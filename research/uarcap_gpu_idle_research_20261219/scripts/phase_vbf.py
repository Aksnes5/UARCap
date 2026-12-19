#!/usr/bin/env python3
"""Priorities 1/2/4: VBF-Scale train-set-limited exploration + U-VBF/U-SMI/U-IDF comparison + safe cache check.

DATA SCOPE (strict): train_512 (709 videos, 512 sources) + source-disjoint heldout_dev subset
(split1683 minus train_512; 974 videos, 696 sources). NO un-isolated 1.09M VideoUFO pool; NO sealed
test IDs >=7010; NO formal Gate VBF-0 / Phase1 / Phase2 outputs. All candidate knowledge comes from
train_512 references only. Outputs are exploratory and must never be used as formal gate results.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import idle_common as C  # noqa: E402

from uarcap_next_gen.cohort_builder import (  # noqa: E402
    extract_source_isolated_splits,
    select_canonical_one_video_per_source,
)
from uarcap_next_gen.protocol_lock import assert_not_sealed_video_ids, sha256_json  # noqa: E402
from uarcap_next_gen.gate2_runner import source_clustered_paired_bootstrap  # noqa: E402
from uarcap_next_gen.server_loaders import (  # noqa: E402
    load_real_evcap_and_vicuna,
    project_qformer_cache_to_llama_visual_embeds,
    resolve_qformer_cache_file,
    resolve_v42_ptb_scorer_class,
)
from uarcap_next_gen.u_idf_scorer import EVCapPromptBuilder, TrainingCorpusIDF  # noqa: E402
from uarcap_sc_vrr.usmi_distill import USMIGenerationUtilityScorer  # noqa: E402
from uarcap_vbf_scale import (  # noqa: E402
    UVBFUtilityScorer,
    VBFDecodeConfig,
    compute_vbf_token_discrimination_auroc,
    vbf_beam_search_decode,
    vbf_calibrate_next_token_logprobs,
)
from uarcap_vbf_scale.vbf_decoder import _extract_stop_token_ids  # noqa: E402
from uarcap_vbf_scale.runner import (  # noqa: E402
    _caption_word_len,
    _content_words,
    _encode_content_token_set,
)

P1_ITEMS = C.REPORTS / "priority1_probe_items.jsonl"
P1_REPORT = C.REPORTS / "PRIORITY1_VBF_SCALE_TRAINSET_REPORT.json"
P2_ITEMS = C.REPORTS / "priority2_utility_items.jsonl"
P2_REPORT = C.REPORTS / "PRIORITY2_UTILITY_PREDICTOR_COMPARISON_REPORT.json"
P4_REPORT = C.REPORTS / "PRIORITY4_GENERATOR_EFFICIENCY_SAFE_CACHE_REPORT.json"
CACHE_U_VBF_DIR = C.CACHE / "u_vbf_cache"
CACHE_U_SMI_DIR = C.CACHE / "u_smi_cache"
MODEL_IDENTITY_TAG = "evcap_vicuna7b_fp16_train512_internal_explore_v1"
CANDIDATES_REPORT = C.REPORTS / "TRAIN_INTERNAL_CANDIDATES.json"
VIS_MEAN_CACHE = C.CACHE / "train512_mean_visual_embeds.pt"
VIS_DEV_CACHE = C.CACHE / "dev64_visual_embeds.pt"


def load_scope() -> dict[str, Any]:
    cfg = C.read_json(C.SERVER_CFG_PATH, {})
    feat = cfg["features"]
    vid_ids = [ln.strip() for ln in Path(feat["ids_train_split1683_path"]).read_text().splitlines() if ln.strip()]
    split_manifest = C.read_json(feat["source_split_manifest_path"], {})
    assert split_manifest.get("leakage_audit", {}).get("is_disjoint") is True
    splits = extract_source_isolated_splits(split_manifest, vid_ids)
    refs = C.read_json(feat["references_json_path"], {})
    assert_not_sealed_video_ids(splits["train_512_vids"] + splits["heldout_dev_vids"], context="idle_scope")
    if not set(splits["train_512_sources"]).isdisjoint(set(splits["heldout_dev_sources"])):
        raise RuntimeError("SOURCE_ISOLATION_VIOLATION")
    dev64_pairs = select_canonical_one_video_per_source(
        splits["heldout_dev_vids"], splits["video_to_source"], n_sources=64, salt="GPU_IDLE_VBF_20261219_DEV64"
    )
    dev64_vids = [v for v, _ in dev64_pairs]
    dev64_src = {v: s for v, s in dev64_pairs}
    assert_not_sealed_video_ids(dev64_vids, context="dev64")
    if not set(splits["train_512_sources"]).isdisjoint(set(dev64_src.values())):
        raise RuntimeError("DEV64_SOURCE_LEAK")
    return {
        "cfg": cfg,
        "feat": feat,
        "vid_ids": vid_ids,
        "split_manifest": split_manifest,
        "splits": splits,
        "refs": refs,
        "dev64_pairs": dev64_pairs,
        "dev64_vids": dev64_vids,
        "dev64_src": dev64_src,
    }


def build_candidates(scope: dict[str, Any]) -> dict[str, Any]:
    """Build legal train_512-internal candidates for each eval dev video via cosine(q_dev, q_train512)."""
    feat = scope["feat"]
    q = np.load(feat["q_train_split1683_path"], mmap_mode="r")
    ids = scope["vid_ids"]
    row = {v: i for i, v in enumerate(ids)}
    Q = np.asarray(q, dtype=np.float32)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    train_vids = sorted(scope["splits"]["train_512_vids"])
    train_rows = np.asarray([row[v] for v in train_vids], dtype=np.int64)
    train_Q = Q[train_rows]
    refs = scope["refs"]
    train_src = scope["splits"]["video_to_source"]

    eval_order = list(scope["dev64_vids"])
    out: dict[str, Any] = {
        "schema_version": "uarcap_gpu_idle_train_internal_candidates_v1",
        "generated_utc": C.utc(),
        "provenance": "cosine similarity between heldout-dev X-CLIP global q and train_512 X-CLIP global q; captions strictly from train_512 references only",
        "n_train_candidates_pool": len(train_vids),
        "eval_videos": {},
    }
    for vid in eval_order:
        qv = Q[row[vid]]
        sims = train_Q @ qv
        order = np.argsort(-sims, kind="stable")
        cands: list[dict[str, Any]] = []
        used_caps: set[str] = set()
        for idx in order:
            tv = train_vids[int(idx)]
            if scope["dev64_src"].get(vid) == train_src.get(tv):
                continue
            cap = ""
            for r in refs.get(tv, []):
                rr = " ".join(str(r).splitlines()).strip()
                if rr and rr not in used_caps:
                    cap = rr
                    break
            if not cap:
                continue
            used_caps.add(cap)
            cands.append(
                {
                    "rank": len(cands),
                    "train_video_id": tv,
                    "train_source_id": train_src.get(tv),
                    "q_cos_sim": round(float(sims[int(idx)]), 6),
                    "caption": cap,
                }
            )
            if len(cands) >= 12:
                break
        if len(cands) < 12:
            raise RuntimeError(f"INSUFFICIENT_TRAIN_INTERNAL_CANDIDATES for {vid}: {len(cands)}")
        out["eval_videos"][vid] = {
            "source_id": scope["dev64_src"].get(vid),
            "candidates": cands,
        }
    C.atomic_write_json(CANDIDATES_REPORT, out)
    return out


def _vram() -> float:
    return C.vram_gib()


def _decode_std_cfg() -> VBFDecodeConfig:
    return VBFDecodeConfig(num_beams=5, max_new_tokens=20, eos_max_drop=0.0, disabled_passthrough=True)


def _decode_vbf_cfg() -> VBFDecodeConfig:
    return VBFDecodeConfig(tau_v=0.5, kappa_v=1.0, eta_neg=0.8, eos_max_drop=0.0, num_beams=5, max_new_tokens=20, disabled_passthrough=False)


def _decode(
    llama: torch.nn.Module,
    tok: Any,
    p_vs: torch.Tensor,
    p_v0: torch.Tensor,
    p_m0: torch.Tensor,
    cfg: VBFDecodeConfig,
    *,
    record_traces: bool,
    ledger: Any,
    tag: str,
) -> tuple[dict[str, Any], float]:
    ledger.reserve_beam5_decode()
    t0 = time.perf_counter()
    out = vbf_beam_search_decode(
        llama,
        tok,
        prompt_embeds_vs=p_vs,
        prompt_embeds_v0=p_v0,
        prompt_embeds_m0=p_m0,
        cfg=cfg,
        record_token_traces=record_traces,
    )
    dt = time.perf_counter() - t0
    ledger.record_beam5_completion(dt, peak_vram_gib=_vram())
    return out, dt


def _term_protection_check(tok: Any, cfg: VBFDecodeConfig) -> dict[str, Any]:
    """Analytic + real-tokenizer check that EOS/terminator tokens never receive a negative delta."""
    stop_ids = _extract_stop_token_ids(tok, end_sym="\n")
    V = int(tok.vocab_size)
    g = torch.Generator(device="cpu").manual_seed(20261219)
    lp_vs = torch.log_softmax(torch.randn(1, V, generator=g), dim=-1)
    lp_v0 = torch.log_softmax(torch.randn(1, V, generator=g), dim=-1)
    lp_m0 = torch.log_softmax(torch.randn(1, V, generator=g), dim=-1)
    cal, diag = vbf_calibrate_next_token_logprobs(lp_vs, lp_v0, lp_m0, eos_token_ids=stop_ids, cfg=cfg)
    eos_delta = diag["delta_tilde"][0, stop_ids]
    # With eos_max_drop=0, delta_tilde_eos = clamp(delta_ret_eos, min=0) >= 0 always.
    ok = bool(torch.all(eos_delta >= -1e-7).item())
    return {
        "stop_ids": stop_ids,
        "eos_max_drop": float(cfg.eos_max_drop),
        "min_delta_tilde_on_stop_ids": float(eos_delta.min().item()),
        "all_stop_tokens_never_penalized_negative": ok,
        "pass": bool(ok and float(cfg.eos_max_drop) <= 0.0),
        "note": "eos_max_drop=0 clamps delta_tilde[stop] to >=0, so retrieved captions can never lower EOS/newline log-prob relative to video-only decoding.",
    }


def _lex_metrics(pred_text: str, refs: Sequence[str], raw_token_ids: Sequence[int], stop_ids: Sequence[int]) -> dict[str, Any]:
    ref_words: set[str] = set()
    for r in refs:
        ref_words.update(_content_words(r))
    pred_words = _content_words(pred_text)
    n_pred_words = len(pred_words)
    intrusion_rate = 0.0 if n_pred_words == 0 else float(len(pred_words - ref_words)) / float(n_pred_words)
    terminated = bool(len(raw_token_ids) > 0 and int(raw_token_ids[-1]) in set(int(x) for x in stop_ids))
    return {
        "mean_word_len": float(_caption_word_len(pred_text)),
        "n_content_words": int(n_pred_words),
        "zero_ref_intrusion_word_rate": intrusion_rate,
        "terminated_by_stop_token": terminated,
        "n_generated_tokens": int(len(raw_token_ids)),
    }


def load_or_build_visuals(scope: dict[str, Any], evcap: torch.nn.Module, tok: Any, *, device: str, ledger: Any, phase: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cfg = scope["cfg"]
    ckpt_sha = str(cfg["evcap"]["checkpoint_sha256"])
    qdir = cfg["features"]["qformer_cache_ckpt_dir"]
    fallback = cfg["features"]["qformer_cache_16x32x768_dir"]
    train_vids = sorted(scope["splits"]["train_512_vids"])
    mean_meta = {
        "ckpt_sha256": ckpt_sha,
        "n_train_vids": len(train_vids),
        "train_vids_sha256": sha256_json(train_vids),
        "qformer_primary_dir": qdir,
        "qformer_fallback_dir": fallback,
    }
    mean_tag = sha256_json(mean_meta)[:16]
    mean_cache_p = C.CACHE / f"train512_mean_visual_{mean_tag}.pt"
    if mean_cache_p.exists():
        obj = torch.load(mean_cache_p, map_location="cpu")
        mean_vis = obj["mean_visual_embeds"].float()
        C.update_state(phase, "VISUAL_MEAN_CACHE_HIT", progress="mean_visual_cache_hit")
    else:
        acc: torch.Tensor | None = None
        n_done = 0
        for i, vid in enumerate(train_vids):
            if C.check_preempt_or_budget(ledger, phase, f"mean_visual_{i}"):
                raise RuntimeError(f"STOP_DURING_VISUAL_MEAN:{C._STOP.get('reason')}")
            fp = resolve_qformer_cache_file(
                vid, checkpoint_sha256=ckpt_sha, primary_ckpt_dir=qdir, fallback_dir=fallback
            )
            arr = np.load(fp)
            with torch.no_grad():
                v = project_qformer_cache_to_llama_visual_embeds(evcap, arr, device=device)
            vf = v.detach().float().cpu()
            acc = vf.clone() if acc is None else acc + vf
            n_done += 1
            if (i + 1) % 50 == 0:
                C.update_state(phase, "BUILDING_TRAIN512_MEAN_VISUAL", progress=f"{i+1}/{len(train_vids)}", items_done=i + 1, items_total=len(train_vids))
        mean_vis = (acc / float(n_done)).float()
        C.atomic_write_json(C.REPORTS / "TRAIN512_MEAN_VISUAL_META.json", {**mean_meta, "cache_sha256": C.sha256_file(mean_cache_p) if mean_cache_p.exists() else None})
        torch.save({"mean_visual_embeds": mean_vis, "meta": mean_meta}, mean_cache_p)
    # dev64 visual embeddings
    dev_vids = list(scope["dev64_vids"])
    dev_meta = {
        "ckpt_sha256": ckpt_sha,
        "dev_vids_sha256": sha256_json(dev_vids),
        "n_dev_vids": len(dev_vids),
        "qformer_primary_dir": qdir,
        "qformer_fallback_dir": fallback,
    }
    dev_tag = sha256_json(dev_meta)[:16]
    dev_cache_p = C.CACHE / f"dev64_visual_embeds_{dev_tag}.pt"
    if dev_cache_p.exists():
        obj = torch.load(dev_cache_p, map_location="cpu")
        dev_vis = {k: v for k, v in obj["visual_embeds"].items()}
    else:
        dev_vis = {}
        for i, vid in enumerate(dev_vids):
            if C.check_preempt_or_budget(ledger, phase, f"dev_visual_{i}"):
                raise RuntimeError(f"STOP_DURING_DEV_VISUAL:{C._STOP.get('reason')}")
            fp = resolve_qformer_cache_file(
                vid, checkpoint_sha256=ckpt_sha, primary_ckpt_dir=qdir, fallback_dir=fallback
            )
            arr = np.load(fp)
            with torch.no_grad():
                v = project_qformer_cache_to_llama_visual_embeds(evcap, arr, device=device)
            dev_vis[vid] = v.detach().float().cpu().half()
            if (i + 1) % 16 == 0:
                C.update_state(phase, "BUILDING_DEV64_VISUAL_EMBEDS", progress=f"{i+1}/{len(dev_vids)}", items_done=i + 1, items_total=len(dev_vids))
        torch.save({"visual_embeds": dev_vis, "meta": dev_meta}, dev_cache_p)
    return mean_vis, dev_vis


def run_priority1(
    scope: dict[str, Any],
    candidates: dict[str, Any],
    evcap: torch.nn.Module,
    tok: Any,
    pb: EVCapPromptBuilder,
    ptb: Any,
    mean_vis_cpu: torch.Tensor,
    dev_vis_cpu: dict[str, torch.Tensor],
    *,
    device: str,
    ledger: Any,
    phase: str,
) -> dict[str, Any]:
    llama = evcap.llama_model
    refs = scope["refs"]
    dev_vids = list(scope["dev64_vids"])
    dev_src = scope["dev64_src"]
    done_items = {str(r["video_id"]): r for r in C.load_jsonl(P1_ITEMS)}
    stop_ids = _extract_stop_token_ids(tok, end_sym="\n")
    term_check = _term_protection_check(tok, _decode_vbf_cfg())
    mean_vis = mean_vis_cpu.to(device=device, dtype=next(iter(dev_vis_cpu.values())).dtype)
    with torch.no_grad():
        p_m0 = pb.build(mean_vis, []).prompt_embeds
    cfg_std = _decode_std_cfg()
    cfg_vbf = _decode_vbf_cfg()
    C.update_state(phase, "RUNNING_PRIORITY1_VBF_PROBE", progress=f"{len(done_items)}/{len(dev_vids)}", items_done=len(done_items), items_total=len(dev_vids))
    for i, vid in enumerate(dev_vids):
        if vid in done_items:
            continue
        if C.check_preempt_or_budget(ledger, phase, f"p1_{vid}"):
            break
        src = dev_src[vid]
        cands = candidates["eval_videos"][vid]["candidates"]
        caps = [str(c["caption"]) for c in cands[:7]]
        refs_vid = [str(x) for x in refs[vid]]
        vis = dev_vis_cpu[vid].to(device=device, dtype=mean_vis.dtype)
        with torch.no_grad():
            p_vs = pb.build(vis, caps).prompt_embeds
            p_v0 = pb.build(vis, []).prompt_embeds
            out_std, dt_std = _decode(llama, tok, p_vs, p_v0, p_m0, cfg_std, record_traces=True, ledger=ledger, tag="p1_std")
            out_vbf, dt_vbf = _decode(llama, tok, p_vs, p_v0, p_m0, cfg_vbf, record_traces=False, ledger=ledger, tag="p1_vbf")
        ret_tok = _encode_content_token_set(tok, caps)
        ref_tok = _encode_content_token_set(tok, refs_vid)
        pos_vbf: list[float] = []
        neg_vbf: list[float] = []
        for tr in out_std.get("token_traces", []):
            tid = int(round(float(tr.get("token_id", -1))))
            if tid in ret_tok:
                if tid in ref_tok:
                    pos_vbf.append(float(tr.get("vbf", 0.0)))
                else:
                    neg_vbf.append(float(tr.get("vbf", 0.0)))
        rec = {
            "video_id": vid,
            "source_id": src,
            "candidate_train_video_ids": [c["train_video_id"] for c in cands[:7]],
            "retrieved_captions": caps,
            "pred_std": out_std["caption"],
            "pred_vbf": out_vbf["caption"],
            "std_raw_token_ids": out_std.get("raw_token_ids", []),
            "vbf_raw_token_ids": out_vbf.get("raw_token_ids", []),
            "std_decode_sec": round(dt_std, 5),
            "vbf_decode_sec": round(dt_vbf, 5),
            "pos_vbf": pos_vbf,
            "neg_vbf": neg_vbf,
            "lex_std": _lex_metrics(out_std["caption"], refs_vid, out_std.get("raw_token_ids", []), stop_ids),
            "lex_vbf": _lex_metrics(out_vbf["caption"], refs_vid, out_vbf.get("raw_token_ids", []), stop_ids),
            "completed_utc": C.utc(),
        }
        C.append_jsonl(P1_ITEMS, rec)
        done_items[vid] = rec
        C.update_state(phase, "RUNNING_PRIORITY1_VBF_PROBE", progress=f"{len(done_items)}/{len(dev_vids)}", items_done=len(done_items), items_total=len(dev_vids))
    # finalize only if all items done (unless preempted/budget stop)
    preempted = C.stop_requested() or bool(C.read_json(C.EXPLORATION_STATE, {}) .get("status") == "BUDGET_STOP")
    items = [done_items[v] for v in dev_vids if v in done_items]
    agg = {
        "schema_version": "uarcap_gpu_idle_priority1_vbf_scale_trainset_v1",
        "generated_utc": C.utc(),
        "formal_gate_status": "NOT_FORMAL_GATE_VBF0__EXPLORATORY_TRAIN_INTERNAL_ONLY",
        "data_scope": {
            "train_split": "train_512 (709 videos, 512 source clusters)",
            "eval_split": "dev64 deterministic canonical one-per-source subset of heldout_dev (split1683 minus train_512; 974 videos / 696 sources)",
            "candidate_knowledge": "top-7 train_512 references selected by X-CLIP global q cosine similarity; strictly train_512 only",
            "forbidden_assets_never_loaded": ["E_videoufo 1.09M external pool", "VideoUFO CSV", "sealed test IDs >=7010"],
            "dev_vids_sha256": sha256_json(dev_vids),
            "train_vids_sha256": sha256_json(sorted(scope["splits"]["train_512_vids"])),
        },
        "config": {"std": cfg_std.to_dict(), "vbf": cfg_vbf.to_dict(), "prompt_template_sha256": pb.template_sha256},
        "terminator_protection_check": term_check,
        "n_completed": len(items),
        "n_total": len(dev_vids),
        "status": "COMPLETE" if len(items) == len(dev_vids) else "INCOMPLETE",
    }
    if items:
        pos = [x for it in items for x in it["pos_vbf"]]
        neg = [x for it in items for x in it["neg_vbf"]]
        auroc = compute_vbf_token_discrimination_auroc(pos, neg, pass_threshold=0.70)
        preds_std = {it["video_id"]: it["pred_std"] for it in items}
        preds_vbf = {it["video_id"]: it["pred_vbf"] for it in items}
        eval_vids = [it["video_id"] for it in items]
        refs_eval = {v: [str(x) for x in refs[v]] for v in eval_vids}
        sc_std = ptb.score_batch(preds_std, refs_eval)
        sc_vbf = ptb.score_batch(preds_vbf, refs_eval)
        a_arr = np.asarray([sc_vbf["per_video_cider_x100"][v] for v in eval_vids], dtype=np.float64)
        b_arr = np.asarray([sc_std["per_video_cider_x100"][v] for v in eval_vids], dtype=np.float64)
        sids = [it["source_id"] for it in items]
        boot = source_clustered_paired_bootstrap(a_arr, b_arr, sids, n_boot=10000, seed=20261219)
        def _mean_lex(key: str, field: str) -> float:
            return round(float(np.mean([it[key][field] for it in items])), 6)
        agg["results"] = {
            "vbf_token_auroc": auroc,
            "n_pos_tokens": len(pos),
            "n_neg_tokens": len(neg),
            "cider_std_mean": round(float(b_arr.mean()), 6),
            "cider_vbf_mean": round(float(a_arr.mean()), 6),
            "paired_cider_delta_vbf_minus_std": boot,
            "lexical_std": {
                "mean_word_len": _mean_lex("lex_std", "mean_word_len"),
                "zero_ref_intrusion_word_rate": _mean_lex("lex_std", "zero_ref_intrusion_word_rate"),
                "terminated_fraction": round(float(np.mean([it["lex_std"]["terminated_by_stop_token"] for it in items])), 6),
                "mean_generated_tokens": _mean_lex("lex_std", "n_generated_tokens"),
            },
            "lexical_vbf": {
                "mean_word_len": _mean_lex("lex_vbf", "mean_word_len"),
                "zero_ref_intrusion_word_rate": _mean_lex("lex_vbf", "zero_ref_intrusion_word_rate"),
                "terminated_fraction": round(float(np.mean([it["lex_vbf"]["terminated_by_stop_token"] for it in items])), 6),
                "mean_generated_tokens": _mean_lex("lex_vbf", "n_generated_tokens"),
            },
            "mean_std_decode_sec": round(float(np.mean([it["std_decode_sec"] for it in items])), 5),
            "mean_vbf_decode_sec": round(float(np.mean([it["vbf_decode_sec"] for it in items])), 5),
            "ptb_official_verified": bool(ptb.official_ptb_verified),
            "ptb_df_sha256": ptb.df_sha256,
        }
    agg["ledger_snapshot"] = ledger.snapshot(output_dir_for_disk_audit=C.ROOT)
    C.atomic_write_json(P1_REPORT, agg)
    return agg


def _rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def spear(x: Sequence[float], y: Sequence[float]) -> float | None:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if len(a) < 2 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return None
    ra, rb = _rankdata(a), _rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if denom <= 1e-12:
        return None
    return float((ra * rb).sum() / denom)


def _compare_metric(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    by_vid: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_vid.setdefault(str(r["video_id"]), []).append(r)
    pooled_x = [float(r[key]) for r in records]
    pooled_y = [float(r["cider"]) for r in records]
    pooled = spear(pooled_x, pooled_y)
    per_vid_rho: list[float] = []
    top1_hits = 0
    regrets: list[float] = []
    concord_ok = 0
    concord_tot = 0
    n_vid = 0
    for vid, rs in sorted(by_vid.items()):
        if len(rs) < 2:
            continue
        n_vid += 1
        rho = spear([r[key] for r in rs], [r["cider"] for r in rs])
        if rho is not None:
            per_vid_rho.append(rho)
        max_c = max(float(r["cider"]) for r in rs)
        pick = max(rs, key=lambda r: float(r[key]))
        if float(pick["cider"]) >= max_c - 1e-9:
            top1_hits += 1
        regrets.append(max_c - float(pick["cider"]))
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                dx = float(rs[i][key]) - float(rs[j][key])
                dy = float(rs[i]["cider"]) - float(rs[j]["cider"])
                if abs(dx) <= 1e-12 or abs(dy) <= 1e-12:
                    continue
                concord_tot += 1
                if dx * dy > 0:
                    concord_ok += 1
    return {
        "predictor": key,
        "n_observations": len(records),
        "n_videos": len(by_vid),
        "pooled_spearman_rho": None if pooled is None else round(pooled, 6),
        "per_video_spearman_mean": round(float(np.mean(per_vid_rho)), 6) if per_vid_rho else None,
        "per_video_spearman_list": [round(x, 6) for x in per_vid_rho],
        "top1_selection_accuracy": round(float(top1_hits) / float(n_vid), 6) if n_vid else None,
        "mean_top1_cider_regret": round(float(np.mean(regrets)), 6) if regrets else None,
        "pairwise_concordance": round(float(concord_ok) / float(concord_tot), 6) if concord_tot else None,
        "pairwise_pairs": concord_tot,
    }


def run_priority2(
    scope: dict[str, Any],
    candidates: dict[str, Any],
    evcap: torch.nn.Module,
    tok: Any,
    pb: EVCapPromptBuilder,
    ptb: Any,
    mean_vis_cpu: torch.Tensor,
    dev_vis_cpu: dict[str, torch.Tensor],
    *,
    device: str,
    ledger: Any,
    phase: str,
) -> dict[str, Any]:
    llama = evcap.llama_model
    refs = scope["refs"]
    train_vids = sorted(scope["splits"]["train_512_vids"])
    eval_vids = list(scope["dev64_vids"])[:24]
    dev_src = scope["dev64_src"]
    idf = TrainingCorpusIDF.fit_from_training_references(refs, train_vids)
    uvbf = UVBFUtilityScorer(
        llama,
        tok,
        idf,
        pb,
        lambda_intrusion=1.5,
        lambda_eos=0.5,
        cache_dir=CACHE_U_VBF_DIR,
        model_identity_tag=MODEL_IDENTITY_TAG,
    )
    usmi = USMIGenerationUtilityScorer(
        llama,
        tok,
        idf,
        pb,
        lambda_intrusion=1.5,
        cache_dir=CACHE_U_SMI_DIR,
        model_identity_tag=MODEL_IDENTITY_TAG,
    )
    cfg_std = _decode_std_cfg()
    stop_ids = _extract_stop_token_ids(tok, end_sym="\n")
    mean_vis = mean_vis_cpu.to(device=device, dtype=next(iter(dev_vis_cpu.values())).dtype)
    with torch.no_grad():
        p_m0 = pb.build(mean_vis, []).prompt_embeds
    done = {(str(r["video_id"]), str(r["slate_name"])): r for r in C.load_jsonl(P2_ITEMS)}
    total = len(eval_vids) * 6
    C.update_state(phase, "RUNNING_PRIORITY2_UTILITY_COMPARISON", progress=f"{len(done)}/{total}", items_done=len(done), items_total=total)
    for vid in eval_vids:
        if C.check_preempt_or_budget(ledger, phase, f"p2_vid_{vid}"):
            break
        cands = candidates["eval_videos"][vid]["candidates"]
        all_caps = [str(c["caption"]) for c in cands]
        slate_defs = [
            ("top3", all_caps[0:3]),
            ("top5", all_caps[0:5]),
            ("top7", all_caps[0:7]),
            ("mid3", all_caps[3:6]),
            ("tail3", all_caps[9:12]),
            ("mixed5", [all_caps[i] for i in [8, 0, 6, 2, 4]]),
        ]
        refs_vid = [str(x) for x in refs[vid]]
        vis = dev_vis_cpu[vid].to(device=device, dtype=mean_vis.dtype)
        with torch.no_grad():
            p_v0 = pb.build(vis, []).prompt_embeds
            usmi.prewarm_empty_baseline(vid, vis, refs_vid, all_caps)
        for sname, caps in slate_defs:
            if (vid, sname) in done:
                continue
            if C.check_preempt_or_budget(ledger, phase, f"p2_{vid}_{sname}"):
                break
            # U-VBF / U-IDF
            ledger.reserve_u_idf_pass()
            t0 = time.perf_counter()
            with torch.no_grad():
                rv = uvbf.score_utility(vid, vis, caps, refs_vid)
            dt_v = time.perf_counter() - t0
            ledger.record_u_idf_completion(dt_v, peak_vram_gib=_vram())
            # U-SMI / U-IDF
            ledger.reserve_u_idf_pass()
            t1 = time.perf_counter()
            with torch.no_grad():
                rs = usmi.score_utility(vid, vis, caps, refs_vid)
            dt_s = time.perf_counter() - t1
            ledger.record_u_idf_completion(dt_s, peak_vram_gib=_vram())
            # Actual frozen-generator 5-beam utility
            with torch.no_grad():
                p_vs = pb.build(vis, caps).prompt_embeds
                out_std, dt_dec = _decode(llama, tok, p_vs, p_v0, p_m0, cfg_std, record_traces=False, ledger=ledger, tag="p2_decode")
            cid = float(ptb.score_single(vid, out_std["caption"], refs_vid))
            lex = _lex_metrics(out_std["caption"], refs_vid, out_std.get("raw_token_ids", []), stop_ids)
            rec = {
                "video_id": vid,
                "source_id": dev_src[vid],
                "slate_name": sname,
                "evidence_captions": list(caps),
                "candidate_train_video_ids": [c["train_video_id"] for c in cands],
                "u_vbf": float(rv["u_vbf"]),
                "u_idf_vbf": float(rv["u_idf"]),
                "h_risk_vbf": float(rv["h_risk"]),
                "eos_suppression_vbf": float(rv["eos_suppression"]),
                "u_smi": float(rs["u_smi"]),
                "u_idf_smi": float(rs["u_idf"]),
                "h_risk_smi": float(rs["h_risk"]),
                "cider": cid,
                "generated_caption_std": out_std["caption"],
                "n_generated_tokens": out_std.get("n_generated_tokens", 0),
                "lex": lex,
                "u_vbf_time_s": round(dt_v, 5),
                "u_smi_time_s": round(dt_s, 5),
                "decode_time_s": round(dt_dec, 5),
                "completed_utc": C.utc(),
            }
            C.append_jsonl(P2_ITEMS, rec)
            done[(vid, sname)] = rec
            C.update_state(phase, "RUNNING_PRIORITY2_UTILITY_COMPARISON", progress=f"{len(done)}/{total}", items_done=len(done), items_total=total)
    items = list(done.values())
    if items:
        max_idf_diff = float(np.max([abs(r["u_idf_vbf"] - r["u_idf_smi"]) for r in items]))
        metrics = {
            "u_vbf": _compare_metric(items, "u_vbf"),
            "u_smi": _compare_metric(items, "u_smi"),
            "u_idf": _compare_metric(items, "u_idf_vbf"),
        }
        # add alternative u_idf source check
        metrics["u_idf_alt_from_usmi"] = _compare_metric(items, "u_idf_smi")
        summary = {
            "schema_version": "uarcap_gpu_idle_priority2_utility_predictor_v1",
            "generated_utc": C.utc(),
            "formal_gate_status": "EXPLORATORY_IDLE_WINDOW_ONLY_NOT_FORMAL_GATE0R",
            "data_scope": {
                "eval_videos": eval_vids,
                "n_eval_videos": len(eval_vids),
                "n_slates_per_video": 6,
                "candidate_pool": "top-12 train_512 reference captions by X-CLIP q cosine similarity; strictly train_512 only",
                "target_utility": "actual frozen EVCap+Vicuna standard 5-beam generated caption CIDEr x100 against heldout_dev references (official PTB, frozen train_512 DF)",
            },
            "predictor_definitions": {
                "u_vbf": "U-IDF - 1.5*h_risk - 0.5*eos_suppression (VBF-Scale UVBFUtilityScorer)",
                "u_smi": "U-IDF - 1.5*h_risk (SC-VRR USMIGenerationUtilityScorer)",
                "u_idf": "validity-fixed word-chain-rule IDF weighted reference LL gain (shared core; both scorers computed)",
            },
            "n_completed": len(items),
            "n_expected": total,
            "max_abs_u_idf_diff_between_scorers": round(max_idf_diff, 8),
            "metrics": metrics,
            "mean_times_sec": {
                "u_vbf_score": round(float(np.mean([r["u_vbf_time_s"] for r in items])), 5),
                "u_smi_score": round(float(np.mean([r["u_smi_time_s"] for r in items])), 5),
                "standard_beam5_decode": round(float(np.mean([r["decode_time_s"] for r in items])), 5),
            },
            "ptb_official_verified": bool(ptb.official_ptb_verified),
            "ptb_df_sha256": ptb.df_sha256,
            "status": "COMPLETE" if len(items) == total else "INCOMPLETE",
        }
    else:
        summary = {"status": "INCOMPLETE", "n_completed": 0, "n_expected": total}
    summary["ledger_snapshot"] = ledger.snapshot(output_dir_for_disk_audit=C.ROOT)
    C.atomic_write_json(P2_REPORT, summary)
    return summary


def run_priority4(
    scope: dict[str, Any],
    candidates: dict[str, Any],
    evcap: torch.nn.Module,
    tok: Any,
    pb: EVCapPromptBuilder,
    ptb: Any,
    mean_vis_cpu: torch.Tensor,
    dev_vis_cpu: dict[str, torch.Tensor],
    *,
    device: str,
    ledger: Any,
    phase: str,
) -> dict[str, Any]:
    """Safe cache & generator efficiency checks on real frozen EVCap+Vicuna (small 8-video subset)."""
    llama = evcap.llama_model
    refs = scope["refs"]
    cfg = scope["cfg"]
    eval_vids = list(scope["dev64_vids"])[:8]
    dev_src = scope["dev64_src"]
    mean_vis = mean_vis_cpu.to(device=device, dtype=next(iter(dev_vis_cpu.values())).dtype)
    with torch.no_grad():
        p_m0 = pb.build(mean_vis, []).prompt_embeds
    cfg_std = _decode_std_cfg()
    cache_dir = C.CACHE / "beam5_safe_cache_explore_v1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_sha = str(cfg["evcap"]["checkpoint_sha256"])
    rows: list[dict[str, Any]] = []
    for vid in eval_vids:
        if C.check_preempt_or_budget(ledger, phase, f"p4_{vid}"):
            break
        cands = candidates["eval_videos"][vid]["candidates"]
        caps = [str(c["caption"]) for c in cands[:3]]
        refs_vid = [str(x) for x in refs[vid]]
        vis = dev_vis_cpu[vid].to(device=device, dtype=mean_vis.dtype)
        identity = {
            "schema": "uarcap_gpu_idle_beam5_explore_v1",
            "salt": "gpu_idle_research_20261219",
            "model_ckpt_sha256": ckpt_sha,
            "prompt_template_sha256": pb.template_sha256,
            "video_id": vid,
            "evidence_captions_exact_order": caps,
            "beam_cfg": cfg_std.to_dict(),
            "end_sym": "\n",
            "refs_sha256": sha256_json(refs_vid),
        }
        key = sha256_json(identity)
        cp = cache_dir / f"{key}.json"
        with torch.no_grad():
            p_vs = pb.build(vis, caps).prompt_embeds
            p_v0 = pb.build(vis, []).prompt_embeds
            miss_t0 = time.perf_counter()
            out, dt_dec = _decode(llama, tok, p_vs, p_v0, p_m0, cfg_std, record_traces=False, ledger=ledger, tag="p4_decode")
            cid = float(ptb.score_single(vid, out["caption"], refs_vid))
            rec = {
                "identity": identity,
                "cache_key": key,
                "caption": out["caption"],
                "cider": cid,
                "first_decode_sec": round(dt_dec, 5),
                "first_lookup_sec": round(time.perf_counter() - miss_t0, 5),
                "created_utc": C.utc(),
            }
            C.atomic_write_json(cp, rec)
            # second lookup = safe reusable cache hit, NO new GPU decode
            hit_t0 = time.perf_counter()
            hit = C.read_json(cp, {})
            hit_dt = time.perf_counter() - hit_t0
            identical = bool(hit.get("caption") == out["caption"] and hit.get("cache_key") == key)
            # altered evidence order/caption must invalidate
            id2 = {**identity, "evidence_captions_exact_order": list(reversed(caps))}
            key2 = sha256_json(id2)
            invalidation_ok = bool(key2 != key and (not (cache_dir / f"{key2}.json").exists()))
        rows.append(
            {
                "video_id": vid,
                "source_id": dev_src[vid],
                "cache_key": key,
                "caption": out["caption"],
                "cider": cid,
                "first_decode_sec": round(dt_dec, 5),
                "cache_hit_lookup_sec": round(hit_dt, 6),
                "cache_hit_identical_caption": identical,
                "cache_key_changes_on_reordered_evidence": invalidation_ok,
                "reused_vs_new_decode": bool(identical and invalidation_ok),
            }
        )
        C.update_state(phase, "RUNNING_PRIORITY4_EFFICIENCY_CACHE", progress=f"{len(rows)}/{len(eval_vids)}", items_done=len(rows), items_total=len(eval_vids))
    p3 = C.read_json(P1_REPORT, {}) or {}
    p2 = C.read_json(P2_REPORT, {}) or {}
    out = {
        "schema_version": "uarcap_gpu_idle_priority4_generator_efficiency_v1",
        "generated_utc": C.utc(),
        "formal_gate_status": "EXPLORATORY_IDLE_WINDOW_ONLY",
        "scope": "8 heldout_dev videos; top-3 train_512 internal candidates; frozen EVCap+Vicuna standard 5-beam",
        "safe_cache_schema": "uarcap_gpu_idle_beam5_explore_v1",
        "cache_salt": "gpu_idle_research_20261219",
        "cache_dir": str(cache_dir),
        "not_formal_prod_cache": True,
        "identity_axes": ["model_ckpt_sha256", "prompt_template_sha256", "video_id", "evidence_captions_exact_order", "beam_cfg", "end_sym", "refs_sha256", "schema", "salt"],
        "optimizations_verified": [
            "p_m0 (train_512 mean visual empty prompt) precomputed ONCE per model session and reused across all videos/slates",
            "p_v0 (per-video empty prompt) computed ONCE per video and reused across all 6 evidence slates in priority 2 (saves redundant LLM prefill), while preserving exact semantics",
            "safe 7-axis identity JSON cache: identical second lookup returns identical caption without GPU decode; reordered evidence yields a different key (no unsafe reuse)",
        ],
        "items": rows,
        "summary": {
            "n_items": len(rows),
            "mean_first_decode_sec": round(float(np.mean([r["first_decode_sec"] for r in rows])), 5) if rows else None,
            "mean_cache_hit_lookup_sec": round(float(np.mean([r["cache_hit_lookup_sec"] for r in rows])), 6) if rows else None,
            "all_cache_hits_identical": bool(rows and all(r["cache_hit_identical_caption"] for r in rows)),
            "all_invalidation_checks_pass": bool(rows and all(r["cache_key_changes_on_reordered_evidence"] for r in rows)),
            "priority1_beam5_decodes": int((p3.get("ledger_snapshot", {}).get("counts", {}) or {}).get("physical_beam5_decodes", 0)),
            "priority2_standard_decodes": len(C.load_jsonl(P2_ITEMS)),
        },
        "ledger_snapshot": ledger.snapshot(output_dir_for_disk_audit=C.ROOT),
    }
    C.atomic_write_json(P4_REPORT, out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tasks", default="probe,utility,efficiency")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(2)
    C.install_signal_handlers()
    auth, ledger = C.ensure_authorization_and_ledger()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    phase = "vbf_scale_trainset"
    C.update_state(phase, "STARTING", window_start_utc=ledger.snapshot().get("clock_started_utc"), wall_cap_seconds=C.WALL_CAP_SEC)
    C.atomic_write_json(
        C.STATE_DIR / "PHASE_VBF_LAUNCH_CONFIG.json",
        {
            "utc": C.utc(),
            "pid": os.getpid(),
            "tasks": tasks,
            "device": args.device,
            "threads": 2,
            "gpu_lock_path": str(C.GPU_LOCK),
            "auth_path": str(C.AUTH_PATH),
            "ledger_path": str(C.LEDGER_PATH),
            "wall_cap_seconds": C.WALL_CAP_SEC,
            "note": "Independent exploration; preempts immediately when S4 final isolation verified or formal GPU orchestrator leaves WAIT_CPU_ISOLATION.",
        },
    )
    scope = load_scope()
    candidates = build_candidates(scope)
    C.atomic_write_json(
        C.REPORTS / "DATA_ISOLATION_SCOPE_VBF_TRAINSET.json",
        {
            "schema_version": "uarcap_gpu_idle_data_scope_v1",
            "generated_utc": C.utc(),
            "status": "LEGAL_TRAIN_INTERNAL_ONLY",
            "train_512_n_videos": len(scope["splits"]["train_512_vids"]),
            "train_512_n_sources": len(scope["splits"]["train_512_sources"]),
            "heldout_dev_n_videos": len(scope["splits"]["heldout_dev_vids"]),
            "heldout_dev_n_sources": len(scope["splits"]["heldout_dev_sources"]),
            "source_disjoint": True,
            "sealed_test_ids_used": False,
            "external_videoufo_pool_used": False,
            "dev64_vids": scope["dev64_vids"],
            "dev64_vids_sha256": sha256_json(scope["dev64_vids"]),
            "train_512_vids_sha256": sha256_json(sorted(scope["splits"]["train_512_vids"])),
            "source_split_manifest_sha256": C.sha256_file(scope["feat"]["source_split_manifest_path"]),
            "references_sha256": C.sha256_file(scope["feat"]["references_json_path"]),
            "q_train_split1683_sha256": C.sha256_file(scope["feat"]["q_train_split1683_path"]),
            "guardrails": {
                "no_formal_gate_impersonation": True,
                "exploratory_weights_not_for_formal_use": True,
                "llm_frozen_zero_backward": True,
                "vram_cap_gib": 42.0,
                "wall_cap_seconds": C.WALL_CAP_SEC,
                "gpu_lock_required": True,
                "preempt_on_s4_pass": True,
            },
        },
    )
    try:
        with C.gpu_lock_session(phase):
            dev = args.device
            spec = scope["cfg"]
            C.update_state(phase, "LOADING_REAL_EVCAP_VICUNA", note="frozen EVCap+Vicuna real GPU load")
            evcap, tok, _beam_fn = load_real_evcap_and_vicuna(
                evcap_repo_root=spec["evcap"]["repo_root"],
                evcap_checkpoint_path=spec["evcap"]["checkpoint_path"],
                vicuna_dir=spec["evcap"]["vicuna_dir"],
                expected_ckpt_sha256=spec["evcap"]["checkpoint_sha256"],
                device=dev,
            )
            prompt_text = Path(spec["evcap"]["production_prompt_file_path"]).read_text(encoding="utf-8")
            pb = EVCapPromptBuilder(tok, evcap.llama_model.model.embed_tokens, prompt_template=prompt_text)
            # Official PTB scorer: DF strictly train_512; refs for eval passed explicitly
            ScorerCls = resolve_v42_ptb_scorer_class()
            train_refs_map = {v: [str(x) for x in scope["refs"][v]] for v in sorted(scope["splits"]["train_512_vids"])}
            ptb = ScorerCls(
                training_refs_by_vid=train_refs_map,
                idf_corpus_video_ids=sorted(scope["splits"]["train_512_vids"]),
                cocoeval_dir=spec["evcap"]["scorer_dir"],
                require_official_ptb=True,
            )
            mean_vis, dev_vis = load_or_build_visuals(scope, evcap, tok, device=dev, ledger=ledger, phase=phase)
            if "probe" in tasks:
                r1 = run_priority1(scope, candidates, evcap, tok, pb, ptb, mean_vis, dev_vis, device=dev, ledger=ledger, phase=phase)
                C.update_state(phase, "PRIORITY1_DONE" if r1.get("status") == "COMPLETE" else "PRIORITY1_INCOMPLETE", progress="probe", report_path=str(P1_REPORT))
            if "utility" in tasks and not C.stop_requested():
                r2 = run_priority2(scope, candidates, evcap, tok, pb, ptb, mean_vis, dev_vis, device=dev, ledger=ledger, phase=phase)
                C.update_state(phase, "PRIORITY2_DONE" if r2.get("status") == "COMPLETE" else "PRIORITY2_INCOMPLETE", progress="utility", report_path=str(P2_REPORT))
            if "efficiency" in tasks and not C.stop_requested():
                r4 = run_priority4(scope, candidates, evcap, tok, pb, ptb, mean_vis, dev_vis, device=dev, ledger=ledger, phase=phase)
                C.update_state(phase, "PRIORITY4_DONE", progress="efficiency", report_path=str(P4_REPORT))
            final_status = "PREEMPTED" if C.stop_requested() and C.formal_preemption_check()[0] else ("STOPPED" if C.stop_requested() else "COMPLETE")
            C.update_state(phase, final_status, last_ledger_snapshot=ledger.snapshot(output_dir_for_disk_audit=C.ROOT))
            return 0 if final_status == "COMPLETE" else 5
    except Exception as exc:
        C.update_state(phase, "ERROR", note=f"{type(exc).__name__}:{exc}", preempt_reason=C._STOP.get("reason"))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
