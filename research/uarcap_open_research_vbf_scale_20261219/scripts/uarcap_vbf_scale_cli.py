#!/usr/bin/env python3
"""Production CLI for UARCap `VBF-Scale` (`SR-Net + U-VBF + VBF-Decode`).

Subcommands:
  - `verify-protocol`          : Zero-GPU protocol, parameter-count, and module wiring verification.
  - `issue-auth`               : Create explicit per-gate GPU authorization JSON with separated LLM vs Retriever backward caps.
  - `gate-vbf0-probe`          : 15-minute zero-training falsification probe (`VBF` AUROC + 64-video 5-beam `VBF-Decode`).
  - `eval-vbf-decode-zeroshot` : Training-free `VBF-Decode` vs standard 5-beam decoding on saved retrieved captions.
  - `train-and-eval-vbf-scale` : Full 2x2 factorial (`SR-Net` x `VBF-Decode` + `qb_norm_mmr`) across nested small -> large corpora.

All GPU commands enforce:
  1. Explicit `--authorize-gpu` + `--auth-token-file` (`load_and_verify_gpu_authorization`).
  2. Non-blocking server GPU lock (`NonBlockingGPULock`, never interrupts running V3 / V4.2 workers).
  3. Crash-resumable `PersistentGPUBudgetLedger` (`physical_llm_backward_steps == 0` strictly!).
  4. Sealed MSR-VTT test guard (`video7010..video9999` strictly forbidden during dev/training).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_PKG_ROOT = _SCRIPT_DIR.parent
_RESEARCH_ROOT = _PKG_ROOT.parent
for _p in (
    _PKG_ROOT / "src",
    _RESEARCH_ROOT / "uarcap_next_gen_pytorch" / "src",
    _RESEARCH_ROOT / "uarcap_v42_frozen_pilot" / "src",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from uarcap_next_gen.gate2_runner import source_clustered_paired_bootstrap  # noqa: E402
from uarcap_next_gen.gpu_ledger import (  # noqa: E402
    PersistentGPUBudgetLedger,
    create_gate_authorization_payload,
    load_and_verify_gpu_authorization,
)
from uarcap_next_gen.protocol_lock import (  # noqa: E402
    assert_not_sealed_video_ids,
    atomic_write_json,
    read_json,
    sha256_file,
    utc_now_iso,
)
from uarcap_next_gen.server_loaders import (  # noqa: E402
    DEFAULT_GPU_LOCK_PATH,
    NonBlockingGPULock,
    load_real_evcap_and_vicuna,
    load_videoufo_captions_and_sources_chunked,
    project_qformer_cache_to_llama_visual_embeds,
    resolve_qformer_cache_file,
    resolve_v42_ptb_scorer_class,
)
from uarcap_next_gen.u_idf_scorer import EVCapPromptBuilder, TrainingCorpusIDF  # noqa: E402

from uarcap_vbf_scale import (  # noqa: E402
    SRNetConfig,
    ScaleRobustSubmodularRetriever,
    UVBF_CACHE_SALT,
    UVBF_CACHE_SCHEMA_VERSION,
    UVBFUtilityScorer,
    VBFDecodeConfig,
    run_gate_vbf0_probe,
    run_vbf_scale_factorial_shootout,
    vbf_beam_search_decode,
)


def _load_refs_map(path: str | Path) -> dict[str, list[str]]:
    raw = read_json(path)
    if isinstance(raw, Mapping) and "references_by_video" in raw:
        raw = raw["references_by_video"]
    return {str(k): [str(x) for x in v] for k, v in raw.items()}


def _build_ptb_scorer_fn(
    refs_by_vid: Mapping[str, Sequence[str]],
    idf_train_vids: Sequence[str],
):
    assert_not_sealed_video_ids(idf_train_vids, context="build_ptb_scorer_fn_idf")
    ScorerCls = resolve_v42_ptb_scorer_class()
    idf_refs = {str(v): list(refs_by_vid[str(v)]) for v in idf_train_vids}
    scorer = ScorerCls.from_training_references(idf_refs)

    def _score(preds: Mapping[str, str], eval_refs: Mapping[str, Sequence[str]]) -> dict[str, float]:
        out: dict[str, float] = {}
        for vid, pred in preds.items():
            out[str(vid)] = float(scorer.score_single_video(str(pred), list(eval_refs[str(vid)])))
        return out

    return _score


def _load_visual_embeds_for_vids(
    evcap_model: torch.nn.Module,
    vids: Sequence[str],
    *,
    ckpt_sha: str,
    qformer_cache_dir: str | Path,
    qformer_fallback_dir: str | Path | None,
    device: str,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for vid in vids:
        fp = resolve_qformer_cache_file(
            vid,
            checkpoint_sha256=ckpt_sha,
            primary_ckpt_dir=qformer_cache_dir,
            fallback_dir=qformer_fallback_dir,
        )
        arr = np.load(fp)
        out[str(vid)] = project_qformer_cache_to_llama_visual_embeds(evcap_model, arr, device=device)
    return out


def cmd_verify_protocol(args: argparse.Namespace) -> int:
    sr = ScaleRobustSubmodularRetriever(SRNetConfig())
    summary = {
        "schema_version": "uarcap_vbf_scale_protocol_verification_v1",
        "verified_utc": utc_now_iso(),
        "status": "PROTOCOL_VERIFIED",
        "method_name": "VBF-Scale (SR-Net + U-VBF + VBF-Decode)",
        "sr_net_trainable_params": sr.count_trainable_params(),
        "sr_net_default_summary": sr.export_summary(),
        "vbf_decode_default_config": VBFDecodeConfig().to_dict(),
        "u_vbf_cache_schema": UVBF_CACHE_SCHEMA_VERSION,
        "u_vbf_cache_salt": UVBF_CACHE_SALT,
        "frozen_llm_backward_policy": "STRICTLY_ZERO_ALWAYS",
        "recommended_gate_budgets": {
            "gate_vbf0_probe": {
                "max_wall_seconds": 1800.0,
                "max_beam5_decodes": 128,
                "max_u_idf_passes": 0,
                "max_llm_backward_steps": 0,
                "max_retriever_backward_steps": 0,
                "max_vram_gib": 42.0,
            },
            "vbf_scale_dev_shootout_512train_256dev": {
                "max_wall_seconds": 18000.0,
                "max_beam5_decodes": 2560,
                "max_u_idf_passes": 16384,
                "max_llm_backward_steps": 0,
                "max_retriever_backward_steps": 4096,
                "max_vram_gib": 42.0,
            },
        },
        "v42_ptb_scorer_resolved": True,
    }
    try:
        resolve_v42_ptb_scorer_class()
    except Exception as exc:
        summary["v42_ptb_scorer_resolved"] = False
        summary["v42_ptb_scorer_error"] = str(exc)

    if args.out_json:
        atomic_write_json(args.out_json, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_issue_auth(args: argparse.Namespace) -> int:
    payload = create_gate_authorization_payload(
        authorized_gate=str(args.gate),
        max_wall_seconds=float(args.max_wall_seconds),
        max_beam5_decodes=int(args.max_beam5_decodes),
        max_u_idf_passes=int(args.max_u_idf_passes),
        max_llm_backward_steps=int(args.max_llm_backward_steps),
        max_retriever_backward_steps=int(args.max_retriever_backward_steps),
        max_vram_gib=float(args.max_vram_gib),
        issued_by=str(args.issued_by),
        notes=str(args.notes),
    )
    atomic_write_json(args.out_file, payload)
    print(json.dumps({"written": str(args.out_file), "sha256": sha256_file(args.out_file)}, indent=2))
    return 0


def cmd_gate_vbf0_probe(args: argparse.Namespace) -> int:
    auth = load_and_verify_gpu_authorization(args.auth_token_file, expected_gate="gate_vbf0_probe")
    ledger = PersistentGPUBudgetLedger.from_authorization(args.budget_ledger, auth)
    probe_manifest = read_json(args.probe_manifest_json)
    refs_by_vid = _load_refs_map(args.references_json)
    train_vids_for_mean = [str(v) for v in probe_manifest["train_vids_for_mean_visual"]]
    probe_items_raw = list(probe_manifest["probe_items"])
    assert_not_sealed_video_ids(train_vids_for_mean, context="gate_vbf0_train_mean")
    assert_not_sealed_video_ids([str(x["video_id"]) for x in probe_items_raw], context="gate_vbf0_probe_items")

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        evcap_model, tok, _beam_fn = load_real_evcap_and_vicuna(
            evcap_repo_root=args.evcap_repo_root,
            evcap_checkpoint_path=args.evcap_checkpoint,
            vicuna_dir=args.vicuna_dir,
            device=args.device,
        )
        ckpt_sha = sha256_file(args.evcap_checkpoint)
        all_vids = sorted(set(train_vids_for_mean + [str(x["video_id"]) for x in probe_items_raw]))
        vis_map = _load_visual_embeds_for_vids(
            evcap_model,
            all_vids,
            ckpt_sha=ckpt_sha,
            qformer_cache_dir=args.qformer_cache_dir,
            qformer_fallback_dir=args.qformer_fallback_dir,
            device=args.device,
        )
        mean_vis = torch.stack([vis_map[v].detach().float().cpu() for v in train_vids_for_mean], dim=0).mean(dim=0)
        mean_vis = mean_vis.to(device=args.device, dtype=next(iter(vis_map.values())).dtype)

        embed_tokens = evcap_model.llama_model.model.embed_tokens
        pb = EVCapPromptBuilder(tok, embed_tokens)
        scorer_fn = _build_ptb_scorer_fn(refs_by_vid, train_vids_for_mean)

        probe_videos = [
            {
                "video_id": str(it["video_id"]),
                "source_id": str(it.get("source_id", it["video_id"])),
                "visual_embeds": vis_map[str(it["video_id"])],
                "retrieved_captions": [str(c) for c in it["retrieved_captions"]],
                "references": refs_by_vid[str(it["video_id"])],
            }
            for it in probe_items_raw
        ]
        vbf_cfg = VBFDecodeConfig(
            tau_v=float(args.tau_v),
            kappa_v=float(args.kappa_v),
            eta_neg=float(args.eta_neg),
            eos_max_drop=float(args.eos_max_drop),
            num_beams=int(args.num_beams),
            max_new_tokens=int(args.max_new_tokens),
        )
        rep = run_gate_vbf0_probe(
            llama_model=evcap_model.llama_model,
            tokenizer=tok,
            prompt_builder=pb,
            scorer_fn=scorer_fn,
            probe_videos=probe_videos,
            mean_visual_embeds=mean_vis,
            vbf_cfg=vbf_cfg,
            ledger=ledger,
            output_dir=args.output_dir,
            auroc_threshold=float(args.auroc_threshold),
        )
    print(json.dumps({"status": rep["vbf_token_auroc"]["status"], "auroc": rep["vbf_token_auroc"]["auroc"]}, indent=2))
    return 0


def cmd_eval_vbf_decode_zeroshot(args: argparse.Namespace) -> int:
    auth = load_and_verify_gpu_authorization(args.auth_token_file, expected_gate="eval_vbf_decode_zeroshot")
    ledger = PersistentGPUBudgetLedger.from_authorization(args.budget_ledger, auth)
    eval_manifest = read_json(args.eval_manifest_json)
    refs_by_vid = _load_refs_map(args.references_json)
    train_vids = [str(v) for v in eval_manifest["train_vids_for_mean_visual"]]
    eval_items = list(eval_manifest["eval_items"])
    assert_not_sealed_video_ids(train_vids, context="zeroshot_train_mean")
    if not args.allow_external_eval_split:
        assert_not_sealed_video_ids([str(x["video_id"]) for x in eval_items], context="zeroshot_eval_items")

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        evcap_model, tok, _ = load_real_evcap_and_vicuna(
            evcap_repo_root=args.evcap_repo_root,
            evcap_checkpoint_path=args.evcap_checkpoint,
            vicuna_dir=args.vicuna_dir,
            device=args.device,
        )
        ckpt_sha = sha256_file(args.evcap_checkpoint)
        all_vids = sorted(set(train_vids + [str(x["video_id"]) for x in eval_items]))
        vis_map = _load_visual_embeds_for_vids(
            evcap_model,
            all_vids,
            ckpt_sha=ckpt_sha,
            qformer_cache_dir=args.qformer_cache_dir,
            qformer_fallback_dir=args.qformer_fallback_dir,
            device=args.device,
        )
        mean_vis = torch.stack([vis_map[v].detach().float().cpu() for v in train_vids], dim=0).mean(dim=0)
        mean_vis = mean_vis.to(device=args.device, dtype=next(iter(vis_map.values())).dtype)
        pb = EVCapPromptBuilder(tok, evcap_model.llama_model.model.embed_tokens)
        p_m0 = pb.build(mean_vis, []).prompt_embeds

        cfg_vbf = VBFDecodeConfig(
            tau_v=float(args.tau_v),
            kappa_v=float(args.kappa_v),
            eta_neg=float(args.eta_neg),
            eos_max_drop=float(args.eos_max_drop),
            num_beams=int(args.num_beams),
            max_new_tokens=int(args.max_new_tokens),
        )
        cfg_std = VBFDecodeConfig(**{**cfg_vbf.to_dict(), "disabled_passthrough": True})

        preds_std: dict[str, str] = {}
        preds_vbf: dict[str, str] = {}
        source_ids: list[str] = []
        eval_vids: list[str] = []
        for it in eval_items:
            vid = str(it["video_id"])
            eval_vids.append(vid)
            source_ids.append(str(it.get("source_id", vid)))
            caps = [str(c) for c in it["retrieved_captions"]]
            p_vs = pb.build(vis_map[vid], caps).prompt_embeds
            p_v0 = pb.build(vis_map[vid], []).prompt_embeds

            ledger.reserve_beam5_decode()
            t0 = time.perf_counter()
            preds_std[vid] = vbf_beam_search_decode(
                evcap_model.llama_model, tok, prompt_embeds_vs=p_vs, prompt_embeds_v0=p_v0, prompt_embeds_m0=p_m0, cfg=cfg_std
            )["caption"]
            ledger.record_beam5_completion(time.perf_counter() - t0)

            ledger.reserve_beam5_decode()
            t1 = time.perf_counter()
            preds_vbf[vid] = vbf_beam_search_decode(
                evcap_model.llama_model, tok, prompt_embeds_vs=p_vs, prompt_embeds_v0=p_v0, prompt_embeds_m0=p_m0, cfg=cfg_vbf
            )["caption"]
            ledger.record_beam5_completion(time.perf_counter() - t1)

        scorer_fn = _build_ptb_scorer_fn(refs_by_vid, train_vids)
        eval_refs = {v: refs_by_vid[v] for v in eval_vids}
        sc_std = scorer_fn(preds_std, eval_refs)
        sc_vbf = scorer_fn(preds_vbf, eval_refs)
        a_arr = np.asarray([sc_vbf[v] for v in eval_vids], dtype=np.float64)
        b_arr = np.asarray([sc_std[v] for v in eval_vids], dtype=np.float64)
        boot = source_clustered_paired_bootstrap(a_arr, b_arr, source_ids, n_boot=10000, seed=20261219)

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = {
            "schema_version": "uarcap_vbf_decode_zeroshot_v1",
            "generated_utc": utc_now_iso(),
            "n_eval_videos": len(eval_vids),
            "cider_std_mean": round(float(b_arr.mean()), 6),
            "cider_vbf_mean": round(float(a_arr.mean()), 6),
            "paired_bootstrap": boot,
            "vbf_config": cfg_vbf.to_dict(),
            "ledger_snapshot": ledger.snapshot(output_dir_for_disk_audit=out_dir),
        }
        atomic_write_json(out_dir / "VBF_DECODE_ZEROSHOT_REPORT.json", out)
        atomic_write_json(out_dir / "preds_std.json", preds_std)
        atomic_write_json(out_dir / "preds_vbf.json", preds_vbf)
    print(json.dumps({"cider_std": out["cider_std_mean"], "cider_vbf": out["cider_vbf_mean"]}, indent=2))
    return 0


def cmd_train_and_eval_vbf_scale(args: argparse.Namespace) -> int:
    auth = load_and_verify_gpu_authorization(args.auth_token_file, expected_gate="vbf_scale_factorial_shootout")
    ledger = PersistentGPUBudgetLedger.from_authorization(args.budget_ledger, auth)

    # Mandatory compliant isolation receipt check!
    iso = read_json(args.isolation_receipt_json)
    if str(iso.get("status", "")).upper() not in {"DATA_ISOLATION_PASS", "PASS", "ISOLATION_VERIFIED"}:
        raise RuntimeError(f"ISOLATION_GATE_BLOCKED: isolation receipt status={iso.get('status')!r}")

    split_data = read_json(args.split_manifest_json)
    refs_by_vid = _load_refs_map(args.references_json)
    train_meta = list(split_data["train_videos"])
    dev_meta = list(split_data["dev_videos"])
    train_vids = [str(x["video_id"]) for x in train_meta]
    dev_vids = [str(x["video_id"]) for x in dev_meta]
    assert_not_sealed_video_ids(train_vids, context="vbf_scale_cli_train")
    assert_not_sealed_video_ids(dev_vids, context="vbf_scale_cli_dev")

    chain = read_json(args.nested_chain_json)
    small_rows = np.asarray(chain["small_active_rows"], dtype=np.int64)
    large_rows = np.asarray(chain["large_active_rows"], dtype=np.int64)
    E_source = np.load(args.corpus_text_embeds_npy, mmap_mode="r")
    _cids, _srcs, captions_large = load_videoufo_captions_and_sources_chunked(
        args.videoufo_csv, active_row_indices=large_rows.tolist()
    )
    # Build indexable full-length caption lookup mapping only needed rows
    max_row = int(large_rows.max()) + 1
    corpus_captions = [""] * max_row
    for r, cap in zip(sorted(set(large_rows.tolist())), captions_large):
        corpus_captions[int(r)] = str(cap)

    q_feats = np.load(args.query_global_embeds_npy, allow_pickle=True).item()
    tw_feats = np.load(args.temporal_window_embeds_npy, allow_pickle=True).item()

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        evcap_model, tok, _ = load_real_evcap_and_vicuna(
            evcap_repo_root=args.evcap_repo_root,
            evcap_checkpoint_path=args.evcap_checkpoint,
            vicuna_dir=args.vicuna_dir,
            device=args.device,
        )
        ckpt_sha = sha256_file(args.evcap_checkpoint)
        vis_map = _load_visual_embeds_for_vids(
            evcap_model,
            sorted(set(train_vids + dev_vids)),
            ckpt_sha=ckpt_sha,
            qformer_cache_dir=args.qformer_cache_dir,
            qformer_fallback_dir=args.qformer_fallback_dir,
            device=args.device,
        )
        pb = EVCapPromptBuilder(tok, evcap_model.llama_model.model.embed_tokens)
        idf = TrainingCorpusIDF.fit_from_training_references(refs_by_vid, train_vids)
        uvbf = UVBFUtilityScorer(
            evcap_model.llama_model,
            tok,
            idf,
            pb,
            lambda_intrusion=float(args.lambda_intrusion),
            lambda_eos=float(args.lambda_eos),
            cache_dir=Path(args.output_dir) / "u_vbf_cache",
        )
        scorer_fn = _build_ptb_scorer_fn(refs_by_vid, train_vids)

        def _pack(meta_list: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for m in meta_list:
                vid = str(m["video_id"])
                out.append(
                    {
                        "video_id": vid,
                        "source_id": str(m.get("source_id", vid)),
                        "q_global": np.asarray(q_feats[vid], dtype=np.float32),
                        "temporal_windows": np.asarray(tw_feats[vid], dtype=np.float32),
                        "visual_embeds": vis_map[vid],
                        "references": refs_by_vid[vid],
                    }
                )
            return out

        rep = run_vbf_scale_factorial_shootout(
            llama_model=evcap_model.llama_model,
            tokenizer=tok,
            prompt_builder=pb,
            uvbf_scorer=uvbf,
            scorer_fn=scorer_fn,
            E_source=E_source,
            corpus_captions=corpus_captions,
            small_active_rows=small_rows,
            large_active_rows=large_rows,
            train_videos=_pack(train_meta),
            dev_videos=_pack(dev_meta),
            output_dir=args.output_dir,
            sr_cfg=SRNetConfig(rank=int(args.rank)),
            vbf_cfg=VBFDecodeConfig(
                tau_v=float(args.tau_v),
                kappa_v=float(args.kappa_v),
                eta_neg=float(args.eta_neg),
                eos_max_drop=float(args.eos_max_drop),
                num_beams=int(args.num_beams),
                max_new_tokens=int(args.max_new_tokens),
            ),
            ledger=ledger,
            k_eval=int(args.k_eval),
            pool_m_eval=int(args.pool_m_eval),
            n_epochs=int(args.n_epochs),
            device=args.device,
        )
    print(json.dumps({"large_arms": rep["arm_summaries"]["large"], "did": rep["paired_comparisons"]["corpus_scaling_did_vbf_scale_vs_orig"]}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UARCap VBF-Scale CLI")
    sub = p.add_subparsers(dest="command", required=True)

    vp = sub.add_parser("verify-protocol", help="Zero-GPU protocol and module verification")
    vp.add_argument("--out-json", default="")
    vp.set_defaults(func=cmd_verify_protocol)

    ia = sub.add_parser("issue-auth", help="Issue auditable per-gate GPU authorization JSON")
    ia.add_argument("--gate", required=True)
    ia.add_argument("--out-file", required=True)
    ia.add_argument("--max-wall-seconds", type=float, required=True)
    ia.add_argument("--max-beam5-decodes", type=int, required=True)
    ia.add_argument("--max-u-idf-passes", type=int, default=0)
    ia.add_argument("--max-llm-backward-steps", type=int, default=0)
    ia.add_argument("--max-retriever-backward-steps", type=int, default=0)
    ia.add_argument("--max-vram-gib", type=float, default=42.0)
    ia.add_argument("--issued-by", default="operator")
    ia.add_argument("--notes", default="")
    ia.set_defaults(func=cmd_issue_auth)

    def _add_common_gpu_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--authorize-gpu", action="store_true")
        sp.add_argument("--auth-token-file", required=True)
        sp.add_argument("--budget-ledger", required=True)
        sp.add_argument("--gpu-lock-path", default=DEFAULT_GPU_LOCK_PATH)
        sp.add_argument("--evcap-repo-root", required=True)
        sp.add_argument("--evcap-checkpoint", required=True)
        sp.add_argument("--vicuna-dir", required=True)
        sp.add_argument("--qformer-cache-dir", required=True)
        sp.add_argument("--qformer-fallback-dir", default=None)
        sp.add_argument("--references-json", required=True)
        sp.add_argument("--output-dir", required=True)
        sp.add_argument("--device", default="cuda:0")
        sp.add_argument("--tau-v", type=float, default=0.5)
        sp.add_argument("--kappa-v", type=float, default=1.0)
        sp.add_argument("--eta-neg", type=float, default=0.8)
        sp.add_argument("--eos-max-drop", type=float, default=0.0)
        sp.add_argument("--num-beams", type=int, default=5)
        sp.add_argument("--max-new-tokens", type=int, default=20)

    g0 = sub.add_parser("gate-vbf0-probe", help="15-min zero-training VBF AUROC + 64-video VBF-Decode probe")
    _add_common_gpu_args(g0)
    g0.add_argument("--probe-manifest-json", required=True)
    g0.add_argument("--auroc-threshold", type=float, default=0.70)
    g0.set_defaults(func=cmd_gate_vbf0_probe)

    zs = sub.add_parser("eval-vbf-decode-zeroshot", help="Zero-shot VBF-Decode evaluation on retrieved captions")
    _add_common_gpu_args(zs)
    zs.add_argument("--eval-manifest-json", required=True)
    zs.add_argument("--allow-external-eval-split", action="store_true")
    zs.set_defaults(func=cmd_eval_vbf_decode_zeroshot)

    tr = sub.add_parser("train-and-eval-vbf-scale", help="Full 2x2 factorial SR-Net x VBF-Decode shootout")
    _add_common_gpu_args(tr)
    tr.add_argument("--isolation-receipt-json", required=True)
    tr.add_argument("--split-manifest-json", required=True)
    tr.add_argument("--nested-chain-json", required=True)
    tr.add_argument("--corpus-text-embeds-npy", required=True)
    tr.add_argument("--videoufo-csv", required=True)
    tr.add_argument("--query-global-embeds-npy", required=True)
    tr.add_argument("--temporal-window-embeds-npy", required=True)
    tr.add_argument("--rank", type=int, default=32)
    tr.add_argument("--lambda-intrusion", type=float, default=1.5)
    tr.add_argument("--lambda-eos", type=float, default=0.5)
    tr.add_argument("--k-eval", type=int, default=5)
    tr.add_argument("--pool-m-eval", type=int, default=64)
    tr.add_argument("--n-epochs", type=int, default=8)
    tr.set_defaults(func=cmd_train_and_eval_vbf_scale)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
