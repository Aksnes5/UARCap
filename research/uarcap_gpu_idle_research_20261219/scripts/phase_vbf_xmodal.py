#!/usr/bin/env python3
"""Refined Priority 1/2 exploration using proper cross-modal train_512-internal candidate retrieval.

Why this refined run exists: the first priority-1/2 pass selected train-internal candidate captions by
q_dev vs q_train512 (video-video feature) similarity. To make "legal train-internal candidate knowledge"
a proper retrieval proxy, this run encodes train_512 reference captions with the real frozen X-CLIP
text encoder on GPU and retrieves top candidates by cross-modal cosine(q_dev_visual, text_embedding).
Still strictly train_512 internal only; no external 1.09M pool; no sealed test IDs >=7010; exploratory
only (NOT formal Gate VBF-0 / Gate 0R). Separate directory/cache/report/ledger accounting.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import idle_common as C  # noqa: E402
import phase_vbf as V  # noqa: E402

from uarcap_next_gen.protocol_lock import assert_not_sealed_video_ids  # noqa: E402
from uarcap_next_gen.server_loaders import load_real_xclip_model, load_real_evcap_and_vicuna, resolve_v42_ptb_scorer_class  # noqa: E402
from uarcap_next_gen.u_idf_scorer import EVCapPromptBuilder  # noqa: E402

TEXT_CACHE = C.CACHE / "xclip_train512_all_refs_text_embeds.npz"
XMODAL_P1_ITEMS = C.REPORTS / "priority1_probe_xmodal_items.jsonl"
XMODAL_P1_REPORT = C.REPORTS / "PRIORITY1_VBF_SCALE_TRAINSET_XMODAL_REPORT.json"
XMODAL_P2_ITEMS = C.REPORTS / "priority2_utility_xmodal_items.jsonl"
XMODAL_P2_REPORT = C.REPORTS / "PRIORITY2_UTILITY_PREDICTOR_COMPARISON_XMODAL_REPORT.json"
XMODAL_CAND = C.REPORTS / "TRAIN_INTERNAL_CANDIDATES_XMODAL.json"


def build_xmodal_candidates(scope: dict[str, Any], ledger: Any, phase: str, device: str) -> dict[str, Any]:
    refs = scope["refs"]
    train_vids = sorted(scope["splits"]["train_512_vids"])
    train_src = scope["splits"]["video_to_source"]
    vid_to_row = {v: i for i, v in enumerate(scope["vid_ids"])}
    pairs: list[tuple[str, int, str]] = []
    for tv in train_vids:
        for ri, r in enumerate(refs.get(tv, [])):
            rr = " ".join(str(r).splitlines()).strip()
            if rr:
                pairs.append((tv, ri, rr))
    ident = {
        "schema": "uarcap_gpu_idle_xclip_train512_ref_text_v1",
        "xclip_ckpt_sha256": scope["cfg"]["xclip"]["checkpoint_sha256"],
        "n_captions": len(pairs),
        "captions_sha256": C.sha256_json([p[2] for p in pairs]),
    }
    if TEXT_CACHE.exists():
        z = np.load(TEXT_CACHE, allow_pickle=True)
        meta = json.loads(str(z["meta"].item()))
        if meta.get("identity_sha256") == C.sha256_json(ident):
            emb = np.asarray(z["embeds"], dtype=np.float32)
        else:
            emb = None
    else:
        emb = None
    if emb is None:
        if C.check_preempt_or_budget(ledger, phase, "xmodal_text_load"):
            raise RuntimeError("STOP_BEFORE_XCLIP_LOAD")
        xcfg = scope["cfg"]["xclip"]
        xmodel = load_real_xclip_model(
            xclip_repo_dir=xcfg["repo_dir"], checkpoint_path=xcfg["checkpoint_path"],
            expected_sha256=xcfg["checkpoint_sha256"], device=device,
        )
        xdir = str(xcfg["repo_dir"])
        if xdir not in sys.path:
            sys.path.insert(0, xdir)
        import clip as xclip_clip_pkg  # type: ignore
        texts = [p[2] for p in pairs]
        out = []
        batch = 32
        for st in range(0, len(texts), batch):
            if C.check_preempt_or_budget(ledger, phase, f"xmodal_text_{st}"):
                raise RuntimeError("STOP_DURING_XCLIP_TEXT")
            toks = xclip_clip_pkg.tokenize(texts[st : st + batch], cut=True).to(device)
            with torch.no_grad():
                e = xmodel.encode_text(toks).float()
                e = F.normalize(e, dim=-1)
            out.append(e.detach().cpu().numpy().astype(np.float32))
            if (st // batch + 1) % 10 == 0:
                C.update_state(phase, "ENCODING_TRAIN512_REF_CAPTIONS_XCLIP_TEXT", progress=f"{min(len(texts), st+batch)}/{len(texts)}")
        emb = np.concatenate(out, axis=0)
        tmp = TEXT_CACHE.with_suffix(".tmp.npz")
        np.savez(tmp, embeds=emb, meta=np.asarray(json.dumps({**ident, "identity_sha256": C.sha256_json(ident), "shape": list(emb.shape), "created_utc": C.utc()})))
        os.replace(tmp, TEXT_CACHE)
        del xmodel
        torch.cuda.empty_cache()
    # For each train video, keep best caption embedding (max cosine against each dev query is computed per caption;
    # choose one canonical first nonempty caption per train video to mirror single-caption candidate pool)
    # Use first caption per train video (deterministic), matching pool_captions style.
    first_idx = {}
    for idx, (tv, ri, txt) in enumerate(pairs):
        if tv not in first_idx:
            first_idx[tv] = idx
    cand_tv = [tv for tv in train_vids if tv in first_idx]
    cand_idx = [first_idx[tv] for tv in cand_tv]
    E = emb[cand_idx]
    q = np.load(scope["feat"]["q_train_split1683_path"], mmap_mode="r")
    Q = np.asarray(q, dtype=np.float32)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    out_obj: dict[str, Any] = {
        "schema_version": "uarcap_gpu_idle_train_internal_candidates_xmodal_v1",
        "generated_utc": C.utc(),
        "provenance": "real frozen X-CLIP text encoder on train_512 reference captions; cosine(q_dev_visual, train_512_text_embedding); strictly train_512 references only",
        "n_train_text_candidates": len(cand_tv),
        "eval_videos": {},
    }
    for vid in scope["dev64_vids"]:
        qv = Q[vid_to_row[vid]]
        sims = E @ qv
        order = np.argsort(-sims, kind="stable")
        used_caps = set()
        cands = []
        for idx in order:
            tv = cand_tv[int(idx)]
            if scope["dev64_src"].get(vid) == train_src.get(tv):
                continue
            cap = pairs[cand_idx[int(idx)]][2]
            if cap in used_caps:
                continue
            used_caps.add(cap)
            cands.append({
                "rank": len(cands),
                "train_video_id": tv,
                "train_source_id": train_src.get(tv),
                "xclip_text_cos_sim": round(float(sims[int(idx)]), 6),
                "q_cos_sim": round(float(sims[int(idx)]), 6),
                "caption": cap,
            })
            if len(cands) >= 12:
                break
        if len(cands) < 12:
            raise RuntimeError(f"INSUFFICIENT_XMODAL_CANDIDATES:{vid}:{len(cands)}")
        out_obj["eval_videos"][vid] = {"source_id": scope["dev64_src"].get(vid), "candidates": cands}
    C.atomic_write_json(XMODAL_CAND, out_obj)
    return out_obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
    torch.set_num_threads(2)
    C.install_signal_handlers()
    auth, ledger = C.ensure_authorization_and_ledger()
    phase = "vbf_scale_trainset_xmodal"
    C.update_state(phase, "STARTING", window_start_utc=ledger.snapshot().get("clock_started_utc"), wall_cap_seconds=C.WALL_CAP_SEC)
    # separate report/cache identities for this refined exploratory pass
    V.P1_ITEMS = XMODAL_P1_ITEMS
    V.P1_REPORT = XMODAL_P1_REPORT
    V.P2_ITEMS = XMODAL_P2_ITEMS
    V.P2_REPORT = XMODAL_P2_REPORT
    V.CANDIDATES_REPORT = XMODAL_CAND
    V.CACHE_U_VBF_DIR = C.CACHE / "u_vbf_cache_xmodal"
    V.CACHE_U_SMI_DIR = C.CACHE / "u_smi_cache_xmodal"
    V.MODEL_IDENTITY_TAG = "evcap_vicuna7b_fp16_train512_internal_xmodal_v1"
    scope = V.load_scope()
    try:
        with C.gpu_lock_session(phase):
            dev = args.device
            candidates = build_xmodal_candidates(scope, ledger, phase, dev)
            spec = scope["cfg"]
            evcap, tok, _beam_fn = load_real_evcap_and_vicuna(
                evcap_repo_root=spec["evcap"]["repo_root"],
                evcap_checkpoint_path=spec["evcap"]["checkpoint_path"],
                vicuna_dir=spec["evcap"]["vicuna_dir"],
                expected_ckpt_sha256=spec["evcap"]["checkpoint_sha256"],
                device=dev,
            )
            prompt_text = Path(spec["evcap"]["production_prompt_file_path"]).read_text(encoding="utf-8")
            pb = EVCapPromptBuilder(tok, evcap.llama_model.model.embed_tokens, prompt_template=prompt_text)
            ScorerCls = resolve_v42_ptb_scorer_class()
            train_refs_map = {v: [str(x) for x in scope["refs"][v]] for v in sorted(scope["splits"]["train_512_vids"])}
            ptb = ScorerCls(
                training_refs_by_vid=train_refs_map,
                idf_corpus_video_ids=sorted(scope["splits"]["train_512_vids"]),
                cocoeval_dir=spec["evcap"]["scorer_dir"],
                require_official_ptb=True,
            )
            mean_vis, dev_vis = V.load_or_build_visuals(scope, evcap, tok, device=dev, ledger=ledger, phase=phase)
            r1 = V.run_priority1(scope, candidates, evcap, tok, pb, ptb, mean_vis, dev_vis, device=dev, ledger=ledger, phase=phase)
            r1["candidate_knowledge_variant"] = "xmodal_real_xclip_text_retrieval_train512_only"
            C.atomic_write_json(V.P1_REPORT, r1)
            C.update_state(phase, "PRIORITY1_XMODAL_DONE" if r1.get("status") == "COMPLETE" else "PRIORITY1_XMODAL_INCOMPLETE", progress="probe", report_path=str(V.P1_REPORT))
            if not C.stop_requested():
                r2 = V.run_priority2(scope, candidates, evcap, tok, pb, ptb, mean_vis, dev_vis, device=dev, ledger=ledger, phase=phase)
                r2["candidate_knowledge_variant"] = "xmodal_real_xclip_text_retrieval_train512_only"
                C.atomic_write_json(V.P2_REPORT, r2)
                C.update_state(phase, "PRIORITY2_XMODAL_DONE" if r2.get("status") == "COMPLETE" else "PRIORITY2_XMODAL_INCOMPLETE", progress="utility", report_path=str(V.P2_REPORT))
            final_status = "PREEMPTED" if C.stop_requested() and C.formal_preemption_check()[0] else ("STOPPED" if C.stop_requested() else "COMPLETE")
            C.update_state(phase, final_status, last_ledger_snapshot=ledger.snapshot(output_dir_for_disk_audit=C.ROOT))
            return 0 if final_status == "COMPLETE" else 5
    except Exception as exc:
        C.update_state(phase, "ERROR", note=f"{type(exc).__name__}:{exc}", preempt_reason=C._STOP.get("reason"))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
