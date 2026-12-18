#!/usr/bin/env python3
"""Independent CLI for UARCap Next-Generation PyTorch Verification & Gate Execution.

Subcommands:
  verify-assets             Zero-GPU server asset audit (no assumptions; checks paths/shapes/SHAs).
  recompute-budget          Prints exact decomposed Low/Mid/High GPU-h, VRAM, & disk budget audit.
  gate0-u-idf-audit         Independent Gate 0 real-model U-IDF vs 5-beam CIDEr verification.
  gate1-stage1-recall-audit Independent Gate 1 million-scale chunked Stage-1 recall & ceiling audit.
  vv-abg-compat-check       Independent VV-ABG zero-init + KV-cache + beam-search + grad check.
  gate2-check-ready         Verifies Gate 0 & Gate 1 PASS receipts before Gate 2 training.
  gate3-check-ready         Verifies Gate 2 + VV-ABG compat PASS receipts before Gate 3 training.

Safety:
  - Refuses to touch GPU unless `--authorize-gpu` is explicitly passed AND non-blocking
    `/home/bn/videoufo_research/gpu.lock` is free.
  - Hard-rejects MSR-VTT test2990/test2690 video IDs (`video7010..video9999`).
  - Never modifies V4.2 frozen protocol or old V3 runtime files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uarcap_next_gen.gates_runner import (
    assert_gate_prerequisites,
    run_gate0_u_idf_audit,
    run_gate1_stage1_recall_audit,
    run_vv_abg_compatibility_audit,
)
from uarcap_next_gen.protocol_lock import (
    assert_not_sealed_video_ids,
    atomic_write_json,
    audit_server_assets,
    load_protocol_lock,
    read_json,
)
from uarcap_next_gen.sc_vrss_torch import (
    ABLATION_PRESETS,
    MultiAspectQueryAdapterTorch,
    XCLIPStage2Conditioner,
)
from uarcap_next_gen.server_loaders import (
    DEFAULT_GPU_LOCK_PATH,
    NonBlockingGPULock,
    load_real_evcap_and_vicuna,
    load_real_xclip_model,
    load_videoufo_captions_and_sources_chunked,
    project_qformer_cache_to_llama_visual_embeds,
    resolve_qformer_cache_file,
)
from uarcap_next_gen.u_idf_scorer import (
    EVCapPromptBuilder,
    PRODUCTION_PROMPT_TEMPLATE,
    TrainingCorpusIDF,
    UIDFReferenceScorer,
)
from uarcap_next_gen.vv_abg_torch import VisualVerifiedAttentionBiasGateTorch


def _cmd_verify_assets(args: argparse.Namespace) -> int:
    q_vids = None
    if args.check_qformer_ids_file:
        q_vids = [ln.strip() for ln in Path(args.check_qformer_ids_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    res = audit_server_assets(
        verify_small_sha256=not args.skip_sha256,
        full_scan_E=bool(args.full_scan_e),
        check_qformer_vids=q_vids,
    )
    if args.output_json:
        atomic_write_json(args.output_json, res)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_recompute_budget(args: argparse.Namespace) -> int:
    """Transparent Low / Mid / High compute & disk envelope (explicitly NOT a verified budget until Gate 0!)."""
    lock = load_protocol_lock()
    # Timing assumptions: (low, mid, high) sec/op
    u_idf_s = (0.045, 0.095, 0.220)
    beam5_s = (0.95, 1.35, 2.10)
    xclip_full_s = (1.50, 3.20, 5.50)
    vv_bwd_s = (0.14, 0.28, 0.55)

    def _hrs(low: float, mid: float, high: float) -> dict[str, float]:
        return {"optimistic_h": round(low / 3600.0, 3), "realistic_h": round(mid / 3600.0, 3), "conservative_h": round(high / 3600.0, 3)}

    g0 = _hrs(
        2152 * u_idf_s[0] + 1024 * beam5_s[0] + 60,
        2152 * u_idf_s[1] + 1024 * beam5_s[1] + 90,
        2152 * u_idf_s[2] + 1024 * beam5_s[2] + 150,
    )
    g1 = _hrs(
        75 + 512 * xclip_full_s[0] + 4096 * u_idf_s[0] + 90,
        180 + 512 * xclip_full_s[1] + 4096 * u_idf_s[1] + 150,
        450 + 512 * xclip_full_s[2] + 4096 * u_idf_s[2] + 240,
    )
    g2 = _hrs(
        17920 * u_idf_s[0] + 5700 * beam5_s[0] + 540,
        17920 * u_idf_s[1] + 5700 * beam5_s[1] + 900,
        17920 * u_idf_s[2] + 7168 * beam5_s[2] + 1500,
    )
    g3 = _hrs(
        6381 * vv_bwd_s[0] + 2304 * beam5_s[0] + 300,
        6381 * vv_bwd_s[1] + 2304 * beam5_s[1] + 480,
        6381 * vv_bwd_s[2] + 2304 * beam5_s[2] + 720,
    )
    payload = {
        "schema_version": "uarcap_next_gen_revised_budget_v1",
        "budget_status": "UNVERIFIED_ANALYTICAL_ENVELOPE_MUST_CALIBRATE_IN_GATE0",
        "revokes_earlier_5p5h_single_point_estimate": True,
        "protocol_lock_schema": lock["schema_version"],
        "ablation_arms_count_gate2": len(ABLATION_PRESETS) + 1,
        "gates": {
            "gate0_u_idf_audit": {**g0, "beam5_decodes": 1024, "u_idf_passes": 2152, "peak_vram_gib_range": [18.5, 22.0], "disk_mb": 25},
            "gate1_stage1_recall": {**g1, "beam5_decodes": 0, "u_idf_passes": 4096, "exact_xclip_scans": 512, "peak_vram_gib_range": [18.5, 22.0], "disk_mb": 45},
            "gate0_plus_gate1_first_auth": {
                "optimistic_h": round(g0["optimistic_h"] + g1["optimistic_h"], 3),
                "realistic_h": round(g0["realistic_h"] + g1["realistic_h"], 3),
                "conservative_h": round(g0["conservative_h"] + g1["conservative_h"], 3),
                "disk_mb": 70,
            },
            "gate2_8arm_ablation": {**g2, "beam5_decodes_range": [5700, 7168], "u_idf_passes": 17920, "peak_vram_gib_range": [18.5, 22.0], "disk_mb": 180},
            "gate3_vv_abg": {**g3, "beam5_decodes": 2304, "backward_steps": 6381, "peak_vram_gib_range": [24.0, 31.0], "disk_mb": 60},
        },
    }
    if args.output_json:
        atomic_write_json(args.output_json, payload)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_gate0_u_idf_audit(args: argparse.Namespace) -> int:
    """Independent Gate 0 real-model U-IDF alignment verification on server GPU."""
    spec = read_json(args.server_config)
    cohort_items = read_json(args.gate0_cohort_json)
    assert_not_sealed_video_ids([str(it["video_id"]) for it in cohort_items], context="cli.gate0")

    refs_all = read_json(spec["features"]["references_json_path"])
    allowed_idf_vids = sorted(v for v in refs_all.keys() if int(str(v).replace("video", "")) < 6513)
    corpus_idf = TrainingCorpusIDF.fit_from_training_references(refs_all, allowed_idf_vids)

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        evcap, tok, beam_search_fn = load_real_evcap_and_vicuna(
            evcap_repo_root=spec["evcap"]["repo_root"],
            evcap_checkpoint_path=spec["evcap"]["checkpoint_path"],
            vicuna_dir=spec["evcap"]["vicuna_dir"],
            expected_ckpt_sha256=spec["evcap"]["checkpoint_sha256"],
            device=args.device,
        )
        prompt_text = Path(spec["evcap"]["production_prompt_file_path"]).read_text(encoding="utf-8")
        builder = EVCapPromptBuilder(tok, evcap.llama_model.model.embed_tokens, prompt_template=prompt_text)
        scorer = UIDFReferenceScorer(
            evcap.llama_model,
            tok,
            corpus_idf,
            builder,
            ref_batch_size=int(args.ref_batch_size),
            cache_dir=Path(args.output_dir) / "u_idf_cache",
        )

        # Official PTB CIDEr scorer (reuses existing V4.2 frozen_ptb_scorer without touching V4.2 files!)
        v42_src = Path(__file__).resolve().parents[3] / "uarcap_v42_frozen_pilot" / "src"
        if str(v42_src) not in sys.path:
            sys.path.insert(0, str(v42_src))
        from uarcap_v42_pilot.frozen_ptb_scorer import FrozenPTBCIDErScorer  # type: ignore

        ptb_scorer = FrozenPTBCIDErScorer(
            training_refs_by_vid=refs_all,
            idf_corpus_video_ids=allowed_idf_vids,
            cocoeval_dir=spec["evcap"]["scorer_dir"],
            require_official_ptb=True,
        )

        vis_cache: dict[str, torch.Tensor] = {}

        def _get_vis(vid: str) -> torch.Tensor:
            if vid not in vis_cache:
                p = resolve_qformer_cache_file(
                    vid,
                    checkpoint_sha256=spec["evcap"]["checkpoint_sha256"],
                    primary_ckpt_dir=spec["features"]["qformer_cache_ckpt_dir"],
                    fallback_dir=spec["features"]["qformer_cache_16x32x768_dir"],
                )
                vis_cache[vid] = project_qformer_cache_to_llama_visual_embeds(evcap, np.load(p), device=args.device)
            return vis_cache[vid]

        def _gen_cider(vid: str, caps: list[str], refs: list[str]) -> float:
            built = builder.build(_get_vis(vid), caps)
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=args.device.startswith("cuda")):
                sent = beam_search_fn(
                    embeddings=built.prompt_embeds,
                    tokenizer=tok,
                    beam_width=5,
                    model=evcap.llama_model,
                )[0]
            pred = str(sent).strip().split("\n")[0].strip()
            return float(ptb_scorer.score_single(vid, pred, refs=refs))

        receipt = run_gate0_u_idf_audit(
            video_items=cohort_items,
            scorer=scorer,
            get_visual_embeds_fn=_get_vis,
            generate_and_cider_fn=_gen_cider,
            output_dir=args.output_dir,
        )
        print(json.dumps({"verdict": receipt["decision"]["verdict"], "metrics": receipt["metrics"], "telemetry": receipt["measured_on_device_telemetry"]}, indent=2))
    return 0


def _cmd_gate1_stage1_recall_audit(args: argparse.Namespace) -> int:
    """Independent Gate 1 real-model million-scale chunked Stage-1 recall & ceiling audit."""
    spec = read_json(args.server_config)
    split_manifest = read_json(spec["features"]["source_split_manifest_path"])
    refs_all = read_json(spec["features"]["references_json_path"])

    ids_all = [ln.strip() for ln in Path(spec["features"]["ids_train_split1683_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert_not_sealed_video_ids(ids_all, context="cli.gate1.ids")
    vid_to_row = {v: i for i, v in enumerate(ids_all)}
    q_mmap = np.load(spec["features"]["q_train_split1683_path"], mmap_mode="r")
    I_mmap = np.load(spec["features"]["I_train_split1683_path"], mmap_mode="r")
    E_mmap = np.load(spec["features"]["E_videoufo_path"], mmap_mode="r")

    # Strictly disjoint source split: train_512 -> reference query bank; split1683 \ train_512 -> dev queries
    splits_v = split_manifest.get("splits_videos", {})
    train512_set = set(str(v) for v in splits_v.get("train_512", []))
    ref_bank_vids = [v for v in ids_all if v in train512_set]
    dev_vids = [v for v in ids_all if v not in train512_set][: int(args.n_dev_videos)]
    if not ref_bank_vids or not dev_vids:
        raise RuntimeError("Failed to partition split1683 into disjoint train_512 query bank and dev queries.")
    ref_q_bank = np.asarray(q_mmap[[vid_to_row[v] for v in ref_bank_vids]], dtype=np.float32)

    dev_queries = [
        {
            "video_id": v,
            "q": np.asarray(q_mmap[vid_to_row[v]], dtype=np.float32),
            "I": np.asarray(I_mmap[vid_to_row[v]], dtype=np.float32),
            "references": list(refs_all[v]),
        }
        for v in dev_vids
    ]

    active_rows = None
    if args.active_rows_npy:
        active_rows = np.load(args.active_rows_npy).astype(np.int64)

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        xclip_model = load_real_xclip_model(
            xclip_repo_dir=spec["xclip"]["repo_dir"],
            checkpoint_path=spec["xclip"]["checkpoint_path"],
            expected_sha256=spec["xclip"]["checkpoint_sha256"],
            device=args.device,
        )
        xclip_cond = XCLIPStage2Conditioner(xclip_model, device=args.device)
        adapter = MultiAspectQueryAdapterTorch(embed_dim=512, n_heads=4, n_patches=196).to(args.device).eval()

        # Optional lazy caption lookup for U-IDF ceiling pass
        u_idf_scorer = None
        get_vis_fn = None
        cap_lookup = lambda gid: ""
        if args.with_u_idf_ceiling:
            _cids, _srcs, all_caps = load_videoufo_captions_and_sources_chunked(spec["features"]["videoufo_csv_path"])
            cap_lookup = lambda gid: all_caps[int(gid)]
            allowed_idf_vids = sorted(v for v in refs_all.keys() if int(str(v).replace("video", "")) < 6513)
            corpus_idf = TrainingCorpusIDF.fit_from_training_references(refs_all, allowed_idf_vids)
            evcap, tok, _ = load_real_evcap_and_vicuna(
                evcap_repo_root=spec["evcap"]["repo_root"],
                evcap_checkpoint_path=spec["evcap"]["checkpoint_path"],
                vicuna_dir=spec["evcap"]["vicuna_dir"],
                expected_ckpt_sha256=spec["evcap"]["checkpoint_sha256"],
                device=args.device,
            )
            prompt_text = Path(spec["evcap"]["production_prompt_file_path"]).read_text(encoding="utf-8")
            builder = EVCapPromptBuilder(tok, evcap.llama_model.model.embed_tokens, prompt_template=prompt_text)
            u_idf_scorer = UIDFReferenceScorer(
                evcap.llama_model,
                tok,
                corpus_idf,
                builder,
                ref_batch_size=int(args.ref_batch_size),
                cache_dir=Path(args.output_dir) / "gate1_u_idf_cache",
            )

            def _get_vis(vid: str) -> torch.Tensor:
                p = resolve_qformer_cache_file(
                    vid,
                    checkpoint_sha256=spec["evcap"]["checkpoint_sha256"],
                    primary_ckpt_dir=spec["features"]["qformer_cache_ckpt_dir"],
                    fallback_dir=spec["features"]["qformer_cache_16x32x768_dir"],
                )
                return project_qformer_cache_to_llama_visual_embeds(evcap, np.load(p), device=args.device)

            get_vis_fn = _get_vis

        receipt = run_gate1_stage1_recall_audit(
            dev_queries=dev_queries,
            E_source=E_mmap,
            caption_lookup_fn=cap_lookup,
            ref_query_bank=ref_q_bank,
            stage1_adapter=adapter,
            xclip_cond=xclip_cond,
            u_idf_scorer=u_idf_scorer,
            get_visual_embeds_fn=get_vis_fn,
            active_row_indices=active_rows,
            pool_size=int(args.pool_size),
            chunk_size=int(args.chunk_size),
            xclip_chunk_size=int(args.xclip_chunk_size),
            u_idf_ceiling_subset_n=int(args.u_idf_subset_n),
            output_dir=args.output_dir,
        )
        print(json.dumps(receipt, indent=2))
    return 0


def _cmd_vv_abg_compat_check(args: argparse.Namespace) -> int:
    spec = read_json(args.server_config)
    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        evcap, tok, _ = load_real_evcap_and_vicuna(
            evcap_repo_root=spec["evcap"]["repo_root"],
            evcap_checkpoint_path=spec["evcap"]["checkpoint_path"],
            vicuna_dir=spec["evcap"]["vicuna_dir"],
            expected_ckpt_sha256=spec["evcap"]["checkpoint_sha256"],
            device=args.device,
        )
        prompt_text = Path(spec["evcap"]["production_prompt_file_path"]).read_text(encoding="utf-8")
        builder = EVCapPromptBuilder(tok, evcap.llama_model.model.embed_tokens, prompt_template=prompt_text)
        p_qf = resolve_qformer_cache_file(
            args.probe_video_id,
            checkpoint_sha256=spec["evcap"]["checkpoint_sha256"],
            primary_ckpt_dir=spec["features"]["qformer_cache_ckpt_dir"],
            fallback_dir=spec["features"]["qformer_cache_16x32x768_dir"],
        )
        assert_not_sealed_video_ids([args.probe_video_id], context="cli.vv_abg_compat")
        vis = project_qformer_cache_to_llama_visual_embeds(evcap, np.load(p_qf), device=args.device)
        n_layers = len(evcap.llama_model.model.layers)
        hidden = int(vis.shape[-1])
        vv = VisualVerifiedAttentionBiasGateTorch(hidden_size=hidden, num_llama_layers=n_layers).to(args.device)
        rep = run_vv_abg_compatibility_audit(
            llama_model=evcap.llama_model,
            tokenizer=tok,
            prompt_builder=builder,
            vv_abg=vv,
            visual_embeds=vis,
            sample_captions=["a person riding a camel in the desert", "a robotic arm in a laboratory"],
            sample_reference="a man is riding a camel across the sand",
            beam_width=5,
            max_new_tokens=16,
            output_dir=args.output_dir,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["passed"] else 2


def _cmd_gate2_check_ready(args: argparse.Namespace) -> int:
    assert_gate_prerequisites(
        required_receipts={
            "gate0": (Path(args.gate0_receipt), ("GATE0_PASS", "GATE0_PIVOT_BEAM_DPO")),
            "gate1": (Path(args.gate1_receipt), ("GATE1_PASS", "GATE1_FALLBACK_WIDEN_M")),
        },
        target_gate="gate2_retriever_shootout",
    )
    print(json.dumps({"status": "GATE2_PREREQUISITES_VERIFIED", "ablation_arms": list(ABLATION_PRESETS.keys())}, indent=2))
    return 0


def _cmd_gate3_check_ready(args: argparse.Namespace) -> int:
    assert_gate_prerequisites(
        required_receipts={
            "gate2": (Path(args.gate2_receipt), ("GATE2_PASS",)),
            "vv_abg_compat": (Path(args.vv_compat_receipt), ("PASS",)),
        },
        target_gate="gate3_vv_abg_dual_side",
    )
    print(json.dumps({"status": "GATE3_PREREQUISITES_VERIFIED"}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UARCap Next-Gen PyTorch CLI (U-IDF / SC-VRSS / VV-ABG)")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("verify-assets", help="Zero-GPU runtime check of all server assets.")
    pa.add_argument("--skip-sha256", action="store_true")
    pa.add_argument("--full-scan-e", action="store_true")
    pa.add_argument("--check-qformer-ids-file", type=str, default=None)
    pa.add_argument("--output-json", type=str, default=None)
    pa.set_defaults(func=_cmd_verify_assets)

    pb = sub.add_parser("recompute-budget", help="Print decomposed Low/Mid/High compute/VRAM/disk audit.")
    pb.add_argument("--output-json", type=str, default=None)
    pb.set_defaults(func=_cmd_recompute_budget)

    p0 = sub.add_parser("gate0-u-idf-audit", help="Run independent Gate 0 U-IDF vs 5-beam CIDEr audit.")
    p0.add_argument("--server-config", required=True)
    p0.add_argument("--gate0-cohort-json", required=True)
    p0.add_argument("--output-dir", required=True)
    p0.add_argument("--device", default="cuda:0")
    p0.add_argument("--ref-batch-size", type=int, default=10)
    p0.add_argument("--gpu-lock-path", default=DEFAULT_GPU_LOCK_PATH)
    p0.add_argument("--authorize-gpu", action="store_true")
    p0.set_defaults(func=_cmd_gate0_u_idf_audit)

    p1 = sub.add_parser("gate1-stage1-recall-audit", help="Run independent Gate 1 chunked 1M recall audit.")
    p1.add_argument("--server-config", required=True)
    p1.add_argument("--output-dir", required=True)
    p1.add_argument("--device", default="cuda:0")
    p1.add_argument("--n-dev-videos", type=int, default=256)
    p1.add_argument("--pool-size", type=int, default=128)
    p1.add_argument("--chunk-size", type=int, default=32768)
    p1.add_argument("--xclip-chunk-size", type=int, default=4096)
    p1.add_argument("--active-rows-npy", type=str, default=None)
    p1.add_argument("--with-u-idf-ceiling", action="store_true")
    p1.add_argument("--u-idf-subset-n", type=int, default=64)
    p1.add_argument("--ref-batch-size", type=int, default=10)
    p1.add_argument("--gpu-lock-path", default=DEFAULT_GPU_LOCK_PATH)
    p1.add_argument("--authorize-gpu", action="store_true")
    p1.set_defaults(func=_cmd_gate1_stage1_recall_audit)

    pv = sub.add_parser("vv-abg-compat-check", help="Verify VV-ABG zero-init + KV-cache + beam + grad on Vicuna.")
    pv.add_argument("--server-config", required=True)
    pv.add_argument("--probe-video-id", default="video2364")
    pv.add_argument("--output-dir", required=True)
    pv.add_argument("--device", default="cuda:0")
    pv.add_argument("--gpu-lock-path", default=DEFAULT_GPU_LOCK_PATH)
    pv.add_argument("--authorize-gpu", action="store_true")
    pv.set_defaults(func=_cmd_vv_abg_compat_check)

    p2 = sub.add_parser("gate2-check-ready", help="Assert Gate 0 + Gate 1 PASS receipts before Gate 2.")
    p2.add_argument("--gate0-receipt", required=True)
    p2.add_argument("--gate1-receipt", required=True)
    p2.set_defaults(func=_cmd_gate2_check_ready)

    p3 = sub.add_parser("gate3-check-ready", help="Assert Gate 2 + VV-ABG compat PASS receipts before Gate 3.")
    p3.add_argument("--gate2-receipt", required=True)
    p3.add_argument("--vv-compat-receipt", required=True)
    p3.set_defaults(func=_cmd_gate3_check_ready)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
