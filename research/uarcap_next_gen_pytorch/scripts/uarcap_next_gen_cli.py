#!/usr/bin/env python3
"""Production CLI for UARCap Next-Generation PyTorch Verification, Training & Evaluation.

Subcommands:
  verify-assets               Zero-GPU server asset audit (paths/shapes/SHAs).
  recompute-budget            Prints exact Low/Mid/High GPU-h, VRAM, & disk envelope.
  issue-gpu-auth              Zero-GPU helper creating a per-gate authorization JSON template.
  build-gate0-cohort          Build strictly compliant, source-exclusive Gate 0 candidate-set cohort.
  gate0-u-idf-audit           Independent Gate 0 real-model U-IDF vs 5-beam CIDEr verification.
  gate1-stage1-recall-audit   Independent Gate 1 million-scale recall + mandatory U-IDF ceiling + isolation audit.
  vv-abg-compat-check         Independent VV-ABG zero-init + KV-cache + beam-search + grad check.
  gate2-check-ready           Verify Gate 0 & Gate 1 PASS receipts before Gate 2 training.
  gate2-run-retriever-shootout Full resumable Gate 2 training, 8-arm ablation, checkpoints & bootstrap stats.
  gate3-check-ready           Verify Gate 2 + VV-ABG compat PASS receipts before Gate 3 training.
  gate3-run-vv-abg-audit      Full resumable Gate 3 zero-init probe, VV-ABG training, eval & bootstrap stats.

Mandatory Safety & Protocol Contracts:
  - EVERY GPU subcommand requires `--authorize-gpu`, `--auth-token-file` (per-gate JSON),
    `--budget-ledger` (persistent atomic cost/time/VRAM ledger), AND free `/home/bn/videoufo_research/gpu.lock`.
  - IDF tables AND official PTB CIDEr scorers are ALWAYS fit strictly on source-isolated `train_512`
    references per `configs/PROTOCOL_LOCK_GATES.json` (NEVER all 6,513 train videos!).
  - Formal Gate 1, Gate 2, and Gate 3 runs MUST bind to a PASSED media-isolation receipt.
  - Hard-rejects MSR-VTT test2990/test2690 video IDs (`video7010..video9999`).
  - Never modifies V4.2 frozen protocol or interrupts running V3/V4.2 jobs.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uarcap_next_gen.cohort_builder import (
    build_gate0_compliant_cohort,
    extract_source_isolated_splits,
    select_canonical_one_video_per_source,
    validate_gate0_cohort_strict,
    verify_media_isolation_and_e_row_mapping,
)
from uarcap_next_gen.gate2_runner import run_gate2_retriever_shootout
from uarcap_next_gen.gate3_runner import run_gate3_vv_abg_audit
from uarcap_next_gen.gates_runner import (
    assert_gate_prerequisites,
    run_gate0_u_idf_audit,
    run_gate1_stage1_recall_audit,
    run_vv_abg_compatibility_audit,
)
from uarcap_next_gen.gpu_ledger import (
    PersistentGPUBudgetLedger,
    create_gate_authorization_payload,
    load_and_verify_gpu_authorization,
)
from uarcap_next_gen.protocol_lock import (
    assert_not_sealed_video_ids,
    atomic_write_json,
    audit_server_assets,
    load_protocol_lock,
    read_json,
    sha256_file,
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
    resolve_v42_ptb_scorer_class,
)
from uarcap_next_gen.u_idf_scorer import (
    EVCapPromptBuilder,
    TrainingCorpusIDF,
    UIDFReferenceScorer,
)
from uarcap_next_gen.vv_abg_torch import VisualVerifiedAttentionBiasGateTorch


def _cuda_autocast(device_str: str):
    if str(device_str).startswith("cuda") and torch.cuda.is_available():
        return torch.amp.autocast("cuda", enabled=True)
    return contextlib.nullcontext()


def _load_split1683_and_strict_splits(spec: Mapping[str, Any]) -> dict[str, Any]:
    split_manifest = read_json(spec["features"]["source_split_manifest_path"])
    refs_all = read_json(spec["features"]["references_json_path"])
    ids_all = [
        ln.strip()
        for ln in Path(spec["features"]["ids_train_split1683_path"]).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    splits = extract_source_isolated_splits(split_manifest, ids_all)
    vid_to_row = {v: i for i, v in enumerate(ids_all)}
    return {
        "split_manifest": split_manifest,
        "refs_all": refs_all,
        "ids_all": ids_all,
        "vid_to_row": vid_to_row,
        "splits": splits,
    }


def _resolve_brief_ids_path(spec: Mapping[str, Any]) -> str:
    feat = spec["features"]
    p = feat.get("E_videoufo_ids_path") or feat.get("videoufo_brief_ids_path")
    if not p:
        raise KeyError("server_config['features'] missing both 'E_videoufo_ids_path' and 'videoufo_brief_ids_path'")
    return str(p)


def _spot_check_csv_clip_ids(csv_clip_ids: Sequence[str], n_e: int) -> dict[int, str]:
    if not csv_clip_ids:
        return {}
    indices = sorted({0, n_e // 4, n_e // 2, (3 * n_e) // 4, n_e - 1})
    return {i: str(csv_clip_ids[i]) for i in indices if 0 <= i < len(csv_clip_ids)}


def _build_nested_scale_rows(
    compliant_rows: np.ndarray,
    *,
    small_n: int = 100000,
    mid_n: int = 500000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Deterministically build nested compliant scale subsets (`100k` ⊂ `500k` ⊂ `full`)."""
    full_rows = np.asarray(compliant_rows, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(full_rows))
    n_small = min(int(small_n), len(full_rows))
    n_mid = min(int(mid_n), len(full_rows))
    return {
        "100k": np.sort(full_rows[perm[:n_small]]),
        "500k": np.sort(full_rows[perm[:n_mid]]),
        "full": np.sort(full_rows),
    }


def _open_gate_auth_and_ledger(args: argparse.Namespace, *, expected_gate: str) -> tuple[dict[str, Any], PersistentGPUBudgetLedger]:
    if not args.authorize_gpu:
        raise RuntimeError(f"GPU_AUTH_DENIED ({expected_gate}): --authorize-gpu flag is mandatory.")
    auth_rec = load_and_verify_gpu_authorization(args.auth_token_file, expected_gate=expected_gate)
    ledger = PersistentGPUBudgetLedger.from_authorization(args.budget_ledger, auth_rec)
    return auth_rec, ledger


# ---------------------------------------------------------------------------
# Zero-GPU Commands
# ---------------------------------------------------------------------------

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
    """Transparent Low / Mid / High compute & disk envelope (explicitly NOT verified until Gate 0!)."""
    lock = load_protocol_lock()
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
        "schema_version": "uarcap_next_gen_revised_budget_v2",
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


def _cmd_issue_gpu_auth(args: argparse.Namespace) -> int:
    payload = create_gate_authorization_payload(
        authorized_gate=args.gate,
        max_wall_seconds=float(args.max_wall_seconds),
        max_beam5_decodes=int(args.max_beam5_decodes),
        max_u_idf_passes=int(args.max_u_idf_passes),
        max_backward_steps=int(args.max_backward_steps),
        max_retriever_backward_steps=int(args.max_retriever_backward_steps),
        max_vram_gib=float(args.max_vram_gib),
        issued_by=args.issued_by,
        notes=args.notes,
    )
    atomic_write_json(args.output_json, payload)
    print(json.dumps({"auth_file": str(args.output_json), "sha256": sha256_file(args.output_json), "payload": payload}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Gate 0 Compliant Cohort Builder & Audit
# ---------------------------------------------------------------------------

def _cmd_build_gate0_cohort(args: argparse.Namespace) -> int:
    """Build strictly source-exclusive, media-isolated Gate 0 candidate-set cohort JSON."""
    _auth, ledger = _open_gate_auth_and_ledger(args, expected_gate="build_gate0_cohort")
    spec = read_json(args.server_config)
    bundle = _load_split1683_and_strict_splits(spec)
    splits = bundle["splits"]
    vid_to_row = bundle["vid_to_row"]
    refs_all = bundle["refs_all"]

    q_mmap = np.load(spec["features"]["q_train_split1683_path"], mmap_mode="r")
    I_mmap = np.load(spec["features"]["I_train_split1683_path"], mmap_mode="r")
    E_mmap = np.load(spec["features"]["E_videoufo_path"], mmap_mode="r")

    selected = select_canonical_one_video_per_source(
        splits["train_512_vids"],
        splits["video_to_source"],
        n_sources=int(args.n_sources),
        salt="UARCap_NextGen_Gate0_v1",
    )
    csv_cids, _csv_srcs, all_caps = load_videoufo_captions_and_sources_chunked(spec["features"]["videoufo_csv_path"])
    csv_checks = _spot_check_csv_clip_ids(csv_cids, int(E_mmap.shape[0]))
    iso_res = verify_media_isolation_and_e_row_mapping(
        isolation_receipt_path=args.isolation_receipt,
        E_shape=E_mmap.shape,
        videoufo_brief_ids_path=_resolve_brief_ids_path(spec),
        active_row_indices=np.load(args.active_rows_npy).astype(np.int64) if args.active_rows_npy else None,
        query_source_ids=[s for _, s in selected],
        caption_csv_check_rows=csv_checks,
    )

    q_by_vid = {v: np.asarray(q_mmap[vid_to_row[v]], dtype=np.float32) for v, _ in selected}
    I_by_vid = {v: np.asarray(I_mmap[vid_to_row[v]], dtype=np.float32) for v, _ in selected}
    refs_by_vid = {v: list(refs_all[v]) for v, _ in selected}
    ref_q_bank = np.asarray(q_mmap[[vid_to_row[v] for v in splits["train_512_vids"]]], dtype=np.float32)

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        xclip_model = load_real_xclip_model(
            xclip_repo_dir=spec["xclip"]["repo_dir"],
            checkpoint_path=spec["xclip"]["checkpoint_path"],
            expected_sha256=spec["xclip"]["checkpoint_sha256"],
            device=args.device,
        )
        xclip_cond = XCLIPStage2Conditioner(xclip_model, device=args.device)
        adapter = MultiAspectQueryAdapterTorch(embed_dim=512, n_heads=4, n_patches=196).to(args.device).eval()

        cohort = build_gate0_compliant_cohort(
            selected_vid_sources=selected,
            q_by_vid=q_by_vid,
            I_by_vid=I_by_vid,
            refs_by_vid=refs_by_vid,
            E_source=E_mmap,
            clip_ids_all=iso_res["all_clip_ids"],
            caption_lookup_fn=lambda gid: all_caps[int(gid)],
            compliant_active_rows=iso_res["compliant_active_rows"],
            ref_query_bank=ref_q_bank,
            xclip_cond=xclip_cond,
            stage1_adapter=adapter,
            k=int(args.k),
            pool_size=int(args.pool_size),
            chunk_size=int(args.chunk_size),
            provenance_meta={
                "source_split_manifest_sha256": sha256_file(spec["features"]["source_split_manifest_path"]),
                "isolation_receipt_sha256": iso_res["isolation_receipt_sha256"],
                "brief_ids_sha256": iso_res["brief_ids_sha256"],
                "xclip_checkpoint_sha256": spec["xclip"]["checkpoint_sha256"],
                "n_compliant_active_rows": iso_res["n_compliant_active_rows"],
            },
            output_json_path=args.output_json,
        )
        val_rep = validate_gate0_cohort_strict(
            cohort,
            enforce_full_protocol_size=not args.allow_small_cohort,
            forbidden_source_ids=splits["heldout_dev_sources"],
        )
        ledger.log_event("build_gate0_cohort_complete", val_rep)
        ledger.snapshot(output_dir_for_disk_audit=Path(args.output_json).parent)
        print(json.dumps({"cohort_json": str(args.output_json), "validation": val_rep}, indent=2))
    return 0


def _cmd_gate0_u_idf_audit(args: argparse.Namespace) -> int:
    """Independent Gate 0 real-model U-IDF alignment verification on server GPU."""
    _auth, ledger = _open_gate_auth_and_ledger(args, expected_gate="gate0_u_idf_audit")
    spec = read_json(args.server_config)
    bundle = _load_split1683_and_strict_splits(spec)
    splits = bundle["splits"]
    refs_all = bundle["refs_all"]
    cohort_payload = read_json(args.gate0_cohort_json)

    # STRICT PROTOCOL LOCK: IDF & PTB CIDEr scorer fit EXCLUSIVELY on source-isolated `train_512`!
    train512_idf_vids = splits["train_512_vids"]
    corpus_idf = TrainingCorpusIDF.fit_from_training_references(refs_all, train512_idf_vids)
    FrozenPTBCIDErScorer = resolve_v42_ptb_scorer_class()
    ptb_scorer = FrozenPTBCIDErScorer(
        training_refs_by_vid=refs_all,
        idf_corpus_video_ids=train512_idf_vids,
        cocoeval_dir=spec["evcap"]["scorer_dir"],
        require_official_ptb=True,
    )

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

        def _gen_cider(vid: str, caps: Sequence[str], refs: Sequence[str]) -> float:
            built = builder.build(_get_vis(vid), caps)
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            with torch.no_grad(), _cuda_autocast(args.device):
                sent = beam_search_fn(
                    embeddings=built.prompt_embeds,
                    tokenizer=tok,
                    beam_width=5,
                    model=evcap.llama_model,
                )[0]
            pred = str(sent).strip().split("\n")[0].strip()
            return float(ptb_scorer.score_single(vid, pred, refs=refs))

        receipt = run_gate0_u_idf_audit(
            video_items=cohort_payload,
            scorer=scorer,
            get_visual_embeds_fn=_get_vis,
            generate_and_cider_fn=_gen_cider,
            output_dir=args.output_dir,
            enforce_full_protocol_size=not args.allow_small_cohort,
            forbidden_source_ids=splits["heldout_dev_sources"],
            ledger=ledger,
        )
        print(json.dumps({"verdict": receipt["decision"]["verdict"], "metrics": receipt["metrics"], "telemetry": receipt["measured_on_device_telemetry"]}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Gate 1 Stage-1 Million-Scale Recall & Mandatory U-IDF Ceiling Audit
# ---------------------------------------------------------------------------

def _cmd_gate1_stage1_recall_audit(args: argparse.Namespace) -> int:
    """Independent Gate 1 real-model million-scale chunked Stage-1 recall & mandatory U-IDF ceiling audit."""
    _auth, ledger = _open_gate_auth_and_ledger(args, expected_gate="gate1_stage1_recall_audit")
    spec = read_json(args.server_config)
    bundle = _load_split1683_and_strict_splits(spec)
    splits = bundle["splits"]
    vid_to_row = bundle["vid_to_row"]
    refs_all = bundle["refs_all"]

    q_mmap = np.load(spec["features"]["q_train_split1683_path"], mmap_mode="r")
    I_mmap = np.load(spec["features"]["I_train_split1683_path"], mmap_mode="r")
    E_mmap = np.load(spec["features"]["E_videoufo_path"], mmap_mode="r")

    ref_q_bank = np.asarray(q_mmap[[vid_to_row[v] for v in splits["train_512_vids"]]], dtype=np.float32)
    selected_dev = select_canonical_one_video_per_source(
        splits["heldout_dev_vids"],
        splits["video_to_source"],
        n_sources=int(args.n_dev_videos),
        salt="UARCap_NextGen_Gate1_Dev_v1",
    )
    dev_queries = [
        {
            "video_id": v,
            "source_id": s,
            "q": np.asarray(q_mmap[vid_to_row[v]], dtype=np.float32),
            "I": np.asarray(I_mmap[vid_to_row[v]], dtype=np.float32),
            "references": list(refs_all[v]),
        }
        for v, s in selected_dev
    ]

    csv_cids, _csv_srcs, all_caps = load_videoufo_captions_and_sources_chunked(spec["features"]["videoufo_csv_path"])
    csv_checks = _spot_check_csv_clip_ids(csv_cids, int(E_mmap.shape[0]))
    active_rows = np.load(args.active_rows_npy).astype(np.int64) if args.active_rows_npy else None

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        xclip_model = load_real_xclip_model(
            xclip_repo_dir=spec["xclip"]["repo_dir"],
            checkpoint_path=spec["xclip"]["checkpoint_path"],
            expected_sha256=spec["xclip"]["checkpoint_sha256"],
            device=args.device,
        )
        xclip_cond = XCLIPStage2Conditioner(xclip_model, device=args.device)
        adapter = MultiAspectQueryAdapterTorch(embed_dim=512, n_heads=4, n_patches=196).to(args.device).eval()

        u_idf_scorer = None
        get_vis_fn = None
        if not args.skip_u_idf_diagnostic_only:
            # STRICT PROTOCOL LOCK: IDF fit EXCLUSIVELY on `train_512`!
            corpus_idf = TrainingCorpusIDF.fit_from_training_references(refs_all, splits["train_512_vids"])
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

            get_vis_fn = _get_vis

        receipt = run_gate1_stage1_recall_audit(
            dev_queries=dev_queries,
            E_source=E_mmap,
            caption_lookup_fn=lambda gid: all_caps[int(gid)],
            ref_query_bank=ref_q_bank,
            stage1_adapter=adapter,
            xclip_cond=xclip_cond,
            u_idf_scorer=u_idf_scorer,
            get_visual_embeds_fn=get_vis_fn,
            active_row_indices=active_rows,
            isolation_receipt_path=args.isolation_receipt,
            videoufo_brief_ids_path=_resolve_brief_ids_path(spec),
            caption_csv_check_rows=csv_checks,
            require_media_isolation=True,
            pool_size=int(args.pool_size),
            chunk_size=int(args.chunk_size),
            xclip_chunk_size=int(args.xclip_chunk_size),
            u_idf_ceiling_subset_n=int(args.u_idf_subset_n),
            output_dir=args.output_dir,
            ledger=ledger,
        )
        print(json.dumps(receipt, indent=2))
    return 0


# ---------------------------------------------------------------------------
# VV-ABG Compatibility Audit
# ---------------------------------------------------------------------------

def _cmd_vv_abg_compat_check(args: argparse.Namespace) -> int:
    _auth, ledger = _open_gate_auth_and_ledger(args, expected_gate="vv_abg_compat_check")
    spec = read_json(args.server_config)
    assert_not_sealed_video_ids([args.probe_video_id], context="cli.vv_abg_compat")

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
        p_qf = resolve_qformer_cache_file(
            args.probe_video_id,
            checkpoint_sha256=spec["evcap"]["checkpoint_sha256"],
            primary_ckpt_dir=spec["features"]["qformer_cache_ckpt_dir"],
            fallback_dir=spec["features"]["qformer_cache_16x32x768_dir"],
        )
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
            prod_beam_search_fn=beam_search_fn,
            output_dir=args.output_dir,
            ledger=ledger,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["passed"] else 2


# ---------------------------------------------------------------------------
# Gate 2: Check Ready + Full End-to-End Training, 8-Arm Ablation & Bootstrap
# ---------------------------------------------------------------------------

def _cmd_gate2_check_ready(args: argparse.Namespace) -> int:
    assert_gate_prerequisites(
        required_receipts={
            "gate0": (Path(args.gate0_receipt), ("GATE0_PASS", "GATE0_PIVOT_BEAM_DPO")),
            "gate1": (Path(args.gate1_receipt), ("GATE1_PASS", "GATE1_FALLBACK_WIDEN_M")),
        },
        target_gate="gate2_retriever_shootout",
    )
    print(json.dumps({"status": "GATE2_PREREQUISITES_VERIFIED", "ablation_arms": list(ABLATION_PRESETS.keys()) + ["replug_nll"]}, indent=2))
    return 0


def _cmd_gate2_run_retriever_shootout(args: argparse.Namespace) -> int:
    """Full end-to-end Gate 2 training, 8-arm ablation, checkpointing, resume & bootstrap stats."""
    _auth, ledger = _open_gate_auth_and_ledger(args, expected_gate="gate2_retriever_shootout")
    spec = read_json(args.server_config)
    bundle = _load_split1683_and_strict_splits(spec)
    splits = bundle["splits"]
    vid_to_row = bundle["vid_to_row"]
    refs_all = bundle["refs_all"]

    q_mmap = np.load(spec["features"]["q_train_split1683_path"], mmap_mode="r")
    I_mmap = np.load(spec["features"]["I_train_split1683_path"], mmap_mode="r")
    E_mmap = np.load(spec["features"]["E_videoufo_path"], mmap_mode="r")

    train_pairs = select_canonical_one_video_per_source(
        splits["train_512_vids"],
        splits["video_to_source"],
        n_sources=int(args.max_train_sources) if args.max_train_sources > 0 else None,
        salt="UARCap_NextGen_Gate2_Train_v1",
    )
    dev_pairs = select_canonical_one_video_per_source(
        splits["heldout_dev_vids"],
        splits["video_to_source"],
        n_sources=int(args.n_dev_videos),
        salt="UARCap_NextGen_Gate2_Dev_v1",
    )

    train_items = [
        {
            "video_id": v,
            "source_id": s,
            "q": np.asarray(q_mmap[vid_to_row[v]], dtype=np.float32),
            "I": np.asarray(I_mmap[vid_to_row[v]], dtype=np.float32),
            "references": list(refs_all[v]),
        }
        for v, s in train_pairs
    ]
    dev_items = [
        {
            "video_id": v,
            "source_id": s,
            "q": np.asarray(q_mmap[vid_to_row[v]], dtype=np.float32),
            "I": np.asarray(I_mmap[vid_to_row[v]], dtype=np.float32),
            "references": list(refs_all[v]),
        }
        for v, s in dev_pairs
    ]

    csv_cids, _csv_srcs, all_caps = load_videoufo_captions_and_sources_chunked(spec["features"]["videoufo_csv_path"])
    csv_checks = _spot_check_csv_clip_ids(csv_cids, int(E_mmap.shape[0]))
    iso_res = verify_media_isolation_and_e_row_mapping(
        isolation_receipt_path=args.isolation_receipt,
        E_shape=E_mmap.shape,
        videoufo_brief_ids_path=_resolve_brief_ids_path(spec),
        active_row_indices=np.load(args.active_rows_npy).astype(np.int64) if args.active_rows_npy else None,
        query_source_ids=[s for _, s in train_pairs] + [s for _, s in dev_pairs],
        caption_csv_check_rows=csv_checks,
    )
    scale_rows = _build_nested_scale_rows(iso_res["compliant_active_rows"])

    # STRICT PROTOCOL LOCK: IDF & PTB CIDEr fit EXCLUSIVELY on source-isolated `train_512`!
    train512_idf_vids = splits["train_512_vids"]
    corpus_idf = TrainingCorpusIDF.fit_from_training_references(refs_all, train512_idf_vids)
    FrozenPTBCIDErScorer = resolve_v42_ptb_scorer_class()
    ptb_scorer = FrozenPTBCIDErScorer(
        training_refs_by_vid=refs_all,
        idf_corpus_video_ids=train512_idf_vids,
        cocoeval_dir=spec["evcap"]["scorer_dir"],
        require_official_ptb=True,
    )

    arms_arg = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else None

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        xclip_model = load_real_xclip_model(
            xclip_repo_dir=spec["xclip"]["repo_dir"],
            checkpoint_path=spec["xclip"]["checkpoint_path"],
            expected_sha256=spec["xclip"]["checkpoint_sha256"],
            device=args.device,
        )
        xclip_cond = XCLIPStage2Conditioner(xclip_model, device=args.device)
        evcap, tok, beam_search_fn = load_real_evcap_and_vicuna(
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
            cache_dir=Path(args.output_dir) / "u_idf_cache",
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

        def _gen_and_score(vid: str, caps: Sequence[str], refs: Sequence[str]) -> tuple[str, float]:
            built = builder.build(_get_vis(vid), caps)
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            with torch.no_grad(), _cuda_autocast(args.device):
                sent = beam_search_fn(
                    embeddings=built.prompt_embeds,
                    tokenizer=tok,
                    beam_width=5,
                    model=evcap.llama_model,
                )[0]
            pred = str(sent).strip().split("\n")[0].strip()
            return pred, float(ptb_scorer.score_single(vid, pred, refs=refs))

        receipt = run_gate2_retriever_shootout(
            train_items=train_items,
            dev_items=dev_items,
            E_source=E_mmap,
            caption_lookup_fn=lambda gid: all_caps[int(gid)],
            scale_active_rows=scale_rows,
            xclip_cond=xclip_cond,
            u_idf_scorer=u_idf_scorer,
            get_visual_embeds_fn=_get_vis,
            generate_and_cider_fn=_gen_and_score,
            output_dir=args.output_dir,
            gate0_receipt_path=args.gate0_receipt,
            gate1_receipt_path=args.gate1_receipt,
            isolation_receipt_path=args.isolation_receipt,
            videoufo_brief_ids_path=_resolve_brief_ids_path(spec),
            require_media_isolation=True,
            arms_to_run=arms_arg,
            k_values=(5, 7),
            train_scale_key="full",
            small_scale_key="100k",
            pool_size=int(args.pool_size) if args.pool_size > 0 else None,
            chunk_size=int(args.chunk_size),
            n_pointwise_cands=int(args.n_pointwise_cands),
            n_seq_steps=int(args.n_seq_steps),
            n_step_cands=int(args.n_step_cands),
            epochs=int(args.epochs),
            lr=float(args.lr),
            device=args.device,
            ledger=ledger,
        )
        print(json.dumps({"verdict": receipt["decision"]["verdict"], "best_arm": receipt["best_arm_name"], "summary_cider_means": receipt["summary_cider_means"]}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Gate 3: Check Ready + Full End-to-End VV-ABG Training, Eval & Bootstrap
# ---------------------------------------------------------------------------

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


def _cmd_gate3_run_vv_abg_audit(args: argparse.Namespace) -> int:
    """Full end-to-end Gate 3 VV-ABG zero-init probe, resumable training, eval & bootstrap stats."""
    _auth, ledger = _open_gate_auth_and_ledger(args, expected_gate="gate3_vv_abg_dual_side")
    spec = read_json(args.server_config)
    bundle = _load_split1683_and_strict_splits(spec)
    splits = bundle["splits"]
    vid_to_row = bundle["vid_to_row"]
    refs_all = bundle["refs_all"]

    q_mmap = np.load(spec["features"]["q_train_split1683_path"], mmap_mode="r")
    I_mmap = np.load(spec["features"]["I_train_split1683_path"], mmap_mode="r")
    E_mmap = np.load(spec["features"]["E_videoufo_path"], mmap_mode="r")

    train_pairs = select_canonical_one_video_per_source(
        splits["train_512_vids"],
        splits["video_to_source"],
        n_sources=int(args.max_train_sources) if args.max_train_sources > 0 else None,
        salt="UARCap_NextGen_Gate3_Train_v1",
    )
    dev_pairs = select_canonical_one_video_per_source(
        splits["heldout_dev_vids"],
        splits["video_to_source"],
        n_sources=int(args.n_dev_videos),
        salt="UARCap_NextGen_Gate3_Dev_v1",
    )
    train_items = [
        {
            "video_id": v,
            "source_id": s,
            "q": np.asarray(q_mmap[vid_to_row[v]], dtype=np.float32),
            "I": np.asarray(I_mmap[vid_to_row[v]], dtype=np.float32),
            "references": list(refs_all[v]),
        }
        for v, s in train_pairs
    ]
    dev_items = [
        {
            "video_id": v,
            "source_id": s,
            "q": np.asarray(q_mmap[vid_to_row[v]], dtype=np.float32),
            "I": np.asarray(I_mmap[vid_to_row[v]], dtype=np.float32),
            "references": list(refs_all[v]),
        }
        for v, s in dev_pairs
    ]

    csv_cids, _csv_srcs, all_caps = load_videoufo_captions_and_sources_chunked(spec["features"]["videoufo_csv_path"])
    csv_checks = _spot_check_csv_clip_ids(csv_cids, int(E_mmap.shape[0]))
    iso_res = verify_media_isolation_and_e_row_mapping(
        isolation_receipt_path=args.isolation_receipt,
        E_shape=E_mmap.shape,
        videoufo_brief_ids_path=_resolve_brief_ids_path(spec),
        active_row_indices=np.load(args.active_rows_npy).astype(np.int64) if args.active_rows_npy else None,
        query_source_ids=[s for _, s in train_pairs] + [s for _, s in dev_pairs],
        caption_csv_check_rows=csv_checks,
    )
    nested = _build_nested_scale_rows(iso_res["compliant_active_rows"])
    scale_rows = {"clean": nested["100k"], "full": nested["full"]}

    train512_idf_vids = splits["train_512_vids"]
    corpus_idf = TrainingCorpusIDF.fit_from_training_references(refs_all, train512_idf_vids)
    FrozenPTBCIDErScorer = resolve_v42_ptb_scorer_class()
    ptb_scorer = FrozenPTBCIDErScorer(
        training_refs_by_vid=refs_all,
        idf_corpus_video_ids=train512_idf_vids,
        cocoeval_dir=spec["evcap"]["scorer_dir"],
        require_official_ptb=True,
    )

    with NonBlockingGPULock(args.gpu_lock_path, authorized=bool(args.authorize_gpu)):
        xclip_model = load_real_xclip_model(
            xclip_repo_dir=spec["xclip"]["repo_dir"],
            checkpoint_path=spec["xclip"]["checkpoint_path"],
            expected_sha256=spec["xclip"]["checkpoint_sha256"],
            device=args.device,
        )
        xclip_cond = XCLIPStage2Conditioner(xclip_model, device=args.device)
        evcap, tok, beam_search_fn = load_real_evcap_and_vicuna(
            evcap_repo_root=spec["evcap"]["repo_root"],
            evcap_checkpoint_path=spec["evcap"]["checkpoint_path"],
            vicuna_dir=spec["evcap"]["vicuna_dir"],
            expected_ckpt_sha256=spec["evcap"]["checkpoint_sha256"],
            device=args.device,
        )
        if args.enable_grad_checkpointing and hasattr(evcap.llama_model, "gradient_checkpointing_enable"):
            evcap.llama_model.gradient_checkpointing_enable()

        prompt_text = Path(spec["evcap"]["production_prompt_file_path"]).read_text(encoding="utf-8")
        builder = EVCapPromptBuilder(tok, evcap.llama_model.model.embed_tokens, prompt_template=prompt_text)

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

        def _gen_only(prompt_embeds: torch.Tensor) -> str:
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)
            with torch.no_grad(), _cuda_autocast(args.device):
                sent = beam_search_fn(
                    embeddings=prompt_embeds,
                    tokenizer=tok,
                    beam_width=5,
                    model=evcap.llama_model,
                )[0]
            return str(sent).strip().split("\n")[0].strip()

        def _score_cider(vid: str, pred: str, refs: Sequence[str]) -> float:
            return float(ptb_scorer.score_single(vid, pred, refs=refs))

        receipt = run_gate3_vv_abg_audit(
            train_items=train_items,
            dev_items=dev_items,
            E_source=E_mmap,
            caption_lookup_fn=lambda gid: all_caps[int(gid)],
            scale_active_rows=scale_rows,
            xclip_cond=xclip_cond,
            llama_model=evcap.llama_model,
            tokenizer=tok,
            corpus_idf=corpus_idf,
            prompt_builder=builder,
            get_visual_embeds_fn=_get_vis,
            generate_fn=_gen_only,
            score_cider_fn=_score_cider,
            output_dir=args.output_dir,
            gate2_receipt_path=args.gate2_receipt,
            vv_compat_receipt_path=args.vv_compat_receipt,
            best_arm_checkpoint_path=args.best_arm_checkpoint,
            orig_arm_checkpoint_path=args.orig_arm_checkpoint,
            isolation_receipt_path=args.isolation_receipt,
            videoufo_brief_ids_path=_resolve_brief_ids_path(spec),
            require_media_isolation=True,
            clean_scale_key="clean",
            full_scale_key="full",
            k=int(args.k),
            pool_size=int(args.pool_size),
            chunk_size=int(args.chunk_size),
            zero_init_probe_n=int(args.zero_init_probe_n),
            epochs=int(args.epochs),
            refs_per_video_per_epoch=int(args.refs_per_video_per_epoch),
            lr=float(args.lr),
            device=args.device,
            ledger=ledger,
        )
        print(json.dumps({"verdict": receipt["decision"]["verdict"], "summary_cider_means": receipt["summary_cider_means"]}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------

def _add_gpu_auth_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-lock-path", default=DEFAULT_GPU_LOCK_PATH)
    parser.add_argument("--authorize-gpu", action="store_true", required=False)
    parser.add_argument("--auth-token-file", required=True, help="Independent per-gate GPU authorization JSON.")
    parser.add_argument("--budget-ledger", required=True, help="Persistent atomic GPU time/cost/op budget ledger JSON.")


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

    pi = sub.add_parser("issue-gpu-auth", help="Create an explicit per-gate GPU authorization JSON.")
    pi.add_argument("--gate", required=True)
    pi.add_argument("--max-wall-seconds", type=float, required=True)
    pi.add_argument("--max-beam5-decodes", type=int, required=True)
    pi.add_argument("--max-u-idf-passes", type=int, required=True)
    pi.add_argument(
        "--max-backward-steps",
        type=int,
        default=0,
        help="Frozen 7B LLM backward step cap (max_llm_backward_steps); keep strictly 0 for pure-retriever phases.",
    )
    pi.add_argument(
        "--max-retriever-backward-steps",
        type=int,
        default=0,
        help="Independent auditable cap for lightweight retriever/query-adapter backward steps (default 0 fail-closed).",
    )
    pi.add_argument("--max-vram-gib", type=float, default=42.0)
    pi.add_argument("--issued-by", default="operator")
    pi.add_argument("--notes", default="")
    pi.add_argument("--output-json", required=True)
    pi.set_defaults(func=_cmd_issue_gpu_auth)

    pc = sub.add_parser("build-gate0-cohort", help="Generate strictly compliant Gate 0 candidate-set cohort.")
    pc.add_argument("--server-config", required=True)
    pc.add_argument("--isolation-receipt", required=True)
    pc.add_argument("--output-json", required=True)
    pc.add_argument("--n-sources", type=int, default=128)
    pc.add_argument("--k", type=int, default=5)
    pc.add_argument("--pool-size", type=int, default=64)
    pc.add_argument("--chunk-size", type=int, default=32768)
    pc.add_argument("--active-rows-npy", type=str, default=None)
    pc.add_argument("--allow-small-cohort", action="store_true")
    _add_gpu_auth_args(pc)
    pc.set_defaults(func=_cmd_build_gate0_cohort)

    p0 = sub.add_parser("gate0-u-idf-audit", help="Run independent Gate 0 U-IDF vs 5-beam CIDEr audit.")
    p0.add_argument("--server-config", required=True)
    p0.add_argument("--gate0-cohort-json", required=True)
    p0.add_argument("--output-dir", required=True)
    p0.add_argument("--ref-batch-size", type=int, default=10)
    p0.add_argument("--allow-small-cohort", action="store_true")
    _add_gpu_auth_args(p0)
    p0.set_defaults(func=_cmd_gate0_u_idf_audit)

    p1 = sub.add_parser("gate1-stage1-recall-audit", help="Run Gate 1 chunked 1M recall + U-IDF ceiling + isolation audit.")
    p1.add_argument("--server-config", required=True)
    p1.add_argument("--isolation-receipt", required=True)
    p1.add_argument("--output-dir", required=True)
    p1.add_argument("--n-dev-videos", type=int, default=256)
    p1.add_argument("--pool-size", type=int, default=128)
    p1.add_argument("--chunk-size", type=int, default=32768)
    p1.add_argument("--xclip-chunk-size", type=int, default=4096)
    p1.add_argument("--active-rows-npy", type=str, default=None)
    p1.add_argument("--u-idf-subset-n", type=int, default=64)
    p1.add_argument("--ref-batch-size", type=int, default=10)
    p1.add_argument("--skip-u-idf-diagnostic-only", action="store_true", help="Non-formal diagnostic only; CANNOT issue GATE1_PASS.")
    _add_gpu_auth_args(p1)
    p1.set_defaults(func=_cmd_gate1_stage1_recall_audit)

    pv = sub.add_parser("vv-abg-compat-check", help="Verify VV-ABG zero-init + KV-cache + beam + grad on Vicuna.")
    pv.add_argument("--server-config", required=True)
    pv.add_argument("--probe-video-id", default="video2364")
    pv.add_argument("--output-dir", required=True)
    _add_gpu_auth_args(pv)
    pv.set_defaults(func=_cmd_vv_abg_compat_check)

    p2c = sub.add_parser("gate2-check-ready", help="Assert Gate 0 + Gate 1 PASS receipts before Gate 2.")
    p2c.add_argument("--gate0-receipt", required=True)
    p2c.add_argument("--gate1-receipt", required=True)
    p2c.set_defaults(func=_cmd_gate2_check_ready)

    p2r = sub.add_parser("gate2-run-retriever-shootout", help="Run full resumable Gate 2 training, 8-arm ablation & bootstrap.")
    p2r.add_argument("--server-config", required=True)
    p2r.add_argument("--gate0-receipt", required=True)
    p2r.add_argument("--gate1-receipt", required=True)
    p2r.add_argument("--isolation-receipt", required=True)
    p2r.add_argument("--output-dir", required=True)
    p2r.add_argument("--active-rows-npy", type=str, default=None)
    p2r.add_argument("--arms", type=str, default=None, help="Comma-separated subset of locked arms (default: all 8).")
    p2r.add_argument("--max-train-sources", type=int, default=0, help="0 = all train_512 unique sources.")
    p2r.add_argument("--n-dev-videos", type=int, default=256)
    p2r.add_argument("--pool-size", type=int, default=0, help="0 = read recommended_pool_size from Gate 1 receipt.")
    p2r.add_argument("--chunk-size", type=int, default=32768)
    p2r.add_argument("--n-pointwise-cands", type=int, default=16)
    p2r.add_argument("--n-seq-steps", type=int, default=5)
    p2r.add_argument("--n-step-cands", type=int, default=8)
    p2r.add_argument("--epochs", type=int, default=8)
    p2r.add_argument("--lr", type=float, default=2e-2)
    p2r.add_argument("--ref-batch-size", type=int, default=10)
    _add_gpu_auth_args(p2r)
    p2r.set_defaults(func=_cmd_gate2_run_retriever_shootout)

    p3c = sub.add_parser("gate3-check-ready", help="Assert Gate 2 + VV-ABG compat PASS receipts before Gate 3.")
    p3c.add_argument("--gate2-receipt", required=True)
    p3c.add_argument("--vv-compat-receipt", required=True)
    p3c.set_defaults(func=_cmd_gate3_check_ready)

    p3r = sub.add_parser("gate3-run-vv-abg-audit", help="Run full resumable Gate 3 zero-init probe, VV-ABG training & eval.")
    p3r.add_argument("--server-config", required=True)
    p3r.add_argument("--gate2-receipt", required=True)
    p3r.add_argument("--vv-compat-receipt", required=True)
    p3r.add_argument("--isolation-receipt", required=True)
    p3r.add_argument("--output-dir", required=True)
    p3r.add_argument("--active-rows-npy", type=str, default=None)
    p3r.add_argument("--best-arm-checkpoint", type=str, default=None)
    p3r.add_argument("--orig-arm-checkpoint", type=str, default=None)
    p3r.add_argument("--max-train-sources", type=int, default=0)
    p3r.add_argument("--n-dev-videos", type=int, default=256)
    p3r.add_argument("--k", type=int, default=5)
    p3r.add_argument("--pool-size", type=int, default=128)
    p3r.add_argument("--chunk-size", type=int, default=32768)
    p3r.add_argument("--zero-init-probe-n", type=int, default=16)
    p3r.add_argument("--epochs", type=int, default=3)
    p3r.add_argument("--refs-per-video-per-epoch", type=int, default=2)
    p3r.add_argument("--lr", type=float, default=3e-4)
    p3r.add_argument("--enable-grad-checkpointing", action="store_true")
    _add_gpu_auth_args(p3r)
    p3r.set_defaults(func=_cmd_gate3_run_vv_abg_audit)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
