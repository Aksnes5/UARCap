"""Unified Python CLI for UARCap Route F (local development + BN server deployment)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .config import DEFAULT_CONFIG_PATH, MODULE_ROOT, load_config
from .dual_protocol_runner import run_dual_protocol
from .evidence_builder import BUDGETS, CUE_CONDITIONS
from .packager import package_route_f_results
from .preflight import run_preflight
from .sample_planner import build_route_f_manifests
from .stats_analyzer import analyze_route_f_run
from .watchdog import run_watchdog_patrol


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="uarcap-route-f", description="UARCap Route F Cross-Protocol CLI")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    sub = ap.add_subparsers(dest="command", required=True)

    # 1. build-manifests
    p_bm = sub.add_parser("build-manifests", help="Deterministically build frozen pilot/formal/reserve manifests")
    p_bm.add_argument("--source-manifest", type=Path, required=True)
    p_bm.add_argument("--out-dir", type=Path, default=MODULE_ROOT / "manifests")
    p_bm.add_argument("--skip-source-sha", action="store_true")

    # 2. preflight
    p_pf = sub.add_parser("preflight", help="Verify BN server checkpoints, caches, videos, GPU, and disk")
    p_pf.add_argument("--pilot-manifest", type=Path, default=MODULE_ROOT / "manifests" / "ROUTE_F_PILOT_MANIFEST.jsonl")
    p_pf.add_argument("--formal-manifest", type=Path, default=MODULE_ROOT / "manifests" / "ROUTE_F_FORMAL_MANIFEST.jsonl")
    p_pf.add_argument("--out-receipt", type=Path, required=True)
    p_pf.add_argument("--skip-checkpoint-sha", action="store_true")
    p_pf.add_argument("--no-require-gpu", action="store_true")
    p_pf.add_argument("--source-git-sha", default=None)

    # 3. run-pilot
    p_pi = sub.add_parser("run-pilot", help="Run source-disjoint technical pilot and evaluate technical gate")
    p_pi.add_argument("--manifest", type=Path, default=MODULE_ROOT / "manifests" / "ROUTE_F_PILOT_MANIFEST.jsonl")
    p_pi.add_argument("--out-dir", type=Path, required=True)
    p_pi.add_argument("--video-dir", type=Path, default=None)
    p_pi.add_argument("--limit-items", type=int, default=0)
    p_pi.add_argument("--device", default="cuda:0")
    p_pi.add_argument("--mock-backend", action="store_true")
    p_pi.add_argument("--source-git-sha", default=None)

    # 4. run-formal
    p_fo = sub.add_parser("run-formal", help="Run gated formal Route F experiment (requires preflight + pilot + author approval)")
    p_fo.add_argument("--manifest", type=Path, default=MODULE_ROOT / "manifests" / "ROUTE_F_FORMAL_MANIFEST.jsonl")
    p_fo.add_argument("--out-dir", type=Path, required=True)
    p_fo.add_argument("--runtime-root", type=Path, default=None)
    p_fo.add_argument("--author-approval", type=Path, default=None)
    p_fo.add_argument("--video-dir", type=Path, default=None)
    p_fo.add_argument("--limit-items", type=int, default=0)
    p_fo.add_argument("--core-only", action="store_true", help="Run NEU/NEG core (8n) instead of full NEU/NEG/POS (12n)")
    p_fo.add_argument("--device", default="cuda:0")
    p_fo.add_argument("--mock-backend", action="store_true")
    p_fo.add_argument("--source-git-sha", default=None)

    # 5. resume
    p_re = sub.add_parser("resume", help="Resume an interrupted pilot or formal run without overwriting completed rows")
    p_re.add_argument("--mode", choices=["pilot", "formal"], required=True)
    p_re.add_argument("--manifest", type=Path, required=True)
    p_re.add_argument("--out-dir", type=Path, required=True)
    p_re.add_argument("--runtime-root", type=Path, default=None)
    p_re.add_argument("--author-approval", type=Path, default=None)
    p_re.add_argument("--video-dir", type=Path, default=None)
    p_re.add_argument("--limit-items", type=int, default=0)
    p_re.add_argument("--core-only", action="store_true")
    p_re.add_argument("--device", default="cuda:0")
    p_re.add_argument("--mock-backend", action="store_true")
    p_re.add_argument("--source-git-sha", default=None)

    # 6. analyze
    p_an = sub.add_parser("analyze", help="Run paired statistical analysis (D = I_caption - I_QA, sensitivities, bounds)")
    p_an.add_argument("--manifest", type=Path, required=True)
    p_an.add_argument("--run-dir", type=Path, required=True)
    p_an.add_argument("--out-json", type=Path, required=True)
    p_an.add_argument("--core-only", action="store_true")
    p_an.add_argument("--n-boot", type=int, default=None)
    p_an.add_argument("--allow-incomplete", action="store_true")

    # 7. watchdog
    p_wd = sub.add_parser("watchdog", help="Run one 30-minute watchdog patrol cycle")
    p_wd.add_argument("--run-dir", type=Path, required=True)
    p_wd.add_argument("--watchdog-dir", type=Path, required=True)
    p_wd.add_argument("--resume-cmd", nargs="*", default=None)
    p_wd.add_argument("--dry-run-no-spawn", action="store_true")

    # 8. package
    p_pk = sub.add_parser("package", help="Bundle results into leak-free SHA-256 verified tar.gz archive")
    p_pk.add_argument("--source-dir", type=Path, required=True)
    p_pk.add_argument("--out-tar-gz", type=Path, required=True)

    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "build-manifests":
        res = build_route_f_manifests(
            source_manifest_path=args.source_manifest,
            cfg=cfg,
            out_manifest_dir=args.out_dir,
            verify_source_lf_sha=not args.skip_source_sha,
        )
        _print_json({
            "status": "OK",
            "pilot_path": res["pilot_path"],
            "formal_path": res["formal_path"],
            "reserve_path": res["reserve_path"],
            "splits": res["sample_flow"]["splits"],
        })
        return 0

    if args.command == "preflight":
        rec = run_preflight(
            cfg=cfg,
            pilot_manifest_path=args.pilot_manifest,
            formal_manifest_path=args.formal_manifest,
            out_receipt_path=args.out_receipt,
            verify_checkpoint_sha=not args.skip_checkpoint_sha,
            require_gpu=not args.no_require_gpu,
            source_git_sha=args.source_git_sha,
        )
        _print_json({"status": rec["status"], "blocking_reasons": rec["blocking_reasons"]})
        return 0 if rec["status"] == "PASS" else 4

    if args.command == "run-pilot":
        res = run_dual_protocol(
            cfg=cfg,
            manifest_path=args.manifest,
            run_dir=args.out_dir,
            run_mode="pilot",
            video_dir=args.video_dir,
            mock_backend=args.mock_backend,
            limit_items=args.limit_items,
            budgets=BUDGETS,
            cue_conditions=CUE_CONDITIONS,
            device=args.device,
            source_git_sha=args.source_git_sha,
        )
        _print_json({"receipt": res["receipt"], "pilot_gate_status": res["pilot_gate"]["gate_status"]})
        return 0 if res["pilot_gate"]["gate_status"] == "PASS" else 3

    if args.command == "run-formal":
        cues = ("NEU", "NEG") if args.core_only else CUE_CONDITIONS
        res = run_dual_protocol(
            cfg=cfg,
            manifest_path=args.manifest,
            run_dir=args.out_dir,
            run_mode="formal",
            video_dir=args.video_dir,
            runtime_root=args.runtime_root,
            author_approval_path=args.author_approval,
            mock_backend=args.mock_backend,
            limit_items=args.limit_items,
            budgets=BUDGETS,
            cue_conditions=cues,
            device=args.device,
            source_git_sha=args.source_git_sha,
        )
        _print_json(res["receipt"])
        return 0 if res["receipt"]["error_pairs"] == 0 else 2

    if args.command == "resume":
        cues = ("NEU", "NEG") if args.core_only else CUE_CONDITIONS
        res = run_dual_protocol(
            cfg=cfg,
            manifest_path=args.manifest,
            run_dir=args.out_dir,
            run_mode=args.mode,
            video_dir=args.video_dir,
            runtime_root=args.runtime_root,
            author_approval_path=args.author_approval,
            mock_backend=args.mock_backend,
            limit_items=args.limit_items,
            budgets=BUDGETS,
            cue_conditions=cues,
            device=args.device,
            source_git_sha=args.source_git_sha,
        )
        _print_json(res["receipt"])
        return 0 if res["receipt"]["error_pairs"] == 0 else 2

    if args.command == "analyze":
        rep = analyze_route_f_run(
            manifest_path=args.manifest,
            run_dir=args.run_dir,
            out_json_path=args.out_json,
            include_pos_auxiliary=not args.core_only,
            n_boot=args.n_boot or int(cfg.sample_plan["bootstrap_replicates"]),
            seed=int(cfg.sample_plan["bootstrap_seed"]),
            equivalence_bound_pp=float(cfg.sample_plan["equivalence_bound_pp_candidate"]),
            strict_fail_on_incomplete=not args.allow_incomplete,
        )
        _print_json({
            "data_authenticity_banner": rep["data_authenticity_banner"],
            "n_items": rep["n_items_denominator"],
            "I_caption_pp": rep["primary_analysis"]["I_caption"]["estimate_pp"],
            "I_mcq_pp": rep["primary_analysis"]["I_mcq"]["estimate_pp"],
            "D_pp": rep["primary_analysis"]["D_caption_minus_mcq"]["estimate_pp"],
            "D_ci95_pp": rep["primary_analysis"]["D_caption_minus_mcq"]["ci95_cluster_bootstrap_envelope_pp"],
            "outcome": rep["primary_analysis"]["outcome_interpretation"]["classification"],
        })
        return 0

    if args.command == "watchdog":
        patrol = run_watchdog_patrol(
            cfg=cfg,
            run_dir=args.run_dir,
            watchdog_dir=args.watchdog_dir,
            resume_cmd=args.resume_cmd,
            dry_run_no_spawn=args.dry_run_no_spawn,
        )
        _print_json(patrol)
        return 0

    if args.command == "package":
        man = package_route_f_results(args.source_dir, args.out_tar_gz)
        _print_json({
            "archive_path": man["archive_path"],
            "archive_sha256": man["archive_sha256"],
            "n_files_packaged": man["n_files_packaged"],
            "n_files_skipped_by_guard": man["n_files_skipped_by_guard"],
        })
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
