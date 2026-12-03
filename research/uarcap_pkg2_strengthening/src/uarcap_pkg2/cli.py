"""Unified CLI entrypoint for UARCap Package 2 (Optimized)."""
from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from .ereal_manifest_builder import generate_ereal_manifests
from .finalize import finalize_pkg2_delivery
from .g2_cpu_audit import run_g2_cpu_retrospective_audit
from .io_utils import read_json
from .packager import package_pkg2_results
from .preflight import run_preflight
from .queue_runner import ALL_TASK_IDS, run_package2_queue
from .stats_ereal import analyze_ereal_suite
from .stats_g1 import analyze_g1_2x2
from .watchdog import run_watchdog_patrol


def _load_msrvtt_clusters(videodatainfo_path: Path | None) -> dict[str, str]:
    if videodatainfo_path is None or not videodatainfo_path.exists():
        return {}
    data = json.loads(videodatainfo_path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for v in data.get("videos", []):
        vid = str(v.get("video_id", ""))
        url = str(v.get("url", ""))
        yt = url.split("v=")[-1] if "v=" in url else vid
        if vid:
            out[vid] = yt
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="UARCap Package 2 unified CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--config", type=Path, required=True)
    p_pre.add_argument("--package-root", type=Path, required=True)
    p_pre.add_argument("--out", type=Path, required=True)
    p_pre.add_argument("--expected-git-sha", default=None)
    p_pre.add_argument("--skip-heavy-sha", action="store_true")

    p_man = sub.add_parser("build-ereal-manifests")
    p_man.add_argument("--source-e1-manifest", type=Path, required=True)
    p_man.add_argument("--out-dir", type=Path, required=True)
    p_man.add_argument("--smoke-n", type=int, default=30)

    p_run = sub.add_parser("run-queue")
    p_run.add_argument("--config", type=Path, required=True)
    p_run.add_argument("--package-root", type=Path, required=True)
    p_run.add_argument("--runtime-root", type=Path, required=True)
    p_run.add_argument("--mode", choices=("smoke", "formal"), required=True)
    p_run.add_argument("--tasks", default=",".join(ALL_TASK_IDS))
    p_run.add_argument("--mock-backend", action="store_true")
    p_run.add_argument("--no-approval-gate", action="store_true")

    p_g1 = sub.add_parser("analyze-g1")
    p_g1.add_argument("--t1v1", type=Path, required=True)
    p_g1.add_argument("--t7v1", type=Path, required=True)
    p_g1.add_argument("--t1v7", type=Path, required=True)
    p_g1.add_argument("--t7v7", type=Path, required=True)
    p_g1.add_argument("--dev300-txt", type=Path, required=True)
    p_g1.add_argument("--videodatainfo", type=Path, default=None)
    p_g1.add_argument("--out", type=Path, required=True)
    p_g1.add_argument("--n-boot", type=int, default=2000)
    p_g1.add_argument("--mock", action="store_true")

    p_er = sub.add_parser("analyze-ereal")
    p_er.add_argument("--manifest", type=Path, required=True)
    p_er.add_argument("--formal-dir", type=Path, required=True)
    p_er.add_argument("--models", default="videollama,mistral,qwen35_9b,qwen35_27b,qwen38")
    p_er.add_argument("--p0-map-json", type=Path, default=None)
    p_er.add_argument("--out", type=Path, required=True)
    p_er.add_argument("--n-boot", type=int, default=2000)

    p_wd = sub.add_parser("watchdog-patrol")
    p_wd.add_argument("--config", type=Path, required=True)
    p_wd.add_argument("--package-root", type=Path, required=True)
    p_wd.add_argument("--runtime-root", type=Path, required=True)
    p_wd.add_argument("--mode", default="formal")
    p_wd.add_argument("--restart-unit", default=None, help="systemd user unit to start when runner is dead")
    p_wd.add_argument("--restart-cmd", default=None, help="Explicit restart command string (parsed via shlex.split)")
    p_wd.add_argument("--dry-run", action="store_true")
    p_wd.add_argument("--min-free-disk-gb", type=float, default=None)

    p_fin = sub.add_parser("finalize")
    p_fin.add_argument("--config", type=Path, required=True)
    p_fin.add_argument("--package-root", type=Path, required=True)
    p_fin.add_argument("--runtime-root", type=Path, required=True)
    p_fin.add_argument("--mode", choices=("smoke", "formal"), default="formal")
    p_fin.add_argument("--g1-python", default=None, help="Python executable for G1 PTB CIDEr analysis (e.g. videollama2)")
    p_fin.add_argument("--n-boot", type=int, default=2000)
    p_fin.add_argument("--mock", action="store_true")
    p_fin.add_argument("--no-tar", action="store_true")

    p_pk = sub.add_parser("package")
    p_pk.add_argument("--runtime-root", type=Path, required=True)
    p_pk.add_argument("--out-dir", type=Path, required=True)
    p_pk.add_argument("--no-tar", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "preflight":
        rec = run_preflight(
            config_path=args.config,
            package_root=args.package_root,
            out_receipt_path=args.out,
            verify_heavy_sha=not args.skip_heavy_sha,
            expected_git_sha=args.expected_git_sha,
        )
        print(json.dumps({"status": rec["status"], "git_commit_sha": rec["git_commit_sha"], "blocking": rec["blocking_reasons"]}, indent=2))
        return 0 if rec["status"] == "PASS" else 2

    if args.cmd == "build-ereal-manifests":
        meta = generate_ereal_manifests(args.source_e1_manifest, args.out_dir, smoke_n=args.smoke_n)
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "run-queue":
        tids = [t.strip() for t in args.tasks.split(",") if t.strip()]
        st = run_package2_queue(
            config_path=args.config,
            package_root=args.package_root,
            runtime_root=args.runtime_root,
            run_mode=args.mode,
            task_ids=tids,
            mock_backend=args.mock_backend,
            require_author_approval=not args.no_approval_gate,
        )
        print(json.dumps({"status": st["status"], "git_commit_sha": st["git_commit_sha"], "tasks": {k: v["status"] for k, v in st["tasks"].items()}}, indent=2))
        return 0 if st["status"] == "COMPLETED" else 1

    if args.cmd == "analyze-g1":
        dev_ids = {ln.strip() for ln in args.dev300_txt.read_text(encoding="utf-8").splitlines() if ln.strip()}
        clusters = _load_msrvtt_clusters(args.videodatainfo)
        rep = analyze_g1_2x2(
            arm_paths={"T1V1": args.t1v1, "T7V1": args.t7v1, "T1V7": args.t1v7, "T7V7": args.t7v7},
            excluded_dev_ids=dev_ids,
            source_cluster_map=clusters,
            out_json_path=args.out,
            n_boot=args.n_boot,
            is_synthetic_mock=args.mock,
        )
        print(json.dumps({"n_videos": rep["n_videos"], "outcome": rep["outcome_interpretation"]}, indent=2))
        return 0

    if args.cmd == "analyze-ereal":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        pred_map = {m: args.formal_dir / f"ereal_{m}" / "predictions.jsonl" for m in models}
        p0_map = {k: Path(v) for k, v in read_json(args.p0_map_json).items()} if args.p0_map_json else None
        rep = analyze_ereal_suite(
            manifest_path=args.manifest,
            model_pred_paths=pred_map,
            historical_p0_paths=p0_map,
            out_json_path=args.out,
            n_boot=args.n_boot,
        )
        print(json.dumps({"models": rep["models_evaluated"], "banner": rep["data_authenticity_banner"]}, indent=2))
        return 0

    if args.cmd == "watchdog-patrol":
        parsed_cmd = shlex.split(args.restart_cmd) if args.restart_cmd else None
        pat = run_watchdog_patrol(
            config_path=args.config,
            package_root=args.package_root,
            runtime_root=args.runtime_root,
            run_mode=args.mode,
            restart_unit=args.restart_unit,
            restart_cmd=parsed_cmd,
            dry_run=args.dry_run,
            min_free_disk_gb_override=args.min_free_disk_gb,
        )
        print(json.dumps(pat, indent=2))
        return 0

    if args.cmd == "finalize":
        status = finalize_pkg2_delivery(
            config_path=args.config,
            package_root=args.package_root,
            runtime_root=args.runtime_root,
            run_mode=args.mode,
            n_boot=args.n_boot,
            mock_mode=args.mock,
            g1_python_executable=args.g1_python,
            include_tarball=not args.no_tar,
        )
        print(json.dumps({"delivery_status": status["delivery_status"], "queue_status": status["queue_status"], "git_commit_sha": status["git_commit_sha"]}, indent=2))
        return 0 if status["delivery_status"] == "COMPLETE_VERIFIED" else 1

    if args.cmd == "package":
        man = package_pkg2_results(
            runtime_root=args.runtime_root,
            out_dir=args.out_dir,
            include_tarball=not args.no_tar,
        )
        print(json.dumps({"n_files": man["n_files_packaged"], "tarball": man["tarball_file"]}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
