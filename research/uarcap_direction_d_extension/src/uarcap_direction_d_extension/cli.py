"""CLI entrypoint for UARCap Direction D Extension (Task E1 & Task E2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from uarcap_direction_d.io_utils import read_json

from .ext_watchdog import run_ext_watchdog_patrol
from .real_disp_pipeline import (
    run_e2_preflight,
    run_e2_track_a_server,
    run_e2_track_b_server,
    run_e2_unified_analysis,
    run_full_cpu_mock_e2e,
)
from .two_27b_pipeline import (
    run_e1_analyze_and_package,
    run_e1_formal_queue,
    run_e1_preflight,
    run_e1_replay_smoke_gate,
    run_e1_swap_smoke_gate,
    wait_for_original_direction_d_and_gpu_lock,
)


def main() -> None:
    p = argparse.ArgumentParser(description="UARCap Direction D Extension CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_e1_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--ext-root", type=Path, required=True)
        sp.add_argument("--direction-d-root", type=Path, required=True)
        sp.add_argument("--config", type=Path, required=True)
        sp.add_argument("--runtime-root", type=Path, required=True)

    sp_wait = sub.add_parser("wait-for-original-d")
    sp_wait.add_argument("--config", type=Path, required=True)
    sp_wait.add_argument("--poll-sec", type=int, default=60)
    sp_wait.add_argument("--max-wait-sec", type=int, default=None)

    sp_pre = sub.add_parser("e1-preflight")
    add_e1_common(sp_pre)
    sp_pre.add_argument("--allow-proxy-tokenizer", action="store_true")

    sp_rep = sub.add_parser("e1-replay-smoke")
    add_e1_common(sp_rep)

    sp_smk = sub.add_parser("e1-swap-smoke")
    add_e1_common(sp_smk)

    sp_q = sub.add_parser("e1-formal-queue")
    add_e1_common(sp_q)

    sp_an = sub.add_parser("e1-analyze")
    add_e1_common(sp_an)
    sp_an.add_argument("--n-boot", type=int, default=2000)

    sp_wd = sub.add_parser("e1-watchdog")
    sp_wd.add_argument("--runtime-root", type=Path, required=True)
    sp_wd.add_argument("--state-filename", default="QUEUE_STATE_E1_FORMAL.json")
    sp_wd.add_argument("--runner-service", default="uarcap-direction-d-e1-runner.service")
    sp_wd.add_argument("--dry-run", action="store_true")

    sp_e2pre = sub.add_parser("e2-preflight")
    sp_e2pre.add_argument("--ext-root", type=Path, required=True)
    sp_e2pre.add_argument("--config", type=Path, required=True)
    sp_e2pre.add_argument("--runtime-root", type=Path, required=True)
    sp_e2pre.add_argument("--allow-proxy-tokenizer", action="store_true")

    sp_e2ta = sub.add_parser("e2-run-track-a")
    sp_e2ta.add_argument("--ext-root", type=Path, required=True)
    sp_e2ta.add_argument("--config", type=Path, required=True)
    sp_e2ta.add_argument("--runtime-root", type=Path, required=True)

    sp_e2tb = sub.add_parser("e2-run-track-b")
    sp_e2tb.add_argument("--ext-root", type=Path, required=True)
    sp_e2tb.add_argument("--config", type=Path, required=True)
    sp_e2tb.add_argument("--runtime-root", type=Path, required=True)
    sp_e2tb.add_argument("--models", default="qwen35_9b,mistral,videollama,qwen35_27b,qwen38")

    sp_e2an = sub.add_parser("e2-analyze")
    sp_e2an.add_argument("--ext-root", type=Path, required=True)
    sp_e2an.add_argument("--config", type=Path, required=True)
    sp_e2an.add_argument("--e1-runtime-root", type=Path, required=True)
    sp_e2an.add_argument("--e2-runtime-root", type=Path, required=True)

    sp_mock = sub.add_parser("full-mock-e2e")
    sp_mock.add_argument("--repo-root", type=Path, required=True)
    sp_mock.add_argument("--ext-root", type=Path, required=True)
    sp_mock.add_argument("--tmp-runtime", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "wait-for-original-d":
        cfg = read_json(args.config)
        bn = cfg["bn_paths"]
        res = wait_for_original_direction_d_and_gpu_lock(
            original_runtime_root=Path(bn["original_direction_d_runtime"]),
            shared_gpu_lock=Path(bn["shared_gpu_lock"]),
            original_service_name=str(bn.get("original_direction_d_service", "uarcap-direction-d-runner.service")),
            poll_interval_sec=args.poll_sec,
            max_wait_sec=args.max_wait_sec,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "e1-preflight":
        res = run_e1_preflight(
            ext_root=args.ext_root,
            direction_d_root=args.direction_d_root,
            config_path=args.config,
            runtime_root=args.runtime_root,
            allow_proxy_tokenizer=args.allow_proxy_tokenizer,
        )
        print(json.dumps({"status": res["status"], "overall_passed": res["overall_passed"]}, indent=2))
    elif args.cmd == "e1-replay-smoke":
        res = run_e1_replay_smoke_gate(
            ext_root=args.ext_root,
            direction_d_root=args.direction_d_root,
            config_path=args.config,
            runtime_root=args.runtime_root,
        )
        print(json.dumps({"overall_passed": res["overall_passed"]}, indent=2))
    elif args.cmd == "e1-swap-smoke":
        res = run_e1_swap_smoke_gate(
            ext_root=args.ext_root,
            direction_d_root=args.direction_d_root,
            config_path=args.config,
            runtime_root=args.runtime_root,
        )
        print(json.dumps({"overall_passed": res["overall_passed"]}, indent=2))
    elif args.cmd == "e1-formal-queue":
        res = run_e1_formal_queue(
            ext_root=args.ext_root,
            direction_d_root=args.direction_d_root,
            config_path=args.config,
            runtime_root=args.runtime_root,
        )
        print(json.dumps({"phase": res["phase"]}, indent=2))
    elif args.cmd == "e1-analyze":
        res = run_e1_analyze_and_package(
            ext_root=args.ext_root,
            direction_d_root=args.direction_d_root,
            config_path=args.config,
            runtime_root=args.runtime_root,
            n_boot=args.n_boot,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "e1-watchdog":
        res = run_ext_watchdog_patrol(
            runtime_root=args.runtime_root,
            state_filename=args.state_filename,
            runner_service=args.runner_service,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "e2-preflight":
        res = run_e2_preflight(
            ext_root=args.ext_root,
            config_path=args.config,
            runtime_root=args.runtime_root,
            allow_proxy_tokenizer=args.allow_proxy_tokenizer,
        )
        print(json.dumps({"overall_passed": res["overall_passed"], "free_disk_gb": res["free_disk_gb"]}, indent=2))
        if not res["overall_passed"]:
            raise SystemExit(2)
    elif args.cmd == "e2-run-track-a":
        res = run_e2_track_a_server(
            ext_root=args.ext_root,
            config_path=args.config,
            runtime_root=args.runtime_root,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "e2-run-track-b":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        res = run_e2_track_b_server(
            ext_root=args.ext_root,
            config_path=args.config,
            runtime_root=args.runtime_root,
            models=models,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "e2-analyze":
        res = run_e2_unified_analysis(
            ext_root=args.ext_root,
            config_path=args.config,
            e1_runtime_root=args.e1_runtime_root,
            e2_runtime_root=args.e2_runtime_root,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "full-mock-e2e":
        res = run_full_cpu_mock_e2e(
            repo_root=args.repo_root,
            ext_root=args.ext_root,
            tmp_runtime=args.tmp_runtime,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
