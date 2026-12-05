"""Production-hardened CLI entrypoint for UARCap Direction D Extension (Task E1 & Task E2).

Strict Exit-Code Contract (P0 #2):
  - 0 (EXIT_OK): Command completed cleanly and all required gates/validations/analyses passed.
  - 2 (EXIT_GATE_BLOCKED): Scientific/preflight/smoke/visual-parity gate failed or blocked execution.
  - 3 (EXIT_EXTERNAL_BLOCKED): External dependency blocked (e.g. original Direction D still active / gpu.lock busy).
  - 4 (EXIT_PARTIAL_OR_TASK_FAILURE): Partial failure, missing/invalid predictions, or incomplete analysis.
  - 5 (EXIT_LOCK_CONFLICT): Concurrent extension runner holds `extension_master.lock`.
  - Never returns 0 when printing `overall_passed=false`, `PARTIAL_FAILURE`, `BLOCKED_BY_GATE`,
    `BLOCKED_EXTERNAL`, `PENDING_OR_INVALID_INPUTS`, or `FAILED`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from uarcap_direction_d.io_utils import read_json

from .ext_watchdog import run_ext_watchdog_patrol, run_full_extension_watchdog_patrol
from .full_queue_orchestrator import (
    EXIT_EXTERNAL_BLOCKED,
    EXIT_GATE_BLOCKED,
    EXIT_LOCK_CONFLICT,
    EXIT_OK,
    EXIT_PARTIAL_OR_TASK_FAILURE,
    ExtensionLockBusyError,
    run_e1_recovery_and_finalize,
    run_full_extension_orchestrator,
)
from .real_disp_pipeline import (
    run_e2_preflight,
    run_e2_track_a_server,
    run_e2_track_b_server,
    run_e2_unified_analysis,
    run_full_cpu_mock_e2e,
    verify_completed_e2_assets_strict,
)
from .two_27b_pipeline import (
    run_e1_analyze_and_package,
    run_e1_formal_queue,
    run_e1_preflight,
    run_e1_replay_smoke_gate,
    run_e1_swap_smoke_gate,
    wait_for_original_direction_d_and_gpu_lock,
)


def map_cli_result_to_exit_code(cmd: str, res: dict[str, Any]) -> int:
    """Deterministically map any CLI command's return payload to an authoritative POSIX exit code."""
    if not isinstance(res, dict):
        return EXIT_PARTIAL_OR_TASK_FAILURE

    if cmd == "wait-for-original-d":
        return EXIT_OK if res.get("ready") is True else EXIT_EXTERNAL_BLOCKED

    if cmd == "e1-preflight":
        ok = (res.get("overall_passed") is True) and (res.get("status") == "PREFLIGHT_PASS")
        return EXIT_OK if ok else EXIT_GATE_BLOCKED

    if cmd in ("e1-replay-smoke", "e1-swap-smoke", "e2-preflight"):
        return EXIT_OK if res.get("overall_passed") is True else EXIT_GATE_BLOCKED

    if cmd == "e1-formal-queue":
        phase = str(res.get("phase", ""))
        if phase == "COMPLETED":
            return EXIT_OK
        if phase == "BLOCKED_BY_GATE":
            return EXIT_GATE_BLOCKED
        if phase == "BLOCKED_EXTERNAL":
            return EXIT_EXTERNAL_BLOCKED
        return EXIT_PARTIAL_OR_TASK_FAILURE

    if cmd == "e1-analyze":
        ok = (res.get("e1_2model_analysis_written") is True) and (res.get("status", "COMPLETED") == "COMPLETED")
        return EXIT_OK if ok else EXIT_PARTIAL_OR_TASK_FAILURE

    if cmd == "e2-run-track-a":
        status = str(res.get("status", ""))
        parity_ok = bool((res.get("visual_parity") or {}).get("passed", False))
        val_ok = bool((res.get("validation") or {}).get("passed", False))
        if not parity_ok:
            return EXIT_GATE_BLOCKED
        if status in ("COMPLETED", "COMPLETED_SKIPPED_EXISTING") and val_ok:
            return EXIT_OK
        return EXIT_PARTIAL_OR_TASK_FAILURE

    if cmd == "e2-run-track-b":
        overall = str(res.get("overall_status", ""))
        if overall == "COMPLETED":
            return EXIT_OK
        # Backward compatibility if raw model dict returned
        models_map = res.get("models", res) if isinstance(res, dict) else {}
        if models_map and all(
            isinstance(v, dict)
            and v.get("status") in ("COMPLETED", "COMPLETED_SKIPPED_EXISTING")
            and bool((v.get("validation") or {}).get("passed", False))
            for v in models_map.values()
        ):
            return EXIT_OK
        return EXIT_PARTIAL_OR_TASK_FAILURE

    if cmd == "e2-analyze":
        if res.get("overall_complete") is True:
            return EXIT_OK
        return EXIT_PARTIAL_OR_TASK_FAILURE

    if cmd == "verify-e2-assets":
        return EXIT_OK if res.get("passed") is True else EXIT_GATE_BLOCKED

    if cmd == "full-mock-e2e":
        return EXIT_OK if res.get("status") == "PASS" else EXIT_PARTIAL_OR_TASK_FAILURE

    if cmd in ("e1-watchdog", "full-watchdog"):
        return EXIT_OK

    return EXIT_OK


def map_exception_to_exit_code(cmd: str, exc: BaseException) -> int:
    """Deterministically map raised exceptions to POSIX exit codes."""
    if isinstance(exc, ExtensionLockBusyError):
        return EXIT_LOCK_CONFLICT
    msg = str(exc).upper()
    if any(tok in msg for tok in ("GATE_BLOCKED", "PREFLIGHT", "SMOKE", "VISUAL_PARITY", "BLOCKED", "PROTECTED_E2")):
        return EXIT_GATE_BLOCKED
    if "WAIT_ORIGINAL_D" in msg or "GPU_LOCK" in msg:
        return EXIT_EXTERNAL_BLOCKED
    return EXIT_PARTIAL_OR_TASK_FAILURE


def build_parser() -> argparse.ArgumentParser:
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

    sp_fwd = sub.add_parser("full-watchdog")
    sp_fwd.add_argument("--runtime-root", type=Path, required=True)
    sp_fwd.add_argument("--state-filename", default="FULL_EXTENSION_QUEUE_STATE.json")
    sp_fwd.add_argument("--runner-service", default="uarcap-direction-d-ext-runner.service")
    sp_fwd.add_argument("--max-restarts", type=int, default=3)
    sp_fwd.add_argument("--stall-patrols-required", type=int, default=2)
    sp_fwd.add_argument("--model-load-grace-sec", type=int, default=900)
    sp_fwd.add_argument("--cpu-stage-grace-sec", type=int, default=1800)
    sp_fwd.add_argument("--dry-run", action="store_true")

    sp_full = sub.add_parser("full-extension-queue")
    sp_full.add_argument("--ext-root", type=Path, required=True)
    sp_full.add_argument("--direction-d-root", type=Path, required=True)
    sp_full.add_argument("--e1-config", type=Path, required=True)
    sp_full.add_argument("--full-config", type=Path, required=True)
    sp_full.add_argument("--runtime-root", type=Path, required=True)
    sp_full.add_argument("--poll-sec", type=int, default=60)
    sp_full.add_argument("--max-wait-sec", type=int, default=None)
    sp_full.add_argument("--e2-expected-git-sha", default=None)
    sp_full.add_argument("--protect-completed-e2", action="store_true")

    sp_rec = sub.add_parser("recover-e1-and-finalize")
    sp_rec.add_argument("--ext-root", type=Path, required=True)
    sp_rec.add_argument("--direction-d-root", type=Path, required=True)
    sp_rec.add_argument("--e1-config", type=Path, required=True)
    sp_rec.add_argument("--full-config", type=Path, required=True)
    sp_rec.add_argument("--runtime-root", type=Path, required=True)
    sp_rec.add_argument("--e2-expected-git-sha", default=None)
    sp_rec.add_argument("--verify-e2-sha256-ledger", action="store_true")
    sp_rec.add_argument("--poll-sec", type=int, default=60)
    sp_rec.add_argument("--max-wait-sec", type=int, default=None)
    sp_rec.add_argument("--n-boot", type=int, default=2000)

    sp_ve2 = sub.add_parser("verify-e2-assets")
    sp_ve2.add_argument("--ext-root", type=Path, required=True)
    sp_ve2.add_argument("--config", type=Path, required=True)
    sp_ve2.add_argument("--e2-runtime-root", type=Path, required=True)
    sp_ve2.add_argument("--e2-expected-git-sha", default=None)
    sp_ve2.add_argument("--verify-sha256-ledger", action="store_true")

    sp_e2pre = sub.add_parser("e2-preflight")
    sp_e2pre.add_argument("--ext-root", type=Path, required=True)
    sp_e2pre.add_argument("--config", type=Path, required=True)
    sp_e2pre.add_argument("--runtime-root", type=Path, required=True)
    sp_e2pre.add_argument("--allow-proxy-tokenizer", action="store_true")

    sp_e2ta = sub.add_parser("e2-run-track-a")
    sp_e2ta.add_argument("--ext-root", type=Path, required=True)
    sp_e2ta.add_argument("--config", type=Path, required=True)
    sp_e2ta.add_argument("--runtime-root", type=Path, required=True)
    sp_e2ta.add_argument("--e2-expected-git-sha", default=None)
    sp_e2ta.add_argument("--protect-existing-e2", action="store_true")

    sp_e2tb = sub.add_parser("e2-run-track-b")
    sp_e2tb.add_argument("--ext-root", type=Path, required=True)
    sp_e2tb.add_argument("--config", type=Path, required=True)
    sp_e2tb.add_argument("--runtime-root", type=Path, required=True)
    sp_e2tb.add_argument("--models", default="qwen35_9b,mistral,videollama,qwen35_27b,qwen38")
    sp_e2tb.add_argument("--e2-expected-git-sha", default=None)
    sp_e2tb.add_argument("--protect-existing-e2", action="store_true")

    sp_e2an = sub.add_parser("e2-analyze")
    sp_e2an.add_argument("--ext-root", type=Path, required=True)
    sp_e2an.add_argument("--config", type=Path, required=True)
    sp_e2an.add_argument("--e1-runtime-root", type=Path, required=True)
    sp_e2an.add_argument("--e2-runtime-root", type=Path, required=True)
    sp_e2an.add_argument("--e1-expected-git-sha", default=None)
    sp_e2an.add_argument("--e2-expected-git-sha", default=None)
    sp_e2an.add_argument("--orig-d-expected-git-sha", default=None)

    sp_mock = sub.add_parser("full-mock-e2e")
    sp_mock.add_argument("--repo-root", type=Path, required=True)
    sp_mock.add_argument("--ext-root", type=Path, required=True)
    sp_mock.add_argument("--tmp-runtime", type=Path, required=True)

    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    cmd = args.cmd

    try:
        if cmd == "wait-for-original-d":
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
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e1-preflight":
            res = run_e1_preflight(
                ext_root=args.ext_root,
                direction_d_root=args.direction_d_root,
                config_path=args.config,
                runtime_root=args.runtime_root,
                allow_proxy_tokenizer=args.allow_proxy_tokenizer,
            )
            print(json.dumps({"status": res.get("status"), "overall_passed": res.get("overall_passed")}, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e1-replay-smoke":
            res = run_e1_replay_smoke_gate(
                ext_root=args.ext_root,
                direction_d_root=args.direction_d_root,
                config_path=args.config,
                runtime_root=args.runtime_root,
            )
            print(json.dumps({"overall_passed": res.get("overall_passed")}, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e1-swap-smoke":
            res = run_e1_swap_smoke_gate(
                ext_root=args.ext_root,
                direction_d_root=args.direction_d_root,
                config_path=args.config,
                runtime_root=args.runtime_root,
            )
            print(json.dumps({"overall_passed": res.get("overall_passed")}, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e1-formal-queue":
            res = run_e1_formal_queue(
                ext_root=args.ext_root,
                direction_d_root=args.direction_d_root,
                config_path=args.config,
                runtime_root=args.runtime_root,
            )
            print(json.dumps({"phase": res.get("phase")}, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e1-analyze":
            res = run_e1_analyze_and_package(
                ext_root=args.ext_root,
                direction_d_root=args.direction_d_root,
                config_path=args.config,
                runtime_root=args.runtime_root,
                n_boot=args.n_boot,
            )
            print(json.dumps(res, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e1-watchdog":
            res = run_ext_watchdog_patrol(
                runtime_root=args.runtime_root,
                state_filename=args.state_filename,
                runner_service=args.runner_service,
                dry_run=args.dry_run,
            )
            print(json.dumps(res, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "full-watchdog":
            res = run_full_extension_watchdog_patrol(
                runtime_root=args.runtime_root,
                state_filename=args.state_filename,
                runner_service=args.runner_service,
                max_restarts=args.max_restarts,
                stall_patrols_required=args.stall_patrols_required,
                model_load_grace_sec=args.model_load_grace_sec,
                cpu_stage_grace_sec=args.cpu_stage_grace_sec,
                dry_run=args.dry_run,
            )
            print(json.dumps(res, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "full-extension-queue":
            receipt, rc = run_full_extension_orchestrator(
                ext_root=args.ext_root,
                direction_d_root=args.direction_d_root,
                e1_config_path=args.e1_config,
                full_config_path=args.full_config,
                runtime_root=args.runtime_root,
                poll_sec=args.poll_sec,
                max_wait_sec=args.max_wait_sec,
                expected_e2_git_sha=args.e2_expected_git_sha,
                protect_completed_e2=(True if args.protect_completed_e2 else None),
            )
            print(json.dumps(receipt, indent=2, ensure_ascii=False))
            return int(rc)

        if cmd == "recover-e1-and-finalize":
            receipt, rc = run_e1_recovery_and_finalize(
                ext_root=args.ext_root,
                direction_d_root=args.direction_d_root,
                e1_config_path=args.e1_config,
                full_config_path=args.full_config,
                runtime_root=args.runtime_root,
                expected_e2_git_sha=args.e2_expected_git_sha,
                verify_e2_sha256_ledger=bool(args.verify_e2_sha256_ledger),
                poll_sec=args.poll_sec,
                max_wait_sec=args.max_wait_sec,
                n_boot=args.n_boot,
            )
            print(json.dumps(receipt, indent=2, ensure_ascii=False))
            return int(rc)

        if cmd == "verify-e2-assets":
            res = verify_completed_e2_assets_strict(
                ext_root=args.ext_root,
                config_path=args.config,
                e2_runtime_root=args.e2_runtime_root,
                expected_e2_git_sha=args.e2_expected_git_sha,
                verify_sha256_ledger=bool(args.verify_sha256_ledger),
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e2-preflight":
            res = run_e2_preflight(
                ext_root=args.ext_root,
                config_path=args.config,
                runtime_root=args.runtime_root,
                allow_proxy_tokenizer=args.allow_proxy_tokenizer,
            )
            print(json.dumps({"overall_passed": res.get("overall_passed"), "free_disk_gb": res.get("free_disk_gb")}, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e2-run-track-a":
            res = run_e2_track_a_server(
                ext_root=args.ext_root,
                config_path=args.config,
                runtime_root=args.runtime_root,
                expected_existing_git_sha=args.e2_expected_git_sha,
                protect_existing_e2=bool(args.protect_existing_e2),
            )
            print(json.dumps(res, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e2-run-track-b":
            models = [m.strip() for m in args.models.split(",") if m.strip()]
            res = run_e2_track_b_server(
                ext_root=args.ext_root,
                config_path=args.config,
                runtime_root=args.runtime_root,
                models=models,
                expected_existing_git_sha=args.e2_expected_git_sha,
                protect_existing_e2=bool(args.protect_existing_e2),
            )
            print(json.dumps(res, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "e2-analyze":
            res = run_e2_unified_analysis(
                ext_root=args.ext_root,
                config_path=args.config,
                e1_runtime_root=args.e1_runtime_root,
                e2_runtime_root=args.e2_runtime_root,
                expected_e1_git_sha=args.e1_expected_git_sha,
                expected_e2_git_sha=args.e2_expected_git_sha,
                expected_orig_d_git_sha=args.orig_d_expected_git_sha,
            )
            print(json.dumps(res, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        if cmd == "full-mock-e2e":
            res = run_full_cpu_mock_e2e(
                repo_root=args.repo_root,
                ext_root=args.ext_root,
                tmp_runtime=args.tmp_runtime,
            )
            print(json.dumps(res, indent=2))
            return map_cli_result_to_exit_code(cmd, res)

        return EXIT_PARTIAL_OR_TASK_FAILURE
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            raise
        rc = map_exception_to_exit_code(cmd, exc)
        print(json.dumps({"cmd": cmd, "status": "ERROR", "exit_code": rc, "error": str(exc)}, indent=2), file=sys.stderr)
        return rc


if __name__ == "__main__":
    raise SystemExit(main())
