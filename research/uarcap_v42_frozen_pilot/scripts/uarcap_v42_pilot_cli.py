#!/usr/bin/env python3
"""Independent CLI Entrypoint for UARCap V4.2 Minimal Frozen Scientific Pilot (ZERO Placeholder Entrypoints).

Every one of the 7 subcommands executes its real operational backend in `uarcap_v42_pilot.server_ops`:
  1. `inspect-assets`     -> `op_inspect_assets` (CPU read-only + search.py contract inspection)
  2. `prepare-isolation`  -> `op_prepare_isolation` (--plan-only OR real `run_source_isolation_audit`)
  3. `build-cohort-chain` -> `op_build_cohort_chain` (real `build_frozen_pilot_cohort` + `build_compliant_nested_chain`)
  4. `validate-assets`    -> `op_validate_assets` (cryptographic verification of ALL prior receipts & generator freeze)
  5. `gpu-acceptance`     -> `op_gpu_acceptance` (real G1-G7 via `run_gpu_acceptance_suite`, continuous budget + GPU lock)
  6. `run-frozen-pilot`   -> `op_run_frozen_pilot` (real calibration + `run_frozen_pilot_execution`, Stage-A first-8 gate + Stage-B batches)
  7. `collect-results`    -> `op_collect_results` (all receipts + cohort/chain summaries + per-source & resource ledgers + SHA256SUMS)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from uarcap_v42_pilot.data_isolation import STATUS_ISOLATION_VERIFIED
from uarcap_v42_pilot.server_backends import DEFAULT_SHARED_GPU_LOCK_PATH
from uarcap_v42_pilot.server_ops import (
    GateBlockedError,
    op_build_cohort_chain,
    op_collect_results,
    op_gpu_acceptance,
    op_inspect_assets,
    op_prepare_isolation,
    op_run_frozen_pilot,
    op_validate_assets,
)


def _print_json(obj: dict) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="uarcap_v42_pilot_cli.py",
        description="UARCap V4.2 Minimal Frozen Scientific Pilot (complete gated execution CLI)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect-assets", help="CPU read-only verification of server assets & search.py contract")
    p_ins.add_argument("--work-dir", required=True)
    p_ins.add_argument("--server-paths-json", default=None)
    p_ins.add_argument("--hash-large-files", action="store_true")

    p_iso = sub.add_parser("prepare-isolation", help="Plan-only media scan OR full deterministic CPU source isolation audit")
    p_iso.add_argument("--work-dir", required=True)
    p_iso.add_argument("--plan-only", action="store_true")
    p_iso.add_argument("--media-manifest-json", default=None)
    p_iso.add_argument("--inputs-json", default=None, help="Structured JSON inputs for offline/custom source isolation audit")
    p_iso.add_argument("--server-paths-json", default=None)
    p_iso.add_argument("--fingerprints-json", default=None)
    p_iso.add_argument("--require-eval-media-coverage", action="store_true")
    p_iso.add_argument("--require-per-clip-coverage", action="store_true")

    p_cc = sub.add_parser("build-cohort-chain", help="Build real 128+8 frozen cohort & 100K->500K nested donor chain")
    p_cc.add_argument("--work-dir", required=True)
    p_cc.add_argument("--inputs-json", default=None)
    p_cc.add_argument("--server-paths-json", default=None)

    p_val = sub.add_parser("validate-assets", help="Cryptographically verify protocol, isolation, cohort/chain & generator freeze")
    p_val.add_argument("--work-dir", required=True)
    p_val.add_argument("--generator-freeze-json", default=None)
    p_val.add_argument("--allow-non-128-local-test", action="store_true", help="Test-only flag; production always requires N=128")

    p_gpu = sub.add_parser("gpu-acceptance", help="Execute real G1-G7 GPU acceptance suite under continuous budget ledger")
    p_gpu.add_argument("--work-dir", required=True)
    p_gpu.add_argument("--authorize-gpu-acceptance", action="store_true")
    p_gpu.add_argument("--server-paths-json", default=None)
    p_gpu.add_argument("--gpu-lock-path", default=DEFAULT_SHARED_GPU_LOCK_PATH)
    p_gpu.add_argument("--local-test-fixture-json", default=None, help="Test-only local fixture; NEVER emits GPU_ACCEPTANCE_PASS")

    p_run = sub.add_parser("run-frozen-pilot", help="Execute complete frozen pilot (Stage-A first-8 gate + Stage-B batches)")
    p_run.add_argument("--work-dir", required=True)
    p_run.add_argument("--authorize-frozen-pilot", action="store_true")
    p_run.add_argument("--server-paths-json", default=None)
    p_run.add_argument("--gpu-lock-path", default=DEFAULT_SHARED_GPU_LOCK_PATH)
    p_run.add_argument("--local-test-fixture-json", default=None, help="Test-only local fixture; NEVER emits production PILOT_PASS")
    p_run.add_argument("--first8-gate-count", type=int, default=8)
    p_run.add_argument("--batch-size", type=int, default=32)

    p_col = sub.add_parser("collect-results", help="Collect all receipts, per-source & resource ledgers, and SHA256SUMS")
    p_col.add_argument("--work-dir", required=True)
    p_col.add_argument("--out-dir", required=True)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "inspect-assets":
            res = op_inspect_assets(
                work_dir=args.work_dir,
                server_paths_json=args.server_paths_json,
                hash_large_files=bool(args.hash_large_files),
            )
            _print_json(res)
            return 0

        if args.command == "prepare-isolation":
            res = op_prepare_isolation(
                work_dir=args.work_dir,
                plan_only=bool(args.plan_only),
                media_manifest_json=args.media_manifest_json,
                inputs_json=args.inputs_json,
                server_paths_json=args.server_paths_json,
                fingerprints_json=args.fingerprints_json,
                require_eval_media_coverage=bool(args.require_eval_media_coverage),
                require_per_clip_coverage_for_multiclip=bool(args.require_per_clip_coverage),
            )
            _print_json(res)
            if args.plan_only:
                return 0
            return 0 if res.get("status") == STATUS_ISOLATION_VERIFIED else 2

        if args.command == "build-cohort-chain":
            res = op_build_cohort_chain(
                work_dir=args.work_dir,
                inputs_json=args.inputs_json,
                server_paths_json=args.server_paths_json,
            )
            _print_json(res)
            return 0

        if args.command == "validate-assets":
            res = op_validate_assets(
                work_dir=args.work_dir,
                generator_freeze_json=args.generator_freeze_json,
                require_production_128=not bool(args.allow_non_128_local_test),
            )
            _print_json(res)
            return 0 if res.get("status") == "PASS" else 2

        if args.command == "gpu-acceptance":
            res = op_gpu_acceptance(
                work_dir=args.work_dir,
                authorized=bool(args.authorize_gpu_acceptance),
                server_paths_json=args.server_paths_json,
                gpu_lock_path=args.gpu_lock_path,
                local_test_fixture_json=args.local_test_fixture_json,
            )
            _print_json(res)
            return 0 if res.get("all_g1_g7_passed") else 2

        if args.command == "run-frozen-pilot":
            res = op_run_frozen_pilot(
                work_dir=args.work_dir,
                authorized=bool(args.authorize_frozen_pilot),
                server_paths_json=args.server_paths_json,
                gpu_lock_path=args.gpu_lock_path,
                local_test_fixture_json=args.local_test_fixture_json,
                first8_gate_count=int(args.first8_gate_count),
                batch_size=int(args.batch_size),
            )
            _print_json(res)
            return 0

        if args.command == "collect-results":
            res = op_collect_results(work_dir=args.work_dir, out_dir=args.out_dir)
            _print_json(res)
            return 0

    except GateBlockedError as exc:
        _print_json({"status": "GATE_BLOCKED", "error": str(exc)})
        return 3
    except RuntimeError as exc:
        _print_json({"status": "RUNTIME_STOP", "error": str(exc)})
        return 4

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
