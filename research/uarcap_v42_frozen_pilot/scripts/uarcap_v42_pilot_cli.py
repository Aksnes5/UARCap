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
from uarcap_v42_pilot.media_pdq_fingerprint import ALLOWED_ISOLATION_PROTOCOLS, ISOLATION_PROTOCOL_V1
from uarcap_v42_pilot.media_validation_suite import ALLOWED_S3A_WORKER_COUNTS
from uarcap_v42_pilot.mp_runtime import ALLOWED_WORKER_COUNTS, DEFAULT_WORKER_SWEEP_COUNTS
from uarcap_v42_pilot.server_backends import DEFAULT_SHARED_GPU_LOCK_PATH
from uarcap_v42_pilot.server_ops import (
    GateBlockedError,
    op_benchmark_fingerprints,
    op_benchmark_s4_accel,
    op_benchmark_workers,
    op_build_cohort_chain,
    op_build_formal_from_pdq_closure,
    op_collect_results,
    op_extract_fingerprints,
    op_gpu_acceptance,
    op_inspect_assets,
    op_prepare_isolation,
    op_run_frozen_pilot,
    op_run_pdq_isolation,
    op_run_pdq_isolation_accel,
    op_validate_assets,
    op_validate_fingerprints,
    op_verify_release,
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

    p_rel = sub.add_parser("verify-release", help="Verify raw frozen protocol bytes, SHA256SUMS.txt, and PDQ goldens (D01/D02)")
    p_rel.add_argument("--package-root", default=None)
    p_rel.add_argument("--work-dir", default=None)
    p_rel.add_argument("--pdq-backend-mode", default="numpy_locked")
    p_rel.add_argument("--cross-check-native-pdq", action="store_true")

    p_bfp = sub.add_parser(
        "benchmark-fingerprints",
        help="Run Codex 1024-clip duration-quartile Meta PDQ256 benchmark with reusable shards (outside 4h GPU clock)",
    )
    p_bfp.add_argument("--work-dir", required=True)
    p_bfp.add_argument("--media-manifest-json", required=True)
    p_bfp.add_argument("--per-quartile", type=int, default=256)
    p_bfp.add_argument("--shard-size", type=int, default=256)
    p_bfp.add_argument("--workers", type=int, default=1, choices=list(ALLOWED_WORKER_COUNTS))
    p_bfp.add_argument("--max-wall-seconds", type=float, default=None)
    p_bfp.add_argument("--per-clip-timeout-sec", type=float, default=120.0)
    p_bfp.add_argument("--pdq-backend-mode", default="numpy_locked")
    p_bfp.add_argument("--isolation-protocol", default=ISOLATION_PROTOCOL_V1, choices=list(ALLOWED_ISOLATION_PROTOCOLS))
    p_bfp.add_argument("--server-paths-json", default=None)
    p_bfp.add_argument("--old-v3-heartbeat-path", default=None)
    p_bfp.add_argument("--v3-whitelist-json", default=None)
    p_bfp.add_argument("--v3-status-json", default=None)
    p_bfp.add_argument("--v3-terminal-receipt-json", default=None)
    p_bfp.add_argument("--v3-watchdog-json", default=None)
    p_bfp.add_argument("--allow-active-v3-overlap", action="store_true")
    p_bfp.add_argument("--disable-v3-guard-for-local-test", action="store_true")
    p_bfp.add_argument("--min-free-disk-gib", type=float, default=20.0)

    p_bw = sub.add_parser(
        "benchmark-workers",
        help="Sweep multiprocess worker counts (1,2,4,8,16,24), verify bit-exact equivalence, and auto-select optimal safe config",
    )
    p_bw.add_argument("--work-dir", required=True)
    p_bw.add_argument("--media-manifest-json", required=True)
    p_bw.add_argument("--worker-counts", nargs="+", type=int, default=list(DEFAULT_WORKER_SWEEP_COUNTS))
    p_bw.add_argument("--per-quartile", type=int, default=64)
    p_bw.add_argument("--shard-size", type=int, default=256)
    p_bw.add_argument("--max-wall-seconds", type=float, default=3600.0)
    p_bw.add_argument("--per-clip-timeout-sec", type=float, default=120.0)
    p_bw.add_argument("--max-ram-fraction", type=float, default=0.50)
    p_bw.add_argument("--min-free-ram-gib", type=float, default=16.0)
    p_bw.add_argument("--min-marginal-gain-pct", type=float, default=3.0)
    p_bw.add_argument("--max-iowait-pct", type=float, default=35.0)
    p_bw.add_argument("--efficiency-margin-pct", type=float, default=3.0)
    p_bw.add_argument("--keep-sweep-shards", action="store_true")
    p_bw.add_argument("--pdq-backend-mode", default="numpy_locked")
    p_bw.add_argument("--isolation-protocol", default=ISOLATION_PROTOCOL_V1, choices=list(ALLOWED_ISOLATION_PROTOCOLS))
    p_bw.add_argument("--server-paths-json", default=None)
    p_bw.add_argument("--old-v3-heartbeat-path", default=None)
    p_bw.add_argument("--v3-whitelist-json", default=None)
    p_bw.add_argument("--v3-status-json", default=None)
    p_bw.add_argument("--v3-terminal-receipt-json", default=None)
    p_bw.add_argument("--v3-watchdog-json", default=None)
    p_bw.add_argument("--allow-active-v3-overlap", action="store_true")
    p_bw.add_argument("--disable-v3-guard-for-local-test", action="store_true")
    p_bw.add_argument("--min-free-disk-gib", type=float, default=20.0)

    p_efp = sub.add_parser(
        "extract-fingerprints",
        help="Run resumable sharded CPU Meta PDQ256 + SHA256 fingerprinting campaign (requires validation pass, --authorize-cpu-campaign, and --max-wall-seconds)",
    )
    p_efp.add_argument("--work-dir", required=True)
    p_efp.add_argument("--media-manifest-json", required=True)
    p_efp.add_argument("--authorize-cpu-campaign", action="store_true")
    p_efp.add_argument("--allow-local-smoke-unauth", action="store_true", help="Test-only flag; never emits production pass")
    p_efp.add_argument("--allow-unit-test-scale", action="store_true", help="Test-only flag; allows small-scale validation receipt and forces fixture_test_only scope")
    p_efp.add_argument("--skip-validation-gate-for-unit-test", action="store_true", help="Test-only flag; forbidden in production mode")
    p_efp.add_argument("--shard-size", type=int, default=2000)
    p_efp.add_argument("--workers", type=int, default=1, choices=list(ALLOWED_WORKER_COUNTS))
    p_efp.add_argument("--auto-workers-from-receipt", action="store_true", help="Read recommended_workers from verified receipt_benchmark_workers.json")
    p_efp.add_argument("--max-ram-fraction", type=float, default=None)
    p_efp.add_argument("--max-wall-seconds", type=float, default=None)
    p_efp.add_argument("--per-clip-timeout-sec", type=float, default=120.0)
    p_efp.add_argument("--max-clips", type=int, default=None)
    p_efp.add_argument("--pdq-backend-mode", default="numpy_locked")
    p_efp.add_argument("--isolation-protocol", default=ISOLATION_PROTOCOL_V1, choices=list(ALLOWED_ISOLATION_PROTOCOLS))
    p_efp.add_argument("--server-paths-json", default=None)
    p_efp.add_argument("--old-v3-heartbeat-path", default=None)
    p_efp.add_argument("--v3-whitelist-json", default=None)
    p_efp.add_argument("--v3-status-json", default=None)
    p_efp.add_argument("--v3-terminal-receipt-json", default=None)
    p_efp.add_argument("--v3-watchdog-json", default=None)
    p_efp.add_argument("--allow-active-v3-overlap", action="store_true")
    p_efp.add_argument("--disable-v3-guard-for-local-test", action="store_true")
    p_efp.add_argument("--min-free-disk-gib", type=float, default=20.0)

    p_vfp = sub.add_parser(
        "validate-fingerprints",
        help="Run accelerated resumable automatic scientific validation (200 stratified + 200 subclip + 8 transforms + 10k neg + shuffle + Wilson CIs)",
    )
    p_vfp.add_argument("--work-dir", required=True)
    p_vfp.add_argument("--media-manifest-json", required=True)
    p_vfp.add_argument("--per-quartile", type=int, default=50)
    p_vfp.add_argument("--subclip-count", type=int, default=200)
    p_vfp.add_argument("--n-synth-neg-pairs", type=int, default=10000)
    p_vfp.add_argument("--n-real-alarm-pairs", type=int, default=10000)
    p_vfp.add_argument("--transforms", nargs="*", default=None)
    p_vfp.add_argument("--workers", type=int, default=1, choices=list(ALLOWED_S3A_WORKER_COUNTS))
    p_vfp.add_argument("--auto-workers-from-receipt", action="store_true", help="Read recommended_workers from verified receipt_benchmark_workers.json (clamped to <=16)")
    p_vfp.add_argument("--max-wall-seconds", type=float, default=None, help="Persistent S3a cumulative wall-clock cap (inherits prior S3a consumed time)")
    p_vfp.add_argument("--inherit-prior-wall-seconds", type=float, default=0.0, help="Explicit prior S3a consumed wall seconds to carry over (NEVER resets budget)")
    p_vfp.add_argument("--prior-s3a-state-json", default=None, help="Optional prior S3a state JSON (e.g. LIVE_EXEC_STATUS.json) to parse inherited wall seconds")
    p_vfp.add_argument("--reuse-shard-dir", default=None, help="Optional verified PDQ shard dir to reuse matching original clip fingerprints (default: <work-dir>/pdq_campaign/shards)")
    p_vfp.add_argument("--long-tail-warn-sec", type=float, default=30.0)
    p_vfp.add_argument("--per-clip-timeout-sec", type=float, default=180.0)
    p_vfp.add_argument("--keep-temp-videos", action="store_true")
    p_vfp.add_argument("--isolation-protocol", default=ISOLATION_PROTOCOL_V1, choices=list(ALLOWED_ISOLATION_PROTOCOLS))
    p_vfp.add_argument("--cohort-seed-prefix", default=None, help="Optional cohort hash prefix override (default: iso42-validation| for v1, iso42-validation-v2| for v2_pdqx, iso42-validation-v2-1| for v2_1_pdqx)")

    p_rpdq = sub.add_parser(
        "run-pdq-isolation",
        help="Run exact + wide/narrow streaming MIH + temporal verification + transitive closure + 42-A feasibility audit",
    )
    p_rpdq.add_argument("--work-dir", required=True)
    p_rpdq.add_argument("--media-manifest-json", required=True)
    p_rpdq.add_argument("--shard-dir", default=None)
    p_rpdq.add_argument("--target-small", type=int, default=100000)
    p_rpdq.add_argument("--target-large", type=int, default=500000)
    p_rpdq.add_argument("--msvd-manifest-json", default=None)
    p_rpdq.add_argument("--skip-validation-gate-for-unit-test", action="store_true")
    p_rpdq.add_argument("--allow-unit-test-scale", action="store_true", help="Test-only flag; never emits production_eligible=true")
    p_rpdq.add_argument("--db-chunk-frames", type=int, default=2000000)
    p_rpdq.add_argument("--workers", type=int, default=1, choices=list(ALLOWED_WORKER_COUNTS))
    p_rpdq.add_argument("--auto-workers-from-receipt", action="store_true", help="Read recommended_workers from verified receipt_benchmark_workers.json")
    p_rpdq.add_argument("--disable-parallel-mih-query", action="store_true", help="Keep parallel temporal pair verification while running MIH chunk lookup sequentially")
    p_rpdq.add_argument("--max-wall-seconds", type=float, default=None)
    p_rpdq.add_argument("--brute-force-sample-size", type=int, default=64)
    p_rpdq.add_argument("--isolation-protocol", default=ISOLATION_PROTOCOL_V1, choices=list(ALLOWED_ISOLATION_PROTOCOLS))

    p_bfp_pdq = sub.add_parser(
        "build-formal-from-pdq",
        help="D06+S5: Start 4h continuous clock, re-verify sealed PDQ closure, and build formal 128+8 & 100K->500K chain",
    )
    p_bfp_pdq.add_argument("--work-dir", required=True)
    p_bfp_pdq.add_argument("--server-paths-json", default=None)
    p_bfp_pdq.add_argument("--target-small", type=int, default=100000)
    p_bfp_pdq.add_argument("--target-large", type=int, default=500000)
    p_bfp_pdq.add_argument("--allow-unit-test-scale", action="store_true")

    p_bs4 = sub.add_parser(
        "benchmark-s4-accel",
        help="Read-only real-media bit-exact equivalence + multi-scale GPU/CPU throughput acceptance for S4 acceleration (does NOT touch running CPU S4)",
    )
    p_bs4.add_argument("--work-dir", required=True)
    p_bs4.add_argument("--out-dir", required=True)
    p_bs4.add_argument("--media-manifest-json", required=True)
    p_bs4.add_argument("--shard-dir", default=None)
    p_bs4.add_argument("--legacy-store-db-path", default=None)
    p_bs4.add_argument("--isolation-protocol", default="v2_1_pdqx", choices=list(ALLOWED_ISOLATION_PROTOCOLS))
    p_bs4.add_argument("--device", default="auto", help="auto|cuda|cuda:N|cpu|numpy")
    p_bs4.add_argument("--disable-cuda-ext", action="store_true", help="Force Tier-2 pure PyTorch fallback instead of Tier-1 fused CUDA C++ JIT")
    p_bs4.add_argument("--cuda-build-dir", default=None)
    p_bs4.add_argument("--workers", type=int, default=8, choices=list(ALLOWED_WORKER_COUNTS))
    p_bs4.add_argument("--equiv-n-clips", type=int, default=2000)
    p_bs4.add_argument("--scale-sizes", nargs="+", type=int, default=[5000, 20000, 100000])
    p_bs4.add_argument("--query-block-frames", type=int, default=1000000)
    p_bs4.add_argument("--gpu-lock-path", default=DEFAULT_SHARED_GPU_LOCK_PATH)

    p_rs4 = sub.add_parser(
        "run-pdq-isolation-accel",
        help="Gated production GPU/CPU exact accelerated S4 isolation & transitive closure (preserves legacy store/ledger untouched)",
    )
    p_rs4.add_argument("--work-dir", required=True)
    p_rs4.add_argument("--media-manifest-json", required=True)
    p_rs4.add_argument("--shard-dir", default=None)
    p_rs4.add_argument("--legacy-store-db-path", default=None)
    p_rs4.add_argument("--target-small", type=int, default=100000)
    p_rs4.add_argument("--target-large", type=int, default=500000)
    p_rs4.add_argument("--msvd-manifest-json", default=None)
    p_rs4.add_argument("--authorize-gpu-isolation-accel", action="store_true", help="Required explicit authorization for GPU-accelerated S4 production execution")
    p_rs4.add_argument("--benchmark-acceptance-receipt", default=None, help="Optional sealed S4_ACCEL_BENCHMARK_ACCEPTANCE_REPORT.json path to cryptographically enforce")
    p_rs4.add_argument("--skip-validation-gate-for-unit-test", action="store_true")
    p_rs4.add_argument("--allow-unit-test-scale", action="store_true", help="Test-only flag; never emits production_eligible=true")
    p_rs4.add_argument("--device", default="auto", help="auto|cuda|cuda:N|cpu|numpy")
    p_rs4.add_argument("--disable-cuda-ext", action="store_true")
    p_rs4.add_argument("--cuda-build-dir", default=None)
    p_rs4.add_argument("--workers", type=int, default=8, choices=list(ALLOWED_WORKER_COUNTS))
    p_rs4.add_argument("--auto-workers-from-receipt", action="store_true")
    p_rs4.add_argument("--query-block-frames", type=int, default=1000000)
    p_rs4.add_argument("--max-wall-seconds", type=float, default=None)
    p_rs4.add_argument("--brute-force-sample-size", type=int, default=64)
    p_rs4.add_argument("--isolation-protocol", default="v2_1_pdqx", choices=list(ALLOWED_ISOLATION_PROTOCOLS))
    p_rs4.add_argument("--gpu-lock-path", default=DEFAULT_SHARED_GPU_LOCK_PATH)
    p_rs4.add_argument("--no-promote-primary-receipt", action="store_true", help="Write only accel receipt without updating receipt_pdq_isolation.json")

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

        if args.command == "verify-release":
            res = op_verify_release(
                package_root=args.package_root,
                work_dir=args.work_dir,
                verify_pdq_goldens=True,
                pdq_backend_mode=args.pdq_backend_mode,
                cross_check_native_pdq=bool(args.cross_check_native_pdq),
            )
            _print_json(res)
            return 0

        if args.command == "benchmark-fingerprints":
            res = op_benchmark_fingerprints(
                work_dir=args.work_dir,
                media_manifest_json=args.media_manifest_json,
                per_quartile=int(args.per_quartile),
                shard_size=int(args.shard_size),
                workers=int(args.workers),
                max_wall_seconds=args.max_wall_seconds,
                per_clip_timeout_sec=float(args.per_clip_timeout_sec),
                pdq_backend_mode=args.pdq_backend_mode,
                isolation_protocol=args.isolation_protocol,
                server_paths_json=args.server_paths_json,
                old_v3_heartbeat_path=args.old_v3_heartbeat_path,
                v3_whitelist_path=args.v3_whitelist_json,
                v3_status_path=args.v3_status_json,
                v3_terminal_receipt_path=args.v3_terminal_receipt_json,
                v3_watchdog_path=args.v3_watchdog_json,
                allow_active_v3_overlap=bool(args.allow_active_v3_overlap),
                disable_v3_guard_for_local_test=bool(args.disable_v3_guard_for_local_test),
                min_free_disk_gib=float(args.min_free_disk_gib),
            )
            _print_json(res)
            return 0 if res.get("status") == "COMPLETE" else 2

        if args.command == "benchmark-workers":
            res = op_benchmark_workers(
                work_dir=args.work_dir,
                media_manifest_json=args.media_manifest_json,
                worker_counts=list(args.worker_counts),
                per_quartile=int(args.per_quartile),
                shard_size=int(args.shard_size),
                max_wall_seconds=args.max_wall_seconds,
                per_clip_timeout_sec=float(args.per_clip_timeout_sec),
                max_ram_fraction=float(args.max_ram_fraction),
                min_free_ram_gib=float(args.min_free_ram_gib),
                min_marginal_gain_pct=float(args.min_marginal_gain_pct),
                max_iowait_pct=float(args.max_iowait_pct),
                efficiency_margin_pct=float(args.efficiency_margin_pct),
                keep_sweep_shards=bool(args.keep_sweep_shards),
                pdq_backend_mode=args.pdq_backend_mode,
                isolation_protocol=args.isolation_protocol,
                server_paths_json=args.server_paths_json,
                old_v3_heartbeat_path=args.old_v3_heartbeat_path,
                v3_whitelist_path=args.v3_whitelist_json,
                v3_status_path=args.v3_status_json,
                v3_terminal_receipt_path=args.v3_terminal_receipt_json,
                v3_watchdog_path=args.v3_watchdog_json,
                allow_active_v3_overlap=bool(args.allow_active_v3_overlap),
                disable_v3_guard_for_local_test=bool(args.disable_v3_guard_for_local_test),
                min_free_disk_gib=float(args.min_free_disk_gib),
            )
            _print_json(res)
            return 0 if res.get("status") == "OPTIMAL_SAFE_SELECTED" else 2

        if args.command == "extract-fingerprints":
            res = op_extract_fingerprints(
                work_dir=args.work_dir,
                media_manifest_json=args.media_manifest_json,
                authorized=bool(args.authorize_cpu_campaign),
                allow_local_smoke_unauth=bool(args.allow_local_smoke_unauth),
                allow_unit_test_scale=bool(args.allow_unit_test_scale),
                require_validation_pass=not bool(args.skip_validation_gate_for_unit_test),
                shard_size=int(args.shard_size),
                workers=int(args.workers),
                auto_workers_from_receipt=bool(args.auto_workers_from_receipt),
                max_ram_fraction=args.max_ram_fraction,
                max_wall_seconds=args.max_wall_seconds,
                per_clip_timeout_sec=float(args.per_clip_timeout_sec),
                max_clips=args.max_clips,
                pdq_backend_mode=args.pdq_backend_mode,
                isolation_protocol=args.isolation_protocol,
                server_paths_json=args.server_paths_json,
                old_v3_heartbeat_path=args.old_v3_heartbeat_path,
                v3_whitelist_path=args.v3_whitelist_json,
                v3_status_path=args.v3_status_json,
                v3_terminal_receipt_path=args.v3_terminal_receipt_json,
                v3_watchdog_path=args.v3_watchdog_json,
                allow_active_v3_overlap=bool(args.allow_active_v3_overlap),
                disable_v3_guard_for_local_test=bool(args.disable_v3_guard_for_local_test),
                min_free_disk_gib=float(args.min_free_disk_gib),
            )
            _print_json(res)
            return 0 if res.get("status") == "COMPLETE" else 2

        if args.command == "validate-fingerprints":
            res = op_validate_fingerprints(
                work_dir=args.work_dir,
                media_manifest_json=args.media_manifest_json,
                per_quartile=int(args.per_quartile),
                subclip_count=int(args.subclip_count),
                n_synth_neg_pairs=int(args.n_synth_neg_pairs),
                n_real_alarm_pairs=int(args.n_real_alarm_pairs),
                transforms=args.transforms,
                workers=int(args.workers),
                auto_workers_from_receipt=bool(args.auto_workers_from_receipt),
                max_wall_seconds=args.max_wall_seconds,
                inherited_prior_wall_seconds=float(args.inherit_prior_wall_seconds),
                prior_s3a_state_json=args.prior_s3a_state_json,
                reuse_shard_dir=args.reuse_shard_dir,
                long_tail_warn_sec=float(args.long_tail_warn_sec),
                per_clip_timeout_sec=float(args.per_clip_timeout_sec),
                keep_temp_videos=bool(args.keep_temp_videos),
                isolation_protocol=args.isolation_protocol,
                cohort_seed_prefix=args.cohort_seed_prefix,
            )
            _print_json(res)
            return 0 if res.get("all_gates_passed") else 2

        if args.command == "run-pdq-isolation":
            res = op_run_pdq_isolation(
                work_dir=args.work_dir,
                media_manifest_json=args.media_manifest_json,
                shard_dir=args.shard_dir,
                target_small=int(args.target_small),
                target_large=int(args.target_large),
                msvd_manifest_json=args.msvd_manifest_json,
                require_validation_pass=not bool(args.skip_validation_gate_for_unit_test),
                allow_unit_test_scale=bool(args.allow_unit_test_scale),
                db_chunk_frames=int(args.db_chunk_frames),
                workers=int(args.workers),
                auto_workers_from_receipt=bool(args.auto_workers_from_receipt),
                parallel_mih_query=not bool(args.disable_parallel_mih_query),
                max_wall_seconds=args.max_wall_seconds,
                brute_force_sample_size=int(args.brute_force_sample_size),
                isolation_protocol=args.isolation_protocol,
            )
            _print_json(res)
            return 0 if res.get("status") == STATUS_ISOLATION_VERIFIED else 2

        if args.command == "build-formal-from-pdq":
            res = op_build_formal_from_pdq_closure(
                work_dir=args.work_dir,
                server_paths_json=args.server_paths_json,
                target_small=int(args.target_small),
                target_large=int(args.target_large),
                require_production_receipt=not bool(args.allow_unit_test_scale),
            )
            _print_json(res)
            return 0

        if args.command == "benchmark-s4-accel":
            res = op_benchmark_s4_accel(
                work_dir=args.work_dir,
                out_dir=args.out_dir,
                media_manifest_json=args.media_manifest_json,
                shard_dir=args.shard_dir,
                legacy_store_db_path=args.legacy_store_db_path,
                isolation_protocol=args.isolation_protocol,
                device=args.device,
                allow_cuda_ext=not bool(args.disable_cuda_ext),
                cuda_build_dir=args.cuda_build_dir,
                workers=int(args.workers),
                equiv_n_clips=int(args.equiv_n_clips),
                scale_sizes=list(args.scale_sizes),
                query_block_frames=int(args.query_block_frames),
                gpu_lock_path=args.gpu_lock_path,
            )
            _print_json(res)
            return 0 if res.get("all_gates_passed") else 2

        if args.command == "run-pdq-isolation-accel":
            res = op_run_pdq_isolation_accel(
                work_dir=args.work_dir,
                media_manifest_json=args.media_manifest_json,
                shard_dir=args.shard_dir,
                legacy_store_db_path=args.legacy_store_db_path,
                target_small=int(args.target_small),
                target_large=int(args.target_large),
                msvd_manifest_json=args.msvd_manifest_json,
                require_validation_pass=not bool(args.skip_validation_gate_for_unit_test),
                allow_unit_test_scale=bool(args.allow_unit_test_scale),
                authorize_gpu_isolation_accel=bool(args.authorize_gpu_isolation_accel),
                benchmark_acceptance_receipt_json=args.benchmark_acceptance_receipt,
                device=args.device,
                allow_cuda_ext=not bool(args.disable_cuda_ext),
                cuda_build_dir=args.cuda_build_dir,
                workers=int(args.workers),
                auto_workers_from_receipt=bool(args.auto_workers_from_receipt),
                query_block_frames=int(args.query_block_frames),
                max_wall_seconds=args.max_wall_seconds,
                brute_force_sample_size=int(args.brute_force_sample_size),
                isolation_protocol=args.isolation_protocol,
                gpu_lock_path=args.gpu_lock_path,
                promote_to_primary_receipt=not bool(args.no_promote_primary_receipt),
            )
            _print_json(res)
            return 0 if res.get("status") == STATUS_ISOLATION_VERIFIED else 2

    except GateBlockedError as exc:
        _print_json({"status": "GATE_BLOCKED", "error": str(exc)})
        return 3
    except RuntimeError as exc:
        _print_json({"status": "RUNTIME_STOP", "error": str(exc)})
        return 4

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
