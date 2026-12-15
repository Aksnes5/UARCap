#!/usr/bin/env python3
"""Independent CLI Entrypoint for UARCap V4.2 Minimal Frozen Scientific Pilot.

Exposes all 7 strictly-gated operations:
  - inspect-assets
  - prepare-isolation
  - build-cohort-chain
  - validate-assets
  - gpu-acceptance
  - run-frozen-pilot
  - collect-results

Safety Guarantees:
  - Zero modification of V3 production DAG, Worker, Watchdog, caches, or X-CLIP/EVCap source files.
  - Strict gating: `run-frozen-pilot` is HARD-BLOCKED unless `ISOLATION_VERIFIED`, `COHORT_CHAIN_FROZEN`,
    `validate-assets == PASS` (including `FROZEN_VERIFIED` generator config), `GPU_ACCEPTANCE_PASS`,
    and explicit `--authorize-frozen-pilot` are ALL satisfied.
  - No unsolicited GPU lock acquisition.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from uarcap_v42_pilot.atomic_io import atomic_write_json, read_json, utc_now_iso
from uarcap_v42_pilot.data_isolation import (
    STATUS_DATA_ISOLATION_BLOCKED,
    plan_media_fingerprint_scan,
)
from uarcap_v42_pilot.server_ops import (
    GateBlockedError,
    check_frozen_pilot_gate,
    check_gpu_acceptance_gate,
    op_collect_results,
    op_inspect_assets,
    op_validate_assets,
)


def _print_json(obj: dict) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="uarcap_v42_pilot_cli.py",
        description="UARCap V4.2 Minimal Frozen Scientific Pilot (strictly gated CLI)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect-assets", help="CPU read-only verification of server asset registry and hashes")
    p_ins.add_argument("--work-dir", required=True, help="Isolated V4.2 working directory")
    p_ins.add_argument("--server-paths-json", default=None, help="Optional override for server_asset_paths_from_handoff.json")
    p_ins.add_argument("--hash-large-files", action="store_true", help="Also compute SHA256 for large checkpoints/features")

    p_iso = sub.add_parser("prepare-isolation", help="CPU deterministic source isolation & media near-duplicate audit")
    p_iso.add_argument("--work-dir", required=True, help="Isolated V4.2 working directory")
    p_iso.add_argument("--media-manifest-json", default=None, help="JSON list of local media paths to plan/audit")
    p_iso.add_argument("--plan-only", action="store_true", help="Only estimate local media availability, disk size, and CPU time")

    p_cc = sub.add_parser("build-cohort-chain", help="Build formal 128+8 cohort & 100K->500K nested chain (gated on ISOLATION_VERIFIED)")
    p_cc.add_argument("--work-dir", required=True, help="Isolated V4.2 working directory")

    p_val = sub.add_parser("validate-assets", help="Verify protocol SHA, isolation, cohort/chain, and generator config freeze")
    p_val.add_argument("--work-dir", required=True, help="Isolated V4.2 working directory")
    p_val.add_argument("--generator-freeze-json", default=None, help="Path to signed generator_config_freeze.json")

    p_gpu = sub.add_parser("gpu-acceptance", help="Run 7-item real GPU acceptance checklist (gated + requires authorization)")
    p_gpu.add_argument("--work-dir", required=True, help="Isolated V4.2 working directory")
    p_gpu.add_argument("--authorize-gpu-acceptance", action="store_true", help="Explicit authorization for GPU acceptance")

    p_run = sub.add_parser("run-frozen-pilot", help="Run 128-source frozen pilot (hard-gated on all prerequisites + authorization)")
    p_run.add_argument("--work-dir", required=True, help="Isolated V4.2 working directory")
    p_run.add_argument("--authorize-frozen-pilot", action="store_true", help="Explicit authorization for formal frozen pilot")

    p_col = sub.add_parser("collect-results", help="Collect anonymized receipts & SHA256SUMS into delivery dir")
    p_col.add_argument("--work-dir", required=True, help="Isolated V4.2 working directory")
    p_col.add_argument("--out-dir", required=True, help="Delivery output directory")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "inspect-assets":
            res = op_inspect_assets(
                work_dir=args.work_dir,
                server_paths_json=args.server_paths_json,
                hash_large_files=args.hash_large_files,
            )
            _print_json(res)
            return 0

        if args.command == "prepare-isolation":
            wd = Path(args.work_dir)
            wd.mkdir(parents=True, exist_ok=True)
            media_list = read_json(args.media_manifest_json) if args.media_manifest_json else []
            plan = plan_media_fingerprint_scan(media_list)
            receipt = {
                "schema_version": "uarcap_v42_isolation_audit_v1",
                "generated_at_utc": utc_now_iso(),
                "status": STATUS_DATA_ISOLATION_BLOCKED,
                "blockers": [
                    "DATA_ISOLATION_BLOCKED: full MSR-VTT & VideoUFO media/visual fingerprint audit not yet completed "
                    "(refusing YouTube-ID-only relaxation; auto-download disabled)."
                ],
                "media_scan_plan": plan,
                "plan_only": bool(args.plan_only),
            }
            atomic_write_json(wd / "receipts" / "receipt_isolation_audit.json", receipt)
            _print_json(receipt)
            return 2

        if args.command == "build-cohort-chain":
            wd = Path(args.work_dir)
            iso_path = wd / "receipts" / "receipt_isolation_audit.json"
            if not iso_path.exists() or read_json(iso_path).get("status") != "ISOLATION_VERIFIED":
                raise GateBlockedError(
                    "DATA_ISOLATION_BLOCKED: cannot build formal 128+8 cohort or 100K->500K chain "
                    "until receipt_isolation_audit.json reports ISOLATION_VERIFIED."
                )
            _print_json({"status": "READY_FOR_SERVER_CHAIN_BUILD", "work_dir": str(wd)})
            return 0

        if args.command == "validate-assets":
            res = op_validate_assets(
                work_dir=args.work_dir,
                generator_freeze_json=args.generator_freeze_json,
            )
            _print_json(res)
            return 0 if res["status"] == "PASS" else 2

        if args.command == "gpu-acceptance":
            gate = check_gpu_acceptance_gate(
                work_dir=args.work_dir,
                authorized=bool(args.authorize_gpu_acceptance),
            )
            _print_json(
                {
                    "status": "GPU_ACCEPTANCE_READY_FOR_SERVER_TORCH_EXECUTION",
                    "gate": gate,
                    "note": "Execute with server venv_preflight Python + RTX A6000 after verifying idle GPU.",
                }
            )
            return 0

        if args.command == "run-frozen-pilot":
            gate = check_frozen_pilot_gate(
                work_dir=args.work_dir,
                authorized=bool(args.authorize_frozen_pilot),
            )
            _print_json(
                {
                    "status": "FROZEN_PILOT_GATE_OPEN_READY_FOR_SERVER_EXECUTION",
                    "gate": gate,
                }
            )
            return 0

        if args.command == "collect-results":
            res = op_collect_results(work_dir=args.work_dir, out_dir=args.out_dir)
            _print_json(res)
            return 0

    except GateBlockedError as exc:
        _print_json({"status": "GATE_BLOCKED", "error": str(exc)})
        return 3

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
