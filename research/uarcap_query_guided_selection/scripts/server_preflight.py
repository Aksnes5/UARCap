"""CLI runner for UARCap V3.0 Stage 1 Executable Scientific Preflight (SP00..SP10)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_qfes.preflight import run_preflight  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="UARCap V3.0 Stage 1 Executable Scientific Preflight")
    parser.add_argument("--mode", choices=["local_dry_run", "server"], default="local_dry_run")
    parser.add_argument("--repo-root", default=str(PKG_ROOT.parents[1]))
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-gpu-probes", action="store_true", help="Skip CUDA probe execution (marks GPU gates NOT_RUN).")
    args = parser.parse_args()

    rec = run_preflight(
        mode=args.mode,
        repo_root=args.repo_root,
        out_receipt_path=args.out,
        run_gpu_probes=(not args.no_gpu_probes),
    )
    compact = {
        "mode": rec["mode"],
        "core_launch_gate_pass": rec["core_launch_gate_pass"],
        "shard_resume_authorized": rec["shard_resume_authorized"],
        "disk_free_gb": rec["disk_free_gb"],
        "per_check_status": {k: v["status"] for k, v in rec["per_check_status"].items()},
        "branch_launch_authorization": rec["branch_launch_authorization"],
    }
    print(json.dumps(compact, indent=2))
    if args.mode == "server":
        return 0 if rec["core_launch_gate_pass"] else 1
    return 0 if rec.get("local_static_checks_pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
