"""CLI runner for UARCap V3.0 Stage 1 Scientific Preflight."""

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
    parser = argparse.ArgumentParser(description="UARCap V3.0 Stage 1 Scientific Preflight")
    parser.add_argument("--mode", choices=["local_dry_run", "server"], default="local_dry_run")
    parser.add_argument("--repo-root", default=str(PKG_ROOT.parents[1]))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rec = run_preflight(mode=args.mode, repo_root=args.repo_root, out_receipt_path=args.out)
    print(json.dumps({"overall_pass": rec["overall_pass"], "mode": rec["mode"], "disk_free_gb": rec["disk_free_gb"], "reusable_baseline_count": rec["reusable_baseline_count"], "branch_asset_gates": rec["branch_asset_gates"]}, indent=2))
    return 0 if rec["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
