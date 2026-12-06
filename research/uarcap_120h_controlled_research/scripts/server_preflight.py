#!/usr/bin/env python3
"""CLI entrypoint for Stage 1 Scientific Preflight (local dry-run or Ubuntu server mode)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from uarcap_120h.constants import CONFIGS_DIR, REPO_ROOT
from uarcap_120h.preflight import run_preflight


def main() -> int:
    ap = argparse.ArgumentParser(description="Run UARCap 120h Stage 1 Scientific Preflight.")
    ap.add_argument("--mode", choices=["local_dry_run", "server"], default="local_dry_run")
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--server-paths", default=str(CONFIGS_DIR / "server_paths.json"))
    ap.add_argument("--out-receipt", default=None)
    args = ap.parse_args()

    receipt = run_preflight(
        mode=args.mode,
        repo_root=args.repo_root,
        server_paths_path=args.server_paths,
        out_receipt_path=args.out_receipt,
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0 if receipt["overall_local_or_server_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
