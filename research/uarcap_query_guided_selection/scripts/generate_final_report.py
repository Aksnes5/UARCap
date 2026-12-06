"""CLI Final Scientific Summary, Unified Statistical Analysis, & Figure Generator (P1-1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_qfes.analysis_pipeline import collect_and_analyze_v3_results  # noqa: E402
from uarcap_qfes.atomic_io import load_json  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Unified Statistical Analysis, Figures, & Final Summary Report")
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--repo-root", default=str(PKG_ROOT.parents[1]))
    parser.add_argument("--split", default="test2990")
    args = parser.parse_args()

    rt = Path(args.runtime_root)
    dag = load_json(rt / "TASK_DAG_LIVE.json")
    res = collect_and_analyze_v3_results(rt, dag, repo_root=args.repo_root, split_name=args.split)
    print(json.dumps({k: v for k, v in res.items() if k != "stats_report"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
