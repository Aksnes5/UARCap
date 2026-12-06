"""CLI Final Scientific Summary & Figure Generator for UARCap V3.0."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_qfes.atomic_io import load_json  # noqa: E402
from uarcap_qfes.capacity_estimator import estimate_gpu_capacity  # noqa: E402
from uarcap_qfes.milestone_delivery import generate_final_summary_markdown  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Final Scientific Summary Report")
    parser.add_argument("--runtime-root", required=True)
    args = parser.parse_args()

    rt = Path(args.runtime_root)
    dag = load_json(rt / "TASK_DAG_LIVE.json")
    stats_p = rt / "reports" / "UNIFIED_STATISTICAL_REPORT.json"
    stats = load_json(stats_p) if stats_p.exists() else None
    cap = estimate_gpu_capacity(dag["tasks"])
    out_md = generate_final_summary_markdown(dag, stats, cap, rt / "reports" / "FINAL_SCIENTIFIC_SUMMARY.md")
    print(f"Wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
