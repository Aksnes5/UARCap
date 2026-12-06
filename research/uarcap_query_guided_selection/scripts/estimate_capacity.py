"""CLI Capacity & Six Stress-Test Scenario Estimator for UARCap V3.0."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_qfes.atomic_io import load_json  # noqa: E402
from uarcap_qfes.capacity_estimator import estimate_gpu_capacity  # noqa: E402
from uarcap_qfes.dag_builder import build_v3_frozen_artifacts  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate UARCap V3.0 GPU Capacity & Stress Tests")
    parser.add_argument("--dag-json", default=None, help="Optional live TASK_DAG JSON path; defaults to frozen builder.")
    args = parser.parse_args()

    if args.dag_json:
        dag = load_json(args.dag_json)
        rep = estimate_gpu_capacity(dag["tasks"])
    else:
        rep = build_v3_frozen_artifacts()["GPU_BUDGET_ESTIMATE.json"]
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
