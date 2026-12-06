#!/usr/bin/env bash
set -euo pipefail

STAGE_NAME="${1:-MANUAL_SNAPSHOT}"
RUNTIME_ROOT="${2:-/home/bn/uarcap_v3_runtime}"
REPO_ROOT="${3:-/home/bn/UARCap_v3_repo}"
PYTHON_BIN="${4:-/home/bn/anaconda3/envs/videollama2/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PKG_ROOT}/src:${PYTHONPATH:-}"
"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
from uarcap_qfes.milestone_delivery import package_milestone_delivery

res = package_milestone_delivery(
    stage_name="${STAGE_NAME}",
    runtime_root="${RUNTIME_ROOT}",
    delivery_root=Path("${REPO_ROOT}") / "research" / "uarcap_query_guided_selection" / "deliveries",
    dag_state_path=Path("${RUNTIME_ROOT}") / "TASK_DAG_LIVE.json",
    repo_dir="${REPO_ROOT}",
    push_to_git=True,
)
print(json.dumps(res["git_push"], indent=2))
PY
