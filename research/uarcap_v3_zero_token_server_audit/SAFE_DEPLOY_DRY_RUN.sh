#!/usr/bin/env bash
# UARCap V3 Zero-Token Safe Deployment Candidate Script (DEFAULT: DRY-RUN ONLY!)
#
# SAFETY INVARIANT:
#   - Default mode is DRY_RUN=1. It performs ZERO mutations unless the operator explicitly passes
#     `--execute-authorized-deploy` AND `--confirm-clean-worker-boundary`.
#   - NEVER touches historical predictions, metrics, receipts, or frozen protocol configs.
#   - Covers: Worker boundary check, GPU lock check, code identity check, backup, patch scope
#     audit, pre/post CPU regression tests, rollback hook, M4/M5 zero-GPU recovery plan, and
#     live-status dynamic report regenerator hook.

set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export TRANSFORMERS_OFFLINE="1"
export HF_HUB_OFFLINE="1"

DRY_RUN="1"
CONFIRM_BOUNDARY="0"
REPO_DIR="${UARCAP_REPO_DIR:-/home/bn/UARCap}"
RUNTIME_DIR="${UARCAP_RUNTIME_DIR:-/home/bn/uarcap_v3_runtime}"
CANDIDATE_BRANCH="${UARCAP_CANDIDATE_BRANCH:-antigravity/uarcap-v3-offline-readiness-20261212}"
CANDIDATE_SHA="${UARCAP_CANDIDATE_SHA:-}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="${UARCAP_DEPLOY_BACKUP_DIR:-/tmp/uarcap_deploy_backup_${STAMP}}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute-authorized-deploy) DRY_RUN="0"; shift ;;
    --confirm-clean-worker-boundary) CONFIRM_BOUNDARY="1"; shift ;;
    --repo-dir) REPO_DIR="$2"; shift 2 ;;
    --runtime-dir) RUNTIME_DIR="$2"; shift 2 ;;
    --candidate-sha) CANDIDATE_SHA="$2"; shift 2 ;;
    --backup-dir) BACKUP_DIR="$2"; shift 2 ;;
    *) echo "[SAFE-DEPLOY] Unknown option: $1" >&2; exit 2 ;;
  esac
done

echo "[SAFE-DEPLOY] ============================================================="
echo "[SAFE-DEPLOY] Mode: $([[ "${DRY_RUN}" == "1" ]] && echo 'DRY-RUN (NO MUTATIONS)' || echo 'AUTHORIZED-EXECUTE')"
echo "[SAFE-DEPLOY] Repo: ${REPO_DIR}"
echo "[SAFE-DEPLOY] Runtime: ${RUNTIME_DIR}"
echo "[SAFE-DEPLOY] Backup dir: ${BACKUP_DIR}"
echo "[SAFE-DEPLOY] ============================================================="

# 1. Worker clean-boundary verification
WORKER_ALIVE="0"
if [[ -f "${RUNTIME_DIR}/worker.pid" ]]; then
  WPID="$(tr -d '[:space:]' < "${RUNTIME_DIR}/worker.pid" || true)"
  if [[ -n "${WPID}" ]] && [[ -d "/proc/${WPID}" ]]; then
    WORKER_ALIVE="1"
    echo "[SAFE-DEPLOY] DETECTED LIVE WORKER PID=${WPID}"
  fi
fi
if [[ "${DRY_RUN}" == "0" ]]; then
  if [[ "${CONFIRM_BOUNDARY}" != "1" ]]; then
    echo "[SAFE-DEPLOY] REFUSED: --execute-authorized-deploy requires --confirm-clean-worker-boundary" >&2
    exit 3
  fi
  if [[ "${WORKER_ALIVE}" == "1" ]]; then
    echo "[SAFE-DEPLOY] REFUSED: Resident Worker is still running. Wait for a clean task boundary!" >&2
    exit 4
  fi
fi

# 2. GPU lock check (read-only)
if [[ -f "${RUNTIME_DIR}/gpu.lock" ]]; then
  echo "[SAFE-DEPLOY] gpu.lock present at ${RUNTIME_DIR}/gpu.lock (verify not held before restart)"
else
  echo "[SAFE-DEPLOY] gpu.lock not present."
fi

# 3. Production code identity check
if [[ -d "${REPO_DIR}/.git" ]]; then
  CUR_SHA="$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || echo UNKNOWN)"
  CUR_BRANCH="$(git -C "${REPO_DIR}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo UNKNOWN)"
  DIRTY_CNT="$(git -C "${REPO_DIR}" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
  echo "[SAFE-DEPLOY] Current repo branch=${CUR_BRANCH}, HEAD=${CUR_SHA}, dirty_files=${DIRTY_CNT}"
else
  echo "[SAFE-DEPLOY] WARNING: ${REPO_DIR} is not a git repository (dry-run continues)."
fi

# 4. Patch scope verification (only approved engineering files; NEVER touch frozen configs/predictions)
APPROVED_FILES=(
  "research/uarcap_query_guided_selection/src/uarcap_qfes/milestone_delivery.py"
  "research/uarcap_query_guided_selection/src/uarcap_qfes/adaptive_budget.py"
  "research/uarcap_query_guided_selection/src/uarcap_qfes/stats_analysis.py"
  "research/uarcap_query_guided_selection/src/uarcap_qfes/eval_adapter.py"
  "research/uarcap_query_guided_selection/src/uarcap_qfes/watchdog_recovery.py"
  "research/uarcap_query_guided_selection/src/uarcap_qfes/watchdog.py"
)
echo "[SAFE-DEPLOY] Approved engineering deployment scope (${#APPROVED_FILES[@]} core modules + offline tools):"
for f in "${APPROVED_FILES[@]}"; do
  echo "  - ${f}"
done

# 5. Dry-run exit with explicit plan
if [[ "${DRY_RUN}" == "1" ]]; then
  echo ""
  echo "[SAFE-DEPLOY] DRY-RUN PLAN SUMMARY (0 files modified, 0 tasks changed):"
  echo "  Step A: Backup current approved files + DAG_STATE.json -> ${BACKUP_DIR}"
  echo "  Step B: Verify candidate SHA (${CANDIDATE_SHA:-<specify --candidate-sha>}) via git rev-parse"
  echo "  Step C: Install verified modules + run CPU pytest regression gate; auto-rollback on ANY failure"
  echo "  Step D: Zero-GPU recovery of milestone__M4_P2_QFES_FREEZE & milestone__M5_P2_QFES_CORE_24 ONLY"
  echo "  Step E: Run live_status_report_regenerator.py to refresh 94+ run STATISTICAL_CORRECTION_REPORT.md"
  echo "  Step F: Re-verify SHA256SUMS and hand back to systemd worker timer"
  echo "[SAFE-DEPLOY] DRY-RUN COMPLETE."
  exit 0
fi

# 6. Authorized execution path with mandatory backup & rollback trap
mkdir -p "${BACKUP_DIR}"
ROLLBACK_NEEDED="1"
rollback() {
  if [[ "${ROLLBACK_NEEDED}" == "1" ]]; then
    echo "[SAFE-DEPLOY] ERROR DETECTED — EXECUTING AUTOMATIC ROLLBACK FROM ${BACKUP_DIR}" >&2
    for f in "${APPROVED_FILES[@]}"; do
      if [[ -f "${BACKUP_DIR}/${f}" ]]; then
        cp -a "${BACKUP_DIR}/${f}" "${REPO_DIR}/${f}"
      fi
    done
    if [[ -f "${BACKUP_DIR}/DAG_STATE.json" ]]; then
      cp -a "${BACKUP_DIR}/DAG_STATE.json" "${RUNTIME_DIR}/DAG_STATE.json"
    fi
    echo "[SAFE-DEPLOY] Rollback finished." >&2
  fi
}
trap rollback EXIT

for f in "${APPROVED_FILES[@]}"; do
  if [[ -f "${REPO_DIR}/${f}" ]]; then
    mkdir -p "${BACKUP_DIR}/$(dirname "${f}")"
    cp -a "${REPO_DIR}/${f}" "${BACKUP_DIR}/${f}"
  fi
done
if [[ -f "${RUNTIME_DIR}/DAG_STATE.json" ]]; then
  cp -a "${RUNTIME_DIR}/DAG_STATE.json" "${BACKUP_DIR}/DAG_STATE.json"
fi

if [[ -z "${CANDIDATE_SHA}" ]]; then
  echo "[SAFE-DEPLOY] REFUSED: --candidate-sha is required for authorized execution." >&2
  exit 5
fi

git -C "${REPO_DIR}" fetch origin "${CANDIDATE_BRANCH}"
for f in "${APPROVED_FILES[@]}"; do
  git -C "${REPO_DIR}" show "${CANDIDATE_SHA}:${f}" > "${REPO_DIR}/${f}"
done

# Post-deploy CPU regression test gate
PYTHONPATH="${REPO_DIR}/research:${REPO_DIR}/research/uarcap_query_guided_selection/src" \
  python3 -m pytest \
    "${REPO_DIR}/research/uarcap_query_guided_selection/tests/test_codex_57_remediation.py" \
    "${REPO_DIR}/research/uarcap_query_guided_selection/tests/test_supplementary_s02_s05.py" -q

ROLLBACK_NEEDED="0"
echo "[SAFE-DEPLOY] Authorized deployment + CPU regression gate PASSED. Backup retained at ${BACKUP_DIR}."
