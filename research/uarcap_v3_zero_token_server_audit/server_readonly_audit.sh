#!/usr/bin/env bash
# UARCap V3 Zero-Token Read-Only Production Server Audit Entrypoint
# Strictly read-only, zero GPU, zero LLM tokens, nice=19, ionice=idle.
# NEVER modifies production code, DAG, gpu.lock, or running Worker.

set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export TRANSFORMERS_OFFLINE="1"
export HF_HUB_OFFLINE="1"
export TOKENIZERS_PARALLELISM="false"
export OMP_NUM_THREADS="1"
export OPENBLAS_NUM_THREADS="1"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_BASE="${UARCAP_AUDIT_OUT_BASE:-/tmp/uarcap_v3_readonly_audit_${STAMP}}"
OUT_DIR="${OUT_BASE}/audit_bundle_${STAMP}"
DECODE_MODE="${UARCAP_AUDIT_DECODE_MODE:-sample}"
SAMPLE_SIZE="${UARCAP_AUDIT_SAMPLE_SIZE:-64}"
PUSH_AUDIT_BRANCH="0"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --decode-mode) DECODE_MODE="$2"; shift 2 ;;
    --sample-size) SAMPLE_SIZE="$2"; shift 2 ;;
    --push-audit-branch) PUSH_AUDIT_BRANCH="1"; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

mkdir -p "${OUT_DIR}"

echo "[UARCap-Audit] 启动只读零-Token诊断 (CUDA_VISIBLE_DEVICES='', nice=19, ionice=idle)"
echo "[UARCap-Audit] 输出目录: ${OUT_DIR}"

# Verify bundle integrity if BUNDLE_SHA256SUMS.txt is present
if [[ -f "${SCRIPT_DIR}/BUNDLE_SHA256SUMS.txt" ]] && command -v sha256sum >/dev/null 2>&1; then
  echo "[UARCap-Audit] 校验诊断脚本完整性..."
  (cd "${SCRIPT_DIR}" && sha256sum -c BUNDLE_SHA256SUMS.txt --quiet)
  echo "[UARCap-Audit] 诊断脚本 SHA-256 校验通过。"
fi

PYTHON_BIN="python3"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

RUNNER_PREFIX=(nice -n 19)
if command -v ionice >/dev/null 2>&1; then
  RUNNER_PREFIX=(ionice -c 3 nice -n 19)
fi

"${RUNNER_PREFIX[@]}" "${PYTHON_BIN}" -B "${SCRIPT_DIR}/run_server_readonly_audit.py" \
  --out-dir "${OUT_DIR}" \
  --decode-mode "${DECODE_MODE}" \
  --sample-size "${SAMPLE_SIZE}" \
  --stability-wait 0.5 \
  "${EXTRA_ARGS[@]}"

ARCHIVE_PATH="$(dirname "${OUT_DIR}")/$(basename "${OUT_DIR}").tar.gz"
echo ""
echo "================================================================="
echo "[UARCap-Audit] 只读核验完成（未触碰 GPU / Worker / 生产文件）"
echo "[UARCap-Audit] 脱敏压缩包: ${ARCHIVE_PATH}"
echo "[UARCap-Audit] 压缩包校验: ${ARCHIVE_PATH}.sha256"
echo "================================================================="

# Optional push to dedicated audit branch ONLY when explicitly requested by user
if [[ "${PUSH_AUDIT_BRANCH}" == "1" ]]; then
  TARGET_BRANCH="bn/uarcap-v3-production-readonly-audit-20261213"
  REPO_URL="${UARCAP_AUDIT_REMOTE:-https://github.com/Aksnes5/UARCap.git}"
  PUSH_TMP="$(mktemp -d "${OUT_BASE}/git_push_XXXXXX")"
  echo "[UARCap-Audit] 用户已显式授权推送脱敏结果至独立诊断分支: ${TARGET_BRANCH}"
  git init -q "${PUSH_TMP}"
  git -C "${PUSH_TMP}" checkout -q -b "${TARGET_BRANCH}"
  mkdir -p "${PUSH_TMP}/audit_deliveries/$(basename "${OUT_DIR}")"
  cp -a "${OUT_DIR}/." "${PUSH_TMP}/audit_deliveries/$(basename "${OUT_DIR}")/"
  git -C "${PUSH_TMP}" add .
  git -C "${PUSH_TMP}" commit -q -m "audit(readonly): zero-token server audit ${STAMP}"
  git -C "${PUSH_TMP}" remote add origin "${REPO_URL}"
  git -C "${PUSH_TMP}" push -u origin "HEAD:${TARGET_BRANCH}"
  echo "[UARCap-Audit] 已安全推送至 ${TARGET_BRANCH} (未修改生产科研交付分支)"
fi
