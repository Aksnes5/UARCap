# UARCap Direction D Extension — BN Server Execution Prompt (Pinned-SHA Production Deployment)

> **Purpose:** Copy-paste this prompt directly to the BN Linux server operator/agent to deploy and execute **Task E1 (Two 27B completion)** followed automatically by **Task E2 (`REAL-DISP`, Verdict B)** in strict priority order once the currently running original Direction D job completes cleanly.

---

## 0. Hard Safety, Non-Interference & Pinned-SHA Rules

1. **MANDATORY PINNED-SHA DEPLOYMENT (NO FLOATING BRANCH HEAD!):**
   - **NEVER** deploy directly from an unverified floating `origin/antigravity/uarcap-direction-d-fourth-state-extension` HEAD!
   - Always pin the exact 40-character `EXPECTED_SHA` delivered in the final handoff message, checkout that exact commit, and **abort immediately** if `git rev-parse HEAD != EXPECTED_SHA`.
2. **DO NOT** touch, stop, restart, or modify:
   - `/home/bn/uarcap_direction_d_deploy` or `/home/bn/uarcap_direction_d_runtime`
   - `uarcap-direction-d-runner.service`, `uarcap-direction-d-watchdog.service`, or `uarcap-direction-d-watchdog.timer`
   - Any historical Package 2 formal outputs (`/home/bn/uarcap_pkg2_runtime/...`)
   - Any network, SSH, ToDesk, Sunlogin, or system configuration.
3. Deploy into a **strictly isolated clone directory**: `/home/bn/uarcap_direction_d_ext_deploy` and write runtime artifacts ONLY under `/home/bn/uarcap_direction_d_ext_runtime`.
4. **Mutual Exclusion & GPU Lock Discipline:**
   - Both `run_full_extension_queue.sh` and `run_e1_two_27b_queue.sh` share the unified kernel singleton lock `/home/bn/uarcap_direction_d_ext_runtime/extension_master.lock` (impossible to run E1-only and Full Extension concurrently).
   - Outer queue NEVER holds `/home/bn/videoufo_research/gpu.lock` around Track B `v3_clean` children (which acquire `gpu.lock` internally). Track A `eval_evcap` acquires `gpu.lock` via `flock`.
   - Full-queue 30-min watchdog (`uarcap-direction-d-ext-watchdog.service`) runs `full-watchdog` monitoring `/home/bn/uarcap_direction_d_ext_runtime/FULL_EXTENSION_QUEUE_STATE.json` across all 16 phases (ignoring log growth, heartbeat, and unrelated GPU PIDs; bounded to `<= 3` restarts).

---

## 1. Exact Pinned-SHA Deployment & Verification Commands

Replace `<FINAL_PINNED_40_CHAR_SHA>` below with the exact final commit SHA reported in the handoff message:

```bash
set -euo pipefail

EXPECTED_SHA="<FINAL_PINNED_40_CHAR_SHA>"
if [[ ! "${EXPECTED_SHA}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: EXPECTED_SHA must be an explicit 40-char hex commit SHA (floating branch deployment forbidden)." >&2
  exit 1
fi

# 1. Clone or update isolated extension deployment checkout and pin EXACT commit SHA
if [ ! -d /home/bn/uarcap_direction_d_ext_deploy/.git ]; then
  git clone https://github.com/Aksnes5/UARCap.git /home/bn/uarcap_direction_d_ext_deploy
fi

cd /home/bn/uarcap_direction_d_ext_deploy
git fetch origin antigravity/uarcap-direction-d-fourth-state-extension
git checkout -B antigravity/uarcap-direction-d-fourth-state-extension "${EXPECTED_SHA}"

ACTUAL_SHA="$(git rev-parse HEAD)"
if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
  echo "FATAL: HEAD mismatch! expected=${EXPECTED_SHA}, actual=${ACTUAL_SHA}" >&2
  exit 1
fi
echo "VERIFIED PINNED SHA: ${ACTUAL_SHA}"

# 2. Verify frozen extension manifest SHA-256 checksums immediately
cd /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/manifests
sha256sum -c EXTENSION_MANIFEST_SHA256SUMS.txt

# 3. Verify original Direction D manifests are untouched
cd /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d
sha256sum -c manifests/DIRECTION_D_MANIFEST_SHA256SUMS.txt

# 4. Verify GPU/disk/service health (read-only)
nvidia-smi
df -h /home/bn /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1
systemctl --user status uarcap-direction-d-runner.service --no-pager || true
```

---

## 2. Launch Full Chained Overnight Queue (Recommended) OR E1-Only

### Option A — Full Chained Queue (`E1 -> E2 Track A -> E2 Track B -> Analyze`, ~7.09 GPU-h total)
```bash
bash /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/scripts/install_full_extension_services.sh
```
Authoritative 16-phase state machine inside `uarcap-direction-d-ext-runner.service` (`FULL_EXTENSION_QUEUE_STATE.json`):
1. **`WAITING_ORIGINAL_D`**: Polls cleanly until original Direction D finishes and `/home/bn/videoufo_research/gpu.lock` is free, and records `original_d_dependency_check` (distinguishing process exit from scientific completion).
2. **Priority 1 — Task E1 (`9,600` formal rows + `560` gate rows, ~2.34 GPU-h, ~43.2 GB VRAM)**:
   - `E1_PREFLIGHT` (real on-disk `Qwen3.5-27B-FP8` & `Qwen3.8-27B-FP8` tokenizers + Package 2 SHA-256)
   - `E1_REPLAY_SMOKE` (`80` rows historical equivalence gate) -> `E1_SWAP_SMOKE` (`480` rows parse/zero-error gate)
   - `E1_FORMAL` (`qwen35_27b` 4,800 rows -> `qwen38` 4,800 rows; isolated attempts, auto-skip if validated; FP8 auto-detect with `--quantization ""` omitted!)
   - `E1_ANALYSIS` (validates real-backend outputs before analyzing; failure marks `e1_analysis = FAILED`, never `|| true`!)
3. **Priority 2 — Task E2 Track A (`2,990` formal rows + `16` visual-parity smoke rows, ~2.33 GPU-h, ~18.7 GB VRAM)**:
   - `E2_PREFLIGHT` (SHA-256 + 5-model real tokenizers + Track A slot-1 contract; hard gate blocks all E2 tasks if failed)
   - `E2_TRACK_A_SMOKE` (`T7V1_SMOKE8` vs `A7_REAL_DISP_SMOKE8` visual tensor parity gate) -> `E2_TRACK_A_FORMAL` (`A7_REAL_DISP`, `visual_topn=1`, safe resume + isolated attempt promotion)
4. **Priority 3 — Task E2 Track B (`5 models × 2,400 = 12,000` formal rows + `600` smoke rows, ~2.42 GPU-h, peak ~43.2 GB VRAM)**:
   - `E2_TRACK_B_SMOKE` -> `E2_TRACK_B_FORMAL` (`qwen35_9b` -> `mistral` -> `videollama` -> `qwen35_27b` -> `qwen38`, per-model failure isolation, safe resume + isolated attempts)
5. **Priority 4 — Unified Extension 4-Condition Analysis (`E2_ANALYSIS`) & Authoritative Terminal Receipt**:
   - Emits **`FINAL_COMPLETION_RECEIPT.json`** (`exit 0`) ONLY when ALL required gates, validations, and full 5-model + Track A analyses pass.
   - On any partial/gate/external failure, preserves all valid outputs & scoped analyses and emits **`PARTIAL_FAILURE_RECEIPT.json`** (`exit 4`), **`BLOCKED_BY_GATE_RECEIPT.json`** (`exit 2`), or **`BLOCKED_EXTERNAL_RECEIPT.json`** (`exit 3`) with explicit `recoverable_entrypoints`.

### Option B — Independent Task E1 Only (`9,600` formal rows, ~2.34 GPU-h)
```bash
bash /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/scripts/install_e1_services.sh
```
*(Mutually exclusive with Option A via `extension_master.lock` and systemd conflict check.)*

---

## 3. Monitoring & Results Handoff (After Completion)

```bash
# Inspect authoritative full queue state & watchdog patrol log
cat /home/bn/uarcap_direction_d_ext_runtime/FULL_EXTENSION_QUEUE_STATE.json
tail -n 20 /home/bn/uarcap_direction_d_ext_runtime/watchdog/full_watchdog_patrol_log.jsonl
systemctl --user status uarcap-direction-d-ext-runner.service uarcap-direction-d-ext-watchdog.timer --no-pager

# Check terminal receipt (exactly one of FINAL_COMPLETION / PARTIAL_FAILURE / BLOCKED_BY_GATE / BLOCKED_EXTERNAL)
ls -la /home/bn/uarcap_direction_d_ext_runtime/*RECEIPT.json
```

---

## 4. Dedicated E1 Recovery & 14,990 Completed E2 Asset Protection (`f467acee` Recovery)

When Task E2 (`2,990` Track A + `12,000` Track B = `14,990` formal predictions) has ALREADY completed and passed validation under pinned SHA `8c6f07ca43800b9e529663da1953d3c7b86e12c1` (partial delivery commit `f467acee7442a4554a2f177653d81d4de0978bfe`), **NEVER re-run E2 GPU inference and NEVER overwrite old E2 `source_git_sha` or `run_receipt.json`**.

1. Checkout the exact fixed `EXPECTED_SHA` in `/home/bn/uarcap_direction_d_ext_deploy` (Step 1 above).
2. Read-only pre-check of all 14,990 protected E2 assets + SHA-256 ledger before starting recovery:
```bash
export PYTHONPATH=/home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d/src:/home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/src
/home/bn/frozen200_venv_20261108/bin/python -m uarcap_direction_d_extension.cli verify-e2-assets \
  --ext-root /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension \
  --config /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/configs/full_extension_config.json \
  --e2-runtime-root /home/bn/uarcap_direction_d_ext_runtime/e2_real_disp \
  --e2-expected-git-sha 8c6f07ca43800b9e529663da1953d3c7b86e12c1 \
  --verify-sha256-ledger
```
3. Launch the dedicated recovery runner + 30-min watchdog (runs ONLY remaining E1 `9,600` formal rows + unified 5-model analysis; marks all 13 E2 execution stages `SKIPPED_VALIDATED`; fails closed with exit `2` if ANY protected E2 asset is tampered or missing):
```bash
bash /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/scripts/install_e1_recovery_services.sh
systemctl --user status uarcap-direction-d-ext-recovery.service uarcap-direction-d-ext-watchdog.timer --no-pager
```
4. Explicit mixed-provenance bindings recorded in `FINAL_COMPLETION_RECEIPT.json` and `E2_UNIFIED_ANALYSIS_SUMMARY.json`:
   - Original Direction D formal predictions: `42e2b63103fc62fc94ae2effe2f5556eb184768e`
   - Completed E2 (`REAL-DISP`, 14,990 rows): `8c6f07ca43800b9e529663da1953d3c7b86e12c1` (`e2_gpu_reexecutions: 0`)
   - Remaining E1 (two 27B models, 9,600 rows): `<EXPECTED_SHA>`
   - Unified analysis code version: `<EXPECTED_SHA>` (prior 3-model scoped partial `E2_ANALYSIS` automatically archived under `e2_real_disp/analysis/archive_prior/`)

