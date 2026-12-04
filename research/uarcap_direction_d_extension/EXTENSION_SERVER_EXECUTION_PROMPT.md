# UARCap Direction D Extension — BN Server Execution Prompt (Chained Overnight Deployment)

> **Purpose:** Copy-paste this prompt directly to the BN Linux server agent (Claude / operator) to deploy and execute **Task E1 (Two 27B completion)** followed automatically by **Task E2 (`REAL-DISP`, Verdict B)** in strict priority order once the currently running original Direction D job completes cleanly.

---

## 0. Hard Safety & Non-Interference Boundaries

1. **DO NOT** touch, stop, restart, or modify:
   - `/home/bn/uarcap_direction_d_deploy` or `/home/bn/uarcap_direction_d_runtime`
   - `uarcap-direction-d-runner.service` or `uarcap-direction-d-watchdog.timer`
   - Any historical Package 2 formal outputs (`/home/bn/uarcap_pkg2_runtime/...`)
   - Any network, SSH, ToDesk, Sunlogin, or system configuration.
2. Deploy into a **strictly isolated clone directory**: `/home/bn/uarcap_direction_d_ext_deploy` and write runtime artifacts ONLY under `/home/bn/uarcap_direction_d_ext_runtime`.
3. **CRITICAL GPU Lock Discipline (ZERO nested `gpu.lock`!):**
   - `run_full_extension_queue.sh` holds ONLY its own singleton lock (`/home/bn/uarcap_direction_d_ext_runtime/full_ext_queue.lock`).
   - It waits cleanly via `wait-for-original-d` until original `uarcap-direction-d-runner.service` is inactive AND `/home/bn/videoufo_research/gpu.lock` is free.
   - Track B `v3_clean` runners acquire `/home/bn/videoufo_research/gpu.lock` internally — NEVER wrap Track B commands in an outer `flock /home/bn/videoufo_research/gpu.lock`.
   - Track A `eval_evcap` calls DO wrap in `flock /home/bn/videoufo_research/gpu.lock` inside `real_disp_pipeline.py`.

---

## 1. Exact Git Branch & Deployment Commands

```bash
set -euo pipefail

# 1. Clone or update isolated extension deployment checkout
if [ ! -d /home/bn/uarcap_direction_d_ext_deploy/.git ]; then
  git clone --branch antigravity/uarcap-direction-d-fourth-state-extension \
    https://github.com/Aksnes5/UARCap.git /home/bn/uarcap_direction_d_ext_deploy
else
  cd /home/bn/uarcap_direction_d_ext_deploy
  git fetch origin antigravity/uarcap-direction-d-fourth-state-extension
  git checkout antigravity/uarcap-direction-d-fourth-state-extension
  git reset --hard origin/antigravity/uarcap-direction-d-fourth-state-extension
fi

cd /home/bn/uarcap_direction_d_ext_deploy
git rev-parse HEAD

# 2. Verify frozen extension manifest SHA-256 checksums immediately
cd /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/manifests
sha256sum -c EXTENSION_MANIFEST_SHA256SUMS.txt

# 3. Verify GPU/disk health (read-only)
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
Execution priority order inside `uarcap-direction-d-ext-runner.service`:
1. **Step 0:** Poll cleanly until original Direction D finishes and `/home/bn/videoufo_research/gpu.lock` is free.
2. **Priority 1 — Task E1 (`9,600` formal rows + `560` gate rows, ~2.34 GPU-h, ~43.2 GB VRAM):**
   - `e1-preflight` (real on-disk `Qwen3.5-27B-FP8` & `Qwen3.8-27B-FP8` tokenizers + Package 2 SHA-256)
   - `e1-replay-smoke` (`80` rows historical equivalence gate)
   - `e1-swap-smoke` (`480` rows parse/zero-error gate)
   - `e1-formal-queue` (`qwen35_27b` 4,800 rows -> `qwen38` 4,800 rows; FP8 auto-detect with `--quantization ""` omitted!)
   - `e1-analyze` (generates `E1_TWO_27B_ANALYSIS.json` immediately — preserved even if E2 hits any issue!)
3. **Priority 2 — Task E2 Track A (`2,990` formal rows + `16` visual-parity smoke rows, ~2.33 GPU-h, ~18.7 GB VRAM):**
   - `e2-preflight` (SHA-256 + 5-model real tokenizers + Track A slot-1 contract)
   - `e2-run-track-a` (`T7V1_SMOKE8` vs `A7_REAL_DISP_SMOKE8` hard visual tensor parity gate -> formal `A7_REAL_DISP` `2,990` rows, `visual_topn=1`)
4. **Priority 3 — Task E2 Track B (`5 models × 2,400 = 12,000` formal rows + `600` smoke rows, ~2.42 GPU-h, peak ~43.2 GB VRAM):**
   - `e2-run-track-b` (`qwen35_9b` -> `mistral` -> `videollama` -> `qwen35_27b` -> `qwen38`, per-model smoke-30 gate + strict failure isolation!)
5. **Priority 4 — Unified Extension 4-Condition Statistical Analysis:**
   - `e2-analyze` (writes `E2_TRACK_A_REAL_DISP_ANALYSIS.json`, `E2_TRACK_B_REAL_DISP_ANALYSIS.json`, `E2_UNIFIED_ANALYSIS_SUMMARY.json`).

### Option B — Independent Task E1 Only (`9,600` formal rows, ~2.34 GPU-h)
```bash
bash /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/scripts/install_e1_services.sh
```

---

## 3. Monitoring & Results Handoff (After Completion)

```bash
# Watch progress cleanly
tail -n 60 /home/bn/uarcap_direction_d_ext_runtime/logs/full_ext_queue_master.log
systemctl --user status uarcap-direction-d-ext-runner.service uarcap-direction-d-ext-watchdog.timer --no-pager

# After completion, push ONLY receipts, validation JSONs, and analysis JSONs (NOT huge raw video/model caches)
# to a new results branch (e.g. bn/uarcap-direction-d-extension-results-20261205) for scientific review.
```
