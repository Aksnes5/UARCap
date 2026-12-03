# UARCap Route F — BN Server Execution & Operations Handoff

**Branch:** `codex/uarcap-route-f-cross-protocol`  
**Base Frozen Baseline:** `a1d6c47b39d81e425011c04839d10f04020ddaf1`  
**Repository:** `https://github.com/Aksnes5/UARCap.git`  
**Recommended BN Deploy Dir:** `/home/bn/uarcap_route_f_deploy`  
**Isolated Runtime Output Root:** `/home/bn/uarcap_route_f_runtime`

---

## 1. Division of Labor (Zero Redundant Server Development)

All source code, evidence construction, shared-input dual-protocol runner, zero-annotation 5-category parser, paired statistical analyzer, frozen manifests, shell entrypoints, user-level systemd units, 30-minute watchdog, packager, and 55 CPU unit/E2E tests were completed and verified on Windows.

The BN server is strictly responsible ONLY for:
1. Checking out the pinned branch/commit into `/home/bn/uarcap_route_f_deploy`.
2. Running `preflight.sh` to verify real server weights, caches, videos, GPU, and disk.
3. Running `run_route_f_pilot.sh` (40 disjoint videos × 12 outputs = 480 outputs, ~15 min on RTX A6000) and inspecting `PILOT_GATE_RECEIPT.json`.
4. **Waiting for explicit author approval (`AUTHOR_FORMAL_APPROVAL.json`)** before running `run_route_f_formal.sh` (800 videos × 12 outputs = 9,600 outputs, ~3.6–5.8 GPU-hours).
5. Running `analyze_route_f.sh` and `package_route_f_results.sh`, then pushing/returning the lightweight delivery package (ZERO model weights, ZERO videos, ZERO secrets).

---

## 2. Step-by-Step Server Execution Sequence

### Step 1 — Clone / Checkout Pinned Commit (Read-Only of Legacy Dirs)

```bash
git clone --branch codex/uarcap-route-f-cross-protocol --single-branch https://github.com/Aksnes5/UARCap.git /home/bn/uarcap_route_f_deploy
cd /home/bn/uarcap_route_f_deploy
git rev-parse HEAD   # MUST match the exact commit SHA reported by the local development handoff!
cd /home/bn/uarcap_route_f_deploy/research/uarcap_route_f
```

### Step 2 — Run Preflight (`SERVER_PREFLIGHT_PENDING -> PASS`)

```bash
bash scripts/preflight.sh
cat /home/bn/uarcap_route_f_runtime/gates/PREFLIGHT_RECEIPT.json
```

- **Stop if `"status": "BLOCKED_EXTERNAL"`.** Report `blocking_reasons` to the author. Never download weights or alter frozen files.

### Step 3 — Run GPU Technical Pilot (`GPU_PILOT_PENDING -> PASS`)

```bash
bash scripts/run_route_f_pilot.sh
cat /home/bn/uarcap_route_f_runtime/pilot/PILOT_GATE_RECEIPT.json
bash scripts/analyze_route_f.sh pilot
```

- Pilot evaluates **ONLY 10 pre-frozen technical & measurement-readiness checks** (shared prefix `torch.equal`, exact token boundary, `visual_topn=0`, zero truncation, cue token parity, zero bare-space token `29871`, visual/evidence logit sensitivity, caption validity/detection/ambiguity thresholds, VRAM `<= 40,960 MiB`).
- **NEVER evaluate pilot on effect direction or statistical significance.**
- If `PILOT_GATE_RECEIPT.json` is `"FAIL"`, **STOP and report telemetry to the author**. Only engineering fixes that preserve the frozen scientific protocol may be applied; any protocol/threshold/model change requires author decision (or reverting to B+).

### Step 4 — Explicit Author Authorization Gate Before Formal Run

Formal execution is **hard-blocked** until the author confirms final thresholds & sample size (`N = 800`, `±5.0 pp`, `12n` vs `8n`) and authorizes creating `/home/bn/uarcap_route_f_runtime/gates/AUTHOR_FORMAL_APPROVAL.json`:

```bash
cat > /home/bn/uarcap_route_f_runtime/gates/AUTHOR_FORMAL_APPROVAL.json <<'EOF'
{
  "approved": true,
  "approved_by": "AUTHOR",
  "approved_utc": "REPLACE_WITH_UTC_TIMESTAMP",
  "formal_manifest_sha256": "d947502273662653047518a7ab94ab99f31319251bbd1d7cdb08a7cac048b3d7",
  "confirmed_formal_n": 800,
  "confirmed_precision_target_pp": 5.0,
  "confirmed_equivalence_bound_pp": 5.0,
  "confirmed_include_pos": true
}
EOF
```

### Step 5 — Install User-Level Systemd Runner & 30-Minute Watchdog, Then Start Formal Run

```bash
bash scripts/install_route_f_services.sh --check-only
bash scripts/install_route_f_services.sh --install-only
bash scripts/install_route_f_services.sh --start-formal
```

Or foreground / manual resume:
```bash
bash scripts/run_route_f_formal.sh
# If interrupted, safely resume without overwriting completed rows:
bash scripts/resume_route_f.sh formal
```

Monitor progress at any time:
```bash
cat /home/bn/uarcap_route_f_runtime/formal/runtime_state.json
cat /home/bn/uarcap_route_f_runtime/watchdog/WATCHDOG_LAST_PATROL.json
systemctl --user status uarcap-route-f-runner.service uarcap-route-f-watchdog.timer --no-pager
```

### Step 6 — Automated Statistical Analysis & Packaging

```bash
bash scripts/analyze_route_f.sh formal
cat /home/bn/uarcap_route_f_runtime/analysis/ROUTE_F_FORMAL_ANALYSIS.json
bash scripts/package_route_f_results.sh
ls -lh /home/bn/uarcap_route_f_runtime/delivery/
```

---

## 3. Coexistence & Safety Guarantees on BN Server

- **Cooperative GPU Lock:** Uses `/home/bn/videoufo_research/gpu.lock` + read-only `nvidia-smi` check. Never kills foreign GPU jobs (e.g., Legal RAG).
- **Zero Root / Zero System Modifications:** Only touches `~/.config/systemd/user/` and `/home/bn/uarcap_route_f_*`. Never alters network, Wi-Fi watchdog, SSH, ToDesk, Sunlogin, or legacy `/home/bn/uarcap_q2_runtime/v3*`.
- **Bounded Auto-Recovery:** 30-minute watchdog retries recoverable process crashes at most `3` times, then halts with `FAILED_EXHAUSTED_RETRIES` / `BLOCKED_EXTERNAL`. Never bypasses technical or scientific gates.
- **No-Upload Guard:** Packager automatically blocks `.pt`, `.pth`, `.bin`, `.safetensors`, `.mp4`, `*secret*`, `*token*`, and files `> 100 MB`.
