# Ubuntu A6000 Server Handoff Guide — UARCap V3.0 (Post Independent Review)

> [!CAUTION]
> **DO NOT LAUNCH FULL UNATTENDED GPU RUNS IMMEDIATELY UPON PULLING THIS BRANCH.**
> First execute Stage 1 Executable Server Preflight (`SP00..SP10`), inspect `PREFLIGHT_RECEIPT.json` (verifying real 5-state gate verdicts and `core_launch_gate_pass`), and **wait for explicit independent review / user sign-off** before starting `scripts/start_v3_research.sh`.
> **FORBIDDEN ON SERVER**: Do NOT invent new algorithms, alter frozen QFES formulas/grids, loosen scientific gates, silently substitute consensus-only for QFES or `caps[:4]` for A3, substitute MSR-VTT checkpoints for MSVD, or touch `codex/uarcap-v3.1.0-direction-d-integrated` / Direction D historical results.

## 1. Exact Frozen Checkout Commands (Ubuntu Server)

```bash
cd /home/bn
git clone https://github.com/Aksnes5/UARCap.git UARCap_v3_repo || true
cd /home/bn/UARCap_v3_repo
git fetch origin antigravity/uarcap-120h-query-guided-selection
git checkout -B antigravity/uarcap-120h-query-guided-selection origin/antigravity/uarcap-120h-query-guided-selection
git rev-parse HEAD   # Confirm exact pinned commit SHA reported in final handoff
```

## 2. Stage 1 Executable Server Preflight (SP00..SP10)

```bash
export PYTHONPATH="/home/bn/UARCap_v3_repo/research/uarcap_query_guided_selection/src:${PYTHONPATH:-}"
/home/bn/anaconda3/envs/videollama2/bin/python \
  /home/bn/UARCap_v3_repo/research/uarcap_query_guided_selection/scripts/server_preflight.py \
  --mode server \
  --repo-root /home/bn/UARCap_v3_repo \
  --out /home/bn/uarcap_v3_runtime/preflight/PREFLIGHT_RECEIPT.json

cat /home/bn/uarcap_v3_runtime/preflight/PREFLIGHT_RECEIPT.json
```

Inspect every individual gate in `per_check_status` (`SP00..SP10`) and `branch_launch_authorization`. Never override a `FAIL` core gate; `BLOCKED` optional branch assets (`SP05`, `SP06`, `SP09` X-CLIP, `SP10` X-CLIP) will automatically isolate only their dependent tasks while independent tasks run cleanly.

## 3. Launch Unattended Execution (ONLY After Review Sign-Off)

```bash
bash /home/bn/UARCap_v3_repo/research/uarcap_query_guided_selection/scripts/start_v3_research.sh
```

Key runtime guarantees enforced after independent-review fixes:
1. **Verified Original Inference Loops**: Text-only, Fusion, and MSVD all execute exact historical `make_data_loader -> dedup -> rearrange -> encode_img -> prompt_wrap -> BOS concat -> search.beam_search` (zero `model.generate` / `MSRVTTDataset`).
2. **Real Vicuna Full-Prompt Token Budget**: All QFES, F1–F5, and P5 Adaptive policies measure exact rendered full-prompt tokens via server offline `LlamaTokenizer`.
3. **Unconditional Task-Level GPU Lock + Singleton Project Lock**: `run_task_worker.sh` holds an exclusive project singleton lock (`v3_worker_singleton.lock`); `server_runner.py` acquires `/home/bn/videoufo_research/gpu.lock` unconditionally ONLY for GPU tasks (`est_gpu_hours > 0`), releasing it during CPU reranking/statistics/Git delivery, and NEVER deleting the shared lock file.
4. **Ownership-Verified Watchdog Recovery & Auto-Stop**: 30-minute `uarcap-v3-watchdog.timer` monitors sample-level progress heartbeats (`samples_done`), verifies `/proc/{pid}/cmdline` ownership before any bounded stall recovery (`max=2/task`), never touches unrelated projects, writes `FINAL_RUN_RECEIPT.json` on terminal completion, and automatically stops & disables the timer.
5. **Real Unified Statistics & Figures**: Every milestone delivery (`M1..M15`) and `final_report` runs `collect_and_analyze_v3_results` to emit real Holm-Bonferroni tables, publication figures, P6/P7/P9 verified metrics, and P8-B observational caveats.

## 4. Read-Only Monitoring Commands

```bash
cat /home/bn/uarcap_v3_runtime/WATCHDOG_LATEST.json
cat /home/bn/uarcap_v3_runtime/HEARTBEAT.json
tail -n 50 /home/bn/uarcap_v3_runtime/logs/worker_stdout.log
systemctl --user status uarcap-v3-watchdog.timer
```
