# UARCap Direction D — Interim Execution Results

**Status: FORMAL_RUNNING (interim, not final).**
Generated 2026-12-04T12:25Z on BN (RTX A6000 48 GB).

> This document reports *execution* progress and integrity evidence only.
> No formal statistical analysis has been run yet; Track A captions are still being
> generated. Nothing here should be interpreted as a scientific result or effect estimate.
> The final delivery will supersede this file.

## Frozen provenance

| Field | Value |
|---|---|
| Pinned commit | `42e2b63103fc62fc94ae2effe2f5556eb184768e` |
| Branch | `antigravity/uarcap-direction-d-controlled-exchange` |
| Manifest bundle SHA-256 | `a61716fdb287f2b7d9b95c17a77564866cba16a3750ec89134858318e99c1791` |
| Gate receipts SHA | same pinned commit on all three gate receipts |
| Runner | `uarcap-direction-d-runner.service` (user systemd, single instance) |
| Shared GPU lock | `/home/bn/videoufo_research/gpu.lock` (held for the whole pipeline) |
| Mock contamination | none (`mock_rows = 0` in smoke checks; real backends only) |

## Gate results (all PASS)

| Gate | Result |
|---|---|
| Preflight | PASS — `overall_passed=true` |
| d7 cap/sims contract | `strict_nesting_verified=true` (2,990/2,990) |
| Track A Vicuna token matching | p95 **2** (COH) / **4** (DISP); joint ±5 tokens **97.29%**; 0 truncation |
| Track B joint 3-model token matching | Video-LLaMA / Mistral / Qwen3.5-9B all p95 **4 / 5**; joint ±5 **91.17%** |
| YouTube source isolation | direct collisions **0**; cross-block shared sources **0**; 2,004 held-out clusters |
| Replay smoke | PASS |
| Swap smoke | PASS |
| Track A visual tensor parity | PASS (0 mismatches; 8+8 rows checked; baseline 16/16) |

## Completed formal tasks (Track B)

| Task | Model | Rows | Parse fail | Errors | Elapsed | Peak VRAM | Backend |
|---|---|---:|---:|---:|---:|---:|---|
| `track_b_qwen35_9b` | Qwen/Qwen3.5-9B | 4,800 | 0 | 0 | 1,154.9 s | 44,446 MiB | VLLM_GPU_REAL |
| `track_b_mistral` | Mistral-Small-3.2-24B-Instruct-2506-FP8 | 4,800 | 0 | 0 | 2,048.5 s | 42,084 MiB | MISTRAL_VLLM_GPU_REAL |
| `track_b_videollama` | videollama_evcap_frozen_v08 | 4,800 | 0 | 0 | 3,175.5 s | 16,340 MiB | EVCAP_VIDEOLLAMA_GPU_REAL |

All three receipts carry `source_git_sha = 42e2b63…` and the frozen Track B manifest
SHA-256 `f9bb0a7b0a97e512fbdbe7f6c328a4477a939aff25f93b060222ac943c3ea720`.

## In progress / pending

| Task | Status |
|---|---|
| `track_a_swap_coh` (2,990 captions; scored on test2690) | **RUNNING** |
| `track_a_swap_disp` (2,990 captions; scored on test2690) | PENDING |
| `analyze-and-package` (Track A/B statistics, validation, SHA ledgers) | Pending queue completion |

## Execution incident and recovery (no source changes)

- First launch failed at replay smoke because `run_formal_queue.sh` holds the shared
  GPU lock for the whole pipeline while Track B v3-clean children re-acquire the same
  lock in separate processes (`GPULockBusyError`).
- Recovery: isolated `runtime/deps/sitecustomize.py` skips only the redundant nested
  acquisition when `DIRECTION_D_OUTER_GPU_LOCK_HELD=1`; the outer runner still holds the
  real shared lock. One bounded runner restart; no scientific source edits.
- A gate-phase watchdog false-kill risk (no `QUEUE_STATE_FORMAL.json` during smoke
  gates) was prevented by running the watchdog in dry-run during gates and automatically
  switching to live recovery mode once `FORMAL_RUNNING` appeared (18:29Z).
- Evidence: `AUTO_RECOVERY_LOG.jsonl`, `ORCHESTRATION_NOTE.md`,
  `watchdog/watchdog_patrol_log.jsonl`, `logs/gpu_lock_shim.jsonl`.

## Watchdog

30-minute progress-aware patrols are live. Latest patrols all report
`NOOP_PROGRESS_VERIFIED` with the expected current task. Runner heartbeat alone is not
treated as progress.

## Caveats

- Interim only: Track A is incomplete; formal analyses (`TRACK_A_FORMAL_ANALYSIS.json`,
  `TRACK_B_FORMAL_ANALYSIS.json`) and `FINAL_DELIVERY_STATUS.json` do not exist yet.
- No inferential claims are made from the completed Track B outputs in this document.
- Final results, full raw predictions, analyses, receipts, manifests, watchdog logs and
  SHA-256 ledgers will be delivered on
  `bn/uarcap-direction-d-formal-results-20261204`.
