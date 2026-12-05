# Direction D Extension — E1 recovery orchestration note

- Recovery code SHA: `0a94225f7690d5ccd28d8ab8347c283f2585f999`
- Original D completion: `a47c2518…`; E2 execution SHA: `8c6f07c…`
- Before any GPU work, `verify-e2-assets` confirmed `passed=true`,
  `total_verified_e2_formal_rows=14990`, SHA-256 ledger 15/15, and all E2 predictions,
  receipts and Track A visual-parity gates. **E2 was not re-executed** (`e2_gpu_reexecutions=0`).
- Recovery runner: `uarcap-direction-d-ext-recovery.service`;
  30-minute watchdog retargeted to that unit (bounded to 3 restarts, driven by strict
  valid-record counts and stage advancement, never heartbeat/log/GPU-util alone).
- Only E1 stages were executed: preflight, replay smoke (80), swap smoke (480),
  Qwen3.5-27B-FP8 4,800 and Qwen3.8-27B-FP8 4,800, then E1 analysis and unified
  5-model analysis.
- No frozen scientific protocol, sample, threshold, prediction, or receipt was modified
  on the server.
