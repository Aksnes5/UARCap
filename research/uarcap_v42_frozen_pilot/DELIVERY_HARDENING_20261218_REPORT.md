# UARCap V4.2 Hardening Delivery Report (D01–D11 Complete, D12 Deferred)

- **Branch**: `antigravity/uarcap-v42-hardening-20261218`
- **Base Commit**: `8824a066e0a41d27fa6ae301a2e6f57988d6a761`
- **Codex Plan Commit**: `e16437fd0b5e13973f3bf56c18e94ae85bcd0038`
- **Frozen Scientific Lock**: `1c42fe44fc86b7182aff144f4a84c0080066e52a` (SHA256 `0b76d93474c496a8263a8b3c9d88267d81bf8464eafff45ee60a64d9ec3d3363`, byte-unchanged)
- **Frozen Isolation Addendum**: `9d583c91f669c0e80c4b7883c630a4bcbd4dbc35` (SHA256 `8986a607492c679c2502494be9691d11ace627786f77acd6b808aca08ca44539`, byte-unchanged)
- **Authorizations**: `cpu_campaign_authorized = false`, `execution_authorized = false`, `training_authorized = false`, `current_status = DATA_ISOLATION_BLOCKED`

## 1. Three-Group Delivery Structure

| Group | Tasks | Core Modules Added / Hardened | Dedicated Tests |
|---|---|---|---|
| **Group 1** | D01, D02, D03, D07 | `protocol.py`, `media_pdq_fingerprint.py`, `cpu_budget.py`, `frozen_ptb_scorer.py`, `server_backends.py`, `server_ops.py`, `scripts/uarcap_v42_pilot_cli.py` | `test_release_contract.py`, `test_pdq_goldens.py`, `test_cpu_guard.py`, `test_production_scoring.py` |
| **Group 2** | D04, D05, D06 | `media_validation_suite.py`, `closure_store.py`, `cohort_chain.py`, `server_ops.py`, `scripts/uarcap_v42_pilot_cli.py` | `test_validation_gate.py`, `test_mih_streaming.py`, `test_pdq_to_cohort.py` |
| **Group 3** | D08, D09, D10, D11 (D12 deferred) | `acceptance_oracles.py`, `cost_replay.py`, `pilot_replay.py`, `training_contract.py`, `pilot_runner.py` | `test_acceptance_oracles.py`, `test_budget_replay.py`, `test_decision_replay.py`, `test_training_contract.py` |

## 2. Four-Column Verification Status

| Category | Scope & Exact Status |
|---|---|
| **Windows Local CPU Passed** | **67/67 pytest tests PASSED (29.74s, 0 failed, 0 skipped)** on Windows 11, Python `3.11.9`, NumPy `2.3.5`, SciPy `1.17.1`, Pillow `12.3.0`, PyAV `18.1.0`, FFmpeg `9.0.2`. Covers full empty-dir-to-sealed simulated CLI path and all negative-example fail-closed receipts. |
| **Linux Server CPU Pending** | `verify-release` on Ubuntu Linux (cross-platform PDQ goldens + SHA256SUMS + real `pycocoevalcap` Java `PTBTokenizer` DF check), S0 V3 state check, S2 standalone 1024-clip `benchmark-fingerprints`, S3 full 200+200 `validate-fingerprints` + authorized `extract-fingerprints`, S4 streaming SQLite `run-pdq-isolation` (+ real MSVD manifest if MSVD scope is required). |
| **Server A6000 GPU Pending (Unauthorized)** | S5 continuous 4h clock `build-formal-from-pdq` -> `validate-assets` -> `gpu-acceptance --authorize-gpu-acceptance` (G1–G7 + B2 beam-5 caption equivalence + B3 live Q-Former `[16,32,768]` equivalence); S6 `run-frozen-pilot --authorize-frozen-pilot`; D12 deferred pending `PILOT_PASS`. |
| **Scientific Results Unknown** | Real-media near-duplicate rate, post-closure `42-A` compliant donor pool size, real 128-source variance/cost contrast (`P+T` vs `U/I/R`), real `q` reachability gain, and whether any variance gain transfers to deployed hard Top-5 captions. |

## 3. Reproducible Clean-Directory Offline CPU Test Command

```powershell
$env:TEMP="D:\Antigravity\tmp_v42_verify"; $env:TMP="D:\Antigravity\tmp_v42_verify"
python -m pytest -v --basetemp="D:\Antigravity\tmp_v42_verify\pytest" research/uarcap_v42_frozen_pilot/tests
```

## 4. Phased Server Execution Instructions (No One-Click Chaining — Stop at Every Gate!)

See [SERVER_FINGERPRINT_EXECUTION_PROMPT.txt](SERVER_FINGERPRINT_EXECUTION_PROMPT.txt) for S1 (`verify-release`) and S2 (standalone 1024-clip `benchmark-fingerprints`). After S2 approval and separate explicit authorization:

- **S3a (Validation — STOP if `VALIDATION_FAILED_HOLD`)**:
  `nice -n 19 ionice -c 3 $PY $CLI validate-fingerprints --work-dir "$WORK_DIR" --media-manifest-json "$MANIFEST" --per-quartile 50 --subclip-count 200 --n-synth-neg-pairs 10000 --n-real-alarm-pairs 10000`
- **S3b (Full Extraction — requires explicit `--authorize-cpu-campaign` AND approved `--max-wall-seconds`)**:
  `nice -n 19 ionice -c 3 $PY $CLI extract-fingerprints --work-dir "$WORK_DIR" --media-manifest-json "$MANIFEST" --authorize-cpu-campaign --max-wall-seconds <APPROVED_CAP_SEC> --per-clip-timeout-sec 120 --pdq-backend-mode numpy_locked --min-free-disk-gib 20.0 --v3-whitelist-json <WL> --v3-status-json <ST> --v3-terminal-receipt-json <TR>`
- **S4 (Streaming SQLite Closure — production mode forbids skip/shrunk targets/bare MSVD bool)**:
  `nice -n 19 ionice -c 3 $PY $CLI run-pdq-isolation --work-dir "$WORK_DIR" --media-manifest-json "$MANIFEST" --target-small 100000 --target-large 500000 --db-chunk-frames 2000000 --max-wall-seconds <APPROVED_CLOSURE_CAP_SEC>`
- **S5 (Starts Continuous 4h Clock — ONLY AFTER separate formal window & GPU authorization)**:
  `$PY $CLI build-formal-from-pdq --work-dir "$WORK_DIR" --target-small 100000 --target-large 500000`
  -> `$PY $CLI validate-assets --work-dir "$WORK_DIR" --generator-freeze-json configs/generator_config_freeze_server_verified.json`
  -> `$PY $CLI gpu-acceptance --work-dir "$WORK_DIR" --authorize-gpu-acceptance`
- **S6 (Pilot — ONLY AFTER G1-G7 `GPU_ACCEPTANCE_PASS` AND separate `--authorize-frozen-pilot`)**:
  `$PY $CLI run-frozen-pilot --work-dir "$WORK_DIR" --authorize-frozen-pilot`
