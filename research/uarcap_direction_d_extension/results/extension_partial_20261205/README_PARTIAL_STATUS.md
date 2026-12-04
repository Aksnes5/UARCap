# UARCap Direction D Extension — Partial Delivery (PARTIAL_FAILURE)

**Status: `PARTIAL_FAILURE`** (authoritative receipt: `PARTIAL_FAILURE_RECEIPT.json`, exit 4).
Pinned commit: `8c6f07ca43800b9e529663da1953d3c7b86e12c1`.
Generated 2026-12-05 on BN (RTX A6000 48 GB). No scientific source was modified on the
server; no gate was bypassed; no mock backend was used.

## What completed (valid, verified)

| Stage | Result |
|---|---|
| `wait_original_d` | COMPLETED — original Direction D fully scientifically complete (`a47c251…`), 34/34 delivery SHA ledger |
| `e1_preflight` | COMPLETED — `overall_passed=true` |
| `e2_preflight` | COMPLETED — `overall_passed=true` |
| `e2_track_a_smoke` | COMPLETED — 16 real caption rows, visual tensor parity PASS |
| `e2_track_a_formal` | COMPLETED — **2,990 / 2,990** captions, `A7_REAL_DISP`, 8,295.36 s, validation PASS |
| `e2_track_b_smoke_*` (5 models) | COMPLETED — 120/120 each |
| `e2_track_b_formal_*` (5 models) | COMPLETED — **2,400 / 2,400 each**, 0 parse fail, 0 errors |
| `e2_analysis` | **FAILED / scoped** — Track A analyzed; Track B scoped to 3 models |

Track B formal receipts:

| Model | Rows | Elapsed | Peak VRAM | Backend |
|---|---:|---:|---:|---|
| Qwen3.5-9B | 2,400 | 994.1 s | 43,844 MiB | VLLM_GPU_REAL |
| Mistral-24B-FP8 | 2,400 | 1,674.2 s | 42,088 MiB | MISTRAL_VLLM_GPU_REAL |
| Video-LLaMA/EVCap | 2,400 | 1,882.2 s | 16,340 MiB | EVCAP_VIDEOLLAMA_GPU_REAL |
| Qwen3.5-27B-FP8 | 2,400 | 2,064.6 s | 43,992 MiB | VLLM_GPU_REAL |
| Qwen3.8-27B-FP8 | 2,400 | 2,071.1 s | 43,992 MiB | VLLM_GPU_REAL |

All receipts carry `source_git_sha = 8c6f07ca…`.

## What blocked E1 (all 9,600 formal 27B rows: 0 executed)

`e1_replay_smoke` failed with a **frozen-source API incompatibility**:

```
TypeError: verify_track_b_replay_equivalence() got an unexpected keyword argument 'historical_rows'
```

- Call site: `research/uarcap_direction_d_extension/src/uarcap_direction_d_extension/two_27b_pipeline.py:750`
  passes `historical_rows`, `expected_conditions`, `min_answer_match`, `min_parse_rate`.
- Actual signature: `research/uarcap_direction_d/src/uarcap_direction_d/replay_equivalence_gate.py:181`
  accepts `historical_indexed`, `require_real_backend`, `min_exact_answer_match`.
- The gate itself was never reached. This is an internal integration bug in the pinned
  commit, not a data/asset failure. E1 preflight passed; no E1 GPU inference ran.
- Cascaded blocks: `e1_swap_smoke`, `e1_formal_qwen35_27b`, `e1_formal_qwen38`, `e1_analysis`.

## Why the 5-model E2 analysis is scoped

`e2_analysis` reports `E2_ANALYSIS_INCOMPLETE_OR_SCOPED: track_a=ANALYZED,
track_b_models=['videollama','mistral','qwen35_9b']`. All five E2 Track B prediction
sets exist and validate, but the unified 5-model claim is gated on E1; without E1 the
two 27B models are excluded from the combined analysis. `E2_UNIFIED_ANALYSIS_SUMMARY`
therefore does **not** permit `complete_5model_claim_permitted`.

## Recovery entrypoint (after a Windows-side source fix)

```bash
python -m uarcap_direction_d_extension.cli full-extension-queue \
  --ext-root /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension \
  --direction-d-root /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d \
  --e1-config /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/configs/two_27b_extension_config.json \
  --full-config /home/bn/uarcap_direction_d_ext_deploy/research/uarcap_direction_d_extension/configs/full_extension_config.json \
  --runtime-root /home/bn/uarcap_direction_d_ext_runtime
```

Validated E2 tasks auto-skip. The fix should align the E1 replay call with the actual
gate signature (index historical rows by `(item_id, condition)` or update the gate API),
then issue a new pinned commit.

## Evidence locations

- `PARTIAL_FAILURE_RECEIPT.json`, `FULL_EXTENSION_QUEUE_STATE.json`
- `E2_GATES/` (preflight, visual parity, smoke gates)
- `E2_FORMAL/` (Track A captions + receipts; five Track B prediction sets + receipts + validations)
- `E2_ANALYSIS/` (Track A analysis; scoped Track B analysis; unified summary)
- `E1_two_27b/gates/E1_PREFLIGHT_RECEIPT.json` (only E1 artifact)
- `watchdog/` (30-minute patrol log)
- `SHA256SUMS.txt`, `DELIVERY_MANIFEST.json`
