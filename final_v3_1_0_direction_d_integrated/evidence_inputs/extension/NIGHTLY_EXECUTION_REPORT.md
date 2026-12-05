# UARCap Direction D Extension — Nightly Execution Report

Generated 2026-12-05 on BN (RTX A6000 48 GB) after unattended overnight execution.

## Verdict

- Authoritative terminal receipt: **`FINAL_COMPLETION_RECEIPT.json`**
- Status: **`COMPLETED`** (exit 0)
- `complete_5model_claim_permitted = true`
- `e2_gpu_reexecutions = 0` (all 14,990 validated E2 rows were reused; none re-inferred)
- Failed tasks: **none**. Blocked tasks: **none**.
- No scientific source, threshold, prediction, or receipt was modified on the server.

## Provenance

| Role | Commit |
|---|---|
| Execution / analysis code | `0a94225f7690d5ccd28d8ab8347c283f2585f999` |
| Original Direction D | `42e2b63103fc62fc94ae2effe2f5556eb184768e` |
| E2 execution (protected) | `8c6f07ca43800b9e529663da1953d3c7b86e12c1` |
| Results branch | `bn/uarcap-direction-d-extension-formal-results-20261205` |

Result-branch history: `f467ace` (E2 partial) → `f035108` (E2 scoped report) →
`4fbb233` (E1 predictions/receipts/analysis) → `317fd61` (terminal delivery) →
this report.

## E1 — two 27B models (completed tonight)

Replay smoke (20 items × 2 conditions per model): Qwen3.5-27B exact-answer match
**1.000** (40/40), Qwen3.8-27B **0.975** (39/40), parse rate **1.000** both,
historical SHA verified; gate PASS.

Formal inference:

| Model | Rows | Parse fail | Errors | Elapsed | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-27B-FP8 | 4,800 | 0 | 0 | 2,812.5 s | 46,236 MiB |
| Qwen3.8-27B-FP8 | 4,800 | 0 | 0 | 2,814.9 s | 46,236 MiB |

E1 contrasts (pp, block-t 95% CI; equivalence margin 2.0 pp):

| Model | J1 REAL−COH | J2 COH−DISP | J3 DISP−S1 | H2 REAL−S1 |
|---|---|---|---|---|
| Qwen3.5-27B | +0.167 [−0.643, 0.976] EQUIV | +0.500 [−0.125, 1.125] EQUIV | −0.583 [−1.493, 0.327] EQUIV | +0.083 [−0.882, 1.049] EQUIV |
| Qwen3.8-27B | +0.500 [−0.181, 1.181] EQUIV | −0.417 [−1.372, 0.539] EQUIV | −0.500 [−1.300, 0.300] EQUIV | −0.417 [−1.672, 0.838] EQUIV |

Supplementary REAL−DISP: Qwen3.5-27B +0.667 [0.031, 1.303] p=0.0406, still
EQUIVALENT_WITHIN_MARGIN; Qwen3.8-27B +0.083 [−0.944, 1.111].

## E2 — unified five-model sensitivity (completed tonight)

J1 = REAL − SWAP_COH conflict-loss difference (positive = REAL buffers conflict more):

| Model | J1 | 95% CI | p | Status |
|---|---:|---|---:|---|
| Video-LLaMA | +0.417 | [−2.353, 3.186] | 0.760 | INCONCLUSIVE |
| Mistral-24B | +2.417 | [0.396, 4.438] | 0.0208 | SIGNIFICANT_POSITIVE |
| Qwen3.5-9B | +1.667 | [0.468, 2.866] | 0.0082 | SIGNIFICANT_POSITIVE |
| Qwen3.5-27B | +0.167 | [−0.643, 0.976] | 0.676 | EQUIVALENT_WITHIN_MARGIN |
| Qwen3.8-27B | +0.500 | [−0.181, 1.181] | 0.144 | EQUIVALENT_WITHIN_MARGIN |

Arm-level NEU/NEG (REAL − COH), required to avoid reading NEU-driven gaps as gains:

| Model | ΔNEU | ΔNEG |
|---|---|---|
| Video-LLaMA | **+4.000 (SIG_POS)** | **+4.417 (SIG_POS)** |
| Mistral | +0.750 (INCONCLUSIVE) | +3.167 (SIG_POS) |
| Qwen3.5-9B | −1.000 (INCONCLUSIVE) | +0.667 (EQUIV) |
| Qwen3.5-27B | −0.250 (EQUIV) | −0.083 (EQUIV) |
| Qwen3.8-27B | −0.167 (EQUIV) | +0.333 (EQUIV) |

J2/J3 are INCONCLUSIVE or EQUIVALENT_WITHIN_MARGIN for all five models
(Holm-adjusted family `B2_org_and_expansion_holm10`). H2 REAL−S1 is significant
positive for Mistral (+4.5) and Qwen3.5-9B (+3.0), INCONCLUSIVE for Video-LLaMA,
EQUIV for both 27B models. No parse failures in any model.

E2 Track A (from the scoped report): REAL_DISP − REAL = **+1.264 CIDEr**
[0.323, 2.204], Holm p = 0.0177, SIG_POS; exploratory 4-condition interaction
+0.595 [−0.696, 1.886], INCONCLUSIVE. Verdict B framing still applies.

## Watchdog and autonomous operation

- 30-minute progress-aware watchdog: **19 patrols**, actions:
  13 × `NOOP_PROGRESS_VERIFIED`, 5 × `TERMINAL_PARTIAL_FAILURE_NOOP` (pre-recovery
  terminal state), 1 × `NOOP_LEGITIMATE_WAIT_ORIGINAL_D`.
- **0 watchdog restarts**; no stalls, deadlocks, or OOM. No false kills.
- E2 asset gate before GPU: `passed=true`, 14,990 rows, 15/15 SHA-256 ledger.
- Automatic stage delivery: E1 pushed as soon as its analysis appeared; terminal
  delivery pushed on completion; operational timers then disabled.
- Engineering fix during the night (non-scientific): the local stage-push helper had
  a `Path`/`str` type bug; fixed in `/home/bn/uarcap_direction_d_ext_runtime/nightly/ext_stage_push.py`
  and re-run successfully. It is not part of the scientific repository.
- No source commit was created on the server; the run used pinned code `0a94225`.

## Unfinished work

None. All E1 and E2 stages and both analyses completed and validated.

## Cleanup

GPU released (0% utilization, 2 MiB), recovery runner exited, stage-push and extension
watchdog timers disabled after successful terminal delivery. All raw predictions,
receipts, analyses, watchdog logs, and SHA-256 ledgers are preserved on disk and in the
results branch.
