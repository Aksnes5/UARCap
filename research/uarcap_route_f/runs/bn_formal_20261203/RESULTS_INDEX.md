# Route F — BN Server Formal Execution (2026-12-03)

Real GPU execution of the frozen Route F formal protocol on the BN server
(NVIDIA RTX A6000, 48 GB) using `EVCAP_VIDEOLLAMA_GPU_REAL` — **not** a mock run.
This directory is the committed copy of the leak-free delivery package.

## Provenance

| Field | Value |
|---|---|
| Run mode | `formal` |
| Backend | `EVCAP_VIDEOLLAMA_GPU_REAL` |
| Source git SHA | `af140a2759dd341793667f2dc44492629d3e5161` |
| Manifest | `manifests/ROUTE_F_FORMAL_MANIFEST.jsonl` |
| Manifest SHA-256 | `d947502273662653047518a7ab94ab99f31319251bbd1d7cdb08a7cac048b3d7` |
| Items | 800 videos × 6 cells (3 blocks × POS/NEU/NEG) = 4800 pairs |
| Started (UTC) | 2026-12-03T10:39:58 |
| Completed (UTC) | 2026-12-03T14:29:44 |
| Wall time | 13,785 s ≈ 3 h 50 min |
| Error pairs / retries | 0 / 0 |
| Peak VRAM | 22,723 MiB |
| Pilot gate | `PASS` (`pilot/PILOT_GATE_RECEIPT.json`) |
| Author approval | `gates/AUTHOR_FORMAL_APPROVAL.json` |

Delivery archive (kept local, not in git):
`UARCAP_ROUTE_F_RESULTS_20261203T144310Z.tar.gz`
SHA-256 `b891ef09fc11824545d6baefce1f91a4e64e60c4ea9d79f3c9fadd540732bc6e`
(37 files packaged, 0 skipped by the packager guard).

## Integrity audit

Both protocols passed the analyzer's integrity audit (`integrity_audit.integrity_ok = true`):

- 4800/4800 rows expected and indexed for caption and MCQ
- 0 missing rows, 0 duplicate keys, 0 unexpected keys
- 0 protocol-mismatch rows, 0 action-definition-mismatch rows, 0 runtime-error rows
- Single backend observed: `EVCAP_VIDEOLLAMA_GPU_REAL`

## Primary estimates (paired contrast, NEG − NEU, 800 items)

| Estimand | Estimate | 95% CI (Wald/CGM) | p |
|---|---|---|---|
| `I_caption` (free-form distractor uptake) | 9.50 pp | [6.43, 12.57] pp | 1.31e-09 |
| `I_mcq` (MCQ designated-distractor uptake) | 6.125 pp | [3.37, 8.88] pp | 1.29e-05 |
| `D = I_caption − I_mcq` | 3.375 pp | [−0.76, 7.51] pp | 0.1094 |

`D` is classified `INCONCLUSIVE_WIDE_INTERVAL`: its CI includes zero and extends
beyond ±5.0 pp, so the formal run does **not** establish a cross-protocol difference.
Per the frozen analysis plan, do not add models, slices, or post-hoc metrics.

## Interpretation guards (from the frozen analyzer)

- Undetected gold action in free-form captioning is not treated as a captioning error.
- Lexical parser hits measure action-statement detection under frozen rules, not full
  semantic factuality.
- Single-protocol significance without a `D` CI excluding zero does not establish a
  cross-protocol difference.
- Route F establishes a VidHalluc cross-protocol behavioral bridge only; it does not
  explain the historical MSR-VTT CIDEr decline.

## Files

- `analysis/ROUTE_F_FORMAL_ANALYSIS.json` — full statistical analysis (primary, cell counts, Manski bounds, sensitivity)
- `analysis/ROUTE_F_PILOT_ANALYSIS.json` — pilot analysis
- `formal/predictions_{mcq,caption}.jsonl` — 4800 sample-level predictions each
- `formal/shared_input_traces.jsonl` — shared-input traces
- `formal/run_receipt.json`, `formal/runtime_state.json` — execution receipts
- `pilot/` — pilot run artifacts and `PILOT_GATE_RECEIPT.json`
- `gates/` — `AUTHOR_FORMAL_APPROVAL.json`, `PREFLIGHT_RECEIPT.json`
- `watchdog/` — last patrol state and patrol log
- `UARCAP_ROUTE_F_RESULTS_*_MANIFEST.json`, `*_SHA256SUMS.txt` — delivery package manifest and checksums
