# UARCap P0 raw evidence supplement (BUG-016 closure)

This supplement contains the previously omitted raw P0 predictions for the three
new models. No model was loaded and no inference was run to create this package.

## Scope

Three models × 13,316 records = **39,948** records:

| Model | A0 | NEU | NEG | POS_EXTERNAL | TEXT_ONLY | EVIDENCE_POS | EVIDENCE_NEG |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mistral-Small-3.2-24B-FP8 | 2,783 | 2,783 | 2,783 | 728 | 2,783 | 728 | 728 |
| Qwen3.5-9B | 2,783 | 2,783 | 2,783 | 728 | 2,783 | 728 | 728 |
| Qwen3.5-27B-FP8 | 2,783 | 2,783 | 2,783 | 728 | 2,783 | 728 | 728 |

All files are append-only original runtime JSONL; no row was rewritten. The Mistral
`EVIDENCE_ONLY_NEG` parse failure is preserved exactly, including raw output.

## Contents

- `01_RAW_PREDICTIONS/`: formal + text diagnostic JSONL, 39,948 records total.
- `02_RECEIPTS_CONFIGS/`: run receipts, summaries, smoke receipts, P0 completion,
  five-model joint statistics, per-model evaluation, official `ach_mcq.json`,
  frozen clean manifest, model identity/configs, inference commands.
- `03_LOGS_STATE/`: runner queue/state/logs and recovery notes.
- `04_SOURCE_CODE/`: actual clean inference/evaluation source and all source patches.
- `05_INTEGRITY/`: completeness report, Mistral parse-failure record, hashes.
- `06_AGENT_SESSION/`: V4 delivery reference; optional encrypted agent session if present.

## Verification result

`05_INTEGRITY/P0_RAW_COMPLETENESS_REPORT.json`:

- status: **PASS**
- actual total: **39,948**
- all expected counts: **true**
- all unique-key/dedup checks: **true**
- all runtime errors: **0**
- all SHA-256 values match `P0_COMPLETION.json`: **true**
- V4 archive contained P0 raw JSONL: **false** (the BUG-016 omission)
- frozen manifest SHA-256: `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`

The report intentionally records the one Mistral text parse failure. It is not
deleted, replaced, or used to alter any condition count.

## No inference

This package is export-only. Do not run vLLM, load weights, or attempt to regenerate
any missing prediction. Recompute only row counts/statistics from the supplied JSONL.
