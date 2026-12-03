# CPU Mock Dry-Run Artifacts (`CPU_MOCK_SYNTHETIC_NOT_FORMAL`)

> **WARNING — SYNTHETIC MOCK OUTPUTS ONLY**
> Every file in this directory was produced on a local Windows CPU using `--mock-backend`
> solely to verify end-to-end orchestration, smoke-gate enforcement, multi-way CGM statistical
> pipelines, and watchdog patrol schemas.
> **Zero real GPU inference was performed here. None of these numbers are formal experimental results.**

## Included Receipts
- `SMOKE_GATE_RECEIPT_MOCK.json`: Synthetic 7-task smoke gate (`PASS` on 100% synthetic parse/completeness).
- `QUEUE_STATE_SMOKE_MOCK.json`: Synthetic 7-task smoke queue state.
- `QUEUE_STATE_FORMAL_MOCK.json`: Synthetic 7-task formal-scale queue state (2,990 rows/arm × 2 G1 arms + 3,600 rows/model × 5 E-Real models).
- `G1_2X2_MOCK_ANALYSIS.json`: Synthetic 2×2 factorial analysis schema check (`is_synthetic_mock: true`).
- `EREAL_MOCK_ANALYSIS.json`: Synthetic 5-model E-Real analysis schema check (`is_synthetic_mock: true`).
- `WATCHDOG_PATROL_MOCK.json`: Synthetic dry-run watchdog patrol receipt (`status: COMPLETED`).
