# UARCap Next-Method Overnight Execution Summary

- Generated (UTC): `2026-12-14T18:48:24Z`
- Hold Status: `HOLD_ACTIVE`
- Elapsed GPU Hours: `0.524661` / `18.0`
- Throughput Scale Factor: `1.0`

| Task ID | Phase | Track | State | Outcome | Est GPU h | Actual GPU h |
|---|---|---|---|---|---:|---:|
| `stage0_cpu` | Stage0 | COMMON | `COMPLETE_VERIFIED` | `PASS` | 0.0 | 0.0 |
| `stage0b_prep_assets` | Stage0B | COMMON | `COMPLETE_VERIFIED` | `PASS` | 1.0 | 5.9e-05 |
| `b0_consistency` | StageB0 | B_CORE | `COMPLETE_VERIFIED` | `PASS` | 0.5 | 0.017783 |
| `b1_probe_96` | StageB1 | B_CORE | `FAILED_SCIENTIFIC` | `REJECT_MECHANISM` | 2.5 | 0.127284 |
| `b2_train_512_dev300` | StageB2 | B_CORE | `SKIPPED_BY_GATE` | `None` | 6.5 | 0.0 |
| `a0_dispute_gate` | StageA0 | A_CORE | `FAILED_TECHNICAL` | `None` | 0.5 | 0.306651 |
| `a1_lcev_train_eval` | StageA1 | A_CORE | `SKIPPED_BY_GATE` | `None` | 3.5 | 0.0 |
| `r1_b_replication_300` | ReserveB | B_RESERVE | `SKIPPED_BY_GATE` | `None` | 2.0 | 0.0 |
| `r2_b_core_ablations` | ReserveB | B_RESERVE | `SKIPPED_BY_GATE` | `None` | 1.5 | 0.0 |
| `c0_mrrb_pair_and_probe_gate` | StageC0 | C_CONDITIONAL | `FAILED_SCIENTIFIC` | `REJECT_INSUFFICIENT_ROLE_SOURCES` | 0.5 | 0.002706 |
| `c1_mrrb_train_vs_plain_ft` | StageC1 | C_CONDITIONAL | `SKIPPED_BY_GATE` | `None` | 4.0 | 0.0 |
| `r3_matched_cost_baselines` | ReserveBaselines | RESERVE | `FAILED_TECHNICAL` | `None` | 2.0 | 0.070178 |

> All negative results are preserved verbatim; dev splits are not external confirmation.
