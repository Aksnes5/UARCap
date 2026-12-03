# UARCap Route F — Cross-Protocol External Evidence Uptake

Independent research strengthening module for UARCap evaluating:

> *With the video, checkpoint, and evidence block held fixed, does expanding the surrounding evidence set change uptake of a designated conflicting action cue differently in free-form descriptions and multiple-choice answers?*

## Status

- `LOCAL_DEVELOPMENT_PASS`
- `LOCAL_SYNTHETIC_TEST_PASS` (55/55 unit & E2E CPU mock tests passing)
- `SERVER_PREFLIGHT_PASS`
- `GPU_PILOT_PASS` (`pilot/PILOT_GATE_RECEIPT.json`, 2026-12-03)
- `FORMAL_EXECUTION_COMPLETE` (4800/4800 pairs, 0 errors; see
  `runs/bn_formal_20261203/RESULTS_INDEX.md`)
- `PRIMARY_D_INCONCLUSIVE_WIDE_INTERVAL` (D = 3.375 pp, 95% CI [−0.76, 7.51] pp)

## Directory Structure

- `configs/`: Configuration & JSON schema (`route_f_config.json`, `route_f_config.schema.json`).
- `src/uarcap_route_f/`: Core Python package (evidence builder, prompt/scorer core, zero-annotation 5-category caption parser, sample planner, single-model shared-prefix dual-protocol runner, paired statistical analyzer, persistent queue/resume state, preflight, 30-min watchdog, leak-free packager, unified CLI).
- `manifests/`: Deterministically frozen, source-disjoint manifests (`PILOT=40`, `FORMAL=800`, `RESERVE=179`) built from frozen `VIDHALLUC_CLEAN_MANIFEST.jsonl`.
- `scripts/`: POSIX LF bash entrypoints for BN server (`preflight.sh`, `run_route_f_pilot.sh`, `run_route_f_formal.sh`, `resume_route_f.sh`, `analyze_route_f.sh`, `package_route_f_results.sh`, `install_route_f_services.sh`).
- `services/`: User-level systemd runner and 30-minute independent watchdog timer units.
- `tests/`: Comprehensive local pytest suite (55 tests).
- `dry_run_artifacts/`: Clearly watermarked `CPU_MOCK_SYNTHETIC_NOT_FORMAL` E2E dry-run outputs.
- `runs/`: Completed real-execution artifacts. `runs/bn_formal_20261203/` holds the BN server pilot + formal run receipts, predictions, traces, and statistical analysis.
- Key handoff documents in this directory:
  - `ROUTE_F_FROZEN_PROTOCOL.json`
  - `ROUTE_F_SAMPLE_FLOW.json`
  - `ROUTE_F_PILOT_FORMAL_SPLIT.json`
  - `ROUTE_F_SAMPLE_SIZE_PLAN.md`
  - `ROUTE_F_SCIENTIFIC_RISK_REGISTER.md`
  - `ROUTE_F_SERVER_PREFLIGHT_CHECKLIST.md`
  - `ROUTE_F_SERVER_HANDOFF.md`
  - `ROUTE_F_LOCAL_DEVELOPMENT_REPORT.md`
  - `ROUTE_F_LOCAL_TEST_RECEIPT.json`
  - `SERVER_AGENT_MINIMAL_PROMPT.md`
  - `ROUTE_F_SHA256SUMS.txt`
