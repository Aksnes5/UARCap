# UARCap 120–168h Unattended Controlled Research Package

Self-contained, pre-frozen scientific protocol, Python framework, task DAG orchestrator, 30-minute unattended watchdog, staged Git delivery packager, and statistical/diagnostic analysis suite built on top of `baseline/original-paper-faithful-retrieval-20261205` (`b0957b75`).

## Directory Structure

- `RESEARCH_PROTOCOL_120H.md` — Complete frozen protocol (RQ1–RQ3, P0–P4, splits, statistical families, non-leakage rules)
- `FROZEN_EXPERIMENT_MATRIX.json` — Frozen matrix of 129 main configs (8 reused + 121 new GPU runs) + pre-frozen P4 reserve pool
- `TASK_DAG.json` — Persistent 7-state task DAG with explicit dependencies, priority ordering, and SHA bindings
- `ASSET_REUSE_MANIFEST.json` — Strict verification inventory for the 8 locally verified reusable baseline runs and server-only assets
- `SCIENTIFIC_PREFLIGHT_CHECKLIST.md` — Stage 1 server verification checklist
- `GPU_BUDGET_ESTIMATE.json` — Transparent GPU capacity and sensitivity analysis (120–168 h target window)
- `LOCAL_TEST_REPORT.md` — Exact Windows ultrabook CPU verification report with explicit `SERVER_PREFLIGHT_REQUIRED` boundaries
- `SERVER_HANDOFF.md` — Ubuntu deployment guide & direct copy-paste handoff prompt
- `configs/` — Frozen server paths, protocol hyperparameters, P2 finite `dev300` grid, P3 nested chain seeds, and `k=0` prompt
- `src/uarcap_120h/` — Complete modular Python package
- `scripts/` — One-click Ubuntu launcher, GPU-locked worker, systemd/cron watchdog installer, staged Git delivery script, local verifier
- `tests/` — Comprehensive CPU unit test suite (`pytest`)

## Local CPU Verification (Windows Ultrabook)

```bash
python research/uarcap_120h_controlled_research/scripts/run_local_verification.py
```
