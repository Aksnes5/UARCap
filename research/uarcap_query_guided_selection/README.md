# UARCap V3.0 — Query-Guided Fine-Grained Evidence Selection & Autonomous Research Suite

- **Branch**: `antigravity/uarcap-120h-query-guided-selection`
- **Base Baseline Commit**: `b0957b75e965d849399635087d3bdf3a27a8cc37` (`origin/baseline/original-paper-faithful-retrieval-20261205`)
- **Diagnostic Paper v3.1.0 (Untouched)**: `baf29d851635081849dc249a8905bb103aca6674` (`origin/codex/uarcap-v3.1.0-direction-d-integrated`)
- **Protocol Version**: `3.0.0-frozen-20261206`

## Overview

This directory contains the complete, frozen Windows-developed codebase, research protocol, 9-state priority-scheduled DAG orchestrator, statistical inference suite, 18-metric zero-human diagnostics suite, autonomous 30-minute watchdog, staged delivery safety verifier, and local CPU test suite for **UARCap V3.0 (120–168h Primary Window / 220–250h+ Extended Capacity Pool)** covering Phases **P0 through P10**:

| Priority Tier | Phases | Scope | QFES-Gate Dependent? |
|---:|---|---|---|
| **0** | `STAGE0`, `PREP`, `P0` | Scientific preflight, fixed strict-membership nested retrieval, Advisor Strict Original Scaling (28 configs: 8 verified reused + 20 new; **all `k=7` first**, then `k=5,3,1`) | No |
| **1** | `P1`, `P2` | Core 3-factor mechanism (`k=0` zero-text control + MSR-VTT/FULL × D/CF × k=1..7 = 17 new runs) + QFES `dev300` 4-tier gate & 24 core ablations (`F1..F5` across FULL & MSR-VTT, `k=5,7`) | P1: No; P2: Gates 1–3 |
| **2** | `P3`, `P5`, `P6` | P3 QFES Cross-Scale (`10K/100K/250K/500K`, 16 runs), P5 Adaptive Evidence Budget (`MSR-VTT/100K/FULL × 5 policies`, 15 runs), P6 Full Visual+Text Fusion Migration (`DecoupledFusionAdapter`, 12 runs) | P3 & P6: Gate 4; P5: No |
| **3** | `P4-A`, `P7`, `P9` | P4-A Independent Nested Chains B & C (12 runs), P7 Authentic MSVD Cross-Dataset Validation (`top3` anchor, 14 runs), P9 VidHalluc ACH-MCQ Independent Ground-Truth Factuality (2 VLMs × 3 arms = 6 runs) | No |
| **4** | `P10`, `P4-B`, `P8-A`, `P8-B` | P10 Remaining 40 CF/D Scale Matrix runs, P4-B Extended Nested Chains D & E (12 runs), P8-A Relevance × Redundancy Control (12 runs), P8-B 4-State Relevance × Consensus Conflict (8 runs) | **No (all 72 independent)** |

## Deliverable Index

- Protocol & Method Specifications:
  - [`RESEARCH_PROTOCOL_V3.md`](RESEARCH_PROTOCOL_V3.md)
  - [`QFES_METHOD_SPEC.md`](QFES_METHOD_SPEC.md)
  - [`ADAPTIVE_BUDGET_SPEC.md`](ADAPTIVE_BUDGET_SPEC.md)
  - [`CROSS_MODEL_VALIDATION_SPEC.md`](CROSS_MODEL_VALIDATION_SPEC.md)
- Frozen Machine-Readable Protocol Artifacts (generated deterministically by `scripts/run_local_verification.py`):
  - `ASSET_REUSE_MANIFEST.json`
  - `FROZEN_EXPERIMENT_MATRIX.json`
  - `FROZEN_RESERVE_TASKS.json`
  - `FROZEN_STATISTICAL_PROTOCOL.json`
  - `TASK_DAG.json`
  - `GPU_BUDGET_ESTIMATE.json`
- Verification & Server Handoff:
  - [`SCIENTIFIC_PREFLIGHT_CHECKLIST.md`](SCIENTIFIC_PREFLIGHT_CHECKLIST.md)
  - [`SERVER_PREFLIGHT_REQUIRED.md`](SERVER_PREFLIGHT_REQUIRED.md)
  - [`LOCAL_TEST_REPORT.md`](LOCAL_TEST_REPORT.md)
  - [`SERVER_HANDOFF.md`](SERVER_HANDOFF.md)

## Quick Local CPU Verification (Windows)

```powershell
python research/uarcap_query_guided_selection/scripts/run_local_verification.py
```

## Non-Negotiable Scientific & Engineering Boundaries

1. **Zero Fabrication**: No local CPU mock test score may ever be presented as real GPU CIDEr.
2. **No Metric Conflation**: CIDEr, BLEU, METEOR, ROUGE-L, SPICE, X-CLIP similarity, and lexical adoption are **NOT** factual correctness.
3. **No Silent Baseline Contamination**: Faithful Text-only baseline (`70.792`, paper `70.75`) is NEVER mixed with the Full Visual+Text Fusion model (`72.20`), and `eval_textonly_original.py`'s missing `model.eval()` is audited in isolation (`textonly_evalmode_audit`) without silently invalidating reused baselines.
4. **Wait for Independent Review**: On Ubuntu server, inspect `SERVER_PREFLIGHT_REQUIRED.md` and wait for independent review sign-off before launching full unattended GPU runs.
