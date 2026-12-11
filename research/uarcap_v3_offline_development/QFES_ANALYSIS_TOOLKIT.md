# QFES Automated Formal Analysis & Optional Evaluators Guide (Work Packages B & H)

- **Branch**: `antigravity/uarcap-v3-analysis-toolkit-20261212` @ `f546e0ba22ec5775c8b6c51bcfc3441bbd1968e4`
- **Primary CLI**: `PYTHONPATH=research python -m uarcap_v3_analysis_toolkit.qfes_analyzer --live-status-dir research/uarcap_v3_live_status --out-dir <OUT> --split test2690`
- **All 8 Required Outputs Verified on Live Snapshot `1825def4`**:
  1. `QFES_CORE_RESULTS.csv` (all 24 P2 cells + 4 Original baselines; pending runs honestly flagged `PENDING`)
  2. `QFES_PAIRWISE_COMPARISONS.csv` (CONF_4..CONF_7 + exploratory contrasts, Cohen's d, win/loss/tie, 95% CI, Holm-p)
  3. `QFES_CONFIRMATORY_RESULTS.json` (protocol-locked, separated Holm-Bonferroni, per-query pooled F2A/F2B)
  4. `QFES_EXPLORATORY_RESULTS.json`
  5. `QFES_BUDGET_FAIRNESS_REPORT.json` (exact Vicuna prompt-token gap 0.31% across span methods vs F1 62.3% unmatchable)
  6. `QFES_BASELINE_CONSISTENCY_REPORT.json` (audits BOTH dev300 Original in-run `64.1653` vs P0 `64.4496` `−0.2843` AND dev300 F2A gate `64.4636` vs formal `65.5200` `+1.0564` without cherry-picking)
  7. `QFES_SCIENTIFIC_SUMMARY_ZH.md`
  8. `QFES_METHOD_DECISION_REPORT.md` (automated Case A / B / C / D / E / PENDING_FORMAL_F5 classifier)
- **Live Snapshot Finding (`1825def4`, VideoUFO FULL k=7 `test2690`)**:
  - `Original`: `69.3642` | `F1 Whole Budget`: `69.9431` (`+0.5789`) | `F2A Random Span`: `70.4309` (`+1.0667` vs Orig, `+0.4878` vs F1!) | `F2B/F3/F4/F5`: `PENDING`.
- **Optional Evaluators (`optional_evaluators.py`)**: Independently toggleable `PublicGTEntityActionEvaluator`, `OOVAndEvidenceConflictEvaluator`, `BERTScoreEvaluator`, `CLIPScoreEvaluator`, `VidHallucOfficialGTEvaluator`, `EfficiencyParetoEvaluator`. Proxy metrics are explicitly flagged as NOT certified factuality.
