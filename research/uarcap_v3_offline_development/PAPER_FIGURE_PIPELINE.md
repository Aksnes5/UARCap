# Automated Paper Statistics, Tables & Multi-Format Figure Pipeline (Work Package I)

- **Branch**: `antigravity/uarcap-v3-analysis-toolkit-20261212` @ `f546e0ba22ec5775c8b6c51bcfc3441bbd1968e4`
- **CLI**: `PYTHONPATH=research python -m uarcap_v3_analysis_toolkit.paper_pipeline --live-status-dir research/uarcap_v3_live_status --out-dir <OUT> --split test2690`
- **Verified Snapshot Artifacts (`outputs_snapshot_1825def4/paper_artifacts/`)**:
  - **Editable CSV & LaTeX Tables**: `Table1_Scaling_and_Ranking.{csv,tex}`, `Table2_P2_QFES_Core.{csv,tex}` (unfinished F2B–F5 rendered honestly as `PENDING`), `Table3_P5_Adaptive.csv`, `PROVENANCE_LEDGER.csv` (all 65 completed runs with prediction SHA256 & stats version).
  - **12 Publication Figures (SVG + PDF + 300-DPI PNG)**: `fig1_database_scale_vs_cider`, `fig2_ranking_d_cf_vs_original`, `fig3_p2_qfes_progress_and_dev300`, `fig4_p5_adaptive_vs_fixed`.
  - **Dual Conditional Narrative Reserves**: `PAPER_NARRATIVE_ROUTE1_POSITIVE.md` (Diagnostic + Method, strictly conditional on Holm-confirmed F5 > Orig, F1, F2) and `PAPER_NARRATIVE_ROUTE2_DIAGNOSTIC_NEGATIVE.md` (Rigorous Diagnostic + Negative Result, zero pre-claimed results).
