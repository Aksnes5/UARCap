# UARCap v2.3.1 B+ — Final Freeze & Acceptance Report

- **Release:** `UARCap v2.3.1 B+` (Anonymous Submission Freeze Candidate)
- **Workspace:** `D:\Antigravity\UARCap_V2_3_1_BPLUS_Submission\`
- **Preserved Historical Packages (Untouched):**
  - `D:\Antigravity\UARCap_V2_2_1_Submission\` (frozen baseline commit `a1d6c47b39d81e425011c04839d10f04020ddaf1`)
  - `D:\Antigravity\UARCap_V2_3_BPLUS_Submission\` (independent review candidate)
- **Independent Review Basis:** `D:\UARCap\_v2_2_1_independent_discussion\UARCap_V2_3_BPLUS_FINAL_INDEPENDENT_REVIEW.md`
- **Freeze Date:** `2026-12-03`
- **Route F Isolation:** Route F (`codex/uarcap-route-f-cross-protocol`, commit `af140a2759dd341793667f2dc44492629d3e5161`) remains strictly isolated; zero Route F inputs, outputs, or claims are referenced or merged into this freeze.

---

## 1. Hard Governance & Stop-Condition Compliance

| Constraint | Status | Verification Evidence |
|---|---|---|
| New GPU inference = 0 | **PASS** | Zero model calls; no GPU script executed |
| New human annotation = 0 | **PASS** | Zero label changes |
| New human adjudication = 0 | **PASS** | Zero adjudication changes |
| New scientific experiments = 0 | **PASS** | Same frozen experimental suite as v2.2.1 / v2.3 B+ |
| New formal statistical recomputation = 0 | **PASS** | `recomputation_executed: false` in `audit/V2_3_1_BPLUS_AUDIT_REPORT.json`; `recompute_n4_gen_letter_cgm.py` not executed |
| Frozen evidence inputs byte-identical | **PASS** | 11/11 SHA-256 parity vs. v2.2.1 (`n4_gen_letter_cgm_receipt.json` = `e00619f13ef7be548f58b44bbb0727fcaeeae98dd7f9c088168e5b7babd0d5f0`) |
| Historical scientific claims unchanged | **PASS** | Only approved precision erratum (`P1-1`), anonymous submission cleanup (`P1-4`), and formatting/attribution clarifications (`P1-2`, `P1-3`, `P2-1`–`P2-4`) |

---

## 2. Itemized Execution of All Approved Fixes (4 P1 + 4 P2 + 1 Visual Inspection Catch)

### P1 Fixes (All 4 Complete)

1. **P1-1 — Exact `OPT_CONT sum` p-value (`§5.3`):**
   - Updated `latex/UARCap_Manuscript_v2.3.1_BPLUS.tex` §5.3 from `p = 4.6 \times 10^{-4}` to exact `p = 4.51 \times 10^{-4}`, matching frozen `0.00045057126...` in `evidence_inputs/v4_full_independent_audit.json`.
   - Retained `p \le 4.6 \times 10^{-4}` in Fig. 5a as a valid conservative upper bound across all three scoring rules.
   - Propagated and verified across LaTeX, PDF, Markdown, and DOCX (`four_format_sync.ok = true`; zero stale `p = 4.6` strings in prose).

2. **P1-2 — OOXML-Compliant Native Word Equations & Real Word Desktop Visual Verification:**
   - Updated `scripts/export_v2_3_1_bplus_companions.py` to place every display equation (`<m:oMathPara>`) inside a borderless 1×3 fixed-layout OOXML table (`0.60 in | 5.37 in | 0.60 in`) so each `<m:oMathPara>` is the sole child of its `<w:p>` paragraph (zero illegal sibling `<w:r>` runs), with right-aligned equation numbers `(1)`–`(7)` in cell 2.
   - **XML Audit:** 517 `<m:oMath>` nodes, 8 `<m:oMathPara>` display equations across 8 borderless 1×3 layout tables, `docx_omath_para_sibling_violations = 0`, 3 data tables, 5 embedded high-DPI PNG figures.
   - **True Microsoft Word Desktop Visual Verification (NOT XML-only):** Exported `UARCap_Manuscript_v2.3.1_BPLUS.docx` to PDF using locally installed Microsoft Word Desktop (`WINWORD.EXE`, Office 16 COM `ExportAsFixedFormat`, 18 pages, exit code 0) and visually inspected rendered page images for Title/Abstract (`p01`), Table 1 (`p04`), Equations (1)–(4) (`p06`), Equations (5)–(7) & Fig. 2 (`p07`), Fig. 3 & Table 2 (`p09`), Table 3 & Fig. 4 (`p10`–`p11`), and Fig. 5 & §5.3 (`p12`). All display equations render natively in Cambria Math, centered, unclipped, with flush right-aligned equation numbers.
   - **Bonus Catch During Word Visual Inspection:** Visual review of Word pages `p09` and `p11` caught a leaked `\end{table*}` token and missing space after `Notes:` at the end of Table 2 and Table 3 notes in both DOCX and Markdown. Fixed `parse_table_env()` in `scripts/export_v2_3_1_bplus_companions.py`, added regression assertions for `\end{table`/`\begin{table` in `scripts/audit_v2_3_1_bplus.py`, re-exported, re-audited, and visually re-verified clean Word Desktop renders (`word_p09_v2.png`, `word_p11_v2.png`).

3. **P1-3 — Executable 137-Field Read-Only Provenance Verification & Live Matplotlib Artist Audit:**
   - Implemented full independent read-only provenance resolution directly in `scripts/audit_v2_3_1_bplus.py`, cleanly separating:
     - **`historical_frozen_provenance_resolution`:** **137/137 passed, 0 failed** (including 2 explicitly marked `DERIVED_EXACT` checks and dotted model-key lookups such as `Qwen/Qwen3.8-27B-FP8|ARM_A0`), covering all 8 data figures (`fig2`: 25, `fig3`: 14, `archive_fig3b`: 5, `fig4`: 21, `fig5`: 8, `figS1`: 14, `figS2`: 14, `figS3`: 36) without executing any statistical estimator.
     - **`current_live_matplotlib_artist_inspection`:** **9/9 live Matplotlib figures inspected in-memory** via `generate_all(save_files=False, return_figs=True)` (`fig1_framework` through `figS3_risk_routing`, 0 issues, `fig1_framework` minimum text size = `7.0 pt`, all figures ≥ `6.35 pt`).
   - Synchronized `latex/FIGURE_DESIGN_OVERVIEW_v2.3.1_BPLUS.tex` and `FIGURE_DESIGN_OVERVIEW_v2.3.1_BPLUS.pdf` (10 pages, 0 overfulls) so every audit claim matches the actual executed script verbatim.

4. **P1-4 — Anonymous Submission Cleanup & Pre-Submission Checklist:**
   - Removed internal version tags (`v2.3 B+`) from running headers in both main manuscript (`Manuscript Preprint`) and supplementary materials (`Supplementary Materials`).
   - Replaced placeholder author/email/GitHub handles (`Author Name(s) To Be Inserted`, `corresponding.author@institution.edu`, `Aksnes5`) with standard anonymous peer-review metadata (`Anonymous Authors`, `Affiliation withheld for anonymous peer review`, anonymized repository note).
   - Generated `PRE_SUBMISSION_AUTHOR_CHECKLIST.md` listing every field the authors must populate before non-anonymous / camera-ready submission.
   - Automated audit enforces absence of forbidden placeholder strings and author-identifying handles in Main & Supplement PDFs.

### P2 Fixes (All 4 Complete)

5. **P2-1 — Markdown Frontmatter Emphasis:** Replaced broken `***` / `** ` emphasis formatting in `UARCap_Manuscript_v2.3.1_BPLUS.md` with clean `**Anonymous Authors**`, `*Affiliation withheld...*`, `*Manuscript prepared...*`, verified by automated audit.
6. **P2-2 — BibTeX Case Protection:** Protected capitalization in `latex/REFERENCES_VERIFIED_v2.3.1_BPLUS.bib` for `[46]` `kashanimotlagh2026returnorrevise` (`{Learning}`) and `[50]` `videoufo2025card` (`{Brief\_Caption}`, `{Detailed\_Caption}`, `{CC BY 4.0}`), visually verified on `main_p12.png`.
7. **P2-3 — Historical Provenance Schema Compatibility:** Retained `"schema": "uarcap_v2_2_1.figure_data_provenance.v2"` in `figures/FIGURE_DATA_PROVENANCE.json` to preserve backward schema compatibility, and added `"manuscript_release": "uarcap_v2_3_1_bplus"` plus an explicit `"schema_note"` explaining the historical provenance schema identifier.
8. **P2-4 — P0 Precision Attribution Wording:** Tightened §3.3 and Data & Code Availability in Main TeX (and synchronized MD/DOCX) so `max |Δ| = 4.4 × 10^-7` (condition accuracies) and `4.8 × 10^-7` (primary contrasts) are strictly scoped to the 62,341-row P0 full-cohort CPU recomputation, while separately reporting raw JSONL verification of the 25,800 natural-retrieval and control predictions.

---

## 3. Final Automated Audit & Deliverable Verification Summary

Source: `audit/V2_3_1_BPLUS_AUDIT_REPORT.json` (`overall_pass: true`, exit code 0)

- **Main Manuscript PDF:** `UARCap_Manuscript_v2.3.1_BPLUS_Publication.pdf` — **12 pages**, 0 Overfull hboxes, 0 Type3 fonts, 62/62 verified references cited (0 uncited, 0 unresolved).
- **Supplementary Materials PDF:** `Supplementary_Materials_v2.3.1_BPLUS.pdf` — **9 pages**, 0 Overfull hboxes, 0 Type3 fonts.
- **Figure Design Overview PDF:** `FIGURE_DESIGN_OVERVIEW_v2.3.1_BPLUS.pdf` — **10 pages**, 0 Overfull hboxes, 0 Type3 fonts.
- **Companion Formats:**
  - `UARCap_Manuscript_v2.3.1_BPLUS.docx` — OOXML-valid native OMML (517 `<m:oMath>`, 8 `<m:oMathPara>` in 8 borderless 1×3 tables, 0 sibling `<w:r>` violations, 3 data tables, 5 high-DPI PNG figures); **visually verified via Microsoft Word Desktop export**.
  - `UARCap_Manuscript_v2.3.1_BPLUS.md` — synchronized single-Abstract Markdown with 5 verified figure paths and zero unresolved LaTeX or emphasis glitches.
- **Figures:** All 9 publication figures (`fig1_framework`–`fig5_controls`, `archive_fig3b_paired_gap`, `figS1_carebench_msvd`–`figS3_risk_routing`) built in PDF + 600 DPI PNG; 137/137 frozen provenance fields verified; 9/9 live Matplotlib artist inspections passed.
- **Static N4 Partition Proof:** 300/300 items verified (`neg_id_differs_from_source_id = 32`, `n_clusters_query = 290`, `n_clusters_neg = 290`, `exact_partition_and_order_equal = true`, `diff_pp = -8.0 == receipt_diff_pp`).
- **Portability:** Zero hardcoded machine-local path hits across scripts and LaTeX sources.
- **Integrity Manifest:** Full deliverable checksums recorded in `SHA256SUMS_V2_3_1_BPLUS.txt`.

---

## 4. Freeze Decision

**APPROVED FOR INDEPENDENT ANONYMOUS SUBMISSION FREEZE (`UARCap v2.3.1 B+`).**
All P1 and P2 items from the independent final review are resolved and verified without introducing new experiments, GPU runs, human labels, or statistical recomputations.
