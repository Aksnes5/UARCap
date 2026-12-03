# Visual Quality Review Log — UARCap v2.1 Publication Typesetting & Figure Redesign

## 1. Reference Production Benchmark Analysis

All 8 pages of the reference published *Displays* article (`D:\XIE_YILONG_Research_Publication.pdf`, *Displays* 93 (2026) 103420) were rendered at 160 DPI and inspected prior to typesetting to extract exact publication layout specifications:

- **Trim & Grid:** `210.0 × 280.0 mm` two-column page geometry (`14.0 mm` left/right margins, `17.5 mm` top/bottom margins, `6.8 mm` column gutter).
- **Typography:** Dense academic serif body (`9 pt`, `newtxtext` / `newtxmath`, tight `1.07` leading with `microtype` protrusion and expansion), numbered bold Level-1 headings (`1. Introduction`), numbered italic Level-2 headings (`3.1. Tasks, frozen systems, and formal estimands`), and subtle academic blue (`#005A8D`) hyperlinks for citations, figures, tables, sections, and equations.
- **Page 1 Frontmatter:** Full-width bold left-aligned title, author/affiliation block, horizontal-rule-bounded two-column `ARTICLE INFO` (Keywords, left) + `ABSTRACT` (right) header block, corresponding author footnote at bottom of left column, with two-column `1. Introduction` beginning immediately on Page 1.
- **Compliance Boundary:** No forged Elsevier logos, ScienceDirect banners, *Displays* cover thumbnails, journal copyright footers, volume/issue numbers, Received/Accepted dates, or DOIs appear anywhere in our preprint manuscript or supplement.

## 2. Scientific Figure Redesign Audit (All 8 Figures)

All 5 main figures (`fig1_framework` through `fig5_controls`) and 3 supplementary figures (`figS1_carebench_msvd` through `figS3_risk_routing`) were redesigned from scratch in `scripts/generate_publication_figures.py` directly from `V2_CANONICAL_PROVENANCE.json` and `FINAL_P0_INDEPENDENT_RECOMPUTATION.json`, exported as vector PDF (`pdf.fonttype = 42`), SVG, 600-DPI PNG, and companion CSV data files:

- **Figure Round 1 -> Round 2 Polish:**
  1. `fig1_framework`: Embedded authentic MSR-VTT query frames (`video6518_f000.png`, `video6518_f120.png`; zero AI-generated visuals); tightened text inside Track A/B and estimand boxes so all equations and bullets sit cleanly inside rounded frames with ample padding.
  2. `fig2_access_utility`: Replaced evenly spaced x-axis with true $\log_{10}$ scale for VideoUFO corpus expansion (10K to 1.09M); widened Panel (c) left x-limit to `-4.85` and lowered Panel (c) y-limit to `-1.08` so the `*Holm-5/BH sig. †Fam-only` note no longer touches the `B_7LQ - B_3` error bar.
  3. `fig3_shared600_core`: Moved Panel (a) legend cleanly above axes (`bbox_to_anchor=(0.5, 0.995)`) so it never crowds Video-LLaMA's `+10.17` interval; unified filled/hollow Holm significance encoding across Panels (a)–(b).
  4. `fig4_full_cohort`: Relocated Panel (a) Wald $Q=621.6$ note to empty lower-right corner; moved Panel (c) `94.18%` label left of `x=0` (`ha="right"`, `xlim=(-0.50, 1.54)`) so it does not intersect the red dashed slope line.
  5. `figS3_risk_routing`: Moved both Panel (a) and Panel (b) legends cleanly above the axes (`pad=18`) so the legend no longer touches Mistral's `0.904` green triangle.

## 3. Main Manuscript (`UARCap_Manuscript_v2.1_Publication.pdf`) — Two-Round Page-by-Page Inspection

Compiled natively via TeX Live 2026 (`pdflatex` + `bibtex` + `pdflatex` × 2; 12 pages, exact `210.0 × 280.0 mm`, zero undefined references/citations, zero overfull `\hbox`).

### Round 1 Page-by-Page Defects Identified (`preview_r1/page_01.png`–`page_12.png`)

| Defect ID | Affected Pages | Visual / Typographic Defect Found in Round 1 | Concrete Fix Applied for Round 2 |
|---|---|---|---|
| **VQR-01** | Pages 4, 7, 10, 11, 12 | `\texttt{...}` and default `\url{...}` loaded bitmap Computer Modern Typewriter (`ectt0800.600pk`, `ectt0900.600pk`), visually clashing with vector Times serif prose and creating code-box aesthetics. | Added `\PassOptionsToPackage{hyphens}{url}` + `\urlstyle{same}` and removed all `\texttt{...}` calls in body prose. **Result:** 100% vector Type 1 fonts (`ztmr`, `ztmb`, `ztmri`, `NewTXMI`, etc.); **0 bitmap `.pk` fonts**. |
| **VQR-02** | Pages 11–12 | Justified bibliography around long URLs caused loose lines (`badness 10000`) and split Ref. `[24]` awkwardly across the Page 11/12 break (`URL https:` on p. 11, path on p. 12). | Wrapped bibliography in `\raggedright\interlinepenalty=10000` with proportional serif `\urlstyle{same}`. **Result:** Ref. `[24]` finishes cleanly at bottom of Page 11; Ref. `[25]` begins cleanly at top of Page 12; zero loose word gaps. |
| **VQR-03** | Page 6 (`Fig. 2c`) | Footnote text `*Holm-5/BH sig. †Fam-only` touched the lower whisker of `B_7LQ - B_3`. | Extended Panel (c) y-axis lower bound to `-1.08` and anchored note at `y=0.02`. Verified clean whitespace separation in Round 2. |
| **VQR-04** | Page 7 (`Table 2`) | `Table 2` was narrower than `\textwidth`, inconsistent with full-width `Table 1` (Page 4) and `Table 3` (Page 8). | Converted `Table 2` and `Table 3` to `\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}...}` matching edge-to-edge `\textwidth`. |
| **VQR-05** | Page 8 (`Fig. 4c`) | Red `94.18%` value label overlapped the dashed red slope line just below the `A_0` marker. | Repositioned `94.18%` cleanly left of the `A_0` marker (`x=-0.06, ha="right"`, `xlim=(-0.50, 1.54)`). Verified zero overlap in Round 2. |

### Round 2 Page-by-Page Verification (`preview_r2/page_01.png`–`page_12.png` & `PAPER_PREVIEW_CONTACT_SHEET.png`)

- **Page 1:** Crisp preprint header, bold title, authors/affiliation, horizontal-rule `ARTICLE INFO` / `ABSTRACT` frontmatter, corresponding author footnote, balanced two-column `1. Introduction`. **PASS.**
- **Page 2:** Full-width vector `Fig. 1` at top with authentic video frames, clean bullets and start of `2. Related work`. **PASS.**
- **Page 3:** Dense balanced Related Work + `3. Evidence settings` + crisp numbered `Eqs. (1)–(3)`. **PASS.**
- **Page 4:** Full-width three-line `Table 1`, numbered frozen system identities, anti-leakage governance (all serif, zero monospace), `3.3`. **PASS.**
- **Page 5:** Numbered `Eqs. (4)–(6)` (CGM, Wald $Q$, Holm FWER) + `4. Retrieval access and net utility`. **PASS.**
- **Page 6:** Full-width vector `Fig. 2` (Panel c footnote clean) + `5. Natural retrieved evidence and controlled conflict`. **PASS.**
- **Page 7:** Flagship full-width `Fig. 3` + full-width three-line `Table 2` aligned edge-to-edge + provenance audit + `5.2`. **PASS.**
- **Page 8:** Full-width three-line `Table 3` + full-width `Fig. 4` (Panel c `94.18%` clean) + `6. Within-system robustness controls`. **PASS.**
- **Page 9:** Full-width `Fig. 5` + `6.2`, `6.3`, and `7. Discussion and limitations`. **PASS.**
- **Page 10:** `7.2. Limitations`, `8. Conclusion`, `Declaration of competing interest`, and `Data and code availability`. **PASS.**
- **Page 11:** Clean proportional-serif `References [1]–[24]`, zero split reference across page break, zero overfull lines. **PASS.**
- **Page 12:** Clean `References [25]–[54]`, balanced two-column ending via `flushend`. **PASS.**

## 4. Supplementary Materials (`Supplementary_Materials_v2.1.pdf`) & Figure Overview (`FIGURE_DESIGN_OVERVIEW.pdf`) Inspection

- **Supplementary Round 1 -> Round 2 Fixes:**
  1. Five wide tables (`Table S1.2`, `Table S4.1`, `Table S4.3`, `Table S5.1`, `Table S7.1`) overflowed the right margin by `15–116 pt` in Round 1; wrapped all five in `\resizebox{\textwidth}{!}{...}` with compact `tabcolsep`, reducing `Overfull \hbox` count from `5` to **`0`**.
  2. Section headings `S2` and `S3` stacked as orphan headings at the bottom of Page S1 in Round 1; inserted clean `\clearpage` boundaries before `S2`, `S3`, and `S7` so every figure and table stays paired with its section heading across 8 clean pages (`S1`–`S8`).
  3. Synchronized Table S7.1 fixed 6-feature real-Jaccard AUROC/AUPRC values (`Qwen3.5-9B: 0.483 / 0.010`, `Video-LLaMA: 0.437 / 0.054`, `Mistral: 0.605 / 0.066`) strictly with `V2_CANONICAL_PROVENANCE.json` and `Fig. S3a`.
- **Figure Design Overview (`FIGURE_DESIGN_OVERVIEW.pdf`, 4 pages):** Fixed missing `\par` before header rule (`Overfull \hbox = 0`); displays all 8 vector PDF figures at full print width with palette/design notes.

## 5. Final Visual Sign-Off

- **Main PDF:** `UARCap_Manuscript_v2.1_Publication.pdf` — 12 pages, `210.0 × 280.0 mm`, 100% vector Type 1 fonts, zero overfull boxes, zero undefined references/citations, verified visually across 2 full rounds.
- **Supplement PDF:** `Supplementary_Materials_v2.1.pdf` — 8 pages, `210.0 × 280.0 mm`, zero overfull boxes, verified visually across 2 rounds.
- **Contact Sheet:** `PAPER_PREVIEW_CONTACT_SHEET.png` — complete 12-page visual overview verified.
