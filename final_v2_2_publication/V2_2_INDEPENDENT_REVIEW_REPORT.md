# UARCap v2.2 — Independent Scientific Figure Audit & Publication Quality Report

- **Baseline Preserved**: v2.1 Commit `7ff29707d19f4271ddd1489dac053ad0bb881e03` (`antigravity/uarcap-v2.1-publication-design`, preserved untouched along with v1.1 `0d90679a` and v2.0 `00f0d791`).
- **Target Delivery Branch**: `antigravity/uarcap-v2.2-figure-audit-and-fixes` (`final_v2_2_publication/`).
- **Hard Constraints Verified**:
  - New GPU inference = **0**
  - New human annotation = **0**
  - New human adjudication = **0**
  - Core scientific results tampering = **0**
- **Final Audit Gate**: `audit/FIGURE_SEMANTIC_AUDIT.json` -> `overall_pass = true` (5/5 suites PASS) + full page-by-page visual inspection of all **8 vector figures**, all **13 Main PDF pages**, and all **8 Supplement PDF pages**.

---

## 1. Executive Summary of Before-vs-After Fixes

| Priority & Area | v2.1 Baseline Defect | v2.2 Verified Fix | Evidence / Verification |
|---|---|---|---|
| **P0 #1 — Fig. 4(c)** | Vertical arrow between `91.70%` and `85.52%` was mislabeled `+5.61 pp`, conflating raw NEG accuracy difference with paired conflict-loss interaction. | Arrow between `91.70%` and `85.52%` explicitly labeled **`Raw NEG gap: +6.18 pp`** (`91.70% − 85.52%`); dedicated callout reports **`Paired Δ_conf interaction: +5.61 pp`**, 95% two-way cluster bootstrap envelope **`[+4.52, +6.72]`**, 10-pair Holm `p = 9.11×10^-24`, and **`Raw A0 gap: +0.57 pp`** (`94.75% − 94.18%`). Fig. 4 caption, Section 5.2, Table 3, and Table S4.2 synchronized. | `FINAL_P0_INDEPENDENT_RECOMPUTATION.json`; `FIGURE_SEMANTIC_AUDIT.json` (`P0_Fig4c_raw_NEG_gap_is_6.18_not_5.61: PASS`); visual check of `fig4_full_cohort.png` & Main Page 9. |
| **P0 #2 — Fig. 5(a)** | `GEN_LETTER` row used `hlines` + bare dot instead of `errorbar`, and listed a hand-entered interval `[-11.33, -4.67]` that was not plotted. | Recomputed `GEN_LETTER` directly from frozen `qwen35_9b/formal_predictions.jsonl` on `N4_MANIFEST.jsonl` (`n=300`, 290 `Q` × 290 `E_NEG` clusters) using exact `cgm_stats_lib.multiway_cgm_mean` (`seed=20261202, B=2000`): **`-8.00 pp`**, 2-way cluster bootstrap envelope **`[-11.41, -4.84]`**, `p = 1.05×10^-6`. All 3 rows (`GEN_LETTER`, `OPT_CONT mean`, `OPT_CONT sum`) now render with unified `errorbar` artists. | `evidence_inputs/n4_gen_letter_cgm_receipt.json`; `FIGURE_SEMANTIC_AUDIT.json` (`P0_Fig5a_all_3_rows_unified_errorbar_authentic_GEN_LETTER_CI: PASS`); visual check of `fig5_controls.png` & Main Page 10. |
| **P0 #3 — Zero Hardcoding & Portability** | `generate_publication_figures.py` hardcoded statistics across Figs. 2, 4, 5, S1, S2, S3 and depended on absolute `D:\Antigravity\...` paths. | Rebuilt `scripts/generate_publication_figures.py` with **0 hardcoded statistics** and **0 machine-specific paths** (`--root` defaults to repo parent). All 8 figures read 100% from 9 SHA-256-hashed frozen files in `evidence_inputs/`, emitting **136 field-level provenance records** in `audit/FIGURE_DATA_PROVENANCE.json` (source file, SHA-256, JSON/CSV locator, model, condition, denominator, unit, statistical method, multiplicity family). | `audit/FIGURE_DATA_PROVENANCE.json`; `portability_audit: PASS`; `evidence_hash_audit: PASS` (9/9 SHA-256 matched). |
| **P0 #4 — Fig. 3 Families, Star Logic & Semantic Audit** | Fig. 3 mixed multiplicity families without explicit legend separation, lacked strict `p_to_stars` guard, and v2.1 audit checked only string presence. | Fig. 3 explicitly separates **`Natural Top-7 Δ_nat (Holm-4)`** from **`Controlled conflict Δ_conf (Holm-5)`** and **`Paired gap (3-way CGM, Holm-5)`**; panel (a) uses clean filled/hollow significance encoding without redundant stars; panel (b) enforces strict thresholds (`<0.001 ***`, `<0.01 **`, `<0.05 *`, else hollow/n.s.). Built `scripts/audit_figures_semantic.py` auditing model binding, CI containment, plotted geometry, arrow semantics, `%` vs. `pp`, denominators, fonts, and cross-doc sync. | `audit/FIGURE_SEMANTIC_AUDIT.json` (`P0_Fig3_strict_star_logic_and_Holm4_vs_Holm5_separation: PASS`, `provenance_semantic_audit: PASS`). |
| **Canonical Number Sync (Bonus Catches)** | (a) Hardcoded v2.0/v2.1 `Table S3.1` & `figS1` had Video-LLaMA CaReBench R-Short `A3=51.31, A5=52.89` instead of canonical `51.46, 53.00`. (b) v2.0/v2.1 `Table 3` and `Table S4.2` listed 1-way query-cluster CIs rather than 2-way bootstrap envelopes from `FINAL_P0_INDEPENDENT_RECOMPUTATION.json`. | Eliminating hardcoding automatically synced CaReBench R-Short to **`51.46` / `53.00`** in both `figS1` and `Table S3.1`, and synced all 5 rows of Main `Table 3` and all 10 pairwise rows of `Table S4.2` to exact 2-way cluster bootstrap envelope CIs from `FINAL_P0_INDEPENDENT_RECOMPUTATION.json`. | `FINAL_PAPER_NUMBER_PROVENANCE.json`; `FINAL_P0_INDEPENDENT_RECOMPUTATION.json`; verified in `audit/FIGURE_SEMANTIC_AUDIT.json`. |
| **All 8 Figures Polished** | Fig. 1 dense text boxes; Fig. 2 blended denominators; Fig. 3 compact; Fig. 4b/5b/S1/S2/S3 missing scope disclosures; Fig. S2a connected discrete models with lines. | Fig. 1 widened with real frames (`video6518_f000/f120.png`), disjoint Source 1 vs. Source 2, explicit I/O; Fig. 2 explicit `val497` / `test2690` / `Fixed-Visual` separation; Fig. 3 expanded flagship height (`3.45 in`); Fig. 4 unified model order + conditional label; Fig. 5b explicit "4 rotations of same 300 items (not indep.)"; Fig. S1 explicit non-comparable CIDEr scales; Fig. S2a grouped dot plot + Oracle `POS†` badge; Fig. S3 small-`n+` variance caution + offline replay disclaimer. | Visual inspection of all 8 PNGs across Round 1, Round 2, and Round 3 (0 overlaps, 0 border clipping). |
| **Optional Qualitative VidHalluc Figure** | Required checking whether authentic local VidHalluc video frames exist before creating a qualitative case figure. | Exhaustive scan of local archives confirmed **0 authentic VidHalluc video or frame files exist locally** (only MSR-VTT frames exist). Per zero-fabrication and zero-new-inference constraints, the qualitative VidHalluc case figure was cleanly omitted and disclosed in `Table S1.1b` and `FIGURE_DESIGN_OVERVIEW_v2.2.pdf`. | Directory scan verified; zero fabricated frames, zero GPU calls. |
| **Tables & Readability (`\resizebox` = 0)** | v2.1 `Supplementary_Materials_v2.1.tex` shrank 5 wide tables (`S1.2`, `S4.1`, `S4.3`, `S5.1`, `S7.1`) via `\resizebox{\textwidth}{!}`, degrading printed font size. | Eliminated **100% of `\resizebox`** calls (`resizebox_count = 0` in both Main and Supplement). Reformatted `Table S1.2` with native `tabularx`, split `S1.1` (`S1.1a/b`), `S4.1` (`S4.1a/b`), `S4.3` (`S4.3a/b`), `S5.1` (`S5.1a/b`), and `S7.1` (`S7.1a/b`) natively at `7.6–8.0 pt`. Main Tables 1–3 set at `7.2–7.4 pt`, unified Table 2 ordering, `0` `Overfull \hbox`, `0` Type3 fonts. | `latex_pdf_typography_audit: PASS`; visual inspection of all 13 Main + 8 Supplement pages. |
| **BibTeX 58 vs. 54 Audit** | `REFERENCES_VERIFIED_v2.bib` contained 58 entries while v2.1 cited 54. | Identified the 4 uncited entries: `xu2016msrvtt` (MSR-VTT), `chen2011msvd` (MSVD), `li2024evcap` (EVCap), and `videoufo2025card` (VideoUFO Brief\_Caption dataset card). All 4 are primary foundational datasets/methods directly used in the study and are now cited in `UARCap_Manuscript_v2.2.tex`, yielding **58/58 compiled references** (`uncited_entries = []`). | `bibtex_audit: 58/58`; verified on Main Pages 11–13. |

---

## 2. Detailed Verification of P0 Items

### 2.1 P0 #1 — Figure 4(c): Raw Accuracy Difference vs. Paired Conflict Interaction

All underlying frozen statistics from `FINAL_P0_INDEPENDENT_RECOMPUTATION.json` (`n = 2,783`, 1,556 query sources × 1,556 NEG evidence sources) remain completely unchanged:

- **Qwen3.5-27B-FP8**: `A0 = 94.75%` (`2,637/2,783`), `NEG = 91.70%` (`2,552/2,783`), conflict drop `Δ_conf = −3.05 pp` (`[−3.79, −2.38]`, Holm `p = 3.26×10^-18`).
- **Qwen3.5-9B (BF16)**: `A0 = 94.18%` (`2,621/2,783`), `NEG = 85.52%` (`2,380/2,783`), conflict drop `Δ_conf = −8.66 pp` (`[−9.79, −7.55]`, Holm `p = 2.08×10^-52`).
- **Raw `A0` accuracy gap**: `94.75% − 94.18% = +0.57 pp`.
- **Raw `NEG` accuracy gap**: `91.70% − 85.52% = +6.18 pp` (exact vertical span between the two plotted `NEG` points).
- **Formal paired conflict-loss interaction**: `Δ_conf(27B) − Δ_conf(9B) = (−3.05) − (−8.66) = +5.61 pp` (`= 6.18 − 0.57 pp`), CGM SE `0.55 pp`, 95% two-way cluster bootstrap envelope `[+4.52, +6.72] pp`, 10-pair Holm `p = 9.11×10^-24`.

In v2.2 `fig4_full_cohort.pdf`, the vertical double-headed arrow between `91.70%` and `85.52%` is explicitly labeled **`Raw NEG gap: +6.18 pp`**, while the formal paired difference-in-differences **`Paired Δ_conf interaction: +5.61 pp / 95% CI [+4.52, +6.72] (Holm p < 10^-23) / (Raw A0 gap: +0.57 pp)`** is shown in a dedicated annotation box below.

### 2.2 P0 #2 — Figure 5(a): Authentic `GEN_LETTER` Interval on `N4_MANIFEST.jsonl` (`n = 300`)

Tracing the v2.1 `GEN_LETTER` interval `[-11.33, -4.67]` revealed it was neither plotted (the script drew `hlines` with `[-11.33, -4.67]` absent from the errorbar path) nor traceable to a formal CGM JSON output. To resolve this with zero new inference and zero fabrication, we joined the frozen `qwen35_9b/formal_predictions.jsonl` (commit `fca8fe47`, SHA-256 `9076947e...`) directly against `N4_MANIFEST.jsonl` (commit `139e501a`, SHA-256 `b823e28b...`) and ran the repository's exact `cgm_stats_lib.multiway_cgm_mean(seed=20261202, n_boot=2000)` over the 290 `Q` × 290 `E_NEG` clusters:

- `A0 = 97.00%` (`291/300`), `NEG = 89.00%` (`267/300`), `Δ = −8.00 pp`.
- Multi-way CGM `SE = 1.6388 pp`, `z = −4.8817`, `p = 1.0515×10^-6`.
- Wald 95% CI: `[−11.21, −4.79] pp`; **Two-way cluster bootstrap envelope 95% CI: `[−11.41, −4.84] pp`**.

The full receipt is archived in `evidence_inputs/n4_gen_letter_cgm_receipt.json` (SHA-256 `47eb0c62...`), plotted with the exact same `errorbar` artist as `OPT_CONT mean` (`−6.00 pp [−8.97, −3.02]`) and `OPT_CONT sum` (`−5.00 pp [−7.90, −2.33]`), and synchronized in Section 6.1 and Fig. 5 caption.

### 2.3 P0 #3 & P0 #4 — Zero Hardcoding, Field Provenance & Semantic Audit

- `scripts/generate_publication_figures.py` loads 100% of plotted values from `evidence_inputs/` (9 SHA-256-verified frozen files) using relative paths (`Path(__file__).resolve().parent.parent`).
- `audit/FIGURE_DATA_PROVENANCE.json` logs **136 plotted data fields** with complete provenance metadata (`source_file`, `source_file_sha256`, `source_locator`, `model`, `condition`, `denominator_n`, `unit`, `value`, `ci95_lo`, `ci95_hi`, `p_value`, `stat_method`, `multiplicity_family`).
- `scripts/audit_figures_semantic.py` -> `audit/FIGURE_SEMANTIC_AUDIT.json` independently re-reads the frozen JSON/CSV files and passes all 5 audit suites:
  1. `portability_audit`: **PASS** (0 absolute paths across all scripts).
  2. `evidence_hash_audit`: **PASS** (9/9 evidence files match `SOURCE_HASH_MANIFEST.json`).
  3. `provenance_semantic_audit`: **PASS** (136 records, 0 missing fields, 0 CI containment violations, 0 hash mismatches, all semantic parity checks exact).
  4. `plot_geometry_audit`: **PASS** (Fig. 4c arrow `+6.18` vs. callout `+5.61`; Fig. 5a 3/3 `errorbar`; Fig. 3 strict star logic & Holm-4 vs. Holm-5 separation; unified Fig. 3/4 model order; Fig. 1 disjoint sources).
  5. `latex_pdf_typography_audit`: **PASS** (0 `Overfull \hbox`, 0 undefined refs/cites across all 3 PDFs; 0 `\resizebox` in Main & Supplement; 58/58 BibTeX coverage; 0 Type3 fonts; 0 missing or forbidden tokens).

---

## 3. Visual Inspection Log (Mandatory Human-Eye Check of Every Figure & Page)

Rather than relying on automated checks alone, every figure PNG and every compiled PDF page was rendered and visually inspected:

1. **Figure Round 1 Inspection (all 8 figures)**:
   - `fig2`, `fig3`, `fig4`, `figS1`: passed cleanly on first visual check.
   - `fig1`: caught box-text overflow after bumping font sizes -> widened canvas (`xlim=(0, 15.6)`) and tightened text.
   - `fig5`: caught yellow info box overlapping `-19.58` label and bottom box touching `OPT_CONT sum` -> moved `-19.58 pp` above diamond and expanded `ylim`.
   - `figS2`: caught green `POS†` box overlapping Mistral `73.3` diamond -> lowered `ylim` to `61.5`.
   - `figS3`: caught `AP=0.054` touching dashed `0.5` line -> moved `AP=0.054` below marker and replaced ASCII `->` with math `\to`.
2. **Figure Round 2 Inspection (`fig1`, `fig5`, `figS2`, `figS3`)**:
   - `fig5`, `figS2`, `figS3`: passed cleanly (zero overlap, crisp typography).
   - `fig1`: caught 3 minor border touches in Track B (`VLMs`, `Conflict Prompt`, `Choice: A/B/C/D`) -> widened `5 Frozen VLMs` box (`w=1.88`) and shortened Track B labels.
3. **Figure Round 3 Inspection (`fig1`)**:
   - `fig1`: passed cleanly with generous padding inside every box.
4. **Full Main PDF Inspection (`main_p01.png` – `main_p13.png`, 13 pages + Contact Sheet)**:
   - All 13 pages inspected: clean preprint header (zero forged journal identity), crisp two-column flow, Figs. 1–5 razor-sharp, Tables 1–3 crisp (`7.2–7.4 pt`, zero clipping), References [1]–[58] end in two evenly balanced columns on Page 13.
5. **Full Supplement PDF Inspection (`supp_p01.png` – `supp_p08.png`)**:
   - Round 1 caught abnormal blank space on Page S1 because 11-row `Table S1.1` floated to Page S2 -> split `Table S1.1` into `Table S1.1a` (rows 1–6 on Page S1) and `Table S1.1b` (rows 7–11 on Page S2 above `Table S1.2`), tightening the Supplement from 9 pages to **8 cleanly balanced pages**.
   - Re-inspected `supp_p01.png` and `supp_p02.png` alongside `supp_p03.png`–`supp_p08.png`: every page balanced, every split table (`S1.1a/b`, `S4.1a/b`, `S4.3a/b`, `S5.1a/b`, `S7.1a/b`) crisp at `7.6–8.0 pt` with zero `\resizebox`, all 3 supplementary vector figures (`S1–S3`) crystal clear.

---

## 4. Delivered Artifacts

- `UARCap_Manuscript_v2.2_Publication.pdf` (13 pages, 210 × 280 mm, 0 Type3 fonts, 0 Overfull hbox, 58/58 refs)
- `Supplementary_Materials_v2.2.pdf` (8 pages, S1–S8, 0 `\resizebox`, 0 Type3 fonts, 0 Overfull hbox)
- `UARCap_Manuscript_v2.2.docx` & `UARCap_Manuscript_v2.2.md` (directly synced from LaTeX + `.bbl`, 5 embedded 600-DPI PNG figures, 0 backticks)
- `FIGURE_DESIGN_OVERVIEW_v2.2.pdf` (9-page design & provenance overview)
- `PAPER_PREVIEW_CONTACT_SHEET_v2.2.png` (13-page manuscript visual preview sheet)
- `latex/` (complete reproducible LaTeX project: `UARCap_Manuscript_v2.2.tex`, `Supplementary_Materials_v2.2.tex`, `FIGURE_DESIGN_OVERVIEW_v2.2.tex`, `REFERENCES_VERIFIED_v2.bib`, `Makefile`, `build_latex.ps1`, `figures/*.pdf`)
- `figures/` (all 8 figures in vector PDF, SVG, 600-DPI PNG + `figures/data/*.csv`)
- `evidence_inputs/` (9 SHA-256-hashed portable frozen evidence inputs + `SOURCE_HASH_MANIFEST.json`)
- `scripts/` (`generate_publication_figures.py`, `audit_figures_semantic.py`, `build_v2_2_docx.py` — 100% portable)
- `audit/` (`FIGURE_DATA_PROVENANCE.json`, `FIGURE_PLOT_GEOMETRY_SNAPSHOT.json`, `FIGURE_SEMANTIC_AUDIT.json`)
- `V2_2_INDEPENDENT_REVIEW_REPORT.md` & `SHA256SUMS_V2_2.txt`
