# Pre-Submission Author Checklist — UARCap v3.0 Package 2 Integrated Manuscript

## 1. Scientific & Statistical Compliance (All Verified PASS)
- [x] **Single unified core RQ** governs Abstract, Introduction, Methods, Results, Discussion, and Conclusion without disconnected sub-paper feel.
- [x] **Disciplined Option C pruning completed:** Superseded `B3/B7HQ/B7LQ`, `val497` `T3V7/T7V3`, MSVD/CaReBench details, full `2,783` & `n=300` control grids, and `H3` slot forest plot cleanly archived in `Supplementary_Materials_v3.0_Package2.pdf`; `Route F` permanently excluded.
- [x] **Section 4 over-interpretation guardrails enforced 100%:**
  - [x] `G1` EVCap `fusion_train()` gating/pooling framed strictly as *verifiable implementation facts offering a plausible explanation* (not proven causal ablation); CIDEr never equated to hallucination.
  - [x] `E-Real` 6 retrieved captions never called "correct" or "neutral."
  - [x] Exact baselines reported separately for both 27B models (`Qwen3.5-27B`: `96.33%` / `95.83%`; `Qwen3.8-27B`: `97.17%` / `97.00%` / `96.67%`); `±3.0 pp` explicitly framed as *absolute* (not proportional) equivalence.
  - [x] Video-LLaMA `H2` (`-0.08 pp`, `[-3.58, +3.35]`) formally retained as **INCONCLUSIVE**.
  - [x] `n=510` `NEITHER` subset strictly labeled *exploratory lexical stratification* with exact substring rule & limits disclosed.
  - [x] Video-LLaMA error-category shifts (`n=600` vs `n=527`) explicitly labeled *auxiliary*, distinguishing population shifts from independently computed exact individual-item transition matrices (Supplementary Table S5).
  - [x] `H3` (`0/5` Holm-5) scoped strictly to short 7-caption packets (`153–168` words) & endpoint slots; `S1 − P0` labeled *retrospective cross-run sensitivity check*.
  - [x] `G1` Linux BN vs. Windows local recomputation boundary transparently disclosed in §3.4, §7.2, and Supplementary Table S1.

## 2. Publication Assets & Format Parity (All Verified PASS)
- [x] **Main PDF (`UARCap_Manuscript_v3.0_Package2_Publication.pdf`):** 12 pages, two-column `210 × 280 mm`, **0 LaTeX warnings / 0 overfull hboxes**, visually inspected page-by-page.
- [x] **Supplement PDF (`Supplementary_Materials_v3.0_Package2.pdf`):** 5 pages, 2 vector figures, 7 wide tables (`≥ 7.6 pt`), visually inspected page-by-page.
- [x] **Editable Word DOCX (`UARCap_Manuscript_v3.0_Package2.docx`):** Synchronized directly from `.tex`/`.bbl`, **`756` inline + `7` display native editable OMML equations**, 4 embedded 600 DPI figures, complete Abstract & 61 numbered references.
- [x] **Markdown (`UARCap_Manuscript_v3.0_Package2.md`):** Synchronized with 38/38 numerical anchors passing automated audit.
- [x] **Vector Figures (`figures/*.pdf`, `*.svg`, `*.png`) & `FIGURE_DESIGN_OVERVIEW_v3.0_Package2.pdf`:** 100% programmatically generated from frozen JSON/CSV with zero manual data edits (`audit/FIGURE_DATA_PROVENANCE.json`).

## 3. Author Action Items Immediately Before Journal Portal Upload
- [ ] Replace `Anonymous Authors` / `Affiliation withheld for anonymous peer review` and insert real repository URL **only** if submitting to a **single-blind** journal (keep anonymized as-is for **double-blind** review).
- [ ] Confirm target journal reference style (currently numbered `unsrtnat`; easily switched via `\bibliographystyle{...}` in `latex/UARCap_Manuscript_v3.0_Package2.tex` if required by target venue, e.g., `elsarticle-num` or `IEEEtran`).
- [ ] Open `UARCap_Manuscript_v3.0_Package2.docx` once in Microsoft Word if submitting `.docx` directly to confirm local Cambria Math font rendering and accept Word page breaks.
- [ ] Keep frozen `v2.3.1 B+` (`8d171845`) archived untouched until final journal acceptance.
