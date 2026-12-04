# Pre-Submission Author Checklist — UARCap v3.0.2 Final Submission Candidate

## 1. Automated & Visual Quality Sign-Off (`v3.0.2`)
- [x] **Independent raw verification (`18,000` E-Real rows):** All 5 models × 4 baseline groups recomputed from raw JSONLs (`scripts/compute_ereal_exploratory_decomposition.py`), with exact identity residuals $\le 1.2\times 10^{-15}\text{ pp}$.
- [x] **49 / 49 numerical anchors** verified identically across LaTeX, PDF, Markdown, and native-OMML Word DOCX (`V3_0_2_FINAL_AUDIT_REPORT.json`).
- [x] **0 banned overclaims / buzzwords** (no `"double-masking"`, no `"strong correlation"`, formal `H2` INCONCLUSIVE preserved for Video-LLaMA, algebraic share only for Qwen3.5-9B, exploratory labeling enforced).
- [x] **63 / 63 verified BibTeX references cited**; **0 LaTeX warnings** across both Main PDF and Supplement PDF.
- [x] **Remote-verifiable SHA-256 manifest:** `SHA256SUMS_V3_0_2_GITHUB.txt` strictly covers GitHub-tracked files (`100% PASS` verified), separated from `audit/SHA256SUMS_V3_0_2_LOCAL_BUILD.txt`.
- [x] **Frozen fallback preserved:** `v3.0.1` (`8cb80b0f`), `v2.3.1 B+` (`8d171845`), and `Route F` (`6004b884`) completely untouched.

## 2. Author Pre-Upload Decisions (Journal Policy & Anonymization)
- [ ] **Abstract word cap:** Current `v3.0.2` Abstract is ~250 words; verify exact target journal cap (trim 1 clause if targeting a strict 200-word cap).
- [ ] **Single-blind vs. Double-blind GitHub handling:** Do **not** delete historical repos; if submitting double-blind, strip `Aksnes5` handle / local paths into an anonymous review archive (OSF / Anonymous GitHub / journal supp. zip) and verify journal policy on public code during review; if single-blind, restore full author names, affiliations, CRediT statement, and permanent archival URL + commit SHA.
- [ ] **Word DOCX check:** If submitting `.docx`, open once locally in Microsoft Word to verify Cambria Math rendering of native OMML equations and pagination.
