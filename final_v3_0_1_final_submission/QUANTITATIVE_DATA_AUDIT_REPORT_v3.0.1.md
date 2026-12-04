# Quantitative Data & Four-Format Consistency Audit Report — UARCap v3.0.1

**Audit Status:** **`PASS`** (Machine-verified via `scripts/audit_v3_0_1_manuscript.py` $\to$ `audit/V3_0_1_FINAL_AUDIT_REPORT.json`).

---

## 1. Automated Cross-Format Numerical, Bibliographic & Guardrail Parity

| Audit Check | Expected Standard | Observed `v3.0.1` Result | Verdict |
|---|---|---|---|
| **39 Core Quantitative Anchors** (incl. formal server `H4` CI `[-0.168, +2.389]`) | Present identically across LaTeX, compiled PDF, Markdown, and Word DOCX | **39 / 39 passed** across all 4 formats | **PASS** |
| **Abstract Word Count & Parity** | 200–250 English words; synchronized across LaTeX, PDF, MD, DOCX | **`231` words**; 100% synchronized across all 4 formats | **PASS** |
| **BibTeX Reference Completeness** | 100% real, verified citations; 0 missing, 0 uncited | **`63 / 63` cited** (`0` missing, `0` uncited) | **PASS** |
| **LaTeX Build Hygiene** | Zero errors, zero undefined refs/citations, zero overfull hboxes | **Main PDF: 12 pages, `0` warnings; Supplement PDF: 5 pages, `0` warnings** | **PASS** |
| **Word DOCX Native Editable Math (OMML)** | Native `<m:oMath>` / `<m:oMathPara>` XML; zero equation screenshots | **`747` inline `<m:oMath>` + `7` display `<m:oMathPara>`**; `4` media files = exact 4 main figures | **PASS** |
| **Banned Overclaim, Jargon & Stale-Number Scan** | Zero matches for stale `2.425`, `entire loss`, `strictly to external text`, `Primary H1, H2, and H3`, `six correct captions`, `both/all 27B > 97%`, `Route F`, `Package 2`, `v2.3.1/B+`, `G2-CPU` | **0 / 11 hits** in Main LaTeX & Markdown | **PASS** |

---

## 2. Formal Server vs. Independent Recomputation Audit (Zero Mixed Statistical Sources)

- **Strict Source Purity Policy:** All pre-registered formal estimates, cluster-bootstrap CIs, and Holm-adjusted $p$-values in `v3.0.1` come exclusively from the frozen server formal analysis JSONs (`G1_2X2_FORMAL_ANALYSIS.json`, `EREAL_FORMAL_ANALYSIS.json`, commit `4037461f`).
- **E-Real Independent Recomputation Verification (18,000 raw rows):**
  - Cell accuracies: $\max |\Delta| \le 0.00033\text{ pp}$ (rounding only).
  - Analytical CGM Wald 95% CIs across all 21 contrasts (`S1`, `H1`, `H2`, `H3` $\times$ 5 models + `H4`): **exact `0.0000 pp` discrepancy**!
  - Independent bootstrap envelopes ($B=2,000$ independent RNG stream): $\max |\Delta| = 0.257\text{ pp}$ (e.g., `H4`: server `[-0.168, +2.389]` vs. independent RNG `[-0.168, +2.425]`; Video-LLaMA `H2`: server `[-3.577, +3.345]` vs. independent RNG `[-3.452, +3.602]`), strictly within expected Monte Carlo sampling variance with zero qualitative or significance flips.
- **G1 Verification Boundary:** Official per-video PTBTokenizer+CIDEr scoring was verified on the Linux compute host (reproducing frozen `A1=71.2085` and `A7=68.2740` to `0.0000` difference); Windows local verification independently confirmed SHA-256 digests, identical 2,690 sample/reference IDs, all five string-rewrite counts, and Holm-5 adjustments without re-executing Java PTBTokenizer locally.
- **Full-Cohort P0 (`62,341` raw rows) & Shared-600 Natural/Controls (`25,800` raw rows):** Independently verified from raw JSONLs ($\max|\Delta| \le 4.8\times 10^{-7}$).
- **Governance:** Zero new human annotation, zero new adjudication, zero new GPU runs, zero hypothesis switching, zero sample expansion, zero `Route F` inclusion, and frozen `v2.3.1 B+` untouched.
