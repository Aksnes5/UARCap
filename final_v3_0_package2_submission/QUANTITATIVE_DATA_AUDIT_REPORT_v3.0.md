# Quantitative Data & Four-Format Consistency Audit Report — UARCap v3.0

**Audit Status:** **`PASS`** (Machine-verified via `scripts/audit_v3_0_manuscript.py` $\to$ `audit/V3_0_QUANTITATIVE_AUDIT_REPORT.json`).

---

## 1. Automated Cross-Format Numerical Parity (`TeX` / `PDF` / `Markdown` / `Word DOCX`)

| Audit Check | Expected Standard | Observed Result | Verdict |
|---|---|---|---|
| **38 Core Quantitative Anchors** (G1 arms, Holm-5 contrasts, string rewrites, all 5 E-Real baselines, $H_1$, $H_2$, $n=510$ exploratory $H_2$, Video-LLaMA `n=600`/`n=527` error shifts, $H_4$, $S_1-P_0$, `val497` sim, full `2,783` Wald $Q$ & Qwen3.5 interaction) | Present identically across LaTeX, compiled PDF, Markdown, and Word DOCX | **38 / 38 passed** across all 4 main formats | **PASS** |
| **Abstract Parity** | Single non-empty, identical Abstract across LaTeX, PDF, MD, DOCX | Present & synchronized across all 4 formats (`288` words in LaTeX source) | **PASS** |
| **Word DOCX Native Editable Math (OMML)** | Native `<m:oMath>` / `<m:oMathPara>` XML elements; zero equation screenshots | **`756` inline `<m:oMath>` + `7` display `<m:oMathPara>`**; `4` media files = exact 4 high-DPI manuscript figures (`fig1`–`fig4`) | **PASS** |
| **LaTeX Compilation Quality** | Zero errors, zero undefined citations/refs, clean margins | Main PDF: **12 pages, 0 warnings/overfull hboxes**; Supplement PDF: **5 pages, 0 undefined refs** (1 benign `3.9 pt` monospace token note) | **PASS** |
| **Programmatic Figure Provenance** | 100% figures generated from frozen JSON/CSV with zero manual edits | All 6 figures (`4` main + `2` supp) logged in `audit/FIGURE_DATA_PROVENANCE.json` with SHA-256 digests | **PASS** |
| **Banned Overclaim & Internal Jargon Scan** | Zero matches for `"six correct captions"`, `"both/all 27B > 97%"`, `"proven non-semantic"`, `"Route F"`, `"Package 2"`, `"v2.3.1/B+"`, `"G2-CPU"`, `"first to discover"` | **0 / 8 hits** in Main LaTeX & Markdown | **PASS** |

---

## 2. Independent Raw-Data Recomputation Scope & Transparency

1. **E-Real (`18,000` raw prediction rows across 5 models, commit `4037461f`):** 100% independently recomputed from raw JSONL files on Windows (`0` runtime errors, `0` parse failures, `0` ties, `0` mock rows, `0` manifest/evidence mismatches). Maximum discrepancy vs. server `EREAL_FORMAL_ANALYSIS.json`: **`0.00033 pp`** (rounding). Exact individual-item transition matrices (`S1_NEG → R6_NEG_TOP1/TOP7`) independently computed from raw predictions for both `n=600` and `n=527` denominators.
2. **Full-Cohort P0 (`62,341` raw rows, commit `8d171845`) & Shared-600 Natural/Controls (`25,800` raw rows):** 100% independently recomputed from raw JSONL files (`max |Δ| ≤ 4.8 × 10^-7`).
3. **G1 $2\times 2$ Factorial (`5,980` newly generated captions + frozen `A1/A7`, commit `4037461f`):**
   - **Verified on BN Linux server:** Official per-video PTBTokenizer+CIDEr scoring reproduced historical frozen `A1 = 71.2085` and `A7 = 68.2740` to **`0.0000` difference**.
   - **Verified locally on Windows:** Input/output SHA-256 digests, exact 2,690 held-out video & reference identities, all 5 caption-string rewrite counts (`0` diff), and Holm-5 adjustments.
   - **Explicit boundary (§3.4 & §7.2):** Local Windows environment lacks `java`/`pycocoevalcap`, so raw per-video PTBTokenizer CIDEr scoring was **not** independently re-executed from scratch on Windows; this boundary is stated verbatim in both Main §3.4/§7.2 and Supplementary Table S1.

---

## 3. Research Integrity Governance Checklist

- **Zero new human annotation:** CONFIRMED.
- **Zero new human adjudication:** CONFIRMED.
- **Zero new GPU inference:** CONFIRMED (100% frozen commits `8d171845`, `5abffdc8`, `4037461f`).
- **Zero post-hoc primary hypothesis switching:** CONFIRMED (`G1` Holm-5 and `E-Real` `H1/H2/H3` Holm-5 match `PKG2_FROZEN_PROTOCOL.json` verbatim; `n=510` lexical stratification, `S1−P0`, Video-LLaMA error shifts, and `val497` paired breakdowns explicitly labeled exploratory / retrospective / auxiliary).
- **Zero result-driven sample expansion:** CONFIRMED (`2,690` / `600` / `2,783` locked identically).
- **Zero selective suppression of negative/inconclusive findings:** CONFIRMED (`G1` $\Delta_{\text{int}}$ Holm $p=0.1289$, `Video-LLaMA` `H2` INCONCLUSIVE `[-3.58,+3.35]`, `0/5` `H3` Holm-5 null, `H4` $p=0.0847$ n.s., and `0/72` `val497` BH-sig. all prominently reported).
- **Frozen `v2.3.1 B+` (`8d171845`) & `Route F` (`6004b884`) untouched:** CONFIRMED.
