# Quantitative Data & Four-Format Consistency Audit Report — UARCap v3.0.2

**Audit Status:** **`PASS`** (Machine-verified via `scripts/audit_v3_0_2_manuscript.py` $\to$ `audit/V3_0_2_FINAL_AUDIT_REPORT.json`).

---

## 1. Independent Verification of New `v3.0.2` Exploratory Decomposition (18,000 Raw Rows)

- Independently computed from scratch via `scripts/compute_ereal_exploratory_decomposition.py` directly on the frozen 18,000 raw E-Real JSONL predictions (`4037461f`), archived in both `audit/EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.json` and `audit/EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.csv`.
- **Exact Identity Residual Check ($\left|\sum_{g\in\{1\to 1,1\to 0,0\to 1,0\to 0\}} \text{Contrib}_g(H_2) - H_2^{\text{exact}}\right|$):**
  - `Video-LLaMA-7B`: **`1.2e-15 pp`** (`+9.583 - 7.000 - 1.167 - 1.500 = -0.083333`)
  - `Mistral-3.2-24B`: **`0.0e+00 pp`** (`+7.000 - 1.167 - 0.333 - 1.000 = +4.500000`)
  - `Qwen3.5-9B`: **`0.0e+00 pp`** (`+3.417 + 0.000 - 0.167 - 0.250 = +3.000000`; exact algebraic shares `63.9%` from $G_{\mathrm{NEG}} = +1.917$ and `36.1%` from $-G_{\mathrm{NEU}} = +1.083$)
  - `Qwen3.5-27B-FP8`: **`1.4e-17 pp`** (`+0.750 - 0.167 - 0.500 + 0.000 = +0.083333`)
  - `Qwen3.8-27B-FP8`: **`5.6e-17 pp`** (`+0.667 - 0.167 - 0.417 - 0.500 = -0.416667`)
- **All 5 models reported in full** (no cherry-picking of favorable models/groups), with explicit explanation of slot-averaged half-integer counts (`.5` = correct at one of `TOP1`/`TOP7`), mathematical coupling ($H_2 \equiv G_{\mathrm{NEG}} - G_{\mathrm{NEU}}$), modest-to-moderate paired correlation ($r = 0.24\text{–}0.39$), structural directional bounds, and ceiling differences.

---

## 2. Four-Format Parity & Guardrail Verification (`v3.0.2`)

- **49 / 49 quantitative anchors** (39 v3.0.1 anchors + 10 new Section 6.1 decomposition anchors) verified identically across LaTeX, compiled PDF, Markdown, and native-OMML Word DOCX.
- **0 / 13 banned terms / overclaims** (including explicit scans for `"double-masking"`, `"strong correlation"`, stale `2.425`, `"entire loss"`, `"strictly to external text"`, `"six correct captions"`, `"Route F"`, `"Package 2"`).
- **BibTeX:** `63 / 63` verified entries cited (`0` missing, `0` uncited).
- **LaTeX Hygiene:** Main PDF `0` warnings / `0` overfull hboxes; Supplement PDF `0` warnings / `0` overfull hboxes.
- **Word DOCX:** Native editable `<m:oMath>` / `<m:oMathPara>` XML equations + 4 embedded 600 DPI figures (including upgraded 2×2 Fig. 4).
- **Frozen Assets Untouched:** `v3.0.1` (`8cb80b0f`), `v2.3.1 B+` (`8d171845`), `Route F` (`6004b884`), and all raw formal predictions untouched.
