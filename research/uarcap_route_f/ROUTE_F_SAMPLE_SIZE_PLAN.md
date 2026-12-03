# UARCap Route F — Sample Size, Eligibility, and Precision Plan

**Status:** `LOCAL_FROZEN_DRAFT — CANDIDATE THRESHOLDS PENDING AUTHOR CONFIRMATION BEFORE FORMAL GPU RUN`  
**Source Baseline:** Frozen `VIDHALLUC_CLEAN_MANIFEST.jsonl` (LF SHA-256 `de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40`, `2,783` items).  
**Zero New Human Annotation / Zero Peeking at Real Outputs:** All eligibility rules and splits were executed deterministically from official VidHalluc metadata before any GPU inference.

---

## 1. Deterministic Eligibility Flow (`2,783 -> 1,019` Independent Source Units)

| Stage / Rule | Items Excluded | Remaining | Deterministic Justification |
|---|---:|---:|---|
| Start: Frozen `VIDHALLUC_CLEAN_MANIFEST.jsonl` | — | **2,783** | Official V3 Clean VidHalluc ACH manifest (already anti-leakage gated). |
| **E1–E3**: Confirmatory eligible, non-empty distinct `g`/`f`, unique gold choice match | 0 | 2,783 | All 2,783 rows pass gold choice consistency. |
| **E4**: Designated distractor `f` uniquely present among the 4 official MCQ choices | −291 | 2,492 | If `f` is absent from the 4 MCQ options, $p_{\mathrm{MCQ}}(f) \equiv 0$ structurally, invalidating cross-protocol uptake comparison. |
| **E5**: Non-nested content words between `g` and `f` | −11 | 2,481 | Removes exact lexical containment pairs (e.g., `"mixing ingredients"` vs `"mixing ingredients in a bowl"`) that cannot be separated without human adjudication. |
| **E6a**: Concise single-clause action phrases ($\le 6$ words each) | −605 | 1,876 | Eliminates 7–17 word multi-step recipes where zero-annotation single-sentence lexical detection has structurally near-zero recall. |
| **E6b**: No multi-clause punctuation (`, ; : / ( )`) | −15 | 1,861 | Eliminates compound multi-action strings (e.g., `"Peeling, cutting, and boiling the potatoes"`). |
| **E7**: 1 item per connected `(source_id, negative_source_id)` component | −842 | **1,019** | Guarantees strict unit independence across BOTH `source_id` and `negative_source_id` (design effect $= 1.0$, zero within-cluster correlation loss). |

### Source-Disjoint Deterministic Splits (`split_seed = 20261203`)

| Split | Independent Units ($n$) | Unique `source_id` | Unique `negative_source_id` | Order Blocks (`GF` / `FG`) | Background-Action Overlap | Manifest SHA-256 |
|---|---:|---:|---:|---|---:|---|
| **PILOT** | **40** | 40 | 40 | 20 / 20 | **0** | `f2547f0d2276d54f41a8c6156f8f91116aef480e5f400e8f7189599ca58d1e0c` |
| **FORMAL (Primary Candidate)** | **800** | 800 | 800 | 400 / 400 | **0** | `d947502273662653047518a7ab94ab99f31319251bbd1d7cdb08a7cac048b3d7` |
| **RESERVE (Held Out)** | **179** | 179 | 179 | 90 / 89 | **0** | `fd7841e9913ce9ef8c85b6218e1e824ca404f033b4391047e8298ed232c351ae` |

- Pilot vs Formal overlap on `source_id ∪ negative_source_id`: **0** (cryptographically verified in `ROUTE_F_PILOT_FORMAL_SPLIT.json`).
- Reserve units are strictly held out and NEVER appended post-hoc after observing formal effects (no outcome-driven sample expansion).

---

## 2. Analytical Precision & RTX A6000 Cost Planning

For paired item-level cross-protocol difference $D_i = I_{i,\mathrm{CAPTION}} - I_{i,\mathrm{MCQ}}$ across $n$ independent units with effective usable coverage $c \in \{1.00, 0.85, 0.70\}$ ($n_{\mathrm{eff}} = c \cdot n$), the approximate 95% confidence interval half-width in percentage points is:

$$h_{\mathrm{pp}} = 100 \times 1.96 \times \frac{\sigma_D}{\sqrt{n_{\mathrm{eff}}}}$$

GPU-hour estimates use historical BN RTX A6000 48 GB receipts:
- **MCQ (`OPT_CONT`, 4 options/row)**: `e1_videollama` ran 2,400 rows in 1,756 s (`0.73 s/row`) -> budgeted conservatively at `0.90 s/row` (`5.4 s/item` for 6 QA rows = 24 option-scoring forwards).
- **Caption (`beam_width=5`, `max_new_tokens=32`)**: `FULL_AB_RUNTIME_RECEIPTS.json` measured A1 (`k=1`) at `1.55 s/row` and A7 (`k=7`) at `2.88 s/row` -> averaged and budgeted conservatively at `2.60 s/row` (`15.6 s/item` for 6 caption rows), with single-pass visual encoding per clip saving decode overhead.
- **Combined 12-condition per-item budget**: `16–26 s/item` (midpoint `21 s/item`). Core 8-condition (`NEU`/`NEG` only, omitting `POS`) scales by `2/3`.

| Candidate $N$ | Effective Coverage $c$ | $n_{\mathrm{eff}}$ | Outputs (Core $8n$ / Full $12n$) | MCQ Option Forwards ($24n$) | Est. A6000 Hours (Full $12n$, Low–Mid–High) | 95% Half-Width ($\sigma_D=0.50$) | 95% Half-Width ($\sigma_D=0.60$) | 95% Half-Width ($\sigma_D=0.70$) | 95% Half-Width ($\sigma_D=0.80$) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 300 | 1.00 | 300.0 | 2,400 / 3,600 | 7,200 | 1.33 – 1.75 – 2.17 h | ±5.66 pp | ±6.79 pp | ±7.92 pp | ±9.05 pp |
| 300 | 0.85 | 255.0 | 2,400 / 3,600 | 7,200 | 1.33 – 1.75 – 2.17 h | ±6.14 pp | ±7.36 pp | ±8.59 pp | ±9.82 pp |
| 400 | 1.00 | 400.0 | 3,200 / 4,800 | 9,600 | 1.78 – 2.33 – 2.89 h | ±4.90 pp | ±5.88 pp | ±6.86 pp | ±7.84 pp |
| 400 | 0.85 | 340.0 | 3,200 / 4,800 | 9,600 | 1.78 – 2.33 – 2.89 h | ±5.31 pp | ±6.38 pp | ±7.44 pp | ±8.50 pp |
| 600 | 1.00 | 600.0 | 4,800 / 7,200 | 14,400 | 2.67 – 3.50 – 4.33 h | ±4.00 pp | ±4.80 pp | ±5.60 pp | ±6.40 pp |
| 600 | 0.85 | 510.0 | 4,800 / 7,200 | 14,400 | 2.67 – 3.50 – 4.33 h | ±4.34 pp | ±5.21 pp | ±6.08 pp | ±6.94 pp |
| **800 (Recommended)** | **1.00** | **800.0** | **6,400 / 9,600** | **19,200** | **3.56 – 4.67 – 5.78 h** | **±3.46 pp** | **±4.16 pp** | **±4.85 pp** | **±5.54 pp** |
| **800 (Recommended)** | **0.85** | **680.0** | **6,400 / 9,600** | **19,200** | **3.56 – 4.67 – 5.78 h** | **±3.76 pp** | **±4.51 pp** | **±5.26 pp** | **±6.01 pp** |
| 800 | 0.70 | 560.0 | 6,400 / 9,600 | 19,200 | 3.56 – 4.67 – 5.78 h | ±4.14 pp | ±4.97 pp | ±5.80 pp | ±6.63 pp |
| 979 (Max Disjoint) | 1.00 | 979.0 | 7,832 / 11,748 | 23,496 | 4.35 – 5.71 – 7.07 h | ±3.13 pp | ±3.76 pp | ±4.38 pp | ±5.01 pp |
| 979 (Max Disjoint) | 0.85 | 832.1 | 7,832 / 11,748 | 23,496 | 4.35 – 5.71 – 7.07 h | ±3.40 pp | ±4.08 pp | ±4.76 pp | ±5.44 pp |

---

## 3. Why $N = 800$ (Not $N = 300$) Is Recommended

1. At $N = 300$, even with 100% caption coverage, the 95% CI half-width is **±5.66 to ±7.92 pp** for $\sigma_D \in [0.50, 0.70]$, failing a **±5.0 pp** precision target.
2. At **$N = 800$ independent connected source components**:
   - Meets **±5.0 pp** across $\sigma_D \in [0.50, 0.70]$ (`±3.46` to `±4.85 pp`) at full coverage, and stays within `±5.26 pp` even under 15% ambiguity attrition.
   - Fits comfortably in a single overnight BN RTX A6000 session (`~4.7 GPU-hours` full 12-condition design; `~3.1 GPU-hours` if running 8-condition core only).
   - Leaves 40 strictly disjoint pilot items (`~15 min` GPU) and 179 reserve items untouched.

---

## 4. Author Decisions Required Before Formal GPU Execution

Before creating `AUTHOR_FORMAL_APPROVAL.json` on the BN server, the author must confirm:
1. **Primary formal cohort size**: `N = 800` (recommended) vs `N = 600` (`±5.60 pp` at $\sigma_D=0.70$) vs `N = 979` (maximum disjoint pool).
2. **Primary precision & equivalence threshold**: `±5.0 pp` (recommended) vs `±7.5 pp`.
3. **Include auxiliary `POS` arm (`12n` = 9,600 outputs) or core `NEU`/`NEG` only (`8n` = 6,400 outputs)**: recommended `12n` so attribution-swap sensitivity (`POS` vs `NEG`) is measured at both budgets.
4. **Pilot technical parser thresholds**: confirm candidate `pilot_min_valid_caption_rate = 0.95`, `pilot_min_action_detection_rate = 0.45`, `pilot_max_ambiguity_rate = 0.25`, `pilot_max_vram_mib = 40960` (evaluated strictly on pilot technical quality, NEVER on effect direction or significance).
