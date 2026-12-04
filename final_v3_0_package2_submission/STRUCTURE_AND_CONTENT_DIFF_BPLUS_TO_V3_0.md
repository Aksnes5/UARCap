# Structural & Content Change Report: Frozen `v2.3.1 B+` $\to$ `v3.0 Package 2 Integrated Manuscript`

> **Purpose:** Documents every scientific, structural, visual, and editorial change made in refactoring frozen `v2.3.1 B+` (`8d1718452052d2ca1776736adc09294b9b2057c6`) into the unified **`UARCap v3.0 Package 2 Integrated Manuscript`** using the author-approved **Option C Disciplined Pruning** strategy. Frozen `v2.3.1 B+` and archived `Route F` (`6004b884`) were never altered.

---

## 1. Strategic Narrative Transformation

| Dimension | Frozen `v2.3.1 B+` | New `v3.0 Package 2 Integrated Manuscript` |
|---|---|---|
| **Title** | *Natural Retrieval Utility and Conflict Susceptibility in Video–Language Models* | *When Retrieved Text Helps, Hurts, or Attenuates: A Controlled Diagnostic Study of External Evidence in Frozen Video–Language Pipelines* |
| **Core Research Question** | Two parallel questions across Track A and Track B; Track A $\to$ Track B jump felt abrupt because `B3/B7HQ/B7LQ` was inconclusive ($p=0.057/0.061$). | **Single unifying RQ:** *Why does improved retrieval access fail to consistently translate into downstream utility in retrieval-augmented video–language systems, and what role does external textual evidence play?* Organized as a progressive 5-stage diagnostic funnel (explicitly framing Track A $\to$ Track B as an *experimentally motivated progression*, not a cross-task causal bridge). |
| **Genre Positioning** | Empirical benchmark report with side-by-side tracks. | Explicit **Controlled Empirical Diagnostic Study** ($\le 3$ genuine empirical/analytical contributions; zero method-paper pretense). |
| **Main Text Footprint** | 7 sections, 5 main figures, 3 main tables (several crowded secondary panels). | 8 tight sections, **4 crisp non-redundant main figures**, **4 flush main tables**, **12 balanced pages** (0 LaTeX warnings) + **5-page Supplement** (2 supp. figures, 7 supp. tables). |

---

## 2. Substantive Scientific Upgrades Added in `v3.0`

1. **Conclusive Pre-Registered Channel Decoupling (`G1` $2\times 2$ Factorial, §4.2, Fig. 2, Table 2):** Replaces `B+`'s inconclusive fixed-visual probe (`p=0.057/0.061`) with an exact $2\times 2$ factorial (`n=2,690`, 2,004 clusters) isolating budget-induced CIDEr decline strictly to external text expansion ($\Delta_{\text{text}} = -2.944$, Holm-5 $p=4.45\times 10^{-7}$; `48.5–49.0%` caption rewrites) while bounding visual expansion inside $\pm 0.75$ ($\Delta_{\text{vis}} = +0.009$; `5.5–6.0%` live rewrites), paired with verifiable EVCap source-code facts (`fusion_train()` vs. `prompt_wrap()`) presented cleanly as a plausible implementation-level explanation.
2. **Pre-Registered Realistic Multi-Caption Conflict Protocol (`E-Real`, §5.2, Fig. 3, Table 4):** Closes `B+`'s #2 limitation (isolated single-sentence conflict vs. 7-caption natural retrieval) via 18,000 formal inferences across 5 frozen VLMs with same-run wrapper-matched `S1` baselines, discovering universal residual pack conflict (`H1`: 5/5 Holm-sig.), strong attenuation in Mistral-24B (`+4.50 pp`) and Qwen3.5-9B (`+3.00 pp`) that persists on the exploratory `n=510` no-detected-mention subset, formally inconclusive regulation in Video-LLaMA-7B, $\pm 3.0\text{ pp}$ absolute-equivalence bounds near high baselines in both 27B configurations (with exact per-model baselines and explicit ceiling caveats), null `H3` slot sensitivity in short 7-caption packets, and retrospective opposite-signed `S1 − P0` cross-run shifts.
3. **Unified Paired Item-Level Turnover & Auxiliary Error-Distribution Lens (§6, Fig. 4, Supp. Tables S5–S7):** Synthesizes retrospective Track A `val497` paired CIDEr wins/losses alongside G1 string rewrites, Track B binary correctness flips ($R, H, T$), and Video-LLaMA's auxiliary designated-vs-other distractor redistribution (`n=600` & `n=527`) plus exact independently computed individual-item transition matrices — while strictly keeping caption CIDEr and QA accuracy visually and conceptually separated.

---

## 3. Pruned, Demoted, or Excluded Experiments (Option C Discipline)

| Historical Asset | Disposition in `v3.0` | Scientific Rationale |
|---|---|---|
| Fixed-visual `B3/B7HQ/B7LQ` ($n=2,618$, $p=0.057/0.061$) | **Moved to Supplementary Table S2** | Completely superseded by conclusive full $2\times 2$ `G1` factorial ($n=2,690$, $p=4.45\times 10^{-7}$). |
| Early `val497` `T3V7/T7V3` partial probes | **Moved to Supplementary Table S2** | Conditional simple effects at $v=3/k=3$, superseded by full $2\times 2$ `G1`. |
| Full `val497` 6-scale curve (`Fig. S1`), MSVD `test670` budgets, Adaptive-$k$, Oracle reranking, CaReBench length-penalty probe | **Condensed to 1 paragraph in §4.1; archived in Supplementary Section S2 & Fig. S1** | Supports background & metric scope without inflating main-text Track A length. |
| Full `n=2,783` per-model breakdown table & `n=300` interface/cyclic-order figures (`B+` Figs. 4–5) | **Condensed into Table 3 & §5.1; archived in Supplementary Section S3, Table S3 & Fig. S2b** | Preserves cohort-scale heterogeneity ($Q=621.61$, Qwen3.5 `+5.61 pp`) and control bounds while keeping main text focused on `E-Real`. |
| `E-Real` `H3` slot-position forest plot | **Moved to Supplementary Fig. S2a & Table S4** | All `0/5` models are Holm-5 non-significant; concise numerical summary stays in §5.2 & Table 4 notes. |
| Exploratory `G3` co-harm, Visual-First probe, offline routing replay | **Excluded from Main Text** | Exploratory/secondary analyses that do not advance the unified core RQ. |
| **`Route F` (`6004b884`)** | **Permanently Excluded (Independently Archived)** | Historical failed route; contributes zero evidence to `v3.0`. |

---

## 4. Scientific Guardrail Corrections Enforced Over Initial Review Drafts

1. **G1 architecture:** Reframed `fusion_train()` softmax-centroid pooling + GRU gating strictly as *verifiable implementation facts offering a plausible explanation*, never an independently verified causal proof.
2. **E-Real real context:** Never calls the 6 retrieved VideoUFO captions "correct" or "neutral"; consistently describes them as *unmodified retrieved context regulating controlled conflict*.
3. **27B exact baselines & ceiling:** Explicitly reports exact baselines (`Qwen3.5-27B`: `96.33%` / `95.83%`, below 97%; `Qwen3.8-27B`: `97.17%` / `97.00%` / `96.67%`); never equates the $\pm 3.0\text{ pp}$ absolute bound to proportional equivalence.
4. **Video-LLaMA `H2`:** Retains the formal **INCONCLUSIVE** judgment (`[-3.58, +3.35]` pp spans zero and exceeds $\pm 3.0\text{ pp}$); never writes "no buffering."
5. **`n=510` `NEITHER` subset:** Strictly labeled *exploratory lexical stratification* with exact substring rule and limitations disclosed; phrased conservatively (*"remained observable in the subset without detected lexical mentions of either designated action"*).
6. **Video-LLaMA error shifts:** Explicitly distinguishes population error-distribution shifts from individual transitions, reports `n=600` and `n=527` separately, and supplies exact raw-computed individual transition matrices in Supplementary Table S5.
7. **`H3`, `S1 − P0`, and `G1` Windows recomputation boundary:** Scoped with full transparency across §3.4, §5.2, §7.2, and Supplementary Table S1.
