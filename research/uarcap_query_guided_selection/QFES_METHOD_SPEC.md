# QFES Method Specification — Query-Guided Fine-Grained Evidence Selection (P2 & P3)

## 1. Originality Boundary vs Existing Methods

| Component | Original Paper (`Displays` / EVCap) | Direction D / Historical `D` | **QFES (`F5`, This Work)** |
|---|---|---|---|
| **Granularity** | Whole-caption selection (`Top-k` intact sentences) | Whole-caption selection (`Top-k` intact sentences) | **Intra-caption modifier-span selection** preserving grammatical SVO/negation core |
| **Signal 1 (Query Relevance)** | Used only in Stage 1 whole-caption retrieval (`Top-20`); **discarded** during Stage 2 reranking | Discarded during Stage 2 sentence-ROUGE reranking | **Prompt-conditioned X-CLIP local span scoring**: calibrated direct span sim + leave-one-span-out (LOO) ablation delta |
| **Signal 2 (Cross-Caption Support)** | Phrase-ROUGE (`beta=1.2`) **including self-match `j == i`** without duplicate down-weighting | Sentence-ROUGE (`beta=1.0`), `j != i`, no duplicate down-weighting | **Self-excluded (`j != i`) span support** across non-host Top-20 captions with **near-duplicate (`Jaccard >= 0.85`) and same-source clip down-weighting** |
| **Structural Safety** | N/A (whole caption kept) | N/A | **Protected SVO / essential arguments / negation markers** + deterministic **conservative fallback**; zero LLM rewriting |

## 2. Formal Mathematical Formulation

Given query video $v$ with Original reranked Top-$k$ captions $\{c_1, \dots, c_k\}$ drawn from the Top-$20$ retrieved pool $\mathcal{P}_{20}(v) = \{p_1, \dots, p_{20}\}$:

### Step 1: Structure-Protected Decomposition & Conservative Fallback
Each caption $c_i$ is parsed on server with `spacy` (`en_core_web_lg`) into contiguous non-overlapping spans $U_i = \{u_{i,1}, \dots, u_{i,m_i}\}$ preserving original character offsets:
- **Protected core (`protected=True`)**: `ROOT` predicate, subjects (`nsubj`, `nsubjpass`, `csubj`), essential arguments (`dobj`, `obj`, `iobj`, `attr`, `oprd`, `xcomp`, `ccomp`), auxiliaries/particles (`aux`, `auxpass`, `cop`, `prt`), their core determiners/compounds/possessives, and **all negation markers** (`neg` + explicit negation lexicon).
- **Safe removable modifiers (`protected=False`)**: contiguous non-overlapping modifier subtrees (`prep`, `agent`, `advcl`, `relcl`, `acl`) containing zero protected tokens and zero negation markers.
- **Conservative Fallback**: If caption length `< 5` tokens, no `ROOT` is parsed, or no safe removable modifier exists, the entire caption is marked `protected=True` (`conservative_fallback=True`) and left completely untouched.

### Step 2: Signal 1 — Calibrated Query-Video Local Visual Relevance
Using the exact server prompt-conditioned X-CLIP scorer $s_v(x) = \cos(\mathbf{q}_v, \text{norm}(\mathbf{t}_x + g_{\text{prompt}}(\mathbf{t}_x, \mathbf{I}_v)))$:
For each removable span $u_{i,r}$ in caption $c_i$, define the ablated caption $c_i^{(-r)}$ obtained by omitting $u_{i,r}$ while preserving span order:
$$r^{\text{dir}}_{i,r} = s_v(u_{i,r}), \qquad r^{\text{loo}}_{i,r} = s_v(c_i) - s_v(c_i^{(-r)}).$$
Because raw short-span similarities and sentence-level ablation deltas lie on systematically different scales, raw values are **never mixed uncalibrated**. Within each query $v$, we apply clipped within-query z-standardization ($z_{\text{clip}}(\cdot, 3.0)$):
$$V_{i,r} = 0.50 \cdot z_{\text{clip}}(r^{\text{dir}}_{i,r}) + 0.50 \cdot z_{\text{clip}}(r^{\text{loo}}_{i,r}).$$

### Step 3: Signal 2 — Self-Excluded, Duplicate-Downweighted Cross-Caption Support
To prevent repeated or near-identical captions from the same source video from manufacturing spurious consensus, assign each candidate $p_j \in \mathcal{P}_{20}(v)$ an inverse cluster weight:
$$w_j = \frac{1}{\max\big(1,\; |\{l : \text{Jacc}(p_j, p_l) \ge 0.85\}|,\; \text{count}(\text{src}(p_j))\big)}.$$
Let $h(i)$ be the index of host caption $c_i$ in $\mathcal{P}_{20}(v)$, and $O_i = \{j \in \{1,\dots,20\} : j \neq h(i)\}$ (strict self-exclusion). Compute weighted phrase-level ROUGE-L and weighted pool-local IDF coverage:
$$S^{\text{raw}}_{i,r} = 0.55 \cdot \frac{\sum_{j \in O_i} w_j \cdot \text{ROUGE-L}_{1.2}(u_{i,r}, \text{segs}(p_j))}{\sum_{j \in O_i} w_j} + 0.45 \cdot \frac{\sum_{j \in O_i} w_j \cdot \text{IDF-Cov}(u_{i,r}, p_j)}{\sum_{j \in O_i} w_j}.$$

### Step 4: Joint Utility & Budget-Matched Deterministic Greedy Deletion
Standardize $V_{i,r}$ and $S^{\text{raw}}_{i,r}$ within the query's removable span pool:
$$U^{\text{QFES}}_{i,r}(\alpha) = \alpha \cdot z_{\text{clip}}(V_{i,r}) + (1 - \alpha) \cdot z_{\text{clip}}(S^{\text{raw}}_{i,r}).$$
Given target deletion ratio $\rho \in \{0.10, 0.20, 0.30\}$ and initial total token budget $T_0$, set $T_{\text{target}} = \max(k \cdot 4, \text{round}((1-\rho) T_0))$. Iterating over removable spans in **ascending order of $U^{\text{QFES}}_{i,r}$** (deterministic tie-break by `(caption_idx, span_idx)`), delete span $u_{i,r}$ until total rendered tokens $\le T_{\text{target}}$, skipping any deletion that would reduce a caption below `min_tokens_per_caption=4` or produce empty text. Re-render remaining spans in strict original order without any lexical rewriting.

## 3. Six Mandatory Controlled Comparison Arms

1. **`F1` (`f1_whole_budget`)**: Whole-caption budget control — retains top-$m$ intact Original captions matching $T_{\text{target}}$ (tests whether shortening alone explains gains).
2. **`F2-A` (`f2a_random_span_seedA`, seed `2026120611`)**: Random deletion over the **exact same legal removable span set** under matched token budget.
3. **`F2-B` (`f2b_random_span_seedB`, seed `2026120629`)**: Second independent random seed; pooled per-query with `F2-A` before paired inference so $N$ is never doubled.
4. **`F3` (`f3_consensus_only`)**: Signal 2 only ($\alpha = 0$), matched token budget.
5. **`F4` (`f4_visual_only`)**: Signal 1 only ($\alpha = 1$), matched token budget.
6. **`F5` (`f5_qfes_joint`)**: Joint QFES ($\alpha$ and $\rho$ frozen strictly from finite `3 × 3` grid on `dev300`: $\rho \in \{0.10, 0.20, 0.30\} \times \alpha \in \{0.35, 0.50, 0.65\}$).

## 4. Four-Tier Scientific Gate (`evaluate_qfes_four_tier_gates`)

- **Gate 1 (Engineering)**: `leakage_violations == 0` (strictly `dev300` only, no GT fields), `invalid_or_empty_rate <= 0.005`, `order_violations == 0`, `negation_losses == 0`.
- **Gate 2 (Intervention Validity)**: `legal_deletion_query_coverage >= 0.65`, `mean_token_reduction_frac >= 0.08`, `conservative_fallback_caption_rate <= 0.40`.
- **Gate 3 (Budget Matching Quality)**: Cross-method mean final token spread across `F2-A..F5` $\le 6\%$.
- **Gate 4 (dev300 Performance & Extension Gate)**:
  - Gates 1–3 pass $\implies$ **P2 formal 24 runs authorized** (including honest publication of negative results if QFES does not win!).
  - Gate 4 passes (`dev300` `F5 >= Original k=7` AND `F5 >= mean(F2-A, F2-B)`) $\implies$ **P3 (16 cross-scale runs) and P6 (12 fusion migration runs) authorized**. If Gate 4 fails, `gate__qfes_extension_authorized` is marked `SCIENTIFIC_FAIL` (never retried), blocking P3/P6 cleanly while all independent branches (P4, P5, P7, P8, P9, P10) run uninterrupted.
