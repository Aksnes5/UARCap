# Adaptive Evidence Budget Specification (P5 — Section 10)

## 1. Honest Continuity with Historical Negative Results

Prior internal repository audits (`scripts/oof_budget.py`, `reports/adaptive_budget_decision.md`, `reports/msvd_external_frozen_validation.md`) already evaluated four heuristic adaptive policies on the **Full Visual+Text Fusion model**:
- `similarity_gap`: `+1.03` CIDEr (n.s.) on MSR-VTT `val497` fusion; `151.94` vs `D1 156.39` on MSVD (`ADAPTIVE_QUALITY_GAIN_NOT_CONFIRMED`).
- `redundancy`, `quality_tail`, `saturation`: all degraded performance (`-0.87` to `-1.19` CIDEr) and were historically rejected.

**Hard Scientific Rule**: We NEVER repackage `similarity_gap` or any historical negative heuristic as a novel method. Instead, `hist_simgap_fair` (`select_k_historical_similarity_gap`) is ported verbatim as a **fair same-model historical baseline** on the current Text-only model, explicitly contrasted against three genuinely distinct V3.0 controllers.

## 2. Five Formal Deployable Policies (`P5_POLICIES`)

Evaluated across 3 databases (`msrvtt_orig`, `videoufo_100k`, `videoufo_full`) $\times$ 5 policies = **15 formal runs** (`test2990`, with `dev300` vs `test2690` split reporting):

1. **`hist_simgap_fair` (Historical Baseline)**:
   - Exact port of `scripts/oof_budget.py::gap_k` (zero fitted parameters). Finds $p^* = \arg\max_{i \in \{1..6\}}(s_i - s_{i+1}) + 1$, mapping to $k \in \{1, 3, 5, 7\}$.
2. **`a1_query_relevance_adaptive` (`A1`)**:
   - Supports explicit **zero-evidence abstention (`k = 0`)** when Top-1 X-CLIP similarity $s_1 < \tau_{\text{abstain}}$.
   - Expands $k: 1 \to 3 \to 5 \to 7$ while each added block's mean similarity remains $\ge \gamma_{\text{rel}} \cdot s_1$.
3. **`a2_marginal_info_gain_adaptive` (`A2`)**:
   - Expands $k: 1 \to 3 \to 5 \to 7$ only while the next block contributes $\ge \gamma_{\text{novel}}$ previously uncovered content words relative to earlier captions.
   - *Explicit Disclaimer*: Novel content-word ratio measures **lexical novelty**, NOT newly verified factual truth.
4. **`a3_joint_qfes_adaptive` (`A3`)**:
   - Joint controller combining relative X-CLIP query alignment, non-redundant lexical gain, and per-caption mean QFES local span utility ($u^{\text{QFES}}$):
     $$\Delta U(k_{\text{prev}} \to k) = 0.50 \cdot \left(\frac{\bar{s}_{\text{block}}}{s_1} - 0.80\right) + 0.35 \cdot (\text{novel\_ratio} - 0.30) + 0.15 \cdot \bar{u}^{\text{QFES}}_{\text{block}}.$$
   - Supports `k = 0` abstention when $s_1 < \tau_{\text{abstain}}$.
5. **`fixed_mean_token_matched_ctrl` (Equal-Token Fixed Control)**:
   - Fixed whole-caption budget control whose target token budget is frozen strictly from `A3`'s `dev300` mean token usage, isolating adaptive allocation from mere average prompt shortening.

## 3. Anti-Leakage Calibration & Non-Deployable Oracle Boundary

- **Strict `dev300` Calibration (`calibrate_adaptive_policy_on_dev300`)**:
  - Sweeps a small, pre-declared 3-point threshold grid strictly on `dev300` (`videoufo_full`). Any candidate evaluation containing a query ID outside `dev300` immediately triggers `RuntimeError("DATA LEAKAGE BLOCKED")`.
  - Frozen parameters are then applied once to `test2990` (reporting `dev300` and `test2690` separately).
- **Offline Exploratory Oracle Upper Bound (`compute_exploratory_oracle_upper_bound`)**:
  - Computed strictly offline across already-evaluated fixed budgets $k \in \{0, 1, 3, 5, 7\}$ as $\max_k \text{CIDEr}(q, k)$ per query.
  - Tagged `"classification": "EXPLORATORY_UPPER_BOUND_NON_DEPLOYABLE"` in every JSON and plotted exclusively as a dashed analytical reference line — **NEVER** presented as a deployable algorithm or method gain.
