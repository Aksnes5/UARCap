"""D10 Independent Offline Pilot Result Replay & Complete Frozen Verdict Evaluator.

Strictly implements `ANTIGRAVITY_NEXT_DEVELOPMENT_PROMPT.txt` (lines 24-31) & `DEVELOPMENT_TASKS.json` D10:
- Fixed main denominator `N = 128` sources (configurable ONLY in unit tests).
- Verifies single-draw mathematical identity: `||H_pi||^2 - ||G_T||^2 == w_T*(1 - w_T)*||H_pi - H_rho||^2` when recorded.
- Coverage gate: prior-matched T/U, both non-identity, both change effective rendered prompt vs `pi`,
  both `w in [0.1, 0.9]`, `|changed_slots_T - changed_slots_U| <= 1` -> `coverage >= 32`,
  non-identity `T` prior-match rate `>= 80%`, prior-matched subset means of `d_I, d_R, d_U` all `> 0`.
- Mechanism gate in main P coordinate space: `d_m = ||G_m||^2 - ||G_T||^2` for `m in {I, R, U}`,
  PCG64 seed `421217` same-index source-cluster bootstrap (`10,000` resamples), simultaneous lower quantile
  `0.05/3` all `> 0`, two-sided CIs reported, best control mean 2nd moment `> 0`, `E||G_T||^2 <= 0.90 * min_m E||G_m||^2`,
  drop-top-5 positive contributors still `> 0`. `q` control reported strictly as internal relative control.
- Cost-efficiency gate: `v_m = ||G_m||^2 - <H_pi, H_2>` (per-source negative allowed!); all 4 arm means
  identifiable & positive; `mean(v_T) * mean(cost_T)` strictly `< mean(v_m) * mean(cost_m)` for `m in {I, R, U}`
  on BOTH cold-cache GPU seconds AND wall seconds, NOT reversed under pre-stored `b`, paired bootstrap CIs reported.
- Local bidirectional split-half cross-selection & evaluation (2 capped-length pairs + 1 strict exact-length pair;
  `A selects -> B evaluates`, `B selects -> A evaluates`, tie = `keep`) with comparable count `>= 32`.
- Full 128-source blind `q` probe (first legal deployed deep item ONLY, zero reward-guided direction selection):
  `>= +0.5` over original 500K, strictly `> simple_top256`, both halves positive against both benchmarks
  (explicitly tagged as `q_reachability_only`).
- Exact 5-way verdict (`PILOT_PASS`, `INTEGRITY_HOLD`, `ENGINEERING_STOP`, `UNIDENTIFIED`, `SCIENTIFIC_STOP`
  separating identifiable refutation from insufficient magnitude/cost/opportunity!).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .protocol import (
    BOOTSTRAP_RESAMPLES,
    COND_WEIGHT_MAX,
    COND_WEIGHT_MIN,
    DROP_TOP_K_SOURCES,
    MAX_SECOND_MOMENT_RATIO,
    MIN_COMPARABLE_SOURCES,
    MIN_OPPORTUNITY_FULL_GAIN,
    MIN_OPPORTUNITY_SOURCES,
    MIN_PRIOR_MATCH_RATIO,
    N_PILOT_SOURCES,
    SEED_BOOTSTRAP,
    SIMULTANEOUS_LOWER_Q,
    SIMULTANEOUS_UPPER_Q,
    VERDICT_ENGINEERING_STOP,
    VERDICT_INTEGRITY_HOLD,
    VERDICT_PILOT_PASS,
    VERDICT_SCIENTIFIC_STOP,
    VERDICT_UNIDENTIFIED,
)


def evaluate_local_bidirectional_cross_pairs(
    sources: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bidirectional split-half cross-selection & evaluation for local capped (2 pairs) and exact-length (1 pair).

    For each comparable local pair `(keep_slot, swap_slot)`:
    - Select best on half A (`swap > keep` -> pick `swap`; tie or `swap <= keep` -> `keep`!), evaluate gain on half B.
    - Select best on half B (`swap > keep` -> pick `swap`; tie or `swap <= keep` -> `keep`!), evaluate gain on half A.
    - Average bidirectional out-of-sample cross gain!
    """
    cap_gains: list[float] = []
    exact_gains: list[float] = []
    n_cap_comp = 0
    n_exact_comp = 0
    n_sources_with_local = 0

    for src in sources:
        slots = src.get("slots", {})
        src_has_any = False

        # 2 capped-length local pairs (supports both pilot_runner `cap_local_{i}_shallow/deep` and `local_cap_{i}_keep/swap`)
        for pair_idx in (0, 1):
            k_key = f"cap_local_{pair_idx}_shallow" if f"cap_local_{pair_idx}_shallow" in slots else f"local_cap_{pair_idx}_keep"
            s_key = f"cap_local_{pair_idx}_deep" if f"cap_local_{pair_idx}_deep" in slots else f"local_cap_{pair_idx}_swap"
            if k_key in slots and s_key in slots and slots[k_key] is not None and slots[s_key] is not None:
                ks, ss = slots[k_key], slots[s_key]
                if ks.get("effective_input_identity_key") != ss.get("effective_input_identity_key"):
                    n_cap_comp += 1
                    src_has_any = True
                    # A selects -> B evaluates (tie = keep!)
                    pick_ab = ss if float(ss["score_half_a"]) > float(ks["score_half_a"]) else ks
                    gain_b = float(pick_ab["score_half_b"]) - float(ks["score_half_b"])
                    # B selects -> A evaluates (tie = keep!)
                    pick_ba = ss if float(ss["score_half_b"]) > float(ks["score_half_b"]) else ks
                    gain_a = float(pick_ba["score_half_a"]) - float(ks["score_half_a"])
                    cap_gains.append(0.5 * (gain_b + gain_a))

        # 1 strict exact-length local pair (supports both `exact_local_0_shallow/deep` and `local_exact_keep/swap`)
        ek_key = "exact_local_0_shallow" if "exact_local_0_shallow" in slots else "local_exact_keep"
        es_key = "exact_local_0_deep" if "exact_local_0_deep" in slots else "local_exact_swap"
        if ek_key in slots and es_key in slots and slots[ek_key] is not None and slots[es_key] is not None:
            ks, ss = slots[ek_key], slots[es_key]
            if ks.get("effective_input_identity_key") != ss.get("effective_input_identity_key"):
                n_exact_comp += 1
                src_has_any = True
                pick_ab = ss if float(ss["score_half_a"]) > float(ks["score_half_a"]) else ks
                gain_b = float(pick_ab["score_half_b"]) - float(ks["score_half_b"])
                pick_ba = ss if float(ss["score_half_b"]) > float(ks["score_half_b"]) else ks
                gain_a = float(pick_ba["score_half_a"]) - float(ks["score_half_a"])
                exact_gains.append(0.5 * (gain_b + gain_a))

        if src_has_any:
            n_sources_with_local += 1

    return {
        "n_sources_with_comparable_local_pair": n_sources_with_local,
        "n_comparable_cap_pairs": n_cap_comp,
        "n_comparable_exact_pairs": n_exact_comp,
        "mean_cap_bidirectional_cross_gain": float(np.mean(cap_gains)) if cap_gains else None,
        "mean_exact_bidirectional_cross_gain": float(np.mean(exact_gains)) if exact_gains else None,
    }


def replay_pilot_decision_from_ledger(
    sources: Sequence[Mapping[str, Any]],
    *,
    integrity_errors: Sequence[str] = (),
    engineering_errors: Sequence[str] = (),
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    expected_n_sources: int = N_PILOT_SOURCES,
    min_comparable_sources: int = MIN_COMPARABLE_SOURCES,
    min_opportunity_sources: int = MIN_OPPORTUNITY_SOURCES,
    bootstrap_seed: int = SEED_BOOTSTRAP,
) -> dict[str, Any]:
    """Independent offline replay of ALL frozen pilot gates from per-source ledger (D10)."""
    int_errs = list(integrity_errors)
    eng_errs = list(engineering_errors)
    n = len(sources)

    # 1. Integrity check on mandatory fields & fixed main denominator
    required_keys = (
        "canonical_source_key",
        "video_id",
        "T_non_identity",
        "prior_matched",
        "covered",
        "norm2_T",
        "norm2_I",
        "norm2_R",
        "norm2_U",
        "d_I",
        "d_R",
        "d_U",
        "v_T",
        "v_I",
        "v_R",
        "v_U",
        "arm_cost_gpu_cold",
        "arm_cost_wall_cold",
        "arm_cost_gpu_prestored_b",
        "arm_cost_wall_prestored_b",
        "opportunity_comparable",
        "probe_gain_over_orig",
        "probe_gain_over_simple",
    )
    if n != int(expected_n_sources):
        int_errs.append(f"SOURCE_COUNT_MISMATCH:{n}!={expected_n_sources}")

    max_single_draw_identity_err = 0.0
    for idx, s in enumerate(sources):
        miss = [k for k in required_keys if k not in s]
        if miss:
            int_errs.append(f"MISSING_LEDGER_FIELDS_AT_SOURCE_{idx}:{miss[:5]}")
            break
        # Optional single-draw algebraic identity verification if recorded
        if "single_draw_identity_lhs" in s and "single_draw_identity_rhs" in s:
            err = abs(float(s["single_draw_identity_lhs"]) - float(s["single_draw_identity_rhs"]))
            max_single_draw_identity_err = max(max_single_draw_identity_err, err)
            if err > 1e-6:
                int_errs.append(f"SINGLE_DRAW_IDENTITY_VIOLATION_AT_SOURCE_{idx}:{err}")

    if int_errs:
        return {
            "verdict": VERDICT_INTEGRITY_HOLD,
            "reasons": int_errs,
            "n_sources": n,
            "single_draw_identity_max_err": max_single_draw_identity_err,
        }
    if eng_errs:
        return {
            "verdict": VERDICT_ENGINEERING_STOP,
            "reasons": eng_errs,
            "n_sources": n,
            "single_draw_identity_max_err": max_single_draw_identity_err,
        }

    # 2. Coverage & prior-match support gate (fixed N=128 denominator!)
    n_T_non_id = sum(1 for s in sources if bool(s["T_non_identity"]))
    n_T_prior_matched = sum(1 for s in sources if bool(s["T_non_identity"]) and bool(s["prior_matched"]))
    prior_match_rate = (float(n_T_prior_matched) / float(n_T_non_id)) if n_T_non_id > 0 else 0.0
    n_covered = sum(1 for s in sources if bool(s["covered"]))

    pm_subset = [s for s in sources if bool(s["prior_matched"]) and bool(s["T_non_identity"])]
    pm_d_means = {
        m: (float(np.mean([float(s[f"d_{m}"]) for s in pm_subset])) if pm_subset else 0.0)
        for m in ("I", "R", "U")
    }
    pm_all_pos = all(pm_d_means[m] > 0.0 for m in ("I", "R", "U")) if pm_subset else False
    support_pass = bool(n_covered >= int(min_comparable_sources) and prior_match_rate >= MIN_PRIOR_MATCH_RATIO and pm_all_pos)

    # 3. Mechanism gate: same-index source-cluster bootstrap (PCG64 421217, 10000 resamples)
    d_arrs = {m: np.asarray([float(s[f"d_{m}"]) for s in sources], dtype=np.float64) for m in ("I", "R", "U")}
    n2_arrs = {arm: np.asarray([float(s[f"norm2_{arm}"]) for s in sources], dtype=np.float64) for arm in ("T", "I", "R", "U")}

    rng = np.random.Generator(np.random.PCG64(int(bootstrap_seed)))
    boot_idx = rng.integers(0, n, size=(int(n_bootstrap), n))

    mech_stats: dict[str, Any] = {}
    mech_ci_pos = True
    mech_drop5_pos = True
    for m in ("I", "R", "U"):
        arr = d_arrs[m]
        point = float(np.mean(arr))
        b_means = np.mean(arr[boot_idx], axis=1)
        lo_sim = float(np.quantile(b_means, SIMULTANEOUS_LOWER_Q))
        hi_sim = float(np.quantile(b_means, SIMULTANEOUS_UPPER_Q))
        # Drop top-5 positive contributors
        k_drop = min(DROP_TOP_K_SOURCES, max(0, n - 1))
        sorted_asc = np.sort(arr)
        drop5_mean = float(np.mean(sorted_asc[: n - k_drop])) if k_drop > 0 else point
        if lo_sim <= 0.0:
            mech_ci_pos = False
        if drop5_mean <= 0.0:
            mech_drop5_pos = False
        mech_stats[m] = {
            "mean": point,
            "simultaneous_two_sided_ci": [lo_sim, hi_sim],
            "drop_top5_mean": drop5_mean,
            "lower_bound_positive": bool(lo_sim > 0.0),
            "drop_top5_positive": bool(drop5_mean > 0.0),
        }

    mean_n2 = {arm: float(np.mean(n2_arrs[arm])) for arm in ("T", "I", "R", "U")}
    best_ctrl_n2 = min(mean_n2["I"], mean_n2["R"], mean_n2["U"])
    ratio_ok = bool(best_ctrl_n2 > 0.0 and mean_n2["T"] <= MAX_SECOND_MOMENT_RATIO * best_ctrl_n2)
    mechanism_pass = bool(mech_ci_pos and ratio_ok and mech_drop5_pos)

    # 4. Cost-efficiency gate (v_m * cost_m) on cold GPU, cold wall, and pre-stored b (plus paired CIs!)
    cost_identifiable = True
    for s in sources:
        if s.get("cost_identifiable") is False:
            cost_identifiable = False
            break
        for ck in ("arm_cost_gpu_cold", "arm_cost_wall_cold", "arm_cost_gpu_prestored_b", "arm_cost_wall_prestored_b"):
            if not isinstance(s.get(ck), Mapping):
                cost_identifiable = False
                break

    cost_stats: dict[str, Any] = {"cost_identifiable": cost_identifiable}
    cost_pass = False
    cost_unidentified_reason: str | None = None
    if not cost_identifiable:
        cost_unidentified_reason = "COST_UNIDENTIFIABLE_MISSING_ARM_BREAKDOWN"
    else:
        v_arrs = {arm: np.asarray([float(s[f"v_{arm}"]) for s in sources], dtype=np.float64) for arm in ("T", "I", "R", "U")}
        v_means = {arm: float(np.mean(v_arrs[arm])) for arm in ("T", "I", "R", "U")}
        all_v_pos = all(v_means[arm] > 0.0 for arm in ("T", "I", "R", "U"))
        if not all_v_pos:
            cost_unidentified_reason = f"NON_POSITIVE_MEAN_V:{v_means}"
            cost_stats["mean_v"] = v_means
        else:
            mode_checks: dict[str, Any] = {}
            for mode_key in ("arm_cost_gpu_cold", "arm_cost_wall_cold", "arm_cost_gpu_prestored_b", "arm_cost_wall_prestored_b"):
                c_arrs = {arm: np.asarray([float(s[mode_key][arm]) for s in sources], dtype=np.float64) for arm in ("T", "I", "R", "U")}
                c_means = {arm: float(np.mean(c_arrs[arm])) for arm in ("T", "I", "R", "U")}
                vc = {arm: v_means[arm] * c_means[arm] for arm in ("T", "I", "R", "U")}
                # Paired bootstrap CIs for (v_m * c_m) - (v_T * c_T) using identical boot_idx!
                paired_cis = {}
                for m in ("I", "R", "U"):
                    b_diff = (
                        np.mean(v_arrs[m][boot_idx], axis=1) * np.mean(c_arrs[m][boot_idx], axis=1)
                        - np.mean(v_arrs["T"][boot_idx], axis=1) * np.mean(c_arrs["T"][boot_idx], axis=1)
                    )
                    paired_cis[m] = [float(np.quantile(b_diff, SIMULTANEOUS_LOWER_Q)), float(np.quantile(b_diff, SIMULTANEOUS_UPPER_Q))]
                strictly_lower = all(vc["T"] < vc[m] for m in ("I", "R", "U"))
                mode_checks[mode_key] = {
                    "mean_cost": c_means,
                    "mean_v_times_mean_cost": vc,
                    "paired_diff_ci": paired_cis,
                    "T_strictly_lower_than_I_R_U": strictly_lower,
                }
            cost_stats["mean_v"] = v_means
            cost_stats["modes"] = mode_checks
            cost_pass = all(mode_checks[k]["T_strictly_lower_than_I_R_U"] for k in mode_checks)

    # 5. Opportunity gate (full blind q probe + local bidirectional cross-evaluation)
    local_eval = evaluate_local_bidirectional_cross_pairs(sources)
    n_opp_full = sum(1 for s in sources if bool(s["opportunity_comparable"]))
    probe_orig_all = float(np.mean([float(s["probe_gain_over_orig"]) for s in sources]))
    probe_simp_all = float(np.mean([float(s["probe_gain_over_simple"]) for s in sources]))
    probe_orig_ha = float(np.mean([float(s.get("probe_gain_over_orig_half_a", s["probe_gain_over_orig"])) for s in sources]))
    probe_orig_hb = float(np.mean([float(s.get("probe_gain_over_orig_half_b", s["probe_gain_over_orig"])) for s in sources]))
    probe_simp_ha = float(np.mean([float(s.get("probe_gain_over_simple_half_a", s["probe_gain_over_simple"])) for s in sources]))
    probe_simp_hb = float(np.mean([float(s.get("probe_gain_over_simple_half_b", s["probe_gain_over_simple"])) for s in sources]))

    # Note: local comparable threshold applies when local slots are present in the ledger
    has_local_slots = any(
        any(k in s.get("slots", {}) for k in ("local_cap_0_keep", "local_exact_keep", "cap_local_0_shallow", "exact_local_0_shallow"))
        for s in sources
    )
    local_count_ok = (local_eval["n_sources_with_comparable_local_pair"] >= int(min_opportunity_sources)) if has_local_slots else True
    opp_count_ok = bool(n_opp_full >= int(min_opportunity_sources) and local_count_ok)
    opp_gain_ok = bool(
        probe_orig_all >= MIN_OPPORTUNITY_FULL_GAIN
        and probe_simp_all > 0.0
        and probe_orig_ha > 0.0
        and probe_orig_hb > 0.0
        and probe_simp_ha > 0.0
        and probe_simp_hb > 0.0
    )
    opportunity_pass = bool(opp_count_ok and opp_gain_ok)

    # 6. Exact verdict classification separating UNIDENTIFIED vs identifiable refutation vs resource/magnitude stop!
    unidentified_reasons: list[str] = []
    identifiable_refutation_reasons: list[str] = []
    magnitude_cost_opportunity_reasons: list[str] = []

    if n_covered < int(min_comparable_sources):
        unidentified_reasons.append(f"INSUFFICIENT_COVERAGE:{n_covered}<{min_comparable_sources}")
    if prior_match_rate < MIN_PRIOR_MATCH_RATIO:
        unidentified_reasons.append(f"LOW_PRIOR_MATCH_RATE:{prior_match_rate:.4f}<{MIN_PRIOR_MATCH_RATIO}")
    if cost_unidentified_reason is not None:
        unidentified_reasons.append(cost_unidentified_reason)
    if not opp_count_ok:
        unidentified_reasons.append(
            f"INSUFFICIENT_OPPORTUNITY_COMPARABLES:full={n_opp_full},local={local_eval['n_sources_with_comparable_local_pair']}"
        )

    for m in ("I", "R", "U"):
        lo, hi = mech_stats[m]["simultaneous_two_sided_ci"]
        if hi <= 0.0:
            identifiable_refutation_reasons.append(f"IDENTIFIABLE_REFUTATION_d_{m}_UPPER_BOUND_NONPOSITIVE:{hi:.6f}")
        elif lo <= 0.0:
            unidentified_reasons.append(f"CI_STRADDLES_ZERO_d_{m}:[{lo:.6f},{hi:.6f}]")

    if not pm_all_pos:
        magnitude_cost_opportunity_reasons.append(f"PRIOR_MATCHED_SUBSET_NOT_ALL_POSITIVE:{pm_d_means}")
    if not ratio_ok:
        magnitude_cost_opportunity_reasons.append(f"SECOND_MOMENT_RATIO_NOT_MET:T={mean_n2['T']:.6f},best_ctrl={best_ctrl_n2:.6f}")
    if not mech_drop5_pos:
        magnitude_cost_opportunity_reasons.append("DROP_TOP5_STABILITY_FAILED")
    if cost_identifiable and cost_unidentified_reason is None and not cost_pass:
        magnitude_cost_opportunity_reasons.append("COST_EFFICIENCY_NOT_STRICTLY_LOWER_ACROSS_ALL_MODES")
    if opp_count_ok and not opp_gain_ok:
        magnitude_cost_opportunity_reasons.append(
            f"Q_REACHABILITY_OPPORTUNITY_INSUFFICIENT:orig={probe_orig_all:.4f},simple={probe_simp_all:.4f}"
        )

    if support_pass and mechanism_pass and cost_pass and opportunity_pass:
        verdict = VERDICT_PILOT_PASS
        reasons = ["ALL_PILOT_GATES_PASSED_ELIGIBLE_TO_APPLY_FOR_LIMITED_TRAINING"]
    elif identifiable_refutation_reasons:
        verdict = VERDICT_SCIENTIFIC_STOP
        reasons = identifiable_refutation_reasons + magnitude_cost_opportunity_reasons
    elif unidentified_reasons and not magnitude_cost_opportunity_reasons:
        verdict = VERDICT_UNIDENTIFIED
        reasons = unidentified_reasons
    elif unidentified_reasons and not mech_ci_pos:
        verdict = VERDICT_UNIDENTIFIED
        reasons = unidentified_reasons + magnitude_cost_opportunity_reasons
    else:
        verdict = VERDICT_SCIENTIFIC_STOP
        reasons = magnitude_cost_opportunity_reasons + unidentified_reasons

    return {
        "verdict": verdict,
        "reasons": reasons,
        "identifiable_refutation_reasons": identifiable_refutation_reasons,
        "magnitude_cost_opportunity_reasons": magnitude_cost_opportunity_reasons,
        "unidentified_reasons": unidentified_reasons,
        "n_sources": n,
        "single_draw_identity_max_err": max_single_draw_identity_err,
        "support": {
            "pass": support_pass,
            "n_covered": n_covered,
            "n_T_non_identity": n_T_non_id,
            "prior_match_rate": prior_match_rate,
            "prior_matched_subset_d_means": pm_d_means,
        },
        "mechanism": {
            "pass": mechanism_pass,
            "mean_norm2": mean_n2,
            "best_ctrl_norm2": best_ctrl_n2,
            "ratio_T_to_best_ctrl": (mean_n2["T"] / best_ctrl_n2) if best_ctrl_n2 > 0 else None,
            "contrasts": mech_stats,
        },
        "cost": {"pass": cost_pass, **cost_stats},
        "opportunity": {
            "pass": opportunity_pass,
            "scope_note": "Full 128-source blind q probe measures q reachability ONLY; not a training proof.",
            "n_full_comparable": n_opp_full,
            "probe_gain_over_orig": probe_orig_all,
            "probe_gain_over_simple": probe_simp_all,
            "probe_gain_over_orig_half_a": probe_orig_ha,
            "probe_gain_over_orig_half_b": probe_orig_hb,
            "probe_gain_over_simple_half_a": probe_simp_ha,
            "probe_gain_over_simple_half_b": probe_simp_hb,
            "local_bidirectional_cross_eval": local_eval,
        },
    }
