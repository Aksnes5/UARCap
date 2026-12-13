"""P5 Adaptive Retrieval Evidence Budget Engine (Section 10).

Explicitly preserves and distinguishes:
1. Historical Similarity-Gap Baseline (`hist_simgap_fair`): exact port of `scripts/oof_budget.py`
   on the current Text-only model (fair same-model baseline; NEVER repackaged as a new method).
2. A1 (`a1_query_relevance_adaptive`): query-relevance driven budget selection over k in {0,1,3,5,7}
   with explicit low-signal k=0 abstain when Top-1 X-CLIP similarity falls below dev300 threshold.
3. A2 (`a2_marginal_info_gain_adaptive`): marginal non-redundant content-token gain & redundancy
   stopping rule (explicitly noting lexical novelty != new factual truth).
4. A3 (`a3_joint_qfes_adaptive`): joint query-relevance + marginal information gain + QFES local
   span utility budget controller.
5. `fixed_mean_token_matched_ctrl`: equal-mean-token fixed control calibrated strictly on dev300.
6. `compute_exploratory_oracle_upper_bound`: offline exploratory upper bound ONLY (NEVER deployable!).
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import numpy as np

from .qfes_filter import STOPWORDS, PromptTokenBudgetCounter, default_token_count


def _content_set(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z0-9']+", text) if w.lower() not in STOPWORDS and len(w) > 1}


def select_k_historical_similarity_gap(top7_sims: Sequence[float]) -> int:
    """Exact port of historical `scripts/oof_budget.py::gap_k` (zero fitted parameters).

    NOTE: Historical negative/mixed baseline on fusion model; evaluated fairly here on Text-only.
    """
    sims = [float(x) for x in top7_sims[:7]]
    if len(sims) < 2:
        return 1
    gaps = [sims[i] - sims[i + 1] for i in range(len(sims) - 1)]
    pos = int(np.argmax(gaps)) + 1  # 1-indexed position after largest drop
    return 1 if pos <= 1 else (3 if pos <= 3 else (5 if pos <= 5 else 7))


def detect_similarity_scale(sims: Sequence[float]) -> dict[str, Any]:
    """Detect whether similarity scores are cosine-scaled (~[0, 1]) or CLIP logit-scaled (~[5, 100]) (B01).

    Does NOT silently mutate frozen thresholds; provides transparent unit diagnostics so cross-corpus
    threshold drift (e.g. MSR-VTT logit median ~27.17 vs VideoUFO FULL cosine median ~0.275) is never hidden.
    """
    vals = [float(x) for x in sims if np.isfinite(float(x))]
    if not vals:
        return {"scale": "empty", "median": 0.0, "max": 0.0, "likely_logit_scaled": False}
    med = float(np.median(vals))
    mx = float(np.max(vals))
    likely_logit = mx > 1.5 or med > 1.5
    return {
        "scale": "logit_x100_approx" if likely_logit else "cosine_unit",
        "median": round(med, 6),
        "max": round(mx, 6),
        "likely_logit_scaled": likely_logit,
    }


def select_k_a1_query_relevance(
    top7_sims: Sequence[float],
    abstain_sim_threshold: float = 0.20,
    rel_drop_ratio: float = 0.85,
    normalize_logit_scale: bool = False,
) -> int:
    """A1: Query-relevance adaptive budget over k in {0, 1, 3, 5, 7}.

    Note (B01): `abstain_sim_threshold` defaults to cosine units (~0.20). Pass `normalize_logit_scale=True`
    only under a new pre-registered cross-corpus scale calibration protocol to divide logit-scaled (>1.5)
    similarities by 100.0; default remains `False` to preserve frozen P5 reproducibility.
    """
    sims = [float(x) for x in top7_sims[:7]]
    if normalize_logit_scale and sims and max(sims) > 1.5:
        sims = [s / 100.0 for s in sims]
    if not sims or sims[0] < abstain_sim_threshold:
        return 0
    s1 = max(sims[0], 1e-8)
    best_k = 1
    for k in (3, 5, 7):
        if len(sims) >= k:
            # Marginal block mean similarity must stay above rel_drop_ratio * s1
            block_mean = float(np.mean(sims[best_k:k]))
            if block_mean >= rel_drop_ratio * s1:
                best_k = k
            else:
                break
    return best_k


def select_k_a2_marginal_info_gain(
    top7_captions: Sequence[str],
    min_novel_gain_ratio: float = 0.40,
) -> int:
    """A2: Marginal novel content-word gain stopping rule over k in {1, 3, 5, 7}.

    Disclaimer: novel content-word ratio measures lexical novelty, NOT newly verified facts.
    """
    caps = [str(c) for c in top7_captions[:7]]
    if not caps:
        return 0
    covered = _content_set(caps[0])
    best_k = 1
    for k in (3, 5, 7):
        if len(caps) < k:
            break
        block_words: set[str] = set()
        for c in caps[best_k:k]:
            block_words |= _content_set(c)
        if not block_words:
            break
        novel_ratio = len(block_words - covered) / float(len(block_words))
        if novel_ratio >= min_novel_gain_ratio:
            covered |= block_words
            best_k = k
        else:
            break
    return best_k


def select_k_a3_joint_qfes(
    top7_captions: Sequence[str],
    top7_sims: Sequence[float],
    span_mean_qfes_per_cap: Sequence[float] | None,
    abstain_sim_threshold: float = 0.20,
    joint_stop_threshold: float = 0.25,
) -> int:
    """A3: Joint query relevance + marginal lexical gain + QFES local score budget controller."""
    caps = [str(c) for c in top7_captions[:7]]
    sims = [float(x) for x in top7_sims[:7]]
    if not caps or not sims or sims[0] < abstain_sim_threshold:
        return 0

    s1 = max(sims[0], 1e-8)
    covered = _content_set(caps[0])
    best_k = 1
    for k in (3, 5, 7):
        if len(caps) < k or len(sims) < k:
            break
        rel_ratio = float(np.mean(sims[best_k:k])) / s1
        block_words: set[str] = set()
        for c in caps[best_k:k]:
            block_words |= _content_set(c)
        novel_ratio = (len(block_words - covered) / float(len(block_words))) if block_words else 0.0
        qfes_bonus = 0.0
        if span_mean_qfes_per_cap and len(span_mean_qfes_per_cap) >= k:
            qfes_bonus = float(np.mean(span_mean_qfes_per_cap[best_k:k]))
        # Marginal utility balances relative visual alignment, non-redundant novelty, and QFES local utility
        marginal_util = 0.50 * (rel_ratio - 0.80) + 0.35 * (novel_ratio - 0.30) + 0.15 * qfes_bonus
        if marginal_util >= joint_stop_threshold - 0.25:
            covered |= block_words
            best_k = k
        else:
            break
    return best_k


def build_adaptive_ext_payload(
    query_ids: Sequence[str],
    base_ext: Mapping[str, Sequence[Any]],
    policy: str,
    params: Mapping[str, Any],
    sim_lookup: Mapping[str, Sequence[float]] | None = None,
    qfes_cap_utility: Mapping[str, Sequence[float]] | None = None,
    token_count_fn: Any = default_token_count,
    prompt_counter: PromptTokenBudgetCounter | None = None,
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Construct exact ext_path JSON and full-prompt token budget diagnostics for an adaptive policy (zero GT access)."""
    counter = prompt_counter or PromptTokenBudgetCounter(encode_len_fn=token_count_fn, tokenizer_provenance="local_cpu_regex_test_only")
    ext_out: dict[str, list[Any]] = {}
    chosen_ks: dict[str, int] = {}
    prompt_tok_counts: list[int] = []
    evidence_tok_counts: list[int] = []
    budget_abs_errs: list[int] = []

    for qk in query_ids:
        entry = base_ext[qk]
        caps = [str(c) for c in entry[0][:7]]
        scores = [float(s) for s in entry[1][:7]]
        cids = [list(c) for c in entry[2][:7]] if len(entry) >= 3 else [[] for _ in caps]
        sims = list(sim_lookup[qk][:7]) if sim_lookup and qk in sim_lookup else scores

        if policy == "hist_simgap_fair":
            k_sel = select_k_historical_similarity_gap(sims)
        elif policy == "a1_query_relevance_adaptive":
            k_sel = select_k_a1_query_relevance(
                sims,
                abstain_sim_threshold=float(params.get("a1_abstain_sim", 0.20)),
                rel_drop_ratio=float(params.get("a1_rel_drop_ratio", 0.85)),
            )
        elif policy == "a2_marginal_info_gain_adaptive":
            k_sel = select_k_a2_marginal_info_gain(
                caps, min_novel_gain_ratio=float(params.get("a2_novel_gain_min", 0.40))
            )
        elif policy == "a3_joint_qfes_adaptive":
            k_sel = select_k_a3_joint_qfes(
                caps,
                sims,
                span_mean_qfes_per_cap=qfes_cap_utility.get(qk) if qfes_cap_utility else None,
                abstain_sim_threshold=float(params.get("a1_abstain_sim", 0.20)),
                joint_stop_threshold=float(params.get("a3_joint_stop", 0.25)),
            )
        elif policy == "fixed_mean_token_matched_ctrl":
            # Fixed full-prompt token-budget matched control using frozen mean full-prompt tokens from dev300
            target_prompt_toks = int(params.get("frozen_mean_target_prompt_tokens", params.get("frozen_mean_target_tokens", 45) + counter.base_template_tokens))
            if target_prompt_toks <= counter.base_template_tokens:
                k_sel = 0
            else:
                plens = [counter.count_full_prompt_tokens(caps[:m]) for m in range(1, len(caps) + 1)]
                k_sel = min(range(1, len(caps) + 1), key=lambda m: (abs(plens[m - 1] - target_prompt_toks), m))
                budget_abs_errs.append(abs(plens[k_sel - 1] - target_prompt_toks))
        else:
            raise ValueError(f"Unsupported adaptive policy: {policy}")

        chosen_ks[qk] = k_sel
        sel_caps = caps[:k_sel]
        ext_out[qk] = [sel_caps, scores[:k_sel], cids[:k_sel]]
        ptok = counter.count_full_prompt_tokens(sel_caps)
        prompt_tok_counts.append(ptok)
        evidence_tok_counts.append(max(0, ptok - counter.base_template_tokens))

    # Fixes F05 (P2): count ALL reachable k values (including even k=2,4,6 for fixed_mean_token_matched_ctrl)
    # and assert strict conservation: sum(k_distribution.values()) == len(chosen_ks)!
    max_k_seen = max([7] + list(chosen_ks.values())) if chosen_ks else 7
    dist = {str(k): sum(1 for v in chosen_ks.values() if v == k) for k in range(0, max_k_seen + 1)}
    if sum(dist.values()) != len(chosen_ks):
        raise AssertionError(f"k_distribution conservation violated: sum={sum(dist.values())} != n={len(chosen_ks)}")
    all_top1_sims = [
        float((sim_lookup[qk][0] if (sim_lookup and qk in sim_lookup and sim_lookup[qk]) else base_ext[qk][1][0]))
        for qk in query_ids
        if base_ext[qk][1]
    ]
    sim_scale = detect_similarity_scale(all_top1_sims)
    diag = {
        "policy": policy,
        "tokenizer_provenance": counter.tokenizer_provenance,
        "base_template_tokens": counter.base_template_tokens,
        "n_queries": len(query_ids),
        "mean_k": round(float(np.mean(list(chosen_ks.values()))) if chosen_ks else 0.0, 4),
        "k_distribution": dist,
        "k_distribution_sum_verified": sum(dist.values()) == len(chosen_ks),
        "abstain_k0_rate": round(dist["0"] / max(1, len(query_ids)), 6),
        "similarity_scale_diagnostics": sim_scale,
        "similarity_scale_unit_warning": bool(
            sim_scale["likely_logit_scaled"]
            and policy in {"a1_query_relevance_adaptive", "a3_joint_qfes_adaptive"}
            and float(params.get("a1_abstain_sim", 0.20)) < 1.5
        ),
        "mean_full_prompt_tokens": round(float(np.mean(prompt_tok_counts)) if prompt_tok_counts else 0.0, 3),
        "mean_total_tokens": round(float(np.mean(evidence_tok_counts)) if evidence_tok_counts else 0.0, 3),
        "mean_abs_budget_error_tokens": round(float(np.mean(budget_abs_errs)) if budget_abs_errs else 0.0, 4),
        "budget_unmatchable_rate": round(sum(1 for e in budget_abs_errs if e > 3) / float(max(1, len(budget_abs_errs))), 6) if budget_abs_errs else 0.0,
        "chosen_k_by_query": chosen_ks,
    }
    return ext_out, diag


# Historical 3-point grid actually executed by frozen 29ec97d server_runner.py (recorded for S02 provenance only;
# NEVER retroactively overwrite configs/adaptive_budget_config.json to hide the historical discrepancy).
HISTORICAL_29EC97D_CALIBRATION_GRID: tuple[dict[str, float], ...] = (
    {"a1_abstain_sim": 0.18, "a1_rel_drop_ratio": 0.85, "a2_novel_gain_min": 0.35, "a3_joint_stop": 0.20},
    {"a1_abstain_sim": 0.20, "a1_rel_drop_ratio": 0.85, "a2_novel_gain_min": 0.40, "a3_joint_stop": 0.25},
    {"a1_abstain_sim": 0.22, "a1_rel_drop_ratio": 0.90, "a2_novel_gain_min": 0.45, "a3_joint_stop": 0.30},
)


def load_single_source_calibration_grid(
    adaptive_cfg: Mapping[str, Any],
    *,
    use_historical_29ec97d_grid: bool = False,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Load P5 dev300 calibration candidates from ONE single config source (fixes S02).

    - Preserves historical `configs/adaptive_budget_config.json` intact without falsifying past receipts.
    - Future runs read candidates directly from `adaptive_cfg` (`calibration_candidates` if present, else
      paired 3-point diagonal from `finite_dev300_calibration_grid`) instead of hardcoded lists in server_runner.py.
    """
    if use_historical_29ec97d_grid:
        grid = [dict(r) for r in HISTORICAL_29EC97D_CALIBRATION_GRID]
        return grid, {
            "grid_source": "HISTORICAL_29EC97D_EXPLICIT_REPLAY",
            "matches_config_json": False,
            "note": "Explicitly opted into historical 29ec97d 3-point grid for provenance replay.",
        }

    if "calibration_candidates" in adaptive_cfg and adaptive_cfg["calibration_candidates"]:
        grid = [dict(r) for r in adaptive_cfg["calibration_candidates"]]
        return grid, {
            "grid_source": "config:calibration_candidates",
            "matches_config_json": True,
        }

    fg = adaptive_cfg.get("finite_dev300_calibration_grid", {})
    a1_abs = list(fg.get("a1_abstain_sim_thresholds", []))
    a1_rel = list(fg.get("a1_marginal_rel_drop_ratios", []))
    a2_nov = list(fg.get("a2_novel_content_gain_thresholds", []))
    a3_stp = list(fg.get("a3_joint_stop_thresholds", []))
    if not (len(a1_abs) == len(a1_rel) == len(a2_nov) == len(a3_stp) and len(a1_abs) > 0):
        raise ValueError("Invalid finite_dev300_calibration_grid in adaptive_budget_config.json")
    grid = [
        {
            "a1_abstain_sim": float(a1_abs[i]),
            "a1_rel_drop_ratio": float(a1_rel[i]),
            "a2_novel_gain_min": float(a2_nov[i]),
            "a3_joint_stop": float(a3_stp[i]),
        }
        for i in range(len(a1_abs))
    ]
    return grid, {
        "grid_source": "config:finite_dev300_calibration_grid",
        "matches_config_json": True,
    }


def validate_calibration_grid_consistency(
    adaptive_cfg: Mapping[str, Any],
    executed_grid: Sequence[Mapping[str, Any]],
    selected_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check strict consistency between config JSON, executed grid, and selected receipt params (S02)."""
    cfg_grid, _ = load_single_source_calibration_grid(adaptive_cfg, use_historical_29ec97d_grid=False)
    exec_norm = [{k: float(v) for k, v in row.items()} for row in executed_grid]
    cfg_norm = [{k: float(v) for k, v in row.items()} for row in cfg_grid]
    grid_matches_config = exec_norm == cfg_norm

    selected_in_executed = None
    selected_in_config = None
    off_config_fields: dict[str, dict[str, Any]] = {}
    if selected_params is not None:
        sel_norm = {k: float(selected_params[k]) for k in ("a1_abstain_sim", "a1_rel_drop_ratio", "a2_novel_gain_min", "a3_joint_stop") if k in selected_params}
        selected_in_executed = any(all(abs(r.get(k, -999.0) - v) <= 1e-9 for k, v in sel_norm.items()) for r in exec_norm)
        selected_in_config = any(all(abs(r.get(k, -999.0) - v) <= 1e-9 for k, v in sel_norm.items()) for r in cfg_norm)
        fg = adaptive_cfg.get("finite_dev300_calibration_grid", {})
        key_map = {
            "a1_abstain_sim": "a1_abstain_sim_thresholds",
            "a1_rel_drop_ratio": "a1_marginal_rel_drop_ratios",
            "a2_novel_gain_min": "a2_novel_content_gain_thresholds",
            "a3_joint_stop": "a3_joint_stop_thresholds",
        }
        for pk, ck in key_map.items():
            if pk in sel_norm:
                allowed = [float(x) for x in fg.get(ck, [])]
                if not any(abs(sel_norm[pk] - a) <= 1e-9 for a in allowed):
                    off_config_fields[pk] = {"selected": sel_norm[pk], "config_candidates": allowed}

    return {
        "consistent": bool(grid_matches_config and (selected_in_config is not False) and not off_config_fields),
        "grid_matches_config": grid_matches_config,
        "selected_in_executed_grid": selected_in_executed,
        "selected_in_config_grid": selected_in_config,
        "off_config_fields": off_config_fields,
        "n_config_candidates": len(cfg_norm),
        "n_executed_candidates": len(exec_norm),
    }


def calibrate_adaptive_policy_on_dev300(
    candidate_evals: Sequence[Mapping[str, Any]],
    allowed_dev300_ids: set[str],
    default_params: Mapping[str, Any],
    *,
    expected_num_candidates: int | None = None,
    require_official_evaluator: bool = False,
) -> dict[str, Any]:
    """Select best adaptive parameters strictly on FULL dev300 (fixes S03).

    Hard guards:
    - Rejects any non-dev300 / test-split ID (data leakage).
    - Rejects incomplete dev300 coverage (e.g. 1/300 or 299/300 samples).
    - Rejects duplicate IDs masquerading as full 300 count.
    - Rejects missing expected candidates if `expected_num_candidates` is declared.
    - Verifies `per_sample_scores` exact key set and mean consistency when provided.
    - Rejects non-official / wrong evaluators when `evaluator_identity` is supplied or required.
    """
    if not allowed_dev300_ids:
        raise RuntimeError("INVALID_DEV300_MANIFEST: allowed_dev300_ids is empty")

    if not candidate_evals:
        if expected_num_candidates is not None and expected_num_candidates > 0:
            raise RuntimeError(
                f"INCOMPLETE_CALIBRATION_GRID: 0 candidates supplied, expected {expected_num_candidates}"
            )
        return {"status": "FALLBACK_DEFAULT", "params": dict(default_params), "selection_split": "dev300"}

    if expected_num_candidates is not None and len(candidate_evals) < expected_num_candidates:
        raise RuntimeError(
            f"INCOMPLETE_CALIBRATION_GRID: got {len(candidate_evals)} candidates < expected {expected_num_candidates}"
        )

    verified_candidates: list[dict[str, Any]] = []
    for idx, row in enumerate(candidate_evals):
        raw_ids = list(row.get("evaluated_query_ids", []))
        if not raw_ids:
            raise RuntimeError(f"S03_COVERAGE_BLOCKED: candidate[{idx}] has empty evaluated_query_ids")
        eval_set = set(raw_ids)
        extra_ids = eval_set - allowed_dev300_ids
        if extra_ids:
            raise RuntimeError(
                f"DATA LEAKAGE BLOCKED: candidate[{idx}] contains {len(extra_ids)} non-dev300 ID(s), e.g. {sorted(extra_ids)[:3]}"
            )
        if len(raw_ids) != len(eval_set):
            raise RuntimeError(
                f"S03_DUPLICATE_IDS_BLOCKED: candidate[{idx}] has {len(raw_ids)} entries but only {len(eval_set)} unique IDs"
            )
        missing_ids = allowed_dev300_ids - eval_set
        if missing_ids:
            raise RuntimeError(
                f"S03_INCOMPLETE_DEV300_COVERAGE: candidate[{idx}] covered {len(eval_set)}/{len(allowed_dev300_ids)} "
                f"unique dev300 IDs ({len(missing_ids)} missing, e.g. {sorted(missing_ids)[:3]})"
            )

        ev_id = row.get("evaluator_identity")
        if require_official_evaluator and not isinstance(ev_id, Mapping):
            raise RuntimeError(f"S03_EVALUATOR_MISSING: candidate[{idx}] missing verified evaluator_identity")
        if isinstance(ev_id, Mapping):
            is_official = ev_id.get("is_official_cocoeval", ev_id.get("is_official", True))
            ev_name = str(ev_id.get("evaluator", ev_id.get("name", ""))).lower()
            if (is_official is False) or (ev_name and not any(tok in ev_name for tok in ("cocoeval", "pycocoevalcap", "official"))):
                raise RuntimeError(
                    f"S03_WRONG_EVALUATOR_BLOCKED: candidate[{idx}] used unauthorized evaluator {dict(ev_id)}"
                )

        per_sample = row.get("per_sample_scores")
        if per_sample is not None:
            if not isinstance(per_sample, Mapping) or set(per_sample.keys()) != allowed_dev300_ids:
                raise RuntimeError(
                    f"S03_PER_SAMPLE_MISMATCH: candidate[{idx}] per_sample_scores keys do not exactly match dev300"
                )
            vals = [float(per_sample[k]) for k in sorted(allowed_dev300_ids)]
            mean_raw = float(np.mean(vals))
            reported = float(row["dev300_cider"])
            # Support both 0..10 raw CIDEr (x100) and already x100 representations
            if abs(mean_raw * 100.0 - reported) > 0.05 and abs(mean_raw - reported) > 0.05:
                raise RuntimeError(
                    f"S03_SCORE_RECONCILIATION_FAILED: candidate[{idx}] reported dev300_cider={reported} "
                    f"inconsistent with per_sample mean={mean_raw:.6f} (x100={mean_raw * 100.0:.4f})"
                )

        verified_candidates.append(
            {
                "candidate_idx": idx,
                "params": dict(row["params"]),
                "dev300_cider": float(row["dev300_cider"]),
                "mean_k": float(row.get("mean_k", 7.0)),
                "n_unique_dev300_verified": len(eval_set),
            }
        )

    best = max(candidate_evals, key=lambda r: (float(r["dev300_cider"]), -float(r.get("mean_k", 7.0))))
    return {
        "status": "FROZEN_FROM_DEV300",
        "params": dict(best["params"]),
        "dev300_cider": float(best["dev300_cider"]),
        "selection_split": "dev300",
        "dev300_expected_n": len(allowed_dev300_ids),
        "dev300_full_coverage_verified": True,
        "n_candidates_verified": len(verified_candidates),
        "verified_candidates": verified_candidates,
        "test2690_accessed": False,
    }


def compute_exploratory_oracle_upper_bound(
    cider_by_k: Mapping[int, Mapping[str, float]],
    query_ids: Sequence[str],
    *,
    expected_ks: Sequence[int] | None = None,
    prompt_sha_by_k: Mapping[int, str] | None = None,
    scope_name: str = "custom",
    tie_eps: float = 1e-12,
) -> dict[str, Any]:
    """Tie-aware offline exploratory Oracle budget upper bound ONLY — strictly non-deployable (fixes S04)."""
    if expected_ks is not None:
        missing_ks = [int(k) for k in expected_ks if int(k) not in cider_by_k]
        if missing_ks:
            raise ValueError(f"S04_INCOMPLETE_ORACLE_CANDIDATES: missing k arms {missing_ks} for scope={scope_name}")
        ks = sorted(int(k) for k in expected_ks)
    else:
        ks = sorted(int(k) for k in cider_by_k.keys())

    if len(ks) < 2:
        raise ValueError(f"Oracle requires at least 2 k arms, got {ks}")

    q_list = list(query_ids)
    if not q_list or len(q_list) != len(set(q_list)):
        raise ValueError("S04_INVALID_QUERY_IDS: query_ids must be non-empty and unique")
    q_set = set(q_list)

    coverage_by_k: dict[str, int] = {}
    for k in ks:
        arm_keys = set(cider_by_k[k].keys())
        missing_q = q_set - arm_keys
        if missing_q:
            raise ValueError(
                f"S04_INCOMPLETE_QUERY_COVERAGE: arm k={k} missing {len(missing_q)} queries (e.g. {sorted(missing_q)[:3]})"
            )
        coverage_by_k[str(k)] = len(q_list)

    oracle_vals: list[float] = []
    min_k_assignment: list[int] = []
    strict_wins = {k: 0 for k in ks}
    tied_at_best = {k: 0 for k in ks}
    n_multiple_best = 0

    for q in q_list:
        vals = [float(cider_by_k[k][q]) for k in ks]
        mx = max(vals)
        oracle_vals.append(mx)
        winners = [ks[i] for i, v in enumerate(vals) if abs(v - mx) <= tie_eps]
        min_k_assignment.append(winners[0])
        if len(winners) == 1:
            strict_wins[winners[0]] += 1
        else:
            n_multiple_best += 1
            for w in winners:
                tied_at_best[w] += 1

    fixed_means = {k: float(np.mean([float(cider_by_k[k][q]) for q in q_list])) for k in ks}
    best_fixed_k = max(ks, key=lambda k: fixed_means[k])
    oracle_mean = float(np.mean(oracle_vals))

    prompt_map = {str(k): str(prompt_sha_by_k[k]) for k in ks if prompt_sha_by_k and k in prompt_sha_by_k}
    unique_prompts = sorted(set(prompt_map.values()))
    mixed_templates = len(unique_prompts) > 1 or (0 in ks and len(ks) > 1 and not prompt_map)

    return {
        "classification": "EXPLORATORY_UPPER_BOUND_NON_DEPLOYABLE",
        "is_post_hoc_upper_bound": True,
        "scope_name": scope_name,
        "candidate_ks": ks,
        "disclaimer": (
            "Post-hoc offline upper bound using per-query ground-truth CIDEr; strictly analytical and NEVER a "
            "deployable adaptive algorithm or hyperparameter selection rule."
        ),
        "n_queries": len(q_list),
        "coverage_by_k": coverage_by_k,
        "prompt_sha_by_k": prompt_map,
        "mixed_prompt_templates": mixed_templates,
        "oracle_mean_cider_x100": round(oracle_mean * 100.0, 4),
        "best_fixed_k": best_fixed_k,
        "best_fixed_mean_cider_x100": round(fixed_means[best_fixed_k] * 100.0, 4),
        "oracle_headroom_cider_x100": round((oracle_mean - fixed_means[best_fixed_k]) * 100.0, 4),
        "fixed_means_cider_x100": {str(k): round(fixed_means[k] * 100.0, 4) for k in ks},
        "n_multiple_best_ties": n_multiple_best,
        "tie_rate": round(n_multiple_best / float(len(q_list)), 6),
        "strict_unique_wins_by_k": {str(k): strict_wins[k] for k in ks},
        "tied_at_best_by_k": {str(k): tied_at_best[k] for k in ks},
        "min_k_tiebreak_assignment_by_k": {str(k): min_k_assignment.count(k) for k in ks},
        "oracle_k_distribution": {str(k): min_k_assignment.count(k) for k in ks},
    }


def compute_dual_scope_oracle_report(
    cider_by_k: Mapping[int, Mapping[str, float]],
    query_ids: Sequence[str],
    *,
    prompt_sha_by_k: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Report 4-tier (k in {1,3,5,7}) and 5-tier (k in {0,1,3,5,7}) offline Oracles separately (S04)."""
    four_tier = compute_exploratory_oracle_upper_bound(
        cider_by_k,
        query_ids,
        expected_ks=(1, 3, 5, 7),
        prompt_sha_by_k=prompt_sha_by_k,
        scope_name="four_tier_positive_k_1_3_5_7",
    )
    out: dict[str, Any] = {
        "schema": "uarcap_v3.oracle_dual_scope.v1",
        "classification": "EXPLORATORY_POST_HOC_UPPER_BOUND_NON_DEPLOYABLE",
        "four_tier_positive_k": four_tier,
        "five_tier_with_k0": None,
        "five_minus_four_cider_x100": None,
        "template_confounding_note": None,
    }
    if 0 in cider_by_k:
        five_tier = compute_exploratory_oracle_upper_bound(
            cider_by_k,
            query_ids,
            expected_ks=(0, 1, 3, 5, 7),
            prompt_sha_by_k=prompt_sha_by_k,
            scope_name="five_tier_with_no_retrieval_k0_0_1_3_5_7",
        )
        diff = round(five_tier["oracle_mean_cider_x100"] - four_tier["oracle_mean_cider_x100"], 4)
        out["five_tier_with_k0"] = five_tier
        out["five_minus_four_cider_x100"] = diff
        out["template_confounding_note"] = (
            f"5-tier minus 4-tier difference ({diff:+.4f} CIDEr x100) simultaneously changes BOTH candidate "
            f"evidence range (adding k=0) AND prompt template (k=0 uses dedicated no-retrieval template); "
            f"it MUST NOT be interpreted as deployable abstention gain. Moreover, out of "
            f"{five_tier['min_k_tiebreak_assignment_by_k']['0']} queries assigned to k=0 under min-k tie-break, "
            f"only {five_tier['strict_unique_wins_by_k']['0']} are strict unique wins "
            f"({five_tier['tied_at_best_by_k']['0']} are ties with positive k)."
        )
    return out
