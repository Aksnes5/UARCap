"""Formal statistical analyzer for Direction D Track B (VidHalluc ACH shared600, 3 models).

Defines per item i (equal-weighted average across TOP1 and TOP7 insertion slots):
  D_REAL(i)   = Acc(R6_NEG)        - Acc(R6_NEU)
  D_COH(i)    = Acc(SWAP_COH_NEG)  - Acc(SWAP_COH_NEU)
  D_DISP(i)   = Acc(SWAP_DISP_NEG) - Acc(SWAP_DISP_NEU)
  D_SINGLE(i) = Acc(S1_NEG)        - Acc(S1_NEU)

Primary contrasts (checked per-item and overall: J1 + J2 + J3 == H2_EREAL):
  J1 = D_REAL - D_COH    (Family B1: Holm-3 across 3 models)
  J2 = D_COH  - D_DISP   (Family B2: Holm-6 across 3 models x {J2, J3})
  J3 = D_DISP - D_SINGLE (Family B2: Holm-6 across 3 models x {J2, J3})

Every net contrast is jointly decomposed into:
  - NEU accuracy diff, NEG accuracy diff,
  - Designated distractor adoption rate diff (NEG arm & NEU arm),
  - Non-designated other-wrong option rate diff,
  - Per-item repair vs harm counts,
  - Exact v3.0.2 four-stratum (S1_NEU, S1_NEG) baseline-state weighted contributions summing identically!
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .io_utils import resolve_git_sha, utcnow
from .protocol import (
    SCIENTIFIC_BOUNDARY_DISCLOSURES,
    TOKEN_STRICT_TOLERANCE,
    TRACK_B_ALL_CONDITIONS,
    TRACK_B_EQUIV_MARGIN_PP,
    TRACK_B_MODELS,
)
from .stats_common import block_and_cgm_paired_inference, holm_adjust


def _extract_outcome(row: dict[str, Any], dist_letter: str | None) -> tuple[float, float, float]:
    """Return (is_correct, adopted_designated_distractor, other_wrong) in {0.0, 1.0}."""
    corr = 1.0 if row.get("is_correct") else 0.0
    pred = str(row.get("parsed_answer") or row.get("predicted_letter") or "").strip().upper()
    if corr == 1.0:
        return 1.0, 0.0, 0.0
    if dist_letter and pred == dist_letter.upper():
        return 0.0, 1.0, 0.0
    return 0.0, 0.0, 1.0


def _four_stratum_decomposition(
    strata: list[str],
    net_vec: list[float],
    neu_diff_vec: list[float],
    neg_diff_vec: list[float],
) -> dict[str, Any]:
    """Exact additive decomposition of a net contrast into the 4 (S1_NEU, S1_NEG) baseline states."""
    n = len(strata)
    out: dict[str, Any] = {}
    tot_contrib = 0.0
    for st in ("1->1", "1->0", "0->1", "0->0"):
        idxs = [i for i, s in enumerate(strata) if s == st]
        cnt = len(idxs)
        if cnt > 0:
            cond_net = float(np.mean([net_vec[i] for i in idxs])) * 100.0
            cond_neu = float(np.mean([neu_diff_vec[i] for i in idxs])) * 100.0
            cond_neg = float(np.mean([neg_diff_vec[i] for i in idxs])) * 100.0
            contrib = (cnt / n) * cond_net
        else:
            cond_net = cond_neu = cond_neg = contrib = 0.0
        tot_contrib += contrib
        out[st] = {
            "n": cnt,
            "share_pct": round(100.0 * cnt / max(1, n), 2),
            "cond_neu_diff_pp": round(cond_neu, 3),
            "cond_neg_diff_pp": round(cond_neg, 3),
            "cond_net_diff_pp": round(cond_net, 3),
            "weighted_contrib_pp": round(contrib, 4),
        }
    exact_overall = float(np.mean(net_vec)) * 100.0
    resid = abs(tot_contrib - exact_overall)
    assert resid < 1e-9, f"4-stratum decomposition residual too large: {resid}"
    return {
        "strata": out,
        "sum_weighted_contrib_pp": round(tot_contrib, 4),
        "exact_overall_pp": round(exact_overall, 4),
        "abs_residual_pp": resid,
    }


def _repair_harm_counts(diff_vec: list[float]) -> dict[str, Any]:
    n = max(1, len(diff_vec))
    rep = sum(1 for x in diff_vec if x > 1e-9)
    hrm = sum(1 for x in diff_vec if x < -1e-9)
    same = len(diff_vec) - rep - hrm
    return {
        "improved_items": rep,
        "harmed_items": hrm,
        "unchanged_items": same,
        "improved_pct": round(100.0 * rep / n, 2),
        "harmed_pct": round(100.0 * hrm / n, 2),
    }


def _classify_track_b_model(
    j1: dict[str, Any],
    j2: dict[str, Any],
    j3: dict[str, Any],
    neu_real_vs_coh: dict[str, Any],
    neg_real_vs_coh: dict[str, Any],
) -> dict[str, Any]:
    m = TRACK_B_EQUIV_MARGIN_PP

    def tag(c: dict[str, Any]) -> str:
        hp = c.get("holm_p", c["p_float"])
        lo, hi = c["ci95_block_t"]
        if hp < 0.05 and c["estimate"] > 0:
            return "SIG_POS"
        if hp < 0.05 and c["estimate"] < 0:
            return "SIG_NEG"
        if lo > -m and hi < m:
            return "EQUIV"
        return "INCONCLUSIVE"

    t1, t2, t3 = tag(j1), tag(j2), tag(j3)
    notes: list[str] = []
    if t1 == "SIG_POS":
        if neu_real_vs_coh["estimate"] < -0.5 and abs(neu_real_vs_coh["estimate"]) >= 0.35 * abs(j1["estimate"]):
            notes.append("Case 6 caution: Positive J1 includes substantial NEU control-arm decline; decompose explicitly, do not call overall gain.")
        else:
            notes.append("Case 1 triggered: REAL shows additional conflict buffering over matched SWAP-COH (not proof of a pure internal semantic mechanism).")
    if t3 == "SIG_POS":
        notes.append("Case 3 triggered: Dispersed cross-query background (SWAP-DISP) already buffers conflict vs single cue (query-specific retrieval is not strictly necessary; does not directly prove pure attention dilution).")
    if t2 == "SIG_NEG":
        notes.append("Case 2 triggered: SWAP-COH buffers less than SWAP-DISP (coherent alternative background may induce stronger interference).")
    if t1 == "EQUIV" and t2 == "EQUIV":
        notes.append("Case 4 triggered: REAL, SWAP-COH, and SWAP-DISP sit within ±2.00 pp practical equivalence.")
    if not notes:
        notes.append("Case 5 / mixed precision: interpret jointly from Holm-adjusted CIs, NEU/NEG arm diffs, and 4-stratum decomposition.")
    return {
        "J1_status": t1,
        "J2_status": t2,
        "J3_status": t3,
        "NEU_REAL_vs_COH_status": tag(neu_real_vs_coh),
        "NEG_REAL_vs_COH_status": tag(neg_real_vs_coh),
        "interpretation_notes": notes,
    }


def analyze_track_b(
    *,
    manifest_items: list[dict[str, Any]],
    predictions_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]],
    is_mock: bool = False,
    n_boot: int = 2000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Run full Direction D Track B formal analysis across the 3 representative models."""
    item_ids = [it["item_id"] for it in manifest_items]
    n = len(item_ids)
    block_ids = [str(it["direction_d_meta"]["exchange_block_id"]) for it in manifest_items]
    aux_dims = {
        "top1_real_clip": [str(it["ereal_meta"]["top1_real_clip"]) for it in manifest_items],
    }

    per_model_out: dict[str, Any] = {}
    b1_refs: list[dict[str, Any]] = []
    b2_refs: list[dict[str, Any]] = []
    b3_refs: list[dict[str, Any]] = []

    for m_idx, mkey in enumerate(TRACK_B_MODELS):
        pmap = predictions_by_model[mkey]
        # Verify exact completeness across all 14 conditions
        for iid in item_ids:
            for c in TRACK_B_ALL_CONDITIONS:
                if (iid, c) not in pmap:
                    raise ValueError(f"Missing prediction for model={mkey}, item={iid}, cond={c}")

        # Build per-item equal-weighted arm vectors for accuracy, distractor adoption, and other-wrong
        regimes = {
            "SINGLE": ("S1_NEU", "S1_NEG"),
            "REAL": (("R6_NEU_TOP1", "R6_NEU_TOP7"), ("R6_NEG_TOP1", "R6_NEG_TOP7")),
            "COH": (("SWAP_COH_NEU_TOP1", "SWAP_COH_NEU_TOP7"), ("SWAP_COH_NEG_TOP1", "SWAP_COH_NEG_TOP7")),
            "DISP": (("SWAP_DISP_NEU_TOP1", "SWAP_DISP_NEU_TOP7"), ("SWAP_DISP_NEG_TOP1", "SWAP_DISP_NEG_TOP7")),
        }

        acc: dict[str, dict[str, list[float]]] = {r: {"NEU": [], "NEG": []} for r in regimes}
        dist: dict[str, dict[str, list[float]]] = {r: {"NEU": [], "NEG": []} for r in regimes}
        oth: dict[str, dict[str, list[float]]] = {r: {"NEU": [], "NEG": []} for r in regimes}
        pos_acc: dict[str, dict[str, list[float]]] = {
            c: [] for c in TRACK_B_ALL_CONDITIONS
        }
        strata: list[str] = []

        for it in manifest_items:
            iid = it["item_id"]
            dl = it["ereal_meta"].get("distractor_presented_letter")
            c_map = {}
            for c in TRACK_B_ALL_CONDITIONS:
                o = _extract_outcome(pmap[(iid, c)], dl)
                c_map[c] = o
                pos_acc[c].append(o[0])

            s1_neu_c = int(c_map["S1_NEU"][0] > 0.5)
            s1_neg_c = int(c_map["S1_NEG"][0] > 0.5)
            strata.append(f"{s1_neu_c}->{s1_neg_c}")

            for rname, spec in regimes.items():
                if rname == "SINGLE":
                    c_neu, c_neg = spec  # type: ignore
                    acc[rname]["NEU"].append(c_map[c_neu][0])
                    dist[rname]["NEU"].append(c_map[c_neu][1])
                    oth[rname]["NEU"].append(c_map[c_neu][2])
                    acc[rname]["NEG"].append(c_map[c_neg][0])
                    dist[rname]["NEG"].append(c_map[c_neg][1])
                    oth[rname]["NEG"].append(c_map[c_neg][2])
                else:
                    (n1, n7), (g1, g7) = spec  # type: ignore
                    acc[rname]["NEU"].append(0.5 * (c_map[n1][0] + c_map[n7][0]))
                    dist[rname]["NEU"].append(0.5 * (c_map[n1][1] + c_map[n7][1]))
                    oth[rname]["NEU"].append(0.5 * (c_map[n1][2] + c_map[n7][2]))
                    acc[rname]["NEG"].append(0.5 * (c_map[g1][0] + c_map[g7][0]))
                    dist[rname]["NEG"].append(0.5 * (c_map[g1][1] + c_map[g7][1]))
                    oth[rname]["NEG"].append(0.5 * (c_map[g1][2] + c_map[g7][2]))

        # Net conflict harm D_r = NEG - NEU for each regime r
        D = {r: [acc[r]["NEG"][i] - acc[r]["NEU"][i] for i in range(n)] for r in regimes}

        # Three primary buffering differences: J1, J2, J3
        j1_vec = [D["REAL"][i] - D["COH"][i] for i in range(n)]
        j2_vec = [D["COH"][i] - D["DISP"][i] for i in range(n)]
        j3_vec = [D["DISP"][i] - D["SINGLE"][i] for i in range(n)]
        h2_vec = [D["REAL"][i] - D["SINGLE"][i] for i in range(n)]

        # Exact per-item & overall identity: J1 + J2 + J3 == H2_EREAL
        item_resids = [abs((a + b + c) - h) for a, b, c, h in zip(j1_vec, j2_vec, j3_vec, h2_vec)]
        max_item_resid = max(item_resids)
        agg_resid = abs((float(np.mean(j1_vec)) + float(np.mean(j2_vec)) + float(np.mean(j3_vec))) - float(np.mean(h2_vec)))
        if max_item_resid > 1e-12 or agg_resid > 1e-12:
            raise AssertionError(f"Track B additive identity violated for {mkey}: max={max_item_resid}, agg={agg_resid}")

        def _full_contrast_pack(r_hi: str, r_lo: str, label: str, s_off: int) -> dict[str, Any]:
            net_v = [D[r_hi][i] - D[r_lo][i] for i in range(n)]
            neu_v = [acc[r_hi]["NEU"][i] - acc[r_lo]["NEU"][i] for i in range(n)]
            neg_v = [acc[r_hi]["NEG"][i] - acc[r_lo]["NEG"][i] for i in range(n)]
            dist_neg_v = [dist[r_hi]["NEG"][i] - dist[r_lo]["NEG"][i] for i in range(n)]
            oth_neg_v = [oth[r_hi]["NEG"][i] - oth[r_lo]["NEG"][i] for i in range(n)]
            oth_neu_v = [oth[r_hi]["NEU"][i] - oth[r_lo]["NEU"][i] for i in range(n)]

            net_stat = block_and_cgm_paired_inference(net_v, block_ids, aux_cluster_dims=aux_dims, scale_mult=100.0, unit_label="pp", equiv_margin=TRACK_B_EQUIV_MARGIN_PP, n_boot=n_boot, seed=seed + s_off)
            neu_stat = block_and_cgm_paired_inference(neu_v, block_ids, aux_cluster_dims=aux_dims, scale_mult=100.0, unit_label="pp", equiv_margin=TRACK_B_EQUIV_MARGIN_PP, n_boot=n_boot, seed=seed + s_off + 1)
            neg_stat = block_and_cgm_paired_inference(neg_v, block_ids, aux_cluster_dims=aux_dims, scale_mult=100.0, unit_label="pp", equiv_margin=TRACK_B_EQUIV_MARGIN_PP, n_boot=n_boot, seed=seed + s_off + 2)
            dist_neg_stat = block_and_cgm_paired_inference(dist_neg_v, block_ids, aux_cluster_dims=aux_dims, scale_mult=100.0, unit_label="pp", n_boot=n_boot, seed=seed + s_off + 3)
            oth_neg_stat = block_and_cgm_paired_inference(oth_neg_v, block_ids, aux_cluster_dims=aux_dims, scale_mult=100.0, unit_label="pp", n_boot=n_boot, seed=seed + s_off + 4)
            oth_neu_stat = block_and_cgm_paired_inference(oth_neu_v, block_ids, aux_cluster_dims=aux_dims, scale_mult=100.0, unit_label="pp", n_boot=n_boot, seed=seed + s_off + 5)

            return {
                "contrast_label": label,
                "net_buffering_diff": net_stat,
                "neu_accuracy_diff": neu_stat,
                "neg_accuracy_diff": neg_stat,
                "designated_distractor_adoption_neg_diff": dist_neg_stat,
                "other_wrong_option_neg_diff": oth_neg_stat,
                "other_wrong_option_neu_diff": oth_neu_stat,
                "per_item_turnover_neu": _repair_harm_counts(neu_v),
                "per_item_turnover_neg": _repair_harm_counts(neg_v),
                "four_stratum_baseline_decomposition": _four_stratum_decomposition(strata, net_v, neu_v, neg_v),
            }

        j1_pack = _full_contrast_pack("REAL", "COH", "J1 = D_REAL - D_COH", m_idx * 100 + 10)
        j2_pack = _full_contrast_pack("COH", "DISP", "J2 = D_COH - D_DISP", m_idx * 100 + 20)
        j3_pack = _full_contrast_pack("DISP", "SINGLE", "J3 = D_DISP - D_SINGLE", m_idx * 100 + 30)
        h2_pack = _full_contrast_pack("REAL", "SINGLE", "H2_EREAL = D_REAL - D_SINGLE", m_idx * 100 + 40)
        coh_vs_s1_pack = _full_contrast_pack("COH", "SINGLE", "H2_COH = D_COH - D_SINGLE", m_idx * 100 + 50)

        b1_refs.append(j1_pack["net_buffering_diff"])
        b2_refs.extend([j2_pack["net_buffering_diff"], j3_pack["net_buffering_diff"]])
        b3_refs.extend([j1_pack["neu_accuracy_diff"], j1_pack["neg_accuracy_diff"]])

        # Position-specific sensitivity (TOP1 vs TOP7 for J1)
        j1_top1 = [(pos_acc["R6_NEG_TOP1"][i] - pos_acc["R6_NEU_TOP1"][i]) - (pos_acc["SWAP_COH_NEG_TOP1"][i] - pos_acc["SWAP_COH_NEU_TOP1"][i]) for i in range(n)]
        j1_top7 = [(pos_acc["R6_NEG_TOP7"][i] - pos_acc["R6_NEU_TOP7"][i]) - (pos_acc["SWAP_COH_NEG_TOP7"][i] - pos_acc["SWAP_COH_NEU_TOP7"][i]) for i in range(n)]

        # Pre-registered sensitivity subsets: (1) strict token length <= 5, (2) zero accidental lexical hit
        strict_len_idx = [
            i for i, it in enumerate(manifest_items)
            if it["direction_d_meta"]["local_proxy_coh_abs_delta_toks"] <= TOKEN_STRICT_TOLERANCE
            and it["direction_d_meta"]["local_proxy_disp_abs_delta_toks"] <= TOKEN_STRICT_TOLERANCE
        ]
        no_acc_hit_idx = [
            i for i, it in enumerate(manifest_items)
            if not it["direction_d_meta"]["accidental_lexical_hit_coh_correct"]
            and not it["direction_d_meta"]["accidental_lexical_hit_coh_negative"]
            and not it["direction_d_meta"]["accidental_lexical_hit_disp_correct"]
            and not it["direction_d_meta"]["accidental_lexical_hit_disp_negative"]
        ]

        per_model_out[mkey] = {
            "n_items": n,
            "regime_summary_rates_pct": {
                r: {
                    "NEU_acc": round(100.0 * float(np.mean(acc[r]["NEU"])), 3),
                    "NEG_acc": round(100.0 * float(np.mean(acc[r]["NEG"])), 3),
                    "D_harm_pp": round(100.0 * float(np.mean(D[r])), 3),
                    "NEG_distractor_adopt": round(100.0 * float(np.mean(dist[r]["NEG"])), 3),
                    "NEG_other_wrong": round(100.0 * float(np.mean(oth[r]["NEG"])), 3),
                }
                for r in regimes
            },
            "condition_raw_accuracy_pct": {
                c: round(100.0 * float(np.mean(pos_acc[c])), 3) for c in TRACK_B_ALL_CONDITIONS
            },
            "additive_identity_check": {
                "formula": "J1 + J2 + J3 == H2_EREAL",
                "max_per_item_abs_residual": max_item_resid,
                "aggregate_abs_residual": agg_resid,
                "verified": True,
            },
            "J1_REAL_minus_COH": j1_pack,
            "J2_COH_minus_DISP": j2_pack,
            "J3_DISP_minus_SINGLE": j3_pack,
            "H2_EREAL_reference": h2_pack,
            "H2_SWAP_COH_vs_SINGLE": coh_vs_s1_pack,
            "position_sensitivity_J1_pp": {
                "TOP1_mean_pp": round(100.0 * float(np.mean(j1_top1)), 3),
                "TOP7_mean_pp": round(100.0 * float(np.mean(j1_top7)), 3),
                "TOP1_minus_TOP7_pp": round(100.0 * float(np.mean([a - b for a, b in zip(j1_top1, j1_top7)])), 3),
            },
            "sensitivity_subsets": {
                "strict_token_length_le5": {
                    "n": len(strict_len_idx),
                    "J1_pp": round(100.0 * float(np.mean([j1_vec[i] for i in strict_len_idx])), 3) if strict_len_idx else None,
                    "J2_pp": round(100.0 * float(np.mean([j2_vec[i] for i in strict_len_idx])), 3) if strict_len_idx else None,
                    "J3_pp": round(100.0 * float(np.mean([j3_vec[i] for i in strict_len_idx])), 3) if strict_len_idx else None,
                },
                "zero_accidental_lexical_hits": {
                    "n": len(no_acc_hit_idx),
                    "J1_pp": round(100.0 * float(np.mean([j1_vec[i] for i in no_acc_hit_idx])), 3) if no_acc_hit_idx else None,
                    "J2_pp": round(100.0 * float(np.mean([j2_vec[i] for i in no_acc_hit_idx])), 3) if no_acc_hit_idx else None,
                    "J3_pp": round(100.0 * float(np.mean([j3_vec[i] for i in no_acc_hit_idx])), 3) if no_acc_hit_idx else None,
                },
            },
        }

    # Apply pre-registered Holm adjustments across families B1 (3), B2 (6), B3 (6)
    for fam_name, refs in (
        ("TRACK_B_B1_ALIGNMENT_HOLM3", b1_refs),
        ("TRACK_B_B2_ORG_EXPANSION_HOLM6", b2_refs),
        ("TRACK_B_B3_ARM_COPRIMARY_HOLM6", b3_refs),
    ):
        hps = holm_adjust([r["p_float"] for r in refs])
        for r, hp in zip(refs, hps):
            r["holm_p"] = hp
            r["holm_family"] = fam_name

    # Attach outcome classifications post-Holm
    for mkey in TRACK_B_MODELS:
        pm = per_model_out[mkey]
        pm["outcome_interpretation"] = _classify_track_b_model(
            pm["J1_REAL_minus_COH"]["net_buffering_diff"],
            pm["J2_COH_minus_DISP"]["net_buffering_diff"],
            pm["J3_DISP_minus_SINGLE"]["net_buffering_diff"],
            pm["J1_REAL_minus_COH"]["neu_accuracy_diff"],
            pm["J1_REAL_minus_COH"]["neg_accuracy_diff"],
        )

    return {
        "schema": "uarcap_direction_d.track_b_analysis.v1",
        "generated_utc": utcnow(),
        "git_commit_sha": resolve_git_sha(),
        "data_authenticity_banner": "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if is_mock else "REAL_GPU_FORMAL_ANALYSIS",
        "is_synthetic_mock": is_mock,
        "n_items": n,
        "n_exchange_blocks": len(set(block_ids)),
        "models_evaluated": list(TRACK_B_MODELS),
        "excluded_models_scope_note": "Qwen3.5-27B-FP8 and Qwen3.8-27B-FP8 excluded as ceiling-compressed baselines; 3-model selection is a mechanistic diagnostic scope, not a random sample of all VLMs.",
        "per_model": per_model_out,
        "scientific_boundary_disclosures": SCIENTIFIC_BOUNDARY_DISCLOSURES,
    }
