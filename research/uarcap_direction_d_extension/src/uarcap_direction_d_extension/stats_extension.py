"""Statistical analyzers for Direction D Extension Task E2 (REAL-DISP, Verdict B).

Hard statistical discipline:
  - NEVER modifies, overwrites, or re-adjusts the frozen primary 3-regime Direction D Holm
    families (Track A C1/C2/C3; Track B 3-model J1/J2/J3).
  - Evaluates Task E2 under strictly isolated secondary pre-registered families:
      * Track A Extension Family (2 contrasts, Holm-2):
          E2_TA1: REAL_DISP - REAL (high-relevance diversity simple effect)
          E2_TA2: I_A = (REAL_DISP - REAL) - (SWAP_DISP - SWAP_COH) (exploratory 2x2 interaction)
      * Track B Extension Families (per contrast across original 3 models Holm-3, plus explicit
        5-model unified sensitivity Holm-5):
          E2_TB1: D_REAL_DISP - D_REAL (high-relevance diversity buffering contrast)
          E2_TB2: I_B = (D_REAL_DISP - D_REAL) - (D_SWAP_DISP - D_SWAP_COH) (exploratory interaction)
  - Includes explicit Track B post-hoc lexical-mention transition stratification (0->0, 1->1, 0->1, 1->0)
    so any behavioral shift can be audited on the unchanged-mention core (n=560/600).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from uarcap_direction_d.io_utils import resolve_git_sha, utcnow
from uarcap_direction_d.lexical_adoption_diag import compute_track_a_lexical_adoption
from uarcap_direction_d.protocol import TRACK_A_EQUIV_MARGIN_CIDER, TRACK_B_EQUIV_MARGIN_PP
from uarcap_direction_d.stats_common import block_and_cgm_paired_inference, holm_adjust
from uarcap_direction_d.stats_track_a import _norm, _paired_turnover, compute_ptb_cider_per_video
from uarcap_direction_d.stats_track_b import (
    _extract_outcome,
    _four_stratum_decomposition,
    _repair_harm_counts,
)

VERDICT_B_DISCLOSURES: list[str] = [
    "VERDICT B FRAMING: REAL-DISP is a length- and similarity-controlled high-relevance diversity-retrieval "
    "complementary study + exploratory 4-condition interaction contrast, NOT a strict marginal-preserving "
    "orthogonal 2x2 factorial design.",
    "MARGINAL DISTRIBUTION ASYMMETRY: Unlike SWAP-COH and SWAP-DISP (exact involutive permutations of the "
    "same caption multiset), REAL-DISP selects new captions from frozen Top-20 ranks 7-20.",
    "DISPERSION STEP ASYMMETRY: Same-query captions inherently share scene/domain vocabulary, so REAL-DISP "
    "retains higher within-packet overlap (~0.072-0.076 Jaccard) than cross-query SWAP-DISP (~0.023-0.026). "
    "Consequently, I = (REAL_DISP - REAL) - (SWAP_DISP - SWAP_COH) compares unequal dispersion steps.",
    "TRACK B SIMILARITY CEILING & LEXICAL SHIFT: Because Track B REAL is raw Top-6, REAL-DISP incurs a small "
    "unavoidable X-CLIP similarity drop (-0.0058 mean, -1.99% relative) and a post-hoc +1.67 pp / +1.17 pp "
    "lexical hit shift for correct_action / negative_action; interpret alongside the unchanged-mention stratum.",
    "ISOLATED HOLM FAMILIES: All Task E2 tests belong to separate secondary Holm families and NEVER alter "
    "or overwrite the original Direction D primary 3-regime confirmatory inference.",
]

TRACK_A_EXT_ARMS = ("A1_T1V1", "A2_T7V1_REAL", "A3_SWAP_COH", "A4_SWAP_DISP", "A7_REAL_DISP")
TRACK_B_ALL5_MODELS = ("videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38")
TRACK_B_ORIG3_MODELS = ("videollama", "mistral", "qwen35_9b")


def _equiv_tag(c: dict[str, Any], margin: float) -> str:
    hp = c.get("holm_p", c["p_float"])
    lo_t, hi_t = c["ci95_block_t"]
    lo_b, hi_b = c["ci95_cluster_bootstrap_envelope"]
    lo, hi = min(lo_t, lo_b), max(hi_t, hi_b)
    if hp < 0.05 and c["estimate"] > 0:
        return "SIG_POS"
    if hp < 0.05 and c["estimate"] < 0:
        return "SIG_NEG"
    if lo > -margin and hi < margin:
        return "EQUIV"
    return "INCONCLUSIVE"


def analyze_track_a_real_disp_extension(
    *,
    arm_records: dict[str, list[dict[str, Any]]],
    dev300_ids: set[str],
    track_a_meta: dict[str, Any],
    real_disp_meta: dict[str, Any],
    shown_caps_by_arm: dict[str, dict[str, list[str]]] | None = None,
    expected_heldout_keys: set[str] | None = None,
    youtube_source_map: dict[str, str] | None = None,
    allow_mock_fallback: bool = False,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Formal 4-condition + T1V1 analyzer for Track A REAL-DISP extension (held-out test2690)."""
    for arm in TRACK_A_EXT_ARMS:
        if arm not in arm_records:
            raise KeyError(f"Missing Track A extension arm records: {arm}")

    filtered: dict[str, dict[str, dict[str, Any]]] = {}
    preds_by_arm: dict[str, dict[str, str]] = {}
    for arm in TRACK_A_EXT_ARMS:
        arm_map: dict[str, dict[str, Any]] = {}
        for r in arm_records[arm]:
            k = str(r["image_name"])
            if Path(k).stem in dev300_ids:
                continue
            if k in arm_map:
                raise ValueError(f"TRACK_A_EXT_DUPLICATE_KEY: {k} in {arm}")
            arm_map[k] = r
        filtered[arm] = arm_map
        preds_by_arm[arm] = {k: str(v["prediction"]) for k, v in arm_map.items()}

    ref_keys = set(filtered["A2_T7V1_REAL"].keys())
    for arm in TRACK_A_EXT_ARMS:
        if set(filtered[arm].keys()) != ref_keys:
            raise ValueError(
                f"TRACK_A_EXT_KEY_MISMATCH: arm={arm} has {len(filtered[arm])} keys vs ref {len(ref_keys)}"
            )
    if expected_heldout_keys is not None and ref_keys != expected_heldout_keys:
        raise ValueError(
            f"TRACK_A_EXT_EXPECTED_MISMATCH: got {len(ref_keys)} vs expected {len(expected_heldout_keys)}"
        )

    keys = sorted(ref_keys)
    # Verify exact GT reference caption equality across all 5 arms
    for k in keys:
        gt0 = filtered["A2_T7V1_REAL"][k]["captions"]
        for arm in TRACK_A_EXT_ARMS:
            if filtered[arm][k]["captions"] != gt0:
                raise ValueError(f"TRACK_A_EXT_GT_MISMATCH for {k} between REAL and {arm}")

    scores_by_arm: dict[str, dict[str, float]] = {}
    for arm in TRACK_A_EXT_ARMS:
        scores_by_arm[arm] = compute_ptb_cider_per_video(
            [filtered[arm][k] for k in keys], allow_mock_fallback=allow_mock_fallback
        )

    # Frozen exchange block IDs + auxiliary clustering dimensions (query YouTube source + REAL-DISP clip0)
    block_ids = [str(track_a_meta[k]["exchange_block_id"]) for k in keys]
    yt_map = youtube_source_map or {}
    aux_dims: dict[str, list[str]] = {
        "query_youtube_source": [str(yt_map.get(k, track_a_meta[k]["video_id"])) for k in keys],
        "real_disp_clip0": [
            str((real_disp_meta[k].get("real_disp_tail_clip_ids") or [k])[0] or k) for k in keys
        ],
    }

    def _diff_vec(arm_a: str, arm_b: str) -> list[float]:
        return [scores_by_arm[arm_a][k] - scores_by_arm[arm_b][k] for k in keys]

    d_rd_real = _diff_vec("A7_REAL_DISP", "A2_T7V1_REAL")
    d_swap_disp_coh = _diff_vec("A4_SWAP_DISP", "A3_SWAP_COH")
    d_inter = [a - b for a, b in zip(d_rd_real, d_swap_disp_coh)]
    d_rd_t1v1 = _diff_vec("A7_REAL_DISP", "A1_T1V1")
    d_rd_sdisp = _diff_vec("A7_REAL_DISP", "A4_SWAP_DISP")
    d_rd_scoh = _diff_vec("A7_REAL_DISP", "A3_SWAP_COH")

    e2_ta1 = block_and_cgm_paired_inference(
        d_rd_real,
        block_ids=block_ids,
        aux_cluster_dims=aux_dims,
        equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER,
        n_boot=n_boot,
        seed=seed + 1,
        scale_mult=1.0,
    )
    e2_ta2 = block_and_cgm_paired_inference(
        d_inter,
        block_ids=block_ids,
        aux_cluster_dims=aux_dims,
        equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER,
        n_boot=n_boot,
        seed=seed + 2,
        scale_mult=1.0,
    )
    adj = holm_adjust([e2_ta1["p_float"], e2_ta2["p_float"]])
    e2_ta1["holm_p"] = adj[0]
    e2_ta2["holm_p"] = adj[1]
    e2_ta1["status_vs_equiv_1_50"] = _equiv_tag(e2_ta1, TRACK_A_EQUIV_MARGIN_CIDER)
    e2_ta2["status_vs_equiv_1_50"] = _equiv_tag(e2_ta2, TRACK_A_EQUIV_MARGIN_CIDER)

    supp_rd_t1v1 = block_and_cgm_paired_inference(
        d_rd_t1v1,
        block_ids=block_ids,
        aux_cluster_dims=aux_dims,
        equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER,
        n_boot=n_boot,
        seed=seed + 3,
        scale_mult=1.0,
    )
    supp_rd_sdisp = block_and_cgm_paired_inference(
        d_rd_sdisp,
        block_ids=block_ids,
        aux_cluster_dims=aux_dims,
        equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER,
        n_boot=n_boot,
        seed=seed + 4,
        scale_mult=1.0,
    )
    supp_rd_scoh = block_and_cgm_paired_inference(
        d_rd_scoh,
        block_ids=block_ids,
        aux_cluster_dims=aux_dims,
        equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER,
        n_boot=n_boot,
        seed=seed + 5,
        scale_mult=1.0,
    )

    arm_means = {
        arm: round(float(np.mean([scores_by_arm[arm][k] for k in keys])), 4) for arm in TRACK_A_EXT_ARMS
    }

    lex_diag: dict[str, Any] = {}
    if shown_caps_by_arm and "A7_REAL_DISP" in shown_caps_by_arm:
        lex_rd = compute_track_a_lexical_adoption(
            video_keys=keys,
            preds_by_arm={"A1": preds_by_arm["A1_T1V1"], "A7_REAL": preds_by_arm["A7_REAL_DISP"]},
            shown_caps_by_arm={"A7_REAL": shown_caps_by_arm["A7_REAL_DISP"]},
            seed=seed,
        )
        lex_diag["A7_REAL_DISP"] = lex_rd["per_arm"].get("A7_REAL", {})
        if "A2_T7V1_REAL" in shown_caps_by_arm:
            lex_real = compute_track_a_lexical_adoption(
                video_keys=keys,
                preds_by_arm={"A1": preds_by_arm["A1_T1V1"], "A7_REAL": preds_by_arm["A2_T7V1_REAL"]},
                shown_caps_by_arm={"A7_REAL": shown_caps_by_arm["A2_T7V1_REAL"]},
                seed=seed,
            )
            lex_diag["A2_T7V1_REAL"] = lex_real["per_arm"].get("A7_REAL", {})

    return {
        "schema": "uarcap_direction_d_extension.track_a_real_disp_analysis.v1",
        "generated_at_utc": utcnow(),
        "git_sha": resolve_git_sha(),
        "is_mock": allow_mock_fallback,
        "n_videos_heldout_test2690": len(keys),
        "n_exchange_blocks": len(set(block_ids)),
        "equiv_margin_cider": TRACK_A_EQUIV_MARGIN_CIDER,
        "arm_mean_cider": arm_means,
        "extension_holm2_family": {
            "family_id": "E2_TA_REAL_DISP_HOLM2",
            "isolated_from_original_3regime_primary": True,
            "E2_TA1_REAL_DISP_minus_REAL": e2_ta1,
            "E2_TA2_interaction_REALDISP_REAL_minus_SWAPDISP_SWAPCOH": e2_ta2,
        },
        "supplementary_descriptive_contrasts": {
            "REAL_DISP_minus_T1V1": supp_rd_t1v1,
            "REAL_DISP_minus_SWAP_DISP": supp_rd_sdisp,
            "REAL_DISP_minus_SWAP_COH": supp_rd_scoh,
        },
        "paired_turnover": {
            "REAL_DISP_vs_REAL": _paired_turnover(
                keys, scores_by_arm["A7_REAL_DISP"], scores_by_arm["A2_T7V1_REAL"],
                preds_by_arm["A7_REAL_DISP"], preds_by_arm["A2_T7V1_REAL"],
            ),
            "REAL_DISP_vs_T1V1": _paired_turnover(
                keys, scores_by_arm["A7_REAL_DISP"], scores_by_arm["A1_T1V1"],
                preds_by_arm["A7_REAL_DISP"], preds_by_arm["A1_T1V1"],
            ),
            "REAL_DISP_vs_SWAP_DISP": _paired_turnover(
                keys, scores_by_arm["A7_REAL_DISP"], scores_by_arm["A4_SWAP_DISP"],
                preds_by_arm["A7_REAL_DISP"], preds_by_arm["A4_SWAP_DISP"],
            ),
        },
        "lexical_adoption_diagnostics": lex_diag,
        "scientific_disclosures": VERDICT_B_DISCLOSURES,
    }


def analyze_track_b_real_disp_extension(
    *,
    manifest_items: list[dict[str, Any]],
    predictions_by_model: dict[str, dict[tuple[str, str], dict[str, Any]]],
    models_to_evaluate: tuple[str, ...] | list[str] = TRACK_B_ALL5_MODELS,
    is_mock: bool = False,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Formal 4-condition analyzer for Track B REAL-DISP extension across up to all 5 models."""
    item_ids = [it["item_id"] for it in manifest_items]
    n = len(item_ids)
    block_ids = [str(it["direction_d_meta"]["exchange_block_id"]) for it in manifest_items]
    aux_dims = {
        "top1_real_clip": [str(it["ereal_meta"]["top1_real_clip"]) for it in manifest_items],
        "real_disp_clip0": [
            str((it.get("real_disp_meta", {}).get("real_disp_clips") or [it["item_id"]])[0] or it["item_id"])
            for it in manifest_items
        ],
    }

    # Precompute post-hoc lexical mention transition strata (0->0, 1->1, 0->1, 1->0)
    mention_strata = [
        f"{int(bool(it['real_disp_meta']['posthoc_correct_action_hit_real']))}->"
        f"{int(bool(it['real_disp_meta']['posthoc_correct_action_hit_real_disp']))}"
        for it in manifest_items
    ]

    regimes = ("R6", "REAL_DISP", "SWAP_COH", "SWAP_DISP")
    per_model: dict[str, Any] = {}

    for m_idx, mkey in enumerate(models_to_evaluate):
        if mkey not in predictions_by_model:
            continue
        pmap = predictions_by_model[mkey]

        # Extract per-item outcomes for P0 + all 4 background regimes
        p0_neu, p0_neg = [], []
        p0_strata: list[str] = []
        reg_acc: dict[str, dict[str, list[float]]] = {r: {"NEU": [], "NEG": []} for r in regimes}
        reg_dist: dict[str, dict[str, list[float]]] = {r: {"NEU": [], "NEG": []} for r in regimes}
        reg_oth: dict[str, dict[str, list[float]]] = {r: {"NEU": [], "NEG": []} for r in regimes}

        for it in manifest_items:
            iid = it["item_id"]
            gt = it["correct_presented_letter"]
            dl = it["ereal_meta"].get("distractor_presented_letter")

            c_p0_neu, _, _, _ = _extract_outcome(pmap[(iid, "S1_NEU")], gt, dl)
            c_p0_neg, _, _, _ = _extract_outcome(pmap[(iid, "S1_NEG")], gt, dl)
            p0_neu.append(c_p0_neu)
            p0_neg.append(c_p0_neg)
            p0_strata.append(f"{int(c_p0_neu)}->{int(c_p0_neg)}")

            for r in regimes:
                for pol in ("NEU", "NEG"):
                    c1, d1, o1, _ = _extract_outcome(pmap[(iid, f"{r}_{pol}_TOP1")], gt, dl)
                    c7, d7, o7, _ = _extract_outcome(pmap[(iid, f"{r}_{pol}_TOP7")], gt, dl)
                    reg_acc[r][pol].append(0.5 * (c1 + c7))
                    reg_dist[r][pol].append(0.5 * (d1 + d7))
                    reg_oth[r][pol].append(0.5 * (o1 + o7))

        # Conflict loss delta_r = (NEU - NEG); buffering D_r = (p0_neu - p0_neg) - (r_neu - r_neg)
        # = (r_neg - p0_neg) - (r_neu - p0_neu)
        d_buf: dict[str, list[float]] = {}
        for r in regimes:
            d_buf[r] = [
                (reg_acc[r]["NEG"][i] - p0_neg[i]) - (reg_acc[r]["NEU"][i] - p0_neu[i])
                for i in range(n)
            ]

        diff_rd_real = [d_buf["REAL_DISP"][i] - d_buf["R6"][i] for i in range(n)]
        diff_swap_disp_coh = [d_buf["SWAP_DISP"][i] - d_buf["SWAP_COH"][i] for i in range(n)]
        diff_inter = [diff_rd_real[i] - diff_swap_disp_coh[i] for i in range(n)]
        diff_rd_sdisp = [d_buf["REAL_DISP"][i] - d_buf["SWAP_DISP"][i] for i in range(n)]
        diff_rd_scoh = [d_buf["REAL_DISP"][i] - d_buf["SWAP_COH"][i] for i in range(n)]

        neu_rd_real = [reg_acc["REAL_DISP"]["NEU"][i] - reg_acc["R6"]["NEU"][i] for i in range(n)]
        neg_rd_real = [reg_acc["REAL_DISP"]["NEG"][i] - reg_acc["R6"]["NEG"][i] for i in range(n)]
        dist_neg_rd_real = [reg_dist["REAL_DISP"]["NEG"][i] - reg_dist["R6"]["NEG"][i] for i in range(n)]
        oth_neg_rd_real = [reg_oth["REAL_DISP"]["NEG"][i] - reg_oth["R6"]["NEG"][i] for i in range(n)]

        def _inf(vec: list[float], off: int) -> dict[str, Any]:
            return block_and_cgm_paired_inference(
                vec,
                block_ids=block_ids,
                aux_cluster_dims=aux_dims,
                equiv_margin=TRACK_B_EQUIV_MARGIN_PP,
                n_boot=n_boot,
                seed=seed + m_idx * 100 + off,
                scale_mult=100.0,
            )

        e2_tb1 = _inf(diff_rd_real, 1)
        e2_tb2 = _inf(diff_inter, 2)
        h2_rd = _inf(d_buf["REAL_DISP"], 3)
        h2_real = _inf(d_buf["R6"], 4)
        supp_rd_sdisp = _inf(diff_rd_sdisp, 5)
        supp_rd_scoh = _inf(diff_rd_scoh, 6)
        arm_neu = _inf(neu_rd_real, 7)
        arm_neg = _inf(neg_rd_real, 8)
        arm_dist_neg = _inf(dist_neg_rd_real, 9)
        arm_oth_neg = _inf(oth_neg_rd_real, 10)

        # Post-hoc lexical mention stratification for D_REAL_DISP - D_REAL
        mention_decomp: dict[str, Any] = {}
        for st in ("0->0", "1->1", "0->1", "1->0"):
            idxs = [i for i, ms in enumerate(mention_strata) if ms == st]
            mention_decomp[st] = {
                "n": len(idxs),
                "mean_D_REAL_DISP_minus_D_REAL_pp": round(
                    100.0 * float(np.mean([diff_rd_real[i] for i in idxs])), 3
                )
                if idxs
                else 0.0,
                "mean_NEU_diff_pp": round(
                    100.0 * float(np.mean([neu_rd_real[i] for i in idxs])), 3
                )
                if idxs
                else 0.0,
                "mean_NEG_diff_pp": round(
                    100.0 * float(np.mean([neg_rd_real[i] for i in idxs])), 3
                )
                if idxs
                else 0.0,
            }
        unchanged_idxs = [i for i, ms in enumerate(mention_strata) if ms in ("0->0", "1->1")]
        mention_decomp["unchanged_mention_core_00_and_11"] = {
            "n": len(unchanged_idxs),
            "mean_D_REAL_DISP_minus_D_REAL_pp": round(
                100.0 * float(np.mean([diff_rd_real[i] for i in unchanged_idxs])), 3
            )
            if unchanged_idxs
            else 0.0,
        }

        per_model[mkey] = {
            "n_items": n,
            "regime_means_pct": {
                "S1_NEU": round(100.0 * float(np.mean(p0_neu)), 3),
                "S1_NEG": round(100.0 * float(np.mean(p0_neg)), 3),
                **{
                    f"{r}_{pol}": round(100.0 * float(np.mean(reg_acc[r][pol])), 3)
                    for r in regimes
                    for pol in ("NEU", "NEG")
                },
            },
            "buffering_H2_by_regime_pp": {
                r: round(100.0 * float(np.mean(d_buf[r])), 3) for r in regimes
            },
            "extension_contrasts": {
                "E2_TB1_D_REAL_DISP_minus_D_REAL": e2_tb1,
                "E2_TB2_interaction_REALDISP_REAL_minus_SWAPDISP_SWAPCOH": e2_tb2,
                "H2_REAL_DISP_vs_P0": h2_rd,
                "H2_REAL_vs_P0": h2_real,
                "supp_D_REAL_DISP_minus_D_SWAP_DISP": supp_rd_sdisp,
                "supp_D_REAL_DISP_minus_D_SWAP_COH": supp_rd_scoh,
            },
            "arm_and_error_decomposition_REAL_DISP_minus_REAL": {
                "NEU_acc_diff_pp": arm_neu,
                "NEG_acc_diff_pp": arm_neg,
                "NEG_designated_distractor_diff_pp": arm_dist_neg,
                "NEG_other_wrong_diff_pp": arm_oth_neg,
                "repair_harm_NEG": _repair_harm_counts(neg_rd_real),
                "repair_harm_NEU": _repair_harm_counts(neu_rd_real),
                "four_stratum_p0_decomposition": _four_stratum_decomposition(
                    p0_strata, diff_rd_real, neu_rd_real, neg_rd_real
                ),
            },
            "posthoc_lexical_mention_stratification": mention_decomp,
        }

    # Separate Holm families:
    # 1. Original 3-model extension family (Holm-3 per contrast)
    # 2. Unified 5-model sensitivity family (Holm-5 per contrast)
    orig3_present = [m for m in TRACK_B_ORIG3_MODELS if m in per_model]
    all5_present = [m for m in TRACK_B_ALL5_MODELS if m in per_model]
    holm_families: dict[str, Any] = {}
    for fam_name, mlist in (("orig3_extension_holm", orig3_present), ("all5_unified_sensitivity_holm", all5_present)):
        if not mlist:
            continue
        fam_out: dict[str, Any] = {"models": mlist}
        for cname in (
            "E2_TB1_D_REAL_DISP_minus_D_REAL",
            "E2_TB2_interaction_REALDISP_REAL_minus_SWAPDISP_SWAPCOH",
        ):
            raw_ps = [per_model[m]["extension_contrasts"][cname]["p_float"] for m in mlist]
            adj_ps = holm_adjust(raw_ps)
            fam_out[cname] = {}
            for m, ap in zip(mlist, adj_ps):
                c_copy = dict(per_model[m]["extension_contrasts"][cname])
                c_copy["holm_p"] = ap
                fam_out[cname][m] = {
                    "estimate_pp": c_copy["estimate"],
                    "p_raw": c_copy["p_float"],
                    "p_holm": ap,
                    "status_vs_equiv_2_00pp": _equiv_tag(c_copy, TRACK_B_EQUIV_MARGIN_PP),
                }
        holm_families[fam_name] = fam_out

    return {
        "schema": "uarcap_direction_d_extension.track_b_real_disp_analysis.v1",
        "generated_at_utc": utcnow(),
        "git_sha": resolve_git_sha(),
        "is_mock": is_mock,
        "n_items": n,
        "n_exchange_blocks": len(set(block_ids)),
        "equiv_margin_pp": TRACK_B_EQUIV_MARGIN_PP,
        "models_evaluated": list(per_model.keys()),
        "holm_families": holm_families,
        "per_model": per_model,
        "scientific_disclosures": VERDICT_B_DISCLOSURES,
    }
