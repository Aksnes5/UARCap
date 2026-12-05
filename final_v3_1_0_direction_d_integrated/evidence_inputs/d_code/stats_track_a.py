"""Formal statistical analyzer for Direction D Track A (fixes P1 #7: strict sample-set & 3-way equiv)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import resolve_git_sha, utcnow
from .lexical_adoption_diag import compute_track_a_lexical_adoption
from .protocol import (
    SCIENTIFIC_BOUNDARY_DISCLOSURES,
    TOKEN_STRICT_TOLERANCE,
    TRACK_A_ALL_ARMS,
    TRACK_A_EQUIV_MARGIN_CIDER,
)
from .stats_common import block_and_cgm_paired_inference, holm_adjust


def _norm(s: str) -> str:
    return " ".join(str(s or "").strip().lower().split())


def compute_ptb_cider_per_video(
    records: list[dict[str, Any]],
    *,
    allow_mock_fallback: bool = False,
) -> dict[str, float]:
    if allow_mock_fallback:
        out: dict[str, float] = {}
        for r in records:
            pw = set(_norm(r["prediction"]).split())
            best = 0.0
            for c in r.get("captions", []):
                cw = set(_norm(c).split())
                if pw or cw:
                    best = max(best, len(pw & cw) / max(1, len(pw | cw)))
            out[str(r["image_name"])] = round(100.0 * best, 4)
        return out

    from pycocoevalcap.cider.cider import Cider  # type: ignore
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer  # type: ignore

    gts = {str(r["image_name"]): [{"caption": str(c)} for c in r["captions"]] for r in records}
    res = {str(r["image_name"]): [{"caption": str(r["prediction"]).strip()}] for r in records}
    tok = PTBTokenizer()
    gts_tok = tok.tokenize(gts)
    res_tok = tok.tokenize(res)
    _mean, scores = Cider().compute_score(gts_tok, res_tok)
    return {k: float(100.0 * s) for k, s in zip(list(gts_tok.keys()), scores)}


def _paired_turnover(
    keys: list[str],
    s_a: dict[str, float],
    s_b: dict[str, float],
    p_a: dict[str, str],
    p_b: dict[str, str],
) -> dict[str, Any]:
    changed = 0
    wins = losses = ties = 0
    for k in keys:
        if _norm(p_a[k]) != _norm(p_b[k]):
            changed += 1
        d = s_a[k] - s_b[k]
        if d > 1e-9:
            wins += 1
        elif d < -1e-9:
            losses += 1
        else:
            ties += 1
    n = max(1, len(keys))
    return {
        "n_videos": len(keys),
        "caption_string_changed_n": changed,
        "caption_string_changed_pct": round(100.0 * changed / n, 2),
        "cider_wins_n": wins,
        "cider_losses_n": losses,
        "cider_ties_n": ties,
        "cider_wins_pct": round(100.0 * wins / n, 2),
        "cider_losses_pct": round(100.0 * losses / n, 2),
    }


def _classify_track_a_pattern(
    c1: dict[str, Any],
    c2: dict[str, Any],
    c3: dict[str, Any],
    real_vs_disp: dict[str, Any],
) -> dict[str, Any]:
    """Pre-registered outcome classifier requiring ALL THREE pairwise contrasts for 3-way equivalence."""
    def sig_dir(c: dict[str, Any]) -> str:
        hp = c.get("holm_p", c["p_float"])
        lo_t, hi_t = c["ci95_block_t"]
        lo_b, hi_b = c["ci95_cluster_bootstrap_envelope"]
        lo, hi = min(lo_t, lo_b), max(hi_t, hi_b)
        m = TRACK_A_EQUIV_MARGIN_CIDER
        if hp < 0.05 and c["estimate"] > 0:
            return "SIG_POS"
        if hp < 0.05 and c["estimate"] < 0:
            return "SIG_NEG"
        if lo > -m and hi < m:
            return "EQUIV"
        return "INCONCLUSIVE"

    d1, d2, d3, d_rd = sig_dir(c1), sig_dir(c2), sig_dir(c3), sig_dir(real_vs_disp)
    notes: list[str] = []
    if d1 == "SIG_POS":
        notes.append("Case 1 triggered: REAL outperforms SWAP-COH (incremental behavioral value under matched exchange; not proof of a pure internal semantic mechanism).")
    if d2 == "SIG_NEG":
        notes.append("Case 2 triggered: SWAP-COH underperforms SWAP-DISP (coherent whole-packet background degrades more than dispersed exchange; residual content attributes must still be considered).")
    if d1 == "EQUIV" and d2 == "EQUIV" and d_rd == "EQUIV":
        notes.append("Case 4 triggered: ALL THREE pairwise contrasts (REAL-COH, COH-DISP, AND direct REAL-DISP) sit strictly within ±1.50 CIDEr equivalence.")
    elif d1 == "EQUIV" and d2 == "EQUIV" and d_rd != "EQUIV":
        notes.append("Adjacent contrasts C1 and C2 fall within ±1.50 CIDEr, but direct REAL-DISP contrast does NOT meet ±1.50 equivalence; three-way equivalence NOT claimed.")
    if not notes:
        notes.append("Mixed or precision-limited pattern; interpret directly from Holm-adjusted CIs without over-claiming.")
    return {
        "C1_status": d1,
        "C2_status": d2,
        "C3_status": d3,
        "REAL_minus_DISP_direct_status": d_rd,
        "three_way_equivalence_verified": (d1 == "EQUIV" and d2 == "EQUIV" and d_rd == "EQUIV"),
        "interpretation_notes": notes,
    }


def analyze_track_a(
    *,
    arm_records: dict[str, list[dict[str, Any]]],
    dev300_ids: set[str],
    track_a_meta: dict[str, Any],
    shown_caps_by_arm: dict[str, dict[str, list[str]]],
    expected_heldout_keys: set[str] | None = None,
    youtube_source_map: dict[str, str] | None = None,
    real_tokenizer_strict_keys: set[str] | None = None,
    allow_mock_fallback: bool = False,
    n_boot: int = 2000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Run formal Track A analysis with STRICT exact-set & reference-caption equality (no silent intersection!)."""
    for arm in TRACK_A_ALL_ARMS:
        if arm not in arm_records:
            raise KeyError(f"Missing Track A arm records: {arm}")

    filtered: dict[str, dict[str, dict[str, Any]]] = {}
    preds_by_arm: dict[str, dict[str, str]] = {}
    for arm in TRACK_A_ALL_ARMS:
        arm_map: dict[str, dict[str, Any]] = {}
        for r in arm_records[arm]:
            k = str(r["image_name"])
            if Path(k).stem in dev300_ids:
                continue
            if k in arm_map:
                raise ValueError(f"TRACK_A_DUPLICATE_KEY: duplicate {k} in arm {arm}")
            arm_map[k] = r
        filtered[arm] = arm_map
        preds_by_arm[arm] = {k: str(v["prediction"]) for k, v in arm_map.items()}

    # STRICT set equality across all 4 arms AND against expected_heldout_keys (never silently drop missing videos!)
    exp_set = expected_heldout_keys if expected_heldout_keys is not None else {
        k for k, v in track_a_meta.items() if v.get("pool") == "TEST2690"
    }
    if not allow_mock_fallback and len(exp_set) != 2690:
        raise ValueError(f"TRACK_A_FORMAL_COUNT_ERROR: formal held-out cohort must equal exact 2,690; got {len(exp_set)}")

    for arm in TRACK_A_ALL_ARMS:
        got_set = set(filtered[arm].keys())
        if got_set != exp_set:
            missing = len(exp_set - got_set)
            extra = len(got_set - exp_set)
            raise ValueError(
                f"TRACK_A_KEY_SET_MISMATCH in arm {arm}: got {len(got_set)}, expected {len(exp_set)} "
                f"(missing={missing}, extra={extra}). Silent set intersection is forbidden."
            )

    common_keys = sorted(exp_set)

    # STRICT reference-caption equality across all 4 arms
    ref_base = {k: [str(c) for c in filtered["A1"][k].get("captions", [])] for k in common_keys}
    for arm in TRACK_A_ALL_ARMS[1:]:
        for k in common_keys:
            ref_cur = [str(c) for c in filtered[arm][k].get("captions", [])]
            if ref_cur != ref_base[k]:
                raise ValueError(f"TRACK_A_REFERENCE_CAPTION_MISMATCH for video {k} between A1 and {arm}")

    scores: dict[str, dict[str, float]] = {}
    for arm in TRACK_A_ALL_ARMS:
        ordered_recs = [filtered[arm][k] for k in common_keys]
        scores[arm] = compute_ptb_cider_per_video(ordered_recs, allow_mock_fallback=allow_mock_fallback)

    block_ids = [str(track_a_meta[k]["exchange_block_id"]) for k in common_keys]
    aux_dims: dict[str, list[str]] = {}
    if youtube_source_map:
        aux_dims["youtube_source"] = [str(youtube_source_map.get(Path(k).stem, Path(k).stem)) for k in common_keys]

    c1_vec = [scores["A7_REAL"][k] - scores["A7_SWAP_COH"][k] for k in common_keys]
    c2_vec = [scores["A7_SWAP_COH"][k] - scores["A7_SWAP_DISP"][k] for k in common_keys]
    c3_vec = [scores["A7_SWAP_DISP"][k] - scores["A1"][k] for k in common_keys]
    tot_vec = [scores["A7_REAL"][k] - scores["A1"][k] for k in common_keys]
    aux_real_vs_disp = [scores["A7_REAL"][k] - scores["A7_SWAP_DISP"][k] for k in common_keys]

    item_resids = [abs((a + b + c) - t) for a, b, c, t in zip(c1_vec, c2_vec, c3_vec, tot_vec)]
    max_item_resid = max(item_resids)
    agg_resid = abs((float(np.mean(c1_vec)) + float(np.mean(c2_vec)) + float(np.mean(c3_vec))) - float(np.mean(tot_vec)))
    if max_item_resid > 1e-9 or agg_resid > 1e-9:
        raise AssertionError(f"Track A additive identity violated: max_item={max_item_resid}, agg={agg_resid}")

    c1_res = block_and_cgm_paired_inference(c1_vec, block_ids, aux_cluster_dims=aux_dims, scale_mult=1.0, unit_label="PTB CIDEr (x100)", equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER, n_boot=n_boot, seed=seed)
    c2_res = block_and_cgm_paired_inference(c2_vec, block_ids, aux_cluster_dims=aux_dims, scale_mult=1.0, unit_label="PTB CIDEr (x100)", equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER, n_boot=n_boot, seed=seed + 1)
    c3_res = block_and_cgm_paired_inference(c3_vec, block_ids, aux_cluster_dims=aux_dims, scale_mult=1.0, unit_label="PTB CIDEr (x100)", equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER, n_boot=n_boot, seed=seed + 2)
    tot_res = block_and_cgm_paired_inference(tot_vec, block_ids, aux_cluster_dims=aux_dims, scale_mult=1.0, unit_label="PTB CIDEr (x100)", equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER, n_boot=n_boot, seed=seed + 3)
    rd_res = block_and_cgm_paired_inference(aux_real_vs_disp, block_ids, aux_cluster_dims=aux_dims, scale_mult=1.0, unit_label="PTB CIDEr (x100)", equiv_margin=TRACK_A_EQUIV_MARGIN_CIDER, n_boot=n_boot, seed=seed + 4)

    holm_ps = holm_adjust([c1_res["p_float"], c2_res["p_float"], c3_res["p_float"]])
    for res, hp in zip((c1_res, c2_res, c3_res), holm_ps):
        res["holm_p"] = hp
        res["holm_family"] = "TRACK_A_PRIMARY_HOLM3"

    # Prefer real-tokenizer strict sensitivity IDs from server preflight when provided!
    if real_tokenizer_strict_keys is not None:
        strict_idx = [i for i, k in enumerate(common_keys) if k in real_tokenizer_strict_keys]
        strict_source = "real_vicuna_tokenizer_preflight"
    else:
        strict_idx = [
            i for i, k in enumerate(common_keys)
            if track_a_meta[k].get("coh_abs_delta_toks", track_a_meta[k].get("local_proxy_coh_abs_delta_toks", 0)) <= TOKEN_STRICT_TOLERANCE
            and track_a_meta[k].get("disp_abs_delta_toks", track_a_meta[k].get("local_proxy_disp_abs_delta_toks", 0)) <= TOKEN_STRICT_TOLERANCE
        ]
        strict_source = "manifest_meta_fallback"

    strict_sens = {
        "strict_id_source": strict_source,
        "n_videos": len(strict_idx),
        "C1_est": round(float(np.mean([c1_vec[i] for i in strict_idx])), 3) if strict_idx else None,
        "C2_est": round(float(np.mean([c2_vec[i] for i in strict_idx])), 3) if strict_idx else None,
        "C3_est": round(float(np.mean([c3_vec[i] for i in strict_idx])), 3) if strict_idx else None,
    }

    lex_diag = compute_track_a_lexical_adoption(
        video_keys=common_keys,
        preds_by_arm=preds_by_arm,
        shown_caps_by_arm=shown_caps_by_arm,
        seed=seed,
    )

    return {
        "schema": "uarcap_direction_d.track_a_analysis.v2",
        "generated_utc": utcnow(),
        "git_commit_sha": resolve_git_sha(),
        "data_authenticity_banner": "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if allow_mock_fallback else "REAL_GPU_FORMAL_ANALYSIS",
        "is_synthetic_mock": allow_mock_fallback,
        "n_videos": len(common_keys),
        "strict_exact_set_and_reference_parity_verified": True,
        "n_exchange_blocks": len(set(block_ids)),
        "arm_means_cider": {a: round(float(np.mean([scores[a][k] for k in common_keys])), 4) for a in TRACK_A_ALL_ARMS},
        "additive_identity_check": {
            "formula": "C1 + C2 + C3 == A7_REAL - A1",
            "max_per_video_abs_residual": max_item_resid,
            "aggregate_abs_residual": agg_resid,
            "verified": True,
        },
        "primary_contrasts_holm3": {
            "C1_A7_REAL_minus_A7_SWAP_COH": c1_res,
            "C2_A7_SWAP_COH_minus_A7_SWAP_DISP": c2_res,
            "C3_A7_SWAP_DISP_minus_A1": c3_res,
        },
        "auxiliary_contrasts": {
            "total_A7_REAL_minus_A1": tot_res,
            "A7_REAL_minus_A7_SWAP_DISP": rd_res,
        },
        "paired_turnover_and_string_changes": {
            "C1_REAL_vs_COH": _paired_turnover(common_keys, scores["A7_REAL"], scores["A7_SWAP_COH"], preds_by_arm["A7_REAL"], preds_by_arm["A7_SWAP_COH"]),
            "C2_COH_vs_DISP": _paired_turnover(common_keys, scores["A7_SWAP_COH"], scores["A7_SWAP_DISP"], preds_by_arm["A7_SWAP_COH"], preds_by_arm["A7_SWAP_DISP"]),
            "C3_DISP_vs_A1": _paired_turnover(common_keys, scores["A7_SWAP_DISP"], scores["A1"], preds_by_arm["A7_SWAP_DISP"], preds_by_arm["A1"]),
            "Total_REAL_vs_A1": _paired_turnover(common_keys, scores["A7_REAL"], scores["A1"], preds_by_arm["A7_REAL"], preds_by_arm["A1"]),
        },
        "lexical_adoption_auxiliary_diagnostic": lex_diag,
        "strict_token_length_sensitivity": strict_sens,
        "outcome_interpretation": _classify_track_a_pattern(c1_res, c2_res, c3_res, rd_res),
        "scientific_boundary_disclosures": SCIENTIFIC_BOUNDARY_DISCLOSURES,
    }
