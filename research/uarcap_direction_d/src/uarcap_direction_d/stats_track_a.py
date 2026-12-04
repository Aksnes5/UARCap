"""Formal statistical analyzer for Direction D Track A (MSR-VTT test2690).

Primary Holm-3 Family (all fixed at visual_topn=1, held-out n=2,690):
  C1 = A7_REAL      - A7_SWAP_COH   (query-aligned vs matched coherent whole-packet exchange)
  C2 = A7_SWAP_COH  - A7_SWAP_DISP  (coherent whole-packet vs slot-dispersed exchange)
  C3 = A7_SWAP_DISP - A1            (dispersed-exchange background expansion vs single-caption baseline)

Exact additive identity checked per-video and overall:
  C1 + C2 + C3 == A7_REAL - A1
"""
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
    """Compute official Stanford PTBTokenizer + pycocoevalcap CIDEr (x100) per video.

    In formal mode (`allow_mock_fallback=False`), strictly requires official pycocoevalcap.
    In CPU mock mode (`allow_mock_fallback=True`), computes deterministic overlap proxy.
    """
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


def _classify_track_a_pattern(c1: dict[str, Any], c2: dict[str, Any], c3: dict[str, Any]) -> dict[str, Any]:
    def sig_dir(c: dict[str, Any]) -> str:
        hp = c.get("holm_p", c["p_float"])
        lo, hi = c["ci95_block_t"]
        m = TRACK_A_EQUIV_MARGIN_CIDER
        if hp < 0.05 and c["estimate"] > 0:
            return "SIG_POS"
        if hp < 0.05 and c["estimate"] < 0:
            return "SIG_NEG"
        if lo > -m and hi < m:
            return "EQUIV"
        return "INCONCLUSIVE"

    d1, d2, d3 = sig_dir(c1), sig_dir(c2), sig_dir(c3)
    notes: list[str] = []
    if d1 == "SIG_POS":
        notes.append("Case 1 triggered: REAL outperforms SWAP-COH (incremental behavioral value of query-aligned background under matched exchange; not proof of a pure internal semantic mechanism).")
    if d2 == "SIG_NEG":
        notes.append("Case 2 triggered: SWAP-COH underperforms SWAP-DISP (coherent whole-packet exchange induces stronger degradation than dispersed exchange; residual content attributes must still be considered).")
    if d1 == "EQUIV" and d2 == "EQUIV" and d3 == "SIG_NEG":
        notes.append("Case 4 triggered: REAL, SWAP-COH, and SWAP-DISP sit within ±1.50 CIDEr equivalence while all underperform A1.")
    if not notes:
        notes.append("Mixed or precision-limited pattern; interpret directly from Holm-adjusted CIs without over-claiming.")
    return {"C1_status": d1, "C2_status": d2, "C3_status": d3, "interpretation_notes": notes}


def analyze_track_a(
    *,
    arm_records: dict[str, list[dict[str, Any]]],
    dev300_ids: set[str],
    track_a_meta: dict[str, Any],
    shown_caps_by_arm: dict[str, dict[str, list[str]]],
    youtube_source_map: dict[str, str] | None = None,
    allow_mock_fallback: bool = False,
    n_boot: int = 2000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Run full Direction D Track A formal analysis over held-out test2690."""
    for arm in TRACK_A_ALL_ARMS:
        if arm not in arm_records:
            raise KeyError(f"Missing Track A arm records: {arm}")

    # Filter strictly to held-out test2690 (exclude dev300_ids)
    filtered: dict[str, list[dict[str, Any]]] = {}
    preds_by_arm: dict[str, dict[str, str]] = {}
    for arm in TRACK_A_ALL_ARMS:
        recs = [r for r in arm_records[arm] if Path(str(r["image_name"])).stem not in dev300_ids]
        filtered[arm] = recs
        preds_by_arm[arm] = {str(r["image_name"]): str(r["prediction"]) for r in recs}

    common_keys = sorted(set.intersection(*(set(preds_by_arm[a].keys()) for a in TRACK_A_ALL_ARMS)))
    if not common_keys:
        raise ValueError("No common held-out keys across Track A arms")

    # Compute per-video CIDEr
    scores: dict[str, dict[str, float]] = {}
    for arm in TRACK_A_ALL_ARMS:
        arm_map = {str(r["image_name"]): r for r in filtered[arm]}
        ordered_recs = [arm_map[k] for k in common_keys]
        scores[arm] = compute_ptb_cider_per_video(ordered_recs, allow_mock_fallback=allow_mock_fallback)

    block_ids = [str(track_a_meta[k]["exchange_block_id"]) for k in common_keys]
    aux_dims: dict[str, list[str]] = {}
    if youtube_source_map:
        aux_dims["youtube_source"] = [str(youtube_source_map.get(Path(k).stem, Path(k).stem)) for k in common_keys]

    # Exact per-video contrast vectors
    c1_vec = [scores["A7_REAL"][k] - scores["A7_SWAP_COH"][k] for k in common_keys]
    c2_vec = [scores["A7_SWAP_COH"][k] - scores["A7_SWAP_DISP"][k] for k in common_keys]
    c3_vec = [scores["A7_SWAP_DISP"][k] - scores["A1"][k] for k in common_keys]
    tot_vec = [scores["A7_REAL"][k] - scores["A1"][k] for k in common_keys]
    aux_real_vs_disp = [scores["A7_REAL"][k] - scores["A7_SWAP_DISP"][k] for k in common_keys]

    # Verify exact per-video & aggregate additive identity: C1 + C2 + C3 == A7_REAL - A1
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

    # Holm-3 adjustment across primary family {C1, C2, C3}
    holm_ps = holm_adjust([c1_res["p_float"], c2_res["p_float"], c3_res["p_float"]])
    for res, hp in zip((c1_res, c2_res, c3_res), holm_ps):
        res["holm_p"] = hp
        res["holm_family"] = "TRACK_A_PRIMARY_HOLM3"

    # Strict-length sensitivity subset (|delta_tok| <= 5)
    strict_idx = [
        i for i, k in enumerate(common_keys)
        if track_a_meta[k].get("local_proxy_coh_abs_delta_toks", 0) <= TOKEN_STRICT_TOLERANCE
        and track_a_meta[k].get("local_proxy_disp_abs_delta_toks", 0) <= TOKEN_STRICT_TOLERANCE
    ]
    strict_sens = {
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
        "schema": "uarcap_direction_d.track_a_analysis.v1",
        "generated_utc": utcnow(),
        "git_commit_sha": resolve_git_sha(),
        "data_authenticity_banner": "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if allow_mock_fallback else "REAL_GPU_FORMAL_ANALYSIS",
        "is_synthetic_mock": allow_mock_fallback,
        "n_videos": len(common_keys),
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
        "outcome_interpretation": _classify_track_a_pattern(c1_res, c2_res, c3_res),
        "scientific_boundary_disclosures": SCIENTIFIC_BOUNDARY_DISCLOSURES,
    }
