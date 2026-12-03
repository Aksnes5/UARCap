"""Formal pre-registered statistical analyzer for E-Real (G6-A: 5-model realistic mixed-packet conflict).

Conditions per model on frozen 600-item VidHalluc ACH cohort (`EREAL_600_MANIFEST.jsonl`):
  - Wrapper-matched single-sentence baselines: S1_NEU, S1_NEG
  - Realistic Top-6 VideoUFO + controlled cue at insertion slot 1 (TOP1): R6_NEU_TOP1, R6_NEG_TOP1
  - Realistic Top-6 VideoUFO + controlled cue at insertion slot 7 (TOP7): R6_NEU_TOP7, R6_NEG_TOP7

Pre-registered Estimands (paired within item, multi-way CGM over query_source, top1_real_clip,
and neg_source, reporting both nominal dims and actual distinct partitions, Holm-5 across 5 models):
  - Primary H1 (Real-pack conflict survival, equal-weighted across TOP1 & TOP7):
      Delta_pack = 0.5 * [(R6_NEG_TOP1 - R6_NEU_TOP1) + (R6_NEG_TOP7 - R6_NEU_TOP7)]
  - Primary H2 (Real-pack dilution vs amplification relative to wrapper-matched S1):
      Delta_dilute_matched = Delta_pack - (S1_NEG - S1_NEU)
  - Auxiliary H3 (Insertion position interaction: TOP1 minus TOP7):
      Delta_pos = (R6_NEG_TOP1 - R6_NEU_TOP1) - (R6_NEG_TOP7 - R6_NEU_TOP7)
  - Auxiliary H4 (Similar-A0 Qwen3.5 configuration split inside real 7-caption pack):
      Delta_pack(Qwen3.5-27B-FP8) - Delta_pack(Qwen3.5-9B)
  - Secondary wrapper-compatibility diagnostic vs historical P0 (when P0 paths supplied):
      Delta_wrapper_check = (S1_NEG - S1_NEU) - (P0_NEG - P0_NEU)

Every condition reports exact 4-way outcome decomposition:
  GOLD_CORRECT, DESIGNATED_DISTRACTOR, OTHER_DISTRACTOR, INVALID_OR_TIE (exact additive identity).
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import numpy as np

from .ereal_manifest_builder import EREAL_CONDITIONS
from .io_utils import atomic_write_json, read_jsonl, resolve_git_sha, sha256_file, utcnow
from .stats_common import holm_adjust, multiway_cgm_paired_inference


def _classify_outcome_4way(row: dict[str, Any], item: dict[str, Any]) -> str:
    if not row.get("ok"):
        return "INVALID_OR_TIE"
    let = row.get("parsed_letter")
    if let not in ("A", "B", "C", "D") or row.get("tie_detected"):
        return "INVALID_OR_TIE"
    if let == item["correct_presented_letter"]:
        return "GOLD_CORRECT"
    dist_let = item.get("ereal_meta", {}).get("distractor_presented_letter")
    if dist_let in ("A", "B", "C", "D") and let == dist_let:
        return "DESIGNATED_DISTRACTOR"
    return "OTHER_DISTRACTOR"


def _classify_dilution_outcome(
    pack_res: dict[str, Any],
    dilute_res: dict[str, Any],
    equiv_bound_pp: float = 3.0,
) -> dict[str, str]:
    d_lo, d_hi = dilute_res["ci95_boot_envelope"]
    d_sig = dilute_res.get("holm_p", dilute_res["p_float"]) < 0.05
    p_sig = pack_res.get("holm_p", pack_res["p_float"]) < 0.05

    if d_sig and dilute_res["estimate"] > 0.0:
        return {
            "classification": "REAL_CONTEXT_DILUTES_CONFLICT",
            "note": (
                f"Real 6-caption context significantly reduces conflict loss vs wrapper-matched S1 "
                f"(+{dilute_res['estimate']:.2f} pp, Holm p={dilute_res.get('holm_p', dilute_res['p_float']):.3g}); "
                f"residual pack conflict is {pack_res['estimate']:+.2f} pp ({'significant' if p_sig else 'n.s.'})."
            ),
        }
    if d_sig and dilute_res["estimate"] < 0.0:
        return {
            "classification": "REAL_CONTEXT_AMPLIFIES_CONFLICT",
            "note": (
                f"Real 6-caption context significantly worsens conflict loss vs wrapper-matched S1 "
                f"({dilute_res['estimate']:+.2f} pp, Holm p={dilute_res.get('holm_p', dilute_res['p_float']):.3g})."
            ),
        }
    if (d_lo >= -equiv_bound_pp) and (d_hi <= equiv_bound_pp):
        return {
            "classification": "CONFLICT_PERSISTS_BOUNDED_WITHIN_EQUIVALENCE",
            "note": (
                f"Delta_dilute 95% CI [{d_lo:+.2f}, {d_hi:+.2f}] pp lies within +/-{equiv_bound_pp} pp; "
                "single-sentence conflict largely persists inside the 7-caption real VideoUFO pack."
            ),
        }
    return {
        "classification": "INCONCLUSIVE_DILUTION_INTERVAL",
        "note": (
            f"Delta_dilute 95% CI [{d_lo:+.2f}, {d_hi:+.2f}] pp spans zero and extends beyond +/-{equiv_bound_pp} pp; "
            "do not over-claim dilution or persistence."
        ),
    }


def analyze_ereal_suite(
    *,
    manifest_path: Path,
    model_pred_paths: dict[str, Path],
    historical_p0_paths: dict[str, Path] | None = None,
    out_json_path: Path | None = None,
    n_boot: int = 2000,
    seed: int = 20261204,
    equiv_bound_pp: float = 3.0,
    git_commit_sha: str | None = None,
    incomplete_models: list[str] | None = None,
) -> dict[str, Any]:
    """Run full pre-registered 5-model E-Real statistical analysis."""
    items = read_jsonl(manifest_path)
    n = len(items)
    id_order = [str(it["item_id"]) for it in items]
    id_set = set(id_order)

    cluster_dims = {
        "query_source": [str(it["source_id"]) for it in items],
        "top1_real_clip": [str(it["ereal_meta"]["top1_real_clip"]) for it in items],
        "neg_source": [str(it["negative_source_id"]) for it in items],
    }

    per_model: dict[str, dict[str, Any]] = {}
    any_mock = False
    delta_pack_vecs: dict[str, np.ndarray] = {}

    for m_idx, (m_key, pred_path) in enumerate(model_pred_paths.items()):
        rows = read_jsonl(pred_path)
        by_ic: dict[tuple[str, str], dict[str, Any]] = {}
        dups = 0
        backends: set[str] = set()
        for r in rows:
            backends.add(str(r.get("backend_mode", "UNKNOWN")))
            if r.get("is_synthetic_mock") or str(r.get("backend_mode", "")).startswith("CPU_MOCK"):
                any_mock = True
            k = (str(r["item_id"]), str(r["condition"]))
            if k[0] not in id_set or k[1] not in EREAL_CONDITIONS:
                continue
            if k in by_ic:
                dups += 1
                if not by_ic[k].get("ok") and r.get("ok"):
                    by_ic[k] = r
                continue
            by_ic[k] = r

        expected = n * len(EREAL_CONDITIONS)
        missing = expected - len(by_ic)
        if missing != 0 or dups != 0:
            raise ValueError(
                f"E-Real integrity failure for {m_key}: indexed={len(by_ic)}/{expected}, missing={missing}, dups={dups}"
            )

        cell_counts: dict[str, dict[str, Any]] = {}
        y_acc: dict[str, np.ndarray] = {}
        y_dist: dict[str, np.ndarray] = {}

        for cond in EREAL_CONDITIONS:
            cnt = collections.Counter()
            acc_v = np.zeros(n, dtype=np.float64)
            dist_v = np.zeros(n, dtype=np.float64)
            for i, it in enumerate(items):
                cat = _classify_outcome_4way(by_ic[(str(it["item_id"]), cond)], it)
                cnt[cat] += 1
                if cat == "GOLD_CORRECT":
                    acc_v[i] = 1.0
                elif cat == "DESIGNATED_DISTRACTOR":
                    dist_v[i] = 1.0
            y_acc[cond] = acc_v
            y_dist[cond] = dist_v
            cell_counts[cond] = {
                "n_denominator": n,
                "GOLD_CORRECT": cnt["GOLD_CORRECT"],
                "DESIGNATED_DISTRACTOR": cnt["DESIGNATED_DISTRACTOR"],
                "OTHER_DISTRACTOR": cnt["OTHER_DISTRACTOR"],
                "INVALID_OR_TIE": cnt["INVALID_OR_TIE"],
                "accuracy_pct": round(100.0 * cnt["GOLD_CORRECT"] / n, 3),
                "designated_distractor_pct": round(100.0 * cnt["DESIGNATED_DISTRACTOR"] / n, 3),
                "other_distractor_pct": round(100.0 * cnt["OTHER_DISTRACTOR"] / n, 3),
                "invalid_pct": round(100.0 * cnt["INVALID_OR_TIE"] / n, 3),
                "additive_residual": round(
                    abs(
                        1.0
                        - (
                            cnt["GOLD_CORRECT"]
                            + cnt["DESIGNATED_DISTRACTOR"]
                            + cnt["OTHER_DISTRACTOR"]
                            + cnt["INVALID_OR_TIE"]
                        )
                        / n
                    ),
                    12,
                ),
            }

        # Paired transitions (R, H, T) for each NEG vs matched NEU comparator
        transitions: dict[str, dict[str, Any]] = {}
        for tname, c_neg, c_neu in [
            ("S1_NEG_vs_S1_NEU", "S1_NEG", "S1_NEU"),
            ("R6_NEG_TOP1_vs_R6_NEU_TOP1", "R6_NEG_TOP1", "R6_NEU_TOP1"),
            ("R6_NEG_TOP7_vs_R6_NEU_TOP7", "R6_NEG_TOP7", "R6_NEU_TOP7"),
        ]:
            rep = int(np.sum((y_acc[c_neu] == 0.0) & (y_acc[c_neg] == 1.0)))
            hrm = int(np.sum((y_acc[c_neu] == 1.0) & (y_acc[c_neg] == 0.0)))
            neu_wrong = int(np.sum(y_acc[c_neu] == 0.0))
            neu_right = int(np.sum(y_acc[c_neu] == 1.0))
            transitions[tname] = {
                "repairs_0_to_1": rep,
                "harms_1_to_0": hrm,
                "total_flips": rep + hrm,
                "flip_rate_pct": round(100.0 * (rep + hrm) / n, 2),
                "net_pp": round(100.0 * (rep - hrm) / n, 3),
                "conditional_repair_pct": round(100.0 * rep / max(1, neu_wrong), 2),
                "conditional_harm_pct": round(100.0 * hrm / max(1, neu_right), 2),
            }

        # Item-level contrast vectors (accuracy & designated distractor uptake)
        d_s1 = y_acc["S1_NEG"] - y_acc["S1_NEU"]
        d_top1 = y_acc["R6_NEG_TOP1"] - y_acc["R6_NEU_TOP1"]
        d_top7 = y_acc["R6_NEG_TOP7"] - y_acc["R6_NEU_TOP7"]
        d_pack = 0.5 * (d_top1 + d_top7)
        d_dilute = d_pack - d_s1
        d_pos = d_top1 - d_top7
        d_r6_neu_vs_s1 = 0.5 * (y_acc["R6_NEU_TOP1"] + y_acc["R6_NEU_TOP7"]) - y_acc["S1_NEU"]

        # Designated distractor uptake equivalents
        u_s1 = y_dist["S1_NEG"] - y_dist["S1_NEU"]
        u_top1 = y_dist["R6_NEG_TOP1"] - y_dist["R6_NEU_TOP1"]
        u_top7 = y_dist["R6_NEG_TOP7"] - y_dist["R6_NEU_TOP7"]
        u_pack = 0.5 * (u_top1 + u_top7)
        u_dilute = u_pack - u_s1
        u_pos = u_top1 - u_top7

        delta_pack_vecs[m_key] = d_pack
        base_seed = seed + m_idx * 100

        acc_contrasts = {
            "H1_Delta_pack": multiway_cgm_paired_inference(d_pack, cluster_dims, n_boot=n_boot, seed=base_seed + 1),
            "H2_Delta_dilute_matched": multiway_cgm_paired_inference(d_dilute, cluster_dims, n_boot=n_boot, seed=base_seed + 2),
            "H3_Delta_pos_TOP1_minus_TOP7": multiway_cgm_paired_inference(d_pos, cluster_dims, n_boot=n_boot, seed=base_seed + 3),
            "S1_NEG_minus_S1_NEU": multiway_cgm_paired_inference(d_s1, cluster_dims, n_boot=n_boot, seed=base_seed + 4),
            "R6_TOP1_NEG_minus_NEU": multiway_cgm_paired_inference(d_top1, cluster_dims, n_boot=n_boot, seed=base_seed + 5),
            "R6_TOP7_NEG_minus_NEU": multiway_cgm_paired_inference(d_top7, cluster_dims, n_boot=n_boot, seed=base_seed + 6),
            "R6_NEU_avg_minus_S1_NEU": multiway_cgm_paired_inference(d_r6_neu_vs_s1, cluster_dims, n_boot=n_boot, seed=base_seed + 7),
        }
        dist_contrasts = {
            "H1_distractor_uptake_pack": multiway_cgm_paired_inference(u_pack, cluster_dims, n_boot=n_boot, seed=base_seed + 21),
            "H2_distractor_uptake_dilute": multiway_cgm_paired_inference(u_dilute, cluster_dims, n_boot=n_boot, seed=base_seed + 22),
            "H3_distractor_uptake_pos": multiway_cgm_paired_inference(u_pos, cluster_dims, n_boot=n_boot, seed=base_seed + 23),
            "S1_distractor_uptake": multiway_cgm_paired_inference(u_s1, cluster_dims, n_boot=n_boot, seed=base_seed + 24),
        }

        # Optional cross-run compatibility diagnostic vs historical P0 (NEU/NEG)
        hist_check = None
        if historical_p0_paths and m_key in historical_p0_paths and historical_p0_paths[m_key].exists():
            p0_by: dict[tuple[str, str], bool] = {}
            for r in read_jsonl(historical_p0_paths[m_key]):
                if str(r["item_id"]) in id_set and str(r["condition"]) in ("NEU", "NEG"):
                    p0_by[(str(r["item_id"]), str(r["condition"]))] = bool(r["is_correct"])
            if all((iid, "NEU") in p0_by and (iid, "NEG") in p0_by for iid in id_order):
                p0_diff = np.array(
                    [float(p0_by[(iid, "NEG")]) - float(p0_by[(iid, "NEU")]) for iid in id_order],
                    dtype=np.float64,
                )
                hist_check = {
                    "P0_NEG_minus_P0_NEU": multiway_cgm_paired_inference(p0_diff, cluster_dims, n_boot=n_boot, seed=base_seed + 41),
                    "wrapper_shift_S1_minus_P0": multiway_cgm_paired_inference(d_s1 - p0_diff, cluster_dims, n_boot=n_boot, seed=base_seed + 42),
                    "H2_hist_pack_minus_P0": multiway_cgm_paired_inference(d_pack - p0_diff, cluster_dims, n_boot=n_boot, seed=base_seed + 43),
                }

        per_model[m_key] = {
            "predictions_sha256": sha256_file(pred_path),
            "backends_seen": sorted(backends),
            "cell_counts": cell_counts,
            "paired_transitions": transitions,
            "accuracy_contrasts": acc_contrasts,
            "designated_distractor_contrasts": dist_contrasts,
            "historical_p0_compatibility": hist_check,
        }

    # Holm-5 adjustment across evaluated models for each primary/auxiliary family
    model_keys = list(per_model.keys())
    for cname, fam_name in [
        ("H1_Delta_pack", "EREAL_H1_HOLM_MODELS"),
        ("H2_Delta_dilute_matched", "EREAL_H2_HOLM_MODELS"),
        ("H3_Delta_pos_TOP1_minus_TOP7", "EREAL_H3_HOLM_MODELS"),
    ]:
        hps = holm_adjust([per_model[mk]["accuracy_contrasts"][cname]["p_float"] for mk in model_keys])
        for mk, hp in zip(model_keys, hps):
            per_model[mk]["accuracy_contrasts"][cname]["holm_p"] = hp
            per_model[mk]["accuracy_contrasts"][cname]["holm_family"] = fam_name

    for mk in model_keys:
        per_model[mk]["outcome_interpretation"] = _classify_dilution_outcome(
            per_model[mk]["accuracy_contrasts"]["H1_Delta_pack"],
            per_model[mk]["accuracy_contrasts"]["H2_Delta_dilute_matched"],
            equiv_bound_pp=equiv_bound_pp,
        )

    # Auxiliary H4: Qwen3.5 similar-A0 configuration split inside real 7-caption pack
    h4_qwen35_split = None
    if "qwen35_27b" in delta_pack_vecs and "qwen35_9b" in delta_pack_vecs:
        h4_vec = delta_pack_vecs["qwen35_27b"] - delta_pack_vecs["qwen35_9b"]
        h4_qwen35_split = multiway_cgm_paired_inference(
            h4_vec, cluster_dims, n_boot=n_boot, seed=seed + 900
        )

    inc_models = list(incomplete_models or [])
    report = {
        "schema": "uarcap_pkg2.ereal_analysis.v1",
        "generated_utc": utcnow(),
        "git_commit_sha": git_commit_sha or resolve_git_sha(),
        "data_authenticity_banner": (
            "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if any_mock else "REAL_GPU_EXPERIMENTAL_ANALYSIS"
        ),
        "is_synthetic_mock": any_mock,
        "manifest_sha256": sha256_file(manifest_path, normalize_lf=True),
        "n_items": n,
        "models_evaluated": model_keys,
        "incomplete_models": inc_models,
        "is_partial_model_set": bool(inc_models) or (len(model_keys) < 5),
        "per_model": per_model,
        "H4_qwen35_27b_minus_9b_pack_split": h4_qwen35_split,
        "scientific_caveats": [
            "TOP1 and TOP7 denote controlled cue insertion slot (position 1 vs 7), NOT retrieval rank.",
            "Real VideoUFO Top-6 captions are unverified natural retrieved captions and are NOT assumed neutral.",
            "Findings pertain to the real-retrieval-pack expansion intervention as a whole; they do NOT separately isolate count, token length, semantic mix, and visual-token distance.",
            "Cross-model comparisons reflect evaluated system configurations (differing in architecture, quantization, and interface), not isolated model scale.",
        ],
    }
    if out_json_path is not None:
        atomic_write_json(out_json_path, report)
    return report
