"""Formal pre-registered statistical analyzer for G1-2x2 (MSR-VTT test2690 channel decoupling).

2x2 Factorial Design (text_topn in {1, 7} x visual_topn in {1, 7}):
  - T1V1: Reused frozen A1 (text_topn=1, visual_topn=1)
  - T7V1: New formal run   (text_topn=7, visual_topn=1)
  - T1V7: New formal run   (text_topn=1, visual_topn=7)
  - T7V7: Reused frozen A7 (text_topn=7, visual_topn=7)

Pre-registered primary family (Holm-5 on held-out test2690, n=2,690, 2,004 YouTube source clusters):
  1. Text main effect:   Delta_text = 0.5 * [(T7V1 - T1V1) + (T7V7 - T1V7)]
  2. Visual main effect: Delta_vis  = 0.5 * [(T1V7 - T1V1) + (T7V7 - T7V1)]
  3. Interaction:        Delta_int  = (T7V7 - T7V1) - (T1V7 - T1V1)
  4. Text simple @ V1:   T7V1 - T1V1
  5. Text simple @ V7:   T7V7 - T1V7

Plus auxiliary simple visual contrasts (T1V7 - T1V1, T7V7 - T7V1), diagonal check (T7V7 - T1V1),
exact caption-string-change vs CIDEr-change decomposition, and explicit historical-reuse caveats.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import atomic_write_json, resolve_git_sha, sha256_file, utcnow
from .stats_common import holm_adjust, multiway_cgm_paired_inference

G1_ARMS: tuple[str, ...] = ("T1V1", "T7V1", "T1V7", "T7V7")
FROZEN_TEST2690_N = 2690
FROZEN_TEST2690_CLUSTERS = 2004
FROZEN_HISTORICAL_CIDER_MEANS: dict[str, float] = {
    "T1V1": 71.2085,
    "T7V7": 68.2740,
}


def _norm_caption(s: str) -> str:
    return " ".join(str(s or "").strip().lower().split())


def load_evcap_caption_records(path: Path) -> list[dict[str, Any]]:
    """Load EVCap generated_captions.json from either a plain JSON file or a bn_v06 zip."""
    p = Path(path)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            names = [n for n in zf.namelist() if n.endswith("generated_captions.json")]
            if not names:
                raise FileNotFoundError(f"No *generated_captions.json inside {p}")
            return json.loads(zf.read(names[0]).decode("utf-8"))
    return json.loads(p.read_text(encoding="utf-8"))


def compute_official_ptb_cider_per_video(
    records: list[dict[str, Any]],
    *,
    allow_mock_fallback: bool = False,
) -> dict[str, float]:
    """Compute per-video official pycocoevalcap PTB CIDEr (x100).

    On BN Linux server (formal runs, `allow_mock_fallback=False`), strictly requires
    official Stanford PTBTokenizer + pycocoevalcap Cider.
    On CPU mock dry-runs (`allow_mock_fallback=True`, stamped CPU_MOCK_SYNTHETIC_NOT_FORMAL),
    uses a deterministic whitespace unigram-overlap synthetic proxy without spawning Java.
    """
    if allow_mock_fallback:
        out: dict[str, float] = {}
        for r in records:
            pred_w = set(_norm_caption(r["prediction"]).split())
            ref_sets = [set(_norm_caption(c).split()) for c in r.get("captions", [])]
            best = 0.0
            for rs in ref_sets:
                if pred_w or rs:
                    best = max(best, len(pred_w & rs) / max(1, len(pred_w | rs)))
            out[str(r["image_name"])] = round(100.0 * best, 4)
        return out

    try:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

        gts = {
            str(r["image_name"]): [{"caption": str(c)} for c in r["captions"]]
            for r in records
        }
        res = {
            str(r["image_name"]): [{"caption": str(r["prediction"]).strip()}]
            for r in records
        }
        tok = PTBTokenizer()
        gts_tok = tok.tokenize(gts)
        res_tok = tok.tokenize(res)
        scorer = Cider()
        _mean, scores = scorer.compute_score(gts_tok, res_tok)
        keys = list(gts_tok.keys())
        return {k: float(100.0 * s) for k, s in zip(keys, scores)}
    except Exception as exc:
        raise RuntimeError(
            "Official pycocoevalcap PTBTokenizer + Cider required for formal G1 evaluation."
        ) from exc


def _classify_g1_outcome(
    text_res: dict[str, Any],
    vis_res: dict[str, Any],
    int_res: dict[str, Any],
    equiv_bound: float = 0.75,
) -> dict[str, str]:
    t_sig = text_res["holm_p"] < 0.05
    v_sig = vis_res["holm_p"] < 0.05
    i_sig = int_res["holm_p"] < 0.05
    v_lo, v_hi = vis_res["ci95_boot_envelope"]
    v_bounded = (v_lo >= -equiv_bound) and (v_hi <= equiv_bound)

    if t_sig and (not v_sig) and (not i_sig) and v_bounded:
        return {
            "classification": "TEXT_CHANNEL_DOMINANT_VISUAL_BOUNDED_NULL",
            "note": (
                f"Text main effect is Holm-significant ({text_res['estimate']:+.2f} CIDEr), "
                f"while visual main effect ({vis_res['estimate']:+.2f}) is bounded within +/-{equiv_bound} CIDEr "
                "with no Holm-significant interaction."
            ),
        }
    if t_sig and v_sig:
        return {
            "classification": "BOTH_TEXT_AND_VISUAL_CHANNELS_ACTIVE",
            "note": "Both text and visual budget main effects are Holm-significant; inspect signs and interaction.",
        }
    if (not t_sig) and v_sig:
        return {
            "classification": "VISUAL_CHANNEL_DOMINANT",
            "note": "Visual budget main effect is Holm-significant while text main effect is not.",
        }
    return {
        "classification": "MIXED_OR_INCONCLUSIVE_CHANNEL_DECOMPOSITION",
        "note": "Channel main effects or interaction do not satisfy clean dominance or bounded equivalence; report all estimates and intervals faithfully.",
    }


def analyze_g1_2x2(
    *,
    arm_paths: dict[str, Path],
    excluded_dev_ids: set[str],
    source_cluster_map: dict[str, str],
    out_json_path: Path | None = None,
    n_boot: int = 2000,
    seed: int = 20261204,
    is_synthetic_mock: bool = False,
    git_commit_sha: str | None = None,
    expected_n_videos: int | None = FROZEN_TEST2690_N,
    expected_n_clusters: int | None = FROZEN_TEST2690_CLUSTERS,
    expected_historical_means: dict[str, float] | None = None,
    historical_mean_tol: float = 0.05,
) -> dict[str, Any]:
    """Run formal pre-registered 2x2 factorial analysis on held-out test2690.

    In formal mode (`is_synthetic_mock=False`), strictly enforces:
      1. Zero duplicate IDs per arm and identical query sets across all 4 arms (no silent shrinkage).
      2. Exact held-out cohort size (`expected_n_videos`, default 2,690).
      3. Identical reference caption lists across all 4 arms for every video.
      4. Complete YouTube source cluster mapping (no silent per-video fallback) with exact
         `expected_n_clusters` (default 2,004).
      5. Official PTB CIDEr reproduction of frozen historical A1 (`71.2085`) and A7 (`68.2740`)
         within `historical_mean_tol` (+/-0.05 CIDEr).
    """
    for arm in G1_ARMS:
        if arm not in arm_paths:
            raise ValueError(f"Missing arm path for {arm}")

    strict_formal = not is_synthetic_mock
    raw_by_arm: dict[str, list[dict[str, Any]]] = {}
    cap_by_arm: dict[str, dict[str, str]] = {}
    refs_by_arm: dict[str, dict[str, list[str]]] = {}
    cider_by_arm: dict[str, dict[str, float]] = {}

    for arm in G1_ARMS:
        recs_all = load_evcap_caption_records(arm_paths[arm])
        recs = [r for r in recs_all if Path(str(r["image_name"])).stem not in excluded_dev_ids]
        raw_by_arm[arm] = recs
        cap_map: dict[str, str] = {}
        ref_map: dict[str, list[str]] = {}
        for r in recs:
            q = str(r["image_name"])
            if strict_formal and q in cap_map:
                raise ValueError(f"G1_DUPLICATE_QUERY_ID: arm={arm} duplicate image_name={q}")
            cap_map[q] = _norm_caption(r["prediction"])
            ref_map[q] = [_norm_caption(c) for c in r.get("captions", [])]
        cap_by_arm[arm] = cap_map
        refs_by_arm[arm] = ref_map
        cider_by_arm[arm] = compute_official_ptb_cider_per_video(
            recs, allow_mock_fallback=is_synthetic_mock
        )

    arm_key_sets = {arm: set(cap_by_arm[arm].keys()) for arm in G1_ARMS}
    base_keys = arm_key_sets["T1V1"]

    if strict_formal:
        for arm in G1_ARMS[1:]:
            if arm_key_sets[arm] != base_keys:
                only_base = len(base_keys - arm_key_sets[arm])
                only_arm = len(arm_key_sets[arm] - base_keys)
                raise ValueError(
                    f"G1_SAMPLE_IDENTITY_MISMATCH: arm {arm} query set differs from T1V1 "
                    f"(missing_vs_T1V1={only_base}, extra_vs_T1V1={only_arm}); silent intersection is forbidden."
                )
        common_queries = sorted(base_keys)
        if expected_n_videos is not None and len(common_queries) != expected_n_videos:
            raise ValueError(
                f"G1_COHORT_SIZE_MISMATCH: got {len(common_queries)} held-out videos, "
                f"expected exact {expected_n_videos} (test2690)."
            )
        # Verify identical reference captions across all 4 arms for every video
        ref_mismatches = 0
        first_mismatch: str | None = None
        for q in common_queries:
            base_refs = refs_by_arm["T1V1"][q]
            for arm in G1_ARMS[1:]:
                if refs_by_arm[arm][q] != base_refs:
                    ref_mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = f"{q} ({arm} vs T1V1)"
        if ref_mismatches > 0:
            raise ValueError(
                f"G1_REFERENCE_CAPTION_MISMATCH: {ref_mismatches} arm/video reference mismatches "
                f"(first: {first_mismatch})."
            )
    else:
        common_queries = sorted(
            arm_key_sets["T1V1"] & arm_key_sets["T7V1"] & arm_key_sets["T1V7"] & arm_key_sets["T7V7"]
        )
        if not common_queries:
            raise ValueError("Zero overlapping queries across T1V1/T7V1/T1V7/T7V7")

    n = len(common_queries)
    if strict_formal:
        unmapped = [q for q in common_queries if Path(q).stem not in source_cluster_map or not str(source_cluster_map[Path(q).stem]).strip()]
        if unmapped:
            raise ValueError(
                f"G1_CLUSTER_MAP_INCOMPLETE: {len(unmapped)}/{n} videos missing YouTube source cluster mapping "
                f"(e.g. {unmapped[0]}); silent per-video fallback is forbidden."
            )
        clusters = [str(source_cluster_map[Path(q).stem]).strip() for q in common_queries]
        n_unique_clusters = len(set(clusters))
        if expected_n_clusters is not None and n_unique_clusters != expected_n_clusters:
            raise ValueError(
                f"G1_CLUSTER_COUNT_MISMATCH: got {n_unique_clusters} unique YouTube clusters, "
                f"expected exact {expected_n_clusters}."
            )
    else:
        clusters = [source_cluster_map.get(Path(q).stem, Path(q).stem) for q in common_queries]
    cluster_dims = {"youtube_source": clusters}

    y = {
        arm: np.array([cider_by_arm[arm][q] for q in common_queries], dtype=np.float64)
        for arm in G1_ARMS
    }

    # Historical PTB CIDEr reproduction verification on frozen A1 (T1V1) and A7 (T7V7)
    hist_targets = (
        FROZEN_HISTORICAL_CIDER_MEANS
        if (strict_formal and expected_historical_means is None)
        else (expected_historical_means or {})
    )
    hist_repro_check: dict[str, Any] = {"checked": bool(hist_targets), "tolerance_cider": historical_mean_tol, "arms": {}, "ok": True}
    for arm, exp_val in hist_targets.items():
        obs_val = float(np.mean(y[arm]))
        abs_diff = abs(obs_val - float(exp_val))
        ok_arm = abs_diff <= historical_mean_tol
        hist_repro_check["arms"][arm] = {
            "expected_historical_cider": float(exp_val),
            "observed_cider": round(obs_val, 4),
            "abs_diff": round(abs_diff, 4),
            "ok": ok_arm,
        }
        if not ok_arm:
            hist_repro_check["ok"] = False
    if strict_formal and not hist_repro_check["ok"]:
        raise ValueError(
            f"G1_HISTORICAL_CIDER_REPRODUCTION_FAILED: PTB CIDEr did not reproduce frozen A1/A7 within "
            f"+/-{historical_mean_tol}: {hist_repro_check['arms']}"
        )

    contrast_vecs: dict[str, np.ndarray] = {
        "text_main_effect": 0.5 * ((y["T7V1"] - y["T1V1"]) + (y["T7V7"] - y["T1V7"])),
        "visual_main_effect": 0.5 * ((y["T1V7"] - y["T1V1"]) + (y["T7V7"] - y["T7V1"])),
        "interaction_text_x_visual": (y["T7V7"] - y["T7V1"]) - (y["T1V7"] - y["T1V1"]),
        "text_simple_at_V1_T7V1_minus_T1V1": y["T7V1"] - y["T1V1"],
        "text_simple_at_V7_T7V7_minus_T1V7": y["T7V7"] - y["T1V7"],
        "visual_simple_at_T1_T1V7_minus_T1V1": y["T1V7"] - y["T1V1"],
        "visual_simple_at_T7_T7V7_minus_T7V1": y["T7V7"] - y["T7V1"],
        "diagonal_T7V7_minus_T1V1": y["T7V7"] - y["T1V1"],
    }

    primary_family = [
        "text_main_effect",
        "visual_main_effect",
        "interaction_text_x_visual",
        "text_simple_at_V1_T7V1_minus_T1V1",
        "text_simple_at_V7_T7V7_minus_T1V7",
    ]

    results: dict[str, dict[str, Any]] = {}
    for idx, (cname, vec) in enumerate(contrast_vecs.items()):
        results[cname] = multiway_cgm_paired_inference(
            vec,
            cluster_dims,
            scale_mult=1.0,
            unit_label="PTB CIDEr (x100)",
            n_boot=n_boot,
            seed=seed + idx,
        )

    holm_ps = holm_adjust([results[k]["p_float"] for k in primary_family])
    for k, hp in zip(primary_family, holm_ps):
        results[k]["holm_p"] = hp
        results[k]["holm_family"] = "G1_PRIMARY_HOLM5"

    # Strict paired caption-string-change vs CIDEr-change decomposition for every pairwise edge
    edge_breakdowns = {}
    for edge_name, a, b in [
        ("T7V1_vs_T1V1", "T7V1", "T1V1"),
        ("T7V7_vs_T1V7", "T7V7", "T1V7"),
        ("T1V7_vs_T1V1", "T1V7", "T1V1"),
        ("T7V7_vs_T7V1", "T7V7", "T7V1"),
        ("T7V7_vs_T1V1", "T7V7", "T1V1"),
    ]:
        diffs = y[a] - y[b]
        str_chg = sum(1 for q in common_queries if cap_by_arm[a][q] != cap_by_arm[b][q])
        cid_imp = int(np.sum(diffs > 1e-9))
        cid_deg = int(np.sum(diffs < -1e-9))
        cid_tie = int(n - cid_imp - cid_deg)
        str_chg_tie = sum(
            1
            for i, q in enumerate(common_queries)
            if cap_by_arm[a][q] != cap_by_arm[b][q] and abs(float(diffs[i])) <= 1e-9
        )
        edge_breakdowns[edge_name] = {
            "n_videos": n,
            "mean_diff_cider": round(float(np.mean(diffs)), 4),
            "caption_str_changed_n": str_chg,
            "caption_str_changed_pct": round(100.0 * str_chg / n, 2),
            "cider_changed_n": cid_imp + cid_deg,
            "cider_improved_n": cid_imp,
            "cider_degraded_n": cid_deg,
            "cider_tied_n": cid_tie,
            "caption_str_changed_with_cider_tie_n": str_chg_tie,
        }

    report = {
        "schema": "uarcap_pkg2.g1_2x2_analysis.v1",
        "generated_utc": utcnow(),
        "git_commit_sha": git_commit_sha or resolve_git_sha(),
        "data_authenticity_banner": (
            "CPU_MOCK_SYNTHETIC_NOT_FORMAL" if is_synthetic_mock else "REAL_GPU_EXPERIMENTAL_ANALYSIS"
        ),
        "is_synthetic_mock": is_synthetic_mock,
        "cohort_note": (
            "MSR-VTT held-out test2690 (dev300 excluded). test2690 was previously used in historical "
            "A0/A1/A7/B3/B7 evaluations and is NOT claimed as an untouched independent test set."
        ),
        "n_videos": n,
        "n_source_clusters": len(set(clusters)),
        "arm_means_cider": {arm: round(float(np.mean(y[arm])), 4) for arm in G1_ARMS},
        "historical_reproduction_check": hist_repro_check,
        "arm_input_sha256": {arm: sha256_file(arm_paths[arm]) for arm in G1_ARMS},
        "primary_family_holm5": primary_family,
        "contrasts": results,
        "paired_string_vs_cider_breakdowns": edge_breakdowns,
        "outcome_interpretation": _classify_g1_outcome(
            results["text_main_effect"],
            results["visual_main_effect"],
            results["interaction_text_x_visual"],
        ),
    }
    if out_json_path is not None:
        atomic_write_json(out_json_path, report)
    return report
