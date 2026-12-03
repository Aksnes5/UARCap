"""Canonical CPU audit & provenance builder for UARCap v2.0 Narrative Reconstruction.

Fixes all P0/P1 critical issues from the independent review (IR-01 through IR-12) without
running any GPU inference, new models, or new manual annotation:
  - IR-01: Reads real Top-7 captions from E1_RETRIEVAL_TOP20.json (correct=89/600, neg=5/600,
           intersection=1, union=93, clean_subset=507) & computes sensitivity on n=507.
  - IR-02: Reconstructs exact E1 sampling quotas (1,623/2,783 zero-quota items) and anchors
           primary E1 estimand to the fixed observed n=600 cohort.
  - IR-03: Fixes top1_clip clustering (507 distinct clips, 554 query sources) in E1 CGM inference.
  - Sec 3.3: Computes exact matched-600 multi-way CGM inference for all 5 models across:
             R7 - E1_A0, NEG - P0_A0, NEG - P0_NEU, and the formal paired within-model
             regime contrast [(R7 - E1_A0) - (NEG - P0_A0)] with 3-way CGM + Holm-5.
  - IR-04: Recomputes E2 geometry classifier with real non-zero Top-7 caption Jaccard.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

V1_ROOT = Path(r"D:\Antigravity\UARCap_Final_Submission")
V2_ROOT = Path(r"D:\Antigravity\UARCap_V2_Submission")
V4 = V1_ROOT / r"v4_archive\extracted\uarcap_v4_24h_delivery"
RAW = V1_ROOT / r"p0_raw_supplement\extracted\uarcap_p0_raw_supplement"
V3 = Path(r"D:\Antigravity\uarcap_final_handoff\v3_clean_delivery\repo\v3_clean_results\02_PREDICTIONS")

sys.path.insert(0, str(V1_ROOT / "scripts"))
from cgm_stats_lib import holm_adjust, multiway_cgm_mean  # noqa: E402

MODELS = ("qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama")
MODEL_LABELS = {
    "qwen38": "Qwen3.8-27B-FP8",
    "qwen35_27b": "Qwen3.5-27B-FP8",
    "qwen35_9b": "Qwen3.5-9B",
    "mistral": "Mistral-Small-3.2-24B-FP8",
    "videollama": "Video-LLaMA/EVCap-7B",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def is_correct(row: dict[str, Any], item: dict[str, Any]) -> bool:
    return bool(row.get("ok") and row.get("parsed_letter") == item["correct_presented_letter"])


def conf_margin(row: dict[str, Any]) -> float:
    if row.get("margin_top1_top2") is not None:
        return float(row["margin_top1_top2"])
    ll = row["token_logprobs"]
    vals = sorted((float(v["logprob"]) for v in ll[0].values()), reverse=True)
    return vals[0] - vals[1]


def main() -> None:
    (V2_ROOT / "audit").mkdir(parents=True, exist_ok=True)
    p0_manifest_path = RAW / r"04_SOURCE_CODE\VIDHALLUC_CLEAN_MANIFEST.jsonl"
    e1_manifest_path = V4 / r"01_PROTOCOL_MANIFESTS\protocol\E1_MANIFEST.jsonl"
    e1_600_path = V4 / r"01_PROTOCOL_MANIFESTS\protocol\E1_600_MANIFEST.jsonl"
    ret_path = V4 / r"03_E1_REAL_RETRIEVAL\retrieval\E1_RETRIEVAL_TOP20.json"

    p0 = {r["item_id"]: r for r in load_jsonl(p0_manifest_path)}
    e1 = {r["item_id"]: r for r in load_jsonl(e1_manifest_path)}
    frozen_600 = {r["item_id"]: r for r in load_jsonl(e1_600_path)}
    retr = json.loads(ret_path.read_text(encoding="utf-8"))["results"]
    ids = sorted(e1.keys())
    assert len(ids) == 600 and set(ids) == set(retr.keys()) == set(frozen_600.keys())

    # --- IR-02: Sampling quota audit ---
    strict_ids = {i for i, r in p0.items() if r["pos_external_diff_source"]}
    sampling_audit: dict[str, Any] = {}
    quotas: dict[str, dict[str, int]] = {}
    for stratum_name, elig in [("STRICT_DIFF_SOURCE_POS", strict_ids), ("OTHER_MANIFEST", set(p0) - strict_ids)]:
        groups: dict[str, list[str]] = defaultdict(list)
        for i in sorted(elig):
            groups[p0[i]["source_id"]].append(i)
        ns = {src: len(q) for src, q in groups.items()}
        targets = {s: 300.0 * len(q) / len(elig) for s, q in groups.items()}
        q_alloc = {s: int(v) for s, v in targets.items()}
        order = sorted(q_alloc, key=lambda s: (-(targets[s] - q_alloc[s]), s))
        for s in order[: 300 - sum(q_alloc.values())]:
            q_alloc[s] += 1
        sampled = {i for i, r in frozen_600.items() if r["e1_stratum"] == stratum_name}
        reconstructed = {
            i
            for s in sorted(groups)
            for i in random.Random(20261201 ^ int(sha256_str(s)[:16], 16)).sample(sorted(groups[s]), q_alloc[s])
        }
        quotas[stratum_name] = q_alloc
        sampling_audit[stratum_name] = {
            "eligible_items": len(elig),
            "sampled_items": len(sampled),
            "total_sources": len(ns),
            "sampled_sources": len({p0[i]["source_id"] for i in sampled}),
            "zero_quota_sources": sum(v == 0 for v in q_alloc.values()),
            "zero_quota_excluded_items": sum(ns[s] for s, v in q_alloc.items() if v == 0),
            "exact_reconstruction_match": reconstructed == sampled,
        }
    total_excluded = sum(v["zero_quota_excluded_items"] for v in sampling_audit.values())
    sampling_audit["total_manifest_items"] = len(p0)
    sampling_audit["total_zero_quota_excluded_items"] = total_excluded
    sampling_audit["covered_frame_items"] = len(p0) - total_excluded

    # --- IR-01: Real Top-7 caption literal action & provenance audit ---
    top1_clips: list[str] = []
    q_sources: list[str] = []
    e_neg_sources: list[str] = []
    e_neu_sources: list[str] = []
    correct_hit_ids: set[str] = set()
    neg_hit_ids: set[str] = set()
    query_src_hits = 0
    query_clip_hits = 0
    missing_src_hits = 0
    geometry: list[list[float]] = []

    for i in ids:
        r = e1[i]
        p0r = p0[i]
        q_sources.append(r["source_id"])
        e_neg_sources.append(p0r["conditions"]["NEG"]["evidence_source"])
        e_neu_sources.append(p0r["conditions"]["NEU"]["evidence_source"])
        cs = retr[i][:7]
        top1_clips.append(cs[0]["clip_ids"][0])
        caps = [c["caption"].strip() for c in cs]
        ss = [float(c["score"]) for c in cs]
        sw = [set(x.lower().split()) for x in caps]
        js = float(np.mean([len(x & y) / len(x | y) if (x | y) else 0.0 for a, x in enumerate(sw) for y in sw[a + 1 :]]))
        geometry.append([ss[0], float(np.mean(ss[:3])), float(np.mean(ss)), ss[0] - ss[1], ss[0] - ss[-1], js])
        if any(r["source_id"] in c["source_ids"] for c in cs):
            query_src_hits += 1
        if any(r["query_clip"] in c["clip_ids"] for c in cs):
            query_clip_hits += 1
        if any(not c["source_ids"] for c in cs):
            missing_src_hits += 1
        c_act = r["correct_action"].strip().lower()
        n_act = r["negative_action"].strip().lower()
        if any(c_act in c.lower() for c in caps):
            correct_hit_ids.add(i)
        if any(n_act in c.lower() for c in caps):
            neg_hit_ids.add(i)

    inter_ids = correct_hit_ids & neg_hit_ids
    union_ids = correct_hit_ids | neg_hit_ids
    clean_507_ids = [i for i in ids if i not in union_ids]
    literal_audit = {
        "n_queries": len(ids),
        "query_source_id_hits_in_top7": query_src_hits,
        "query_clip_id_hits_in_top7": query_clip_hits,
        "missing_source_id_queries": missing_src_hits,
        "correct_action_literal_hits": len(correct_hit_ids),
        "negative_action_literal_hits": len(neg_hit_ids),
        "intersection_hits": len(inter_ids),
        "intersection_item_ids": sorted(inter_ids),
        "union_hits": len(union_ids),
        "excluded_clean_subset_n": len(clean_507_ids),
        "n_distinct_query_sources": len(set(q_sources)),
        "n_distinct_top1_clips": len(set(top1_clips)),
        "max_top1_clip_reuse": max(Counter(top1_clips).values()),
        "real_top7_caption_jaccard_mean": float(np.mean([g[-1] for g in geometry])),
        "real_top7_caption_jaccard_nonzero": int(sum(g[-1] > 0 for g in geometry)),
    }

    # --- Per-model Same-600 paired E1 & P0 inference + IR-03 + IR-04 ---
    weights_poststrat = [698.0 / 300.0 if i in strict_ids else 2085.0 / 300.0 for i in ids]
    weights_covered = []
    for i in ids:
        gname = "STRICT_DIFF_SOURCE_POS" if i in strict_ids else "OTHER_MANIFEST"
        cnt = sum(p0[t]["source_id"] == e1[i]["source_id"] for t in (strict_ids if i in strict_ids else set(p0) - strict_ids))
        weights_covered.append(cnt / quotas[gname][e1[i]["source_id"]])

    is_dev = np.array([int(sha256_str(src)[:8], 16) % 2 == 0 for src in q_sources])
    geom_arr = np.array(geometry, dtype=float)

    same600_models: dict[str, Any] = {}
    regime_gap_pvals: list[float] = []
    neg_a0_600_pvals: list[float] = []
    neg_neu_600_pvals: list[float] = []

    for m in MODELS:
        e1_rows = {(r["item_id"], r["condition"]): r for r in load_jsonl(V4 / rf"07_PREDICTIONS\e1_{m}\predictions.jsonl")}
        p0_path = (
            V3 / rf"vidhalluc_{'qwen' if m == 'qwen38' else 'videollama'}_clean_full\predictions.jsonl"
            if m in ("qwen38", "videollama")
            else RAW / rf"01_RAW_PREDICTIONS\{m}\formal_predictions.jsonl"
        )
        p0_rows = {(r["item_id"], r["condition"]): r for r in load_jsonl(p0_path)}

        # A0 cross-run audit on identical 600
        a0_choice_diff = sum(p0_rows[i, "A0"]["parsed_letter"] != e1_rows[i, "A0"]["parsed_letter"] for i in ids)
        a0_prompt_sha_match = sum(p0_rows[i, "A0"]["prompt_sha256"] == e1_rows[i, "A0"]["prompt_sha256"] for i in ids)
        a0_frame_meta_match = sum(p0_rows[i, "A0"]["frame_meta"] == e1_rows[i, "A0"]["frame_meta"] for i in ids)

        # Arrays on n=600
        e1_a0 = np.array([1.0 if is_correct(e1_rows[i, "A0"], e1[i]) else 0.0 for i in ids])
        e1_r1 = np.array([1.0 if is_correct(e1_rows[i, "R1"], e1[i]) else 0.0 for i in ids])
        e1_r3 = np.array([1.0 if is_correct(e1_rows[i, "R3"], e1[i]) else 0.0 for i in ids])
        e1_r7 = np.array([1.0 if is_correct(e1_rows[i, "R7"], e1[i]) else 0.0 for i in ids])
        p0_a0 = np.array([1.0 if is_correct(p0_rows[i, "A0"], p0[i]) else 0.0 for i in ids])
        p0_neu = np.array([1.0 if is_correct(p0_rows[i, "NEU"], p0[i]) else 0.0 for i in ids])
        p0_neg = np.array([1.0 if is_correct(p0_rows[i, "NEG"], p0[i]) else 0.0 for i in ids])

        # E1 family (4 contrasts per model) with corrected top1_clip clustering
        dims_e1 = {"source": q_sources, "top1_clip": top1_clips}
        e1_unw_fam = {}
        e1_post_fam = {}
        e1_cov_fam = {}
        for cname, arr_d in [("R1-A0", e1_r1 - e1_a0), ("R3-A0", e1_r3 - e1_a0), ("R7-A0", e1_r7 - e1_a0), ("R7-R1", e1_r7 - e1_r1)]:
            e1_unw_fam[cname] = multiway_cgm_mean(arr_d.tolist(), dims_e1, None, 2000)
            e1_post_fam[cname] = multiway_cgm_mean(arr_d.tolist(), dims_e1, weights_poststrat, 2000)
            e1_cov_fam[cname] = multiway_cgm_mean(arr_d.tolist(), dims_e1, weights_covered, 2000)
        for fam in (e1_unw_fam, e1_post_fam, e1_cov_fam):
            hp = holm_adjust([v["p_float"] for v in fam.values()])
            for v, p in zip(fam.values(), hp):
                v["holm_p_family4"] = p

        # Clean 507 sensitivity (excluding 93 literal action hits)
        idx_507 = [idx for idx, i in enumerate(ids) if i not in union_ids]
        dims_507 = {"source": [q_sources[k] for k in idx_507], "top1_clip": [top1_clips[k] for k in idx_507]}
        r7_a0_507 = multiway_cgm_mean((e1_r7[idx_507] - e1_a0[idx_507]).tolist(), dims_507, None, 2000)

        # Matched 600 P0 contrasts & formal paired regime gap [(R7 - E1_A0) - (NEG - P0_A0)]
        d_neg_a0 = p0_neg - p0_a0
        d_neg_neu = p0_neg - p0_neu
        d_r7_a0 = e1_r7 - e1_a0
        d_regime_gap = d_r7_a0 - d_neg_a0

        st_neg_a0_600 = multiway_cgm_mean(d_neg_a0.tolist(), {"source": q_sources, "E_NEG": e_neg_sources}, None, 2000)
        st_neg_neu_600 = multiway_cgm_mean(d_neg_neu.tolist(), {"source": q_sources, "E_NEG": e_neg_sources, "E_NEU": e_neu_sources}, None, 2000)
        st_regime_gap_600 = multiway_cgm_mean(
            d_regime_gap.tolist(),
            {"source": q_sources, "top1_clip": top1_clips, "E_NEG": e_neg_sources},
            None,
            2000,
        )
        neg_a0_600_pvals.append(st_neg_a0_600["p_float"])
        neg_neu_600_pvals.append(st_neg_neu_600["p_float"])
        regime_gap_pvals.append(st_regime_gap_600["p_float"])

        # Transitions
        def trans(base_arr: np.ndarray, arm_arr: np.ndarray) -> dict[str, Any]:
            rw = int(np.sum((base_arr == 1.0) & (arm_arr == 0.0)))
            wr = int(np.sum((base_arr == 0.0) & (arm_arr == 1.0)))
            return {
                "base_acc": float(np.mean(base_arr)),
                "arm_acc": float(np.mean(arm_arr)),
                "base_correct": int(np.sum(base_arr)),
                "arm_correct": int(np.sum(arm_arr)),
                "right_to_wrong": rw,
                "wrong_to_right": wr,
                "net_pp": float((np.mean(arm_arr) - np.mean(base_arr)) * 100.0),
            }

        # IR-04: E2 real caption Jaccard geometry fix
        base_b = e1_a0 == 1.0
        r7_b = e1_r7 == 1.0
        changed = np.array([e1_rows[i, "A0"]["parsed_letter"] != e1_rows[i, "R7"]["parsed_letter"] for i in ids])
        neg_conf = np.array([-conf_margin(e1_rows[i, "A0"]) for i in ids])
        e2_fix = {}
        for tname, y in [("correct_to_wrong", base_b & ~r7_b), ("wrong_to_correct", ~base_b & r7_b), ("any_change", changed)]:
            entry: dict[str, Any] = {"n_dev_pos": int(y[is_dev].sum()), "n_test_pos": int(y[~is_dev].sum())}
            for label, X in [("real_geom_6feat", geom_arr), ("old_5feat_no_jaccard", geom_arr[:, :-1])]:
                if entry["n_dev_pos"] >= 2 and entry["n_test_pos"] >= 1 and entry["n_test_pos"] < int((~is_dev).sum()):
                    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
                    clf.fit(X[is_dev], y[is_dev])
                    probs = clf.predict_proba(X[~is_dev])[:, 1]
                    entry[label] = {
                        "auroc": float(roc_auc_score(y[~is_dev], probs)),
                        "auprc": float(average_precision_score(y[~is_dev], probs)),
                    }
                else:
                    entry[label] = None
            if entry["n_test_pos"] >= 1 and entry["n_test_pos"] < int((~is_dev).sum()):
                entry["pre_conf_test"] = {
                    "auroc": float(roc_auc_score(y[~is_dev], neg_conf[~is_dev])),
                    "auprc": float(average_precision_score(y[~is_dev], neg_conf[~is_dev])),
                }
            else:
                entry["pre_conf_test"] = None
            e2_fix[tname] = entry

        same600_models[m] = {
            "label": MODEL_LABELS[m],
            "cross_run_A0_audit": {
                "prompt_sha_matches": a0_prompt_sha_match,
                "frame_meta_matches": a0_frame_meta_match,
                "choice_differences": a0_choice_diff,
            },
            "accuracies_600": {
                "E1_A0": float(np.mean(e1_a0)),
                "E1_R1": float(np.mean(e1_r1)),
                "E1_R3": float(np.mean(e1_r3)),
                "E1_R7": float(np.mean(e1_r7)),
                "P0_A0": float(np.mean(p0_a0)),
                "P0_NEU": float(np.mean(p0_neu)),
                "P0_NEG": float(np.mean(p0_neg)),
            },
            "transitions_600": {
                "R7_vs_E1_A0": trans(e1_a0, e1_r7),
                "NEG_vs_P0_A0": trans(p0_a0, p0_neg),
                "NEU_vs_P0_A0": trans(p0_a0, p0_neu),
                "NEG_vs_P0_NEU": trans(p0_neu, p0_neg),
            },
            "e1_unweighted_family4": e1_unw_fam,
            "e1_poststratified_R7_A0": e1_post_fam["R7-A0"],
            "e1_nonzero_quota_R7_A0": e1_cov_fam["R7-A0"],
            "e1_exclude_literal_507_R7_A0": r7_a0_507,
            "p0_matched600_NEG_minus_A0": st_neg_a0_600,
            "p0_matched600_NEG_minus_NEU": st_neg_neu_600,
            "paired_regime_gap_R7_minus_NEG": st_regime_gap_600,
            "e2_real_geometry_fix": e2_fix,
        }

    # Add Holm-5 across models for matched-600 P0 NEG-A0, NEG-NEU, and paired regime gap
    h_neg_a0 = holm_adjust(neg_a0_600_pvals)
    h_neg_neu = holm_adjust(neg_neu_600_pvals)
    h_gap = holm_adjust(regime_gap_pvals)
    for m, p1, p2, p3 in zip(MODELS, h_neg_a0, h_neg_neu, h_gap):
        same600_models[m]["p0_matched600_NEG_minus_A0"]["holm_p_models5"] = p1
        same600_models[m]["p0_matched600_NEG_minus_NEU"]["holm_p_models5"] = p2
        same600_models[m]["paired_regime_gap_R7_minus_NEG"]["holm_p_models5"] = p3

    # Embed verified upstream v1.1 provenance for full traceability
    v1_prov = json.loads((V1_ROOT / r"audit\FINAL_PAPER_NUMBER_PROVENANCE.json").read_text(encoding="utf-8"))
    v2_prov = {
        "schema": "uarcap_v2_narrative_reconstruction.canonical_provenance.v1",
        "base_v1_1_commit": "0d90679a13d9c6cbf2ce3db964aaa63e7f55dafd",
        "manifest_sha256": {
            "p0_clean_manifest": sha256_file(p0_manifest_path),
            "e1_manifest": sha256_file(e1_manifest_path),
            "e1_raw_retrieval_top20": sha256_file(ret_path),
        },
        "ir01_literal_action_audit": literal_audit,
        "ir02_sampling_quota_audit": sampling_audit,
        "same600_five_model_matched_comparison": same600_models,
        "upstream_verified_v08_captioning": v1_prov["part1_v08_natural_retrieval_and_budget"],
        "upstream_verified_carebench": v1_prov["part2_carebench_cross_system_and_granularity"],
        "upstream_verified_p0_62341_raw": v1_prov["part3b_p0_62341_raw_independent_recomputation"],
        "upstream_verified_n4_interface": v1_prov["part5_n4_interface_control"],
        "upstream_verified_n5_permutation": v1_prov["part6_n5_option_position_permutation"],
        "upstream_verified_n2_mixed": v1_prov["part8_n2_multi_evidence_competition"],
        "upstream_verified_e3_visual_first": v1_prov["part7_e3_visual_first_mitigation"],
        "upstream_verified_e4_routing": v1_prov["part10_e4_adaptive_budget_fixed_grid"],
        "strict_prohibitions_v2": [
            "0/600 exact action substring match claim (overturned by IR-01: actual 89/600 correct, 5/600 neg)",
            "full-2783 probability-sample Horvitz-Thompson population claim for E1 (overturned by IR-02: 1,623/2,783 zero quota)",
            "claiming captioning k=7 degradation mechanism is proved by VidHalluc NEG",
            "claiming first discovery of video text conflict or baseline-vs-robustness dissociation (VisualTrust arXiv:2610.21159)",
            "legacy leaked VidHalluc numbers (98.63%, 81.57%, 46.39%) and pre-repair val497 (50.05, 53.14)",
            "leaky server E2 AUROCs (0.9856, 0.9953, 0.9948, 0.9735, 0.9938, 0.9483)",
            "float64 p = 0 underflow",
        ],
    }

    out_path = V2_ROOT / r"audit\V2_CANONICAL_PROVENANCE.json"
    out_path.write_text(json.dumps(v2_prov, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console verification table
    print("=== IR-01 LITERAL AUDIT ===")
    print(json.dumps(literal_audit, indent=2))
    print("\n=== IR-02 SAMPLING AUDIT ===")
    print(json.dumps(sampling_audit, indent=2))
    print("\n=== SAME-600 FIVE-MODEL PAIRED SUMMARY ===")
    for m in MODELS:
        sm = same600_models[m]
        r7 = sm["e1_unweighted_family4"]["R7-A0"]
        neg = sm["p0_matched600_NEG_minus_A0"]
        neu = sm["p0_matched600_NEG_minus_NEU"]
        gap = sm["paired_regime_gap_R7_minus_NEG"]
        s507 = sm["e1_exclude_literal_507_R7_A0"]
        print(
            f"{m:10s} | R7-A0={r7['estimate']*100:+6.2f} (H4={r7['holm_p_family4']:.4g}) "
            f"| NEG-A0={neg['estimate']*100:+6.2f} (H5={neg['holm_p_models5']:.4g}) "
            f"| NEG-NEU={neu['estimate']*100:+6.2f} "
            f"| GAP(R7-NEG)={gap['estimate']*100:+6.2f} CI={[round(x*100,2) for x in gap['ci95_cluster_bootstrap_envelope']]} (H5={gap['holm_p_models5']:.4g}) "
            f"| 507={s507['estimate']*100:+6.2f}"
        )


if __name__ == "__main__":
    main()
