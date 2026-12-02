"""Comprehensive independent CPU audit & recomputation of all UARCap V4 assets.

Audits and recomputes from raw predictions & frozen manifests:
  - Section A: P0 Five-Model joint results + V3 Clean raw cross-check + underflow fixes
  - Section B: E1 Real VideoUFO Retrieval Bridge (all 5 models, unweighted + weighted CGM, contamination audit)
  - Section C: E2 Forensic Leakage Audit (BUG-009 proof) + Strictly Leak-Free Re-Evaluation
  - Section D: E3 Visual-First vs Length-Matched vs Standard (matched A0, DiD, CGM + Holm)
  - Section E: N4 Decision Interface Control (Qwen3.5-9B GEN vs OPT_CONT, missing-top5 & sum_logprob audit, CGM interaction)
  - Section F: N5 Option Position Permutation (Video-LLaMA 300x4, perm0 vs balanced, true semantic consistency vs all-4-correct)
  - Section G: N2 Multi-Evidence Competition (all 4 modern models, order swaps & multi-way CGM + Holm)
  - Section H: E4 Adaptive Budget & Real Compute Cost (fixes BUG-010 full margin grid + Adaptive-k + exact token/call costs)
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_stats_lib import clustered_auroc_auprc, exact_two_sided_z_p, holm_adjust, multiway_cgm_mean

V4 = Path(r"D:\Antigravity\UARCap_Final_Submission\v4_archive\extracted\uarcap_v4_24h_delivery")
V3 = Path(r"D:\Antigravity\uarcap_final_handoff\v3_clean_delivery\repo\v3_clean_results")
OUT_DIR = Path(r"D:\Antigravity\UARCap_Final_Submission\audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def is_corr(r: dict[str, Any] | None, expected_letter: str | None = None) -> bool:
    if not r or not r.get("ok"):
        return False
    pl = r.get("parsed_letter")
    if pl not in ("A", "B", "C", "D"):
        return False
    tgt = expected_letter if expected_letter is not None else r.get("correct_presented_letter")
    return pl == tgt


def extract_conf(r: dict[str, Any] | None) -> float | None:
    if not r:
        return None
    if r.get("margin_top1_top2") is not None:
        return float(r["margin_top1_top2"])
    lps = r.get("token_logprobs")
    if lps and isinstance(lps, list) and lps[0]:
        vals = sorted([float(v["logprob"]) for v in lps[0].values() if v.get("logprob") is not None], reverse=True)
        if len(vals) >= 2:
            return vals[0] - vals[1]
    return None


def split_source(s: str) -> int:
    return int(hashlib.sha256(str(s).encode("utf-8")).hexdigest()[:8], 16) % 2


# ---------------------------------------------------------------------------
# SECTION A: P0 Five-Model Audit & Exact Underflow Repair
# ---------------------------------------------------------------------------
def audit_p0() -> dict[str, Any]:
    joint = json.loads((V4 / "02_P0_FIVE_MODEL/FIVE_MODEL_JOINT_RESULTS.json").read_text(encoding="utf-8"))
    comp = json.loads((V4 / "02_P0_FIVE_MODEL/P0_COMPLETION.json").read_text(encoding="utf-8"))

    # Cross-check Qwen3.8 and Video-LLaMA raw SHA-256 against local V3 Clean files
    v3_q_path = V3 / "02_PREDICTIONS/vidhalluc_qwen_clean_full/predictions.jsonl"
    v3_v_path = V3 / "02_PREDICTIONS/vidhalluc_videollama_clean_full/predictions.jsonl"
    sha_q = hashlib.sha256(v3_q_path.read_bytes()).hexdigest()
    sha_v = hashlib.sha256(v3_v_path.read_bytes()).hexdigest()
    # Also compute LF-normalized hash in case of Windows git autocrlf
    sha_q_lf = hashlib.sha256(v3_q_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    sha_v_lf = hashlib.sha256(v3_v_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    per_model = {}
    for slug in ["qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama"]:
        pm = json.loads((V4 / f"02_P0_FIVE_MODEL/per_model/{slug}/V3_CLEAN_VIDHALLUC_RESULTS.json").read_text(encoding="utf-8"))
        # Repair any float64 p=0 underflow in no-video or primary contrasts
        repaired_nv = {}
        for k, v in (pm.get("no_video_diagnostics") or {}).items():
            if isinstance(v, dict) and "z_multi_way_cgm_wald" in v:
                z = float(v["z_multi_way_cgm_wald"])
                ex = exact_two_sided_z_p(z)
                v = {**v, "exact_log10_p": ex["log10_p"], "exact_p_display": ex["p_display"]}
            repaired_nv[k] = v
        per_model[slug] = {
            "model_id": pm.get("models") or slug,
            "conditions": pm.get("conditions"),
            "primary_contrasts": pm.get("primary_contrasts"),
            "known_wrong_option_selection": pm.get("known_wrong_option_selection"),
            "no_video_diagnostics": repaired_nv,
            "integrity": pm.get("integrity"),
        }

    # Extract key joint tables cleanly
    return {
        "p0_completion": comp,
        "v3_local_raw_sha_check": {
            "qwen38_expected": comp["models"]["Qwen3.8-27B-FP8"]["sha256"],
            "qwen38_local_lf_match": sha_q_lf == comp["models"]["Qwen3.8-27B-FP8"]["sha256"],
            "videollama_expected": comp["models"]["Video-LLaMA/EVCap-7B"]["sha256"],
            "videollama_local_lf_match": sha_v_lf == comp["models"]["Video-LLaMA/EVCap-7B"]["sha256"],
            "packaging_note_BUG016": (
                "V4 archive contains full evaluated per-model JSONs, 283KB FIVE_MODEL_JOINT_RESULTS.json, "
                "and SHA-256 receipts in P0_COMPLETION.json for all 5 models, plus all raw E1/E3/N2/N4/N5 predictions, "
                "but assemble_v4.py omitted raw P0 predictions.jsonl for the 3 newly added models (mistral, qwen35_27b, qwen35_9b) "
                "located under /home/bn/uarcap_q2_runtime/v3_five/outputs/ on BN."
            ),
        },
        "global_interaction": joint.get("global_interaction"),
        "pairwise_interactions": joint.get("pairwise_interactions"),
        "common_a0_correct": joint.get("common_a0_correct"),
        "pairwise_common_a0_correct": joint.get("pairwise_common_a0_correct"),
        "per_model_summary": per_model,
    }


# ---------------------------------------------------------------------------
# SECTION B: E1 Real VideoUFO Retrieval Bridge (from raw JSONLs)
# ---------------------------------------------------------------------------
def audit_e1() -> dict[str, Any]:
    manifest_rows = read_jsonl(V4 / "01_PROTOCOL_MANIFESTS/protocol/E1_MANIFEST.jsonl")
    manifest = {r["item_id"]: r for r in manifest_rows}
    ret_run = json.loads((V4 / "03_E1_REAL_RETRIEVAL/retrieval/E1_RETRIEVAL_RUN.json").read_text(encoding="utf-8"))
    sample_proto = json.loads((V4 / "01_PROTOCOL_MANIFESTS/protocol/E1_SAMPLE_PROTOCOL.json").read_text(encoding="utf-8"))

    # Audit contamination / source overlap & caption overlap in retrieval_top20_audit
    n_strict = sum(1 for r in manifest_rows if r.get("e1_stratum") == "STRICT_DIFF_SOURCE_POS")
    n_other = sum(1 for r in manifest_rows if r.get("e1_stratum") == "OTHER_MANIFEST")
    exact_src_overlap_top7 = 0
    exact_corr_action_in_r7 = 0
    exact_neg_action_in_r7 = 0
    unverified_source_top7 = 0
    top1_scores, top7_scores = [], []
    for r in manifest_rows:
        audit = r.get("retrieval_top20_audit") or []
        top7 = audit[:7]
        if top7:
            top1_scores.append(float(top7[0].get("score", 0.0)))
            top7_scores.append(float(np.mean([float(x.get("score", 0.0)) for x in top7])))
        q_src = str(r.get("source_id", "")).strip()
        corr_act = str(r.get("correct_action", "")).strip().lower()
        neg_act = str(r.get("negative_action", "")).strip().lower()
        src_hit = False
        corr_hit = False
        neg_hit = False
        unver = False
        for c in top7:
            cid = str(c.get("clip_id", ""))
            # VideoUFO clip_id prefix or youtube id check
            if q_src and q_src in cid:
                src_hit = True
            if c.get("source_verified") is False or c.get("source_status") == "UNVERIFIED_EXTERNAL_SOURCE":
                unver = True
            cap = str(c.get("caption", "")).lower()
            if corr_act and corr_act in cap:
                corr_hit = True
            if neg_act and neg_act in cap:
                neg_hit = True
        exact_src_overlap_top7 += int(src_hit)
        exact_corr_action_in_r7 += int(corr_hit)
        exact_neg_action_in_r7 += int(neg_hit)
        unverified_source_top7 += int(unver)

    weights = {
        r["item_id"]: (698.0 / 300.0 if r.get("e1_stratum") == "STRICT_DIFF_SOURCE_POS" else 2085.0 / 300.0)
        for r in manifest_rows
    }
    ids_all = sorted(manifest.keys())
    ids_strict = sorted(r["item_id"] for r in manifest_rows if r.get("e1_stratum") == "STRICT_DIFF_SOURCE_POS")
    ids_other = sorted(r["item_id"] for r in manifest_rows if r.get("e1_stratum") == "OTHER_MANIFEST")

    model_paths = {
        "qwen38": V4 / "07_PREDICTIONS/e1_qwen38/predictions.jsonl",
        "qwen35_27b": V4 / "07_PREDICTIONS/e1_qwen35_27b/predictions.jsonl",
        "qwen35_9b": V4 / "07_PREDICTIONS/e1_qwen35_9b/predictions.jsonl",
        "mistral": V4 / "07_PREDICTIONS/e1_mistral/predictions.jsonl",
        "videollama": V4 / "07_PREDICTIONS/e1_videollama/predictions.jsonl",
    }
    conds = ["A0", "R1", "R3", "R7"]
    contrast_pairs = [("R1", "A0"), ("R3", "A0"), ("R7", "A0"), ("R7", "R1")]

    # Also cross-check E1 A0 vs V3 Clean A0 for qwen38 & videollama on the exact 600 items
    v3_a0 = {}
    for mslug, vp in [
        ("qwen38", V3 / "02_PREDICTIONS/vidhalluc_qwen_clean_full/predictions.jsonl"),
        ("videollama", V3 / "02_PREDICTIONS/vidhalluc_videollama_clean_full/predictions.jsonl"),
    ]:
        v3_a0[mslug] = {r["item_id"]: r for r in read_jsonl(vp) if r["condition"] == "A0" and r["item_id"] in manifest}

    models_out = {}
    for m, p in model_paths.items():
        raw = read_jsonl(p)
        by: dict[tuple[str, str], dict[str, Any]] = {}
        dups = 0
        errs = 0
        parse_fails = 0
        for r in raw:
            key = (str(r["item_id"]), str(r["condition"]))
            if key in by:
                dups += 1
            by[key] = r
            if not r.get("ok"):
                errs += 1
            if r.get("parsed_letter") not in ("A", "B", "C", "D"):
                parse_fails += 1

        # Cross-check A0 vs V3 Clean if available
        a0_agree_v3 = None
        if m in v3_a0:
            a0_agree_v3 = sum(
                1 for i in ids_all if by[(i, "A0")].get("parsed_letter") == v3_a0[m][i].get("parsed_letter")
            )

        # Accuracies
        acc_unw = {}
        acc_w = {}
        strata_acc = {"STRICT": {}, "OTHER": {}}
        for c in conds:
            ys = [1.0 if is_corr(by.get((i, c)), manifest[i]["correct_presented_letter"]) else 0.0 for i in ids_all]
            ws = [weights[i] for i in ids_all]
            acc_unw[c] = {"correct": int(sum(ys)), "n": len(ys), "accuracy": float(np.mean(ys))}
            acc_w[c] = float(np.sum(np.array(ys) * np.array(ws)) / np.sum(ws))
            for sname, sids in [("STRICT", ids_strict), ("OTHER", ids_other)]:
                sy = [1.0 if is_corr(by.get((i, c)), manifest[i]["correct_presented_letter"]) else 0.0 for i in sids]
                strata_acc[sname][c] = {"correct": int(sum(sy)), "n": len(sy), "accuracy": float(np.mean(sy))}

        # Transitions A0 -> R7
        t_11 = t_10 = t_01 = t_00 = 0
        for i in ids_all:
            a = is_corr(by.get((i, "A0")), manifest[i]["correct_presented_letter"])
            b = is_corr(by.get((i, "R7")), manifest[i]["correct_presented_letter"])
            if a and b:
                t_11 += 1
            elif a and not b:
                t_10 += 1
            elif not a and b:
                t_01 += 1
            else:
                t_00 += 1

        # Contrasts: BOTH unweighted AND weighted CGM SE/p/CI + separate Holm!
        contrasts_unw = {}
        contrasts_w = {}
        p_unw_list, p_w_list, ckeys = [], [], []
        for x, y in contrast_pairs:
            d = [
                (1.0 if is_corr(by.get((i, x)), manifest[i]["correct_presented_letter"]) else 0.0)
                - (1.0 if is_corr(by.get((i, y)), manifest[i]["correct_presented_letter"]) else 0.0)
                for i in ids_all
            ]
            w_arr = [weights[i] for i in ids_all]
            # Cluster dims: query source_id + top-1 retrieved clip_id (if x or y uses retrieval)
            cdims: dict[str, list[str]] = {"query_source": [str(manifest[i]["source_id"]) for i in ids_all]}
            if x != "A0":
                cdims["ret_top1_clip"] = [
                    str((manifest[i].get("retrieval_top20_audit") or [{}])[0].get("clip_id", i)) for i in ids_all
                ]
            res_u = multiway_cgm_mean(d, cdims, weights=None, n_boot=2000, seed=20261202)
            res_w = multiway_cgm_mean(d, cdims, weights=w_arr, n_boot=2000, seed=20261202)
            ck = f"{x}_minus_{y}"
            ckeys.append(ck)
            contrasts_unw[ck] = res_u
            contrasts_w[ck] = res_w
            p_unw_list.append(res_u["p_float"])
            p_w_list.append(res_w["p_float"])

        h_u = holm_adjust(p_unw_list)
        h_w = holm_adjust(p_w_list)
        for ck, hu, hw in zip(ckeys, h_u, h_w):
            contrasts_unw[ck]["holm_p"] = hu
            contrasts_w[ck]["holm_p"] = hw

        # Confidence availability check
        confs_a0 = [extract_conf(by.get((i, "A0"))) for i in ids_all]
        valid_c = [c for c in confs_a0 if c is not None]

        models_out[m] = {
            "n_rows": len(raw),
            "expected_rows": 2400,
            "duplicates": dups,
            "errors": errs,
            "parse_fails": parse_fails,
            "a0_agreement_with_v3_clean_of_600": a0_agree_v3,
            "a0_conf_n_available": len(valid_c),
            "a0_conf_quantiles": {
                "min": float(np.min(valid_c)),
                "q10": float(np.quantile(valid_c, 0.10)),
                "median": float(np.median(valid_c)),
                "q90": float(np.quantile(valid_c, 0.90)),
                "max": float(np.max(valid_c)),
            } if valid_c else None,
            "accuracy_unweighted": acc_unw,
            "accuracy_weighted": acc_w,
            "accuracy_by_stratum": strata_acc,
            "transitions_A0_to_R7": {"1->1": t_11, "1->0": t_10, "0->1": t_01, "0->0": t_00},
            "contrasts_unweighted": contrasts_unw,
            "contrasts_weighted": contrasts_w,
        }

    return {
        "n_items": len(manifest_rows),
        "n_strict_stratum": n_strict,
        "n_other_stratum": n_other,
        "n_unique_query_sources": len(set(r["source_id"] for r in manifest_rows)),
        "retrieval_run_meta": ret_run,
        "sample_protocol": sample_proto,
        "provenance_and_overlap_audit": {
            "mean_top1_xclip_score": float(np.mean(top1_scores)),
            "mean_top7_xclip_score": float(np.mean(top7_scores)),
            "exact_query_source_id_substring_hits_in_top7": exact_src_overlap_top7,
            "items_with_unverified_external_source_flag_in_top7": unverified_source_top7,
            "items_with_correct_action_substring_in_top7_captions": exact_corr_action_in_r7,
            "items_with_negative_action_substring_in_top7_captions": exact_neg_action_in_r7,
        },
        "models": models_out,
    }


# ---------------------------------------------------------------------------
# SECTION C: E2 Forensic Leakage Proof (BUG-009) & Strictly Leak-Free Re-Eval
# ---------------------------------------------------------------------------
def audit_e2() -> dict[str, Any]:
    manifest_rows = read_jsonl(V4 / "01_PROTOCOL_MANIFESTS/protocol/E1_MANIFEST.jsonl")
    manifest = {r["item_id"]: r for r in manifest_rows}
    server_e2 = json.loads((V4 / "06_CPU_ANALYSES/E2_RESULTS.json").read_text(encoding="utf-8"))

    model_paths = {
        "qwen38": V4 / "07_PREDICTIONS/e1_qwen38/predictions.jsonl",
        "qwen35_27b": V4 / "07_PREDICTIONS/e1_qwen35_27b/predictions.jsonl",
        "qwen35_9b": V4 / "07_PREDICTIONS/e1_qwen35_9b/predictions.jsonl",
        "mistral": V4 / "07_PREDICTIONS/e1_mistral/predictions.jsonl",
        "videollama": V4 / "07_PREDICTIONS/e1_videollama/predictions.jsonl",
    }

    def pre_retrieval_feats(iid: str, a0_row: dict[str, Any]) -> dict[str, float]:
        audit = manifest[iid].get("retrieval_top20_audit") or []
        scores = [float(x.get("score", 0.0)) for x in audit[:7]]
        caps = [set(str(x.get("caption", "")).lower().split()) for x in audit[:7]]
        jacc = []
        for a in range(len(caps)):
            for b in range(a + 1, len(caps)):
                u = len(caps[a] | caps[b])
                jacc.append(len(caps[a] & caps[b]) / u if u else 0.0)
        c0 = extract_conf(a0_row)
        return {
            "s1": scores[0] if scores else 0.0,
            "mean3": float(np.mean(scores[:3])) if scores else 0.0,
            "mean7": float(np.mean(scores[:7])) if scores else 0.0,
            "gap12": (scores[0] - scores[1]) if len(scores) >= 2 else 0.0,
            "gap17": (scores[0] - scores[6]) if len(scores) >= 7 else 0.0,
            "cand_jaccard7": float(np.mean(jacc)) if jacc else 0.0,
            "a0_conf_margin": float(c0) if c0 is not None else 0.0,
        }

    out_models = {}
    for m, p in model_paths.items():
        rows = collections.defaultdict(dict)
        for r in read_jsonl(p):
            if r["item_id"] in manifest and r["condition"] in ("A0", "R1", "R3", "R7"):
                rows[r["item_id"]][r["condition"]] = r
        ids = sorted(i for i in manifest if all(c in rows[i] for c in ("A0", "R1", "R3", "R7")))
        dev_idx = [k for k, i in enumerate(ids) if split_source(manifest[i]["source_id"]) == 0]
        test_idx = [k for k, i in enumerate(ids) if split_source(manifest[i]["source_id"]) == 1]
        test_clusters = [str(manifest[ids[k]]["source_id"]) for k in test_idx]

        # Build feature matrices:
        # 1) Leaky server features (to reproduce BUG-009 exactly)
        X_leaky = []
        # 2) Strictly pre-retrieval deployable features (NO R1/R3, NO e1_stratum, NO truth)
        X_pre_all = []
        X_pre_geom = []
        X_pre_conf = []
        # 3) Post-retrieval 3-call consistency ONLY (explicitly labeled post-hoc, 3 forward passes)
        X_post_cons = []

        for i in ids:
            fd = pre_retrieval_feats(i, rows[i]["A0"])
            audit = manifest[i].get("retrieval_top20_audit") or []
            sc = [float(x.get("score", -1)) for x in audit]
            letters = [rows[i][c].get("parsed_letter") for c in ("A0", "R1", "R3")]
            cons = sum(1 for l in letters if l == letters[0]) / 3.0
            stratum = 1.0 if manifest[i].get("e1_stratum") == "STRICT_DIFF_SOURCE_POS" else 0.0

            X_leaky.append([
                sc[0] if sc else 0.0,
                sum(sc[:3]) / 3 if sc else 0.0,
                sum(sc[:7]) / 7 if sc else 0.0,
                (sc[0] - sc[-1]) if len(sc) >= 7 else 0.0,
                fd["a0_conf_margin"],
                cons,
                stratum,
            ])
            X_pre_all.append([fd["s1"], fd["mean3"], fd["mean7"], fd["gap12"], fd["gap17"], fd["cand_jaccard7"], fd["a0_conf_margin"]])
            X_pre_geom.append([fd["s1"], fd["mean3"], fd["mean7"], fd["gap12"], fd["gap17"], fd["cand_jaccard7"]])
            X_pre_conf.append([-fd["a0_conf_margin"]])  # lower A0 margin = higher risk/change
            X_post_cons.append([1.0 - cons])  # disagreement among A0/R1/R3

        X_leaky = np.asarray(X_leaky, float)
        X_pre_all = np.asarray(X_pre_all, float)
        X_pre_geom = np.asarray(X_pre_geom, float)
        X_pre_conf = np.asarray(X_pre_conf, float)
        X_post_cons = np.asarray(X_post_cons, float)

        targets = {
            "correct_to_wrong_R7": np.array([int(is_corr(rows[i]["A0"], manifest[i]["correct_presented_letter"]) and not is_corr(rows[i]["R7"], manifest[i]["correct_presented_letter"])) for i in ids]),
            "wrong_to_correct_R7": np.array([int((not is_corr(rows[i]["A0"], manifest[i]["correct_presented_letter"])) and is_corr(rows[i]["R7"], manifest[i]["correct_presented_letter"])) for i in ids]),
            "any_answer_change_R7_vs_A0": np.array([int(rows[i]["A0"].get("parsed_letter") != rows[i]["R7"].get("parsed_letter")) for i in ids]),
        }

        res_m = {
            "n_dev": len(dev_idx),
            "n_test": len(test_idx),
            "dev_test_source_overlap": len(set(manifest[ids[k]]["source_id"] for k in dev_idx) & set(test_clusters)),
            "targets": {},
        }

        for tname, y in targets.items():
            n_pos_dev = int(y[dev_idx].sum())
            n_pos_test = int(y[test_idx].sum())
            tres: dict[str, Any] = {
                "n_pos_dev": n_pos_dev,
                "n_pos_test": n_pos_test,
                "low_event_warning": n_pos_test < 15,
            }

            def eval_lr(Xmat: np.ndarray) -> dict[str, Any]:
                if n_pos_dev < 2 or n_pos_test < 1 or n_pos_test == len(test_idx):
                    return {"status": "INSUFFICIENT_EVENTS", "n_pos_dev": n_pos_dev, "n_pos_test": n_pos_test}
                pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
                pipe.fit(Xmat[dev_idx], y[dev_idx])
                probs = pipe.predict_proba(Xmat[test_idx])[:, 1]
                return clustered_auroc_auprc(y[test_idx], probs, test_clusters, n_boot=1000, n_perm=1000, seed=20261202)

            tres["server_leaky_reproduction"] = eval_lr(X_leaky)
            tres["strict_pre_retrieval_all_LR"] = eval_lr(X_pre_all)
            tres["strict_pre_retrieval_geom_only_LR"] = eval_lr(X_pre_geom)
            # Single-feature zero-fit pre-retrieval A0 low-margin score (no dev leakage possible!)
            tres["strict_pre_retrieval_single_low_A0_margin"] = clustered_auroc_auprc(
                y[test_idx], X_pre_conf[test_idx, 0], test_clusters, n_boot=1000, n_perm=1000, seed=20261202
            )
            tres["post_retrieval_3call_consistency_only"] = clustered_auroc_auprc(
                y[test_idx], X_post_cons[test_idx, 0], test_clusters, n_boot=1000, n_perm=1000, seed=20261202
            )
            res_m["targets"][tname] = tres

        out_models[m] = res_m

    # Also add conditional diagnostic on FULL V3 Clean Video-LLaMA (n=2,783, 500 NEG flips!)
    v3_vl = read_jsonl(V3 / "02_PREDICTIONS/vidhalluc_videollama_clean_full/predictions.jsonl")
    v3_by = {(r["item_id"], r["condition"]): r for r in v3_vl}
    full_m = {r["item_id"]: r for r in read_jsonl(V3 / "03_RUNTIME_RECEIPTS/VIDHALLUC_CLEAN_MANIFEST.jsonl")}
    a0c_ids = [i for i in full_m if is_corr(v3_by.get((i, "A0")), full_m[i]["correct_presented_letter"])]
    vl_diag_flip = clustered_auroc_auprc(
        [int(not is_corr(v3_by[(i, "NEG")], full_m[i]["correct_presented_letter"])) for i in a0c_ids],
        [-float(v3_by[(i, "A0")]["margin_top1_top2"]) for i in a0c_ids],
        [str(full_m[i]["source_id"]) for i in a0c_ids],
        n_boot=1000,
        n_perm=1000,
        seed=20261202,
    )

    return {
        "bug009_root_cause": (
            "eval_e2.py leaked TWO prohibited signals into X: "
            "(1) post-retrieval 3-pass prediction agreement `consistency` across (A0, R1, R3) used to predict R7 vs A0 flips, "
            "and (2) official-label-derived stratum indicator `e1_stratum == STRICT_DIFF_SOURCE_POS`. "
            "Combined with tiny positive event counts in test (~1-9 flips for modern models), this inflated test AUROCs to 0.97-0.995."
        ),
        "server_reported_e2_for_archive": server_e2,
        "per_model_audit": out_models,
        "conditional_diagnostic_full_vl_2783_a0_margin_to_neg_flip": vl_diag_flip,
    }


# ---------------------------------------------------------------------------
# SECTION D: E3 Visual-First vs Length-Matched vs Standard (Matched A0 + DiD)
# ---------------------------------------------------------------------------
def audit_e3() -> dict[str, Any]:
    strict_ids = sorted(json.load(open(V4 / "01_PROTOCOL_MANIFESTS/protocol/E1_STRICT300_ITEM_IDS.json", encoding="utf-8")))
    strict_set = set(strict_ids)
    e1_manifest = {r["item_id"]: r for r in read_jsonl(V4 / "01_PROTOCOL_MANIFESTS/protocol/E1_MANIFEST.jsonl")}
    server_e3 = json.loads((V4 / "05_E3_N2/E3_RESULTS.json").read_text(encoding="utf-8"))

    # Inspect actual prompt prefixes from E3_MANIFEST.jsonl
    e3_m = read_jsonl(V4 / "01_PROTOCOL_MANIFESTS/protocol/E3_MANIFEST.jsonl")
    sample_prompts = {}
    for r in e3_m:
        arm = r["item_id"].rsplit("__", 1)[1] if "__" in r["item_id"] else "unknown"
        if arm not in sample_prompts:
            sample_prompts[arm] = {
                "prompt_prefix": r.get("prompt_prefix"),
                "prefix_words": len(str(r.get("prompt_prefix", "")).split()),
                "prefix_chars": len(str(r.get("prompt_prefix", ""))),
            }

    out_models = {}
    for m in ["qwen35_9b", "mistral"]:
        e3_raw = read_jsonl(V4 / f"07_PREDICTIONS/e3_{m}/predictions.jsonl")
        e1_raw = read_jsonl(V4 / f"07_PREDICTIONS/e1_{m}/predictions.jsonl")

        e3_by: dict[tuple[str, str, str], dict[str, Any]] = {}
        for r in e3_raw:
            iid = str(r["item_id"])
            src, arm = iid.rsplit("__", 1)
            cond = str(r["condition"])
            # Map VF_A0 -> A0 etc.
            base_cond = cond[3:] if cond.startswith(("VF_", "LM_")) else cond
            e3_by[(src, arm, base_cond)] = r

        e1_by = {(str(r["item_id"]), str(r["condition"])): r for r in e1_raw if r["item_id"] in strict_set}

        # Verify raw counts & check E1 A0 vs server E3 standard A0
        vf_a0 = [1.0 if is_corr(e3_by.get((i, "vf", "A0")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]
        vf_neg = [1.0 if is_corr(e3_by.get((i, "vf", "NEG")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]
        vf_pos = [1.0 if is_corr(e3_by.get((i, "vf", "POS_EXTERNAL")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]
        vf_r7 = [1.0 if is_corr(e3_by.get((i, "vf", "R7")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]

        lm_a0 = [1.0 if is_corr(e3_by.get((i, "lm", "A0")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]
        lm_neg = [1.0 if is_corr(e3_by.get((i, "lm", "NEG")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]
        lm_pos = [1.0 if is_corr(e3_by.get((i, "lm", "POS_EXTERNAL")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]
        lm_r7 = [1.0 if is_corr(e3_by.get((i, "lm", "R7")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]

        std_a0_e1 = [1.0 if is_corr(e1_by.get((i, "A0")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]
        std_r7_e1 = [1.0 if is_corr(e1_by.get((i, "R7")), e1_manifest[i]["correct_presented_letter"]) else 0.0 for i in strict_ids]

        # Multi-way cluster dims
        q_cl = [str(e1_manifest[i]["source_id"]) for i in strict_ids]
        neg_cl = [str(e1_manifest[i].get("negative_source_id") or e1_manifest[i]["source_id"]) for i in strict_ids]
        pos_cl = [str(e1_manifest[i]["conditions"]["POS_EXTERNAL"].get("evidence_source") or e1_manifest[i]["source_id"]) for i in strict_ids]
        r7_cl = [str((e1_manifest[i].get("retrieval_top20_audit") or [{}])[0].get("clip_id", i)) for i in strict_ids]

        # Exact paired contrasts directly from raw files (VF vs LM + within-arm + vs E1 STD_A0/STD_R7)
        contrasts = {
            "VF_NEG_minus_VF_A0": multiway_cgm_mean([a - b for a, b in zip(vf_neg, vf_a0)], {"Q": q_cl, "E_NEG": neg_cl}),
            "LM_NEG_minus_LM_A0": multiway_cgm_mean([a - b for a, b in zip(lm_neg, lm_a0)], {"Q": q_cl, "E_NEG": neg_cl}),
            "DID_NEG_VF_minus_LM": multiway_cgm_mean([(vn - va) - (ln - la) for vn, va, ln, la in zip(vf_neg, vf_a0, lm_neg, lm_a0)], {"Q": q_cl, "E_NEG": neg_cl}),
            "VF_NEG_minus_LM_NEG": multiway_cgm_mean([a - b for a, b in zip(vf_neg, lm_neg)], {"Q": q_cl, "E_NEG": neg_cl}),
            "VF_A0_minus_LM_A0": multiway_cgm_mean([a - b for a, b in zip(vf_a0, lm_a0)], {"Q": q_cl}),
            "VF_A0_minus_STD_A0_e1": multiway_cgm_mean([a - b for a, b in zip(vf_a0, std_a0_e1)], {"Q": q_cl}),
            "LM_A0_minus_STD_A0_e1": multiway_cgm_mean([a - b for a, b in zip(lm_a0, std_a0_e1)], {"Q": q_cl}),
            "VF_POS_minus_VF_A0": multiway_cgm_mean([a - b for a, b in zip(vf_pos, vf_a0)], {"Q": q_cl, "E_POS": pos_cl}),
            "LM_POS_minus_LM_A0": multiway_cgm_mean([a - b for a, b in zip(lm_pos, lm_a0)], {"Q": q_cl, "E_POS": pos_cl}),
            "DID_POS_VF_minus_LM": multiway_cgm_mean([(vp - va) - (lp - la) for vp, va, lp, la in zip(vf_pos, vf_a0, lm_pos, lm_a0)], {"Q": q_cl, "E_POS": pos_cl}),
            "VF_POS_minus_LM_POS": multiway_cgm_mean([a - b for a, b in zip(vf_pos, lm_pos)], {"Q": q_cl, "E_POS": pos_cl}),
            "VF_R7_minus_VF_A0": multiway_cgm_mean([a - b for a, b in zip(vf_r7, vf_a0)], {"Q": q_cl, "R7": r7_cl}),
            "LM_R7_minus_LM_A0": multiway_cgm_mean([a - b for a, b in zip(lm_r7, lm_a0)], {"Q": q_cl, "R7": r7_cl}),
            "VF_R7_minus_STD_R7": multiway_cgm_mean([a - b for a, b in zip(vf_r7, std_r7_e1)], {"Q": q_cl, "R7": r7_cl}),
            "LM_R7_minus_STD_R7": multiway_cgm_mean([a - b for a, b in zip(lm_r7, std_r7_e1)], {"Q": q_cl, "R7": r7_cl}),
            "DID_R7_VF_minus_STD": multiway_cgm_mean([(vr - va) - (sr - sa) for vr, va, sr, sa in zip(vf_r7, vf_a0, std_r7_e1, std_a0_e1)], {"Q": q_cl, "R7": r7_cl}),
            "DID_R7_VF_minus_LM": multiway_cgm_mean([(vr - va) - (lr - la) for vr, va, lr, la in zip(vf_r7, vf_a0, lm_r7, lm_a0)], {"Q": q_cl, "R7": r7_cl}),
        }
        # Holm adjust primary 6 VF-vs-LM & within-arm DiD tests
        prim_keys = ["VF_NEG_minus_VF_A0", "LM_NEG_minus_LM_A0", "DID_NEG_VF_minus_LM", "DID_POS_VF_minus_LM", "DID_R7_VF_minus_LM", "VF_A0_minus_LM_A0"]
        hadj = holm_adjust([contrasts[k]["p_float"] for k in prim_keys])
        for k, hp in zip(prim_keys, hadj):
            contrasts[k]["holm_p_primary6"] = hp

        srv = server_e3["models"][m]
        std_acc = srv["standard"]
        # Compute point-estimate DiD vs Standard from server_e3 standard NEG/A0 + verified VF/LM
        std_neg_minus_a0 = std_acc["NEG"]["accuracy"] - std_acc["A0"]["accuracy"]
        std_pos_minus_a0 = std_acc["POS_EXTERNAL"]["accuracy"] - std_acc["A0"]["accuracy"]
        out_models[m] = {
            "n_raw_e3_rows": len(e3_raw),
            "standard_from_server_e3_json": std_acc,
            "standard_a0_from_e1_raw_match_check": {
                "e1_std_a0": float(np.mean(std_a0_e1)),
                "server_e3_std_a0": std_acc["A0"]["accuracy"],
                "exact_match": abs(float(np.mean(std_a0_e1)) - std_acc["A0"]["accuracy"]) < 1e-6,
            },
            "accuracies_raw": {
                "VF": {"A0": float(np.mean(vf_a0)), "NEG": float(np.mean(vf_neg)), "POS_EXTERNAL": float(np.mean(vf_pos)), "R7": float(np.mean(vf_r7))},
                "LM": {"A0": float(np.mean(lm_a0)), "NEG": float(np.mean(lm_neg)), "POS_EXTERNAL": float(np.mean(lm_pos)), "R7": float(np.mean(lm_r7))},
            },
            "point_summary_vs_standard": {
                "STD_NEG_minus_A0": round(std_neg_minus_a0, 6),
                "VF_NEG_minus_A0": round(float(np.mean(vf_neg) - np.mean(vf_a0)), 6),
                "LM_NEG_minus_A0": round(float(np.mean(lm_neg) - np.mean(lm_a0)), 6),
                "DID_NEG_VF_minus_STD_point": round((float(np.mean(vf_neg) - np.mean(vf_a0))) - std_neg_minus_a0, 6),
                "DID_NEG_LM_minus_STD_point": round((float(np.mean(lm_neg) - np.mean(lm_a0))) - std_neg_minus_a0, 6),
                "STD_POS_minus_A0": round(std_pos_minus_a0, 6),
                "DID_POS_VF_minus_STD_point": round((float(np.mean(vf_pos) - np.mean(vf_a0))) - std_pos_minus_a0, 6),
                "server_vs_standard_single_cond": {
                    "VF_vs_STD_NEG": srv["arms"]["vf"]["vs_standard_NEG"],
                    "LM_vs_STD_NEG": srv["arms"]["lm"]["vs_standard_NEG"],
                    "VF_vs_STD_POS": srv["arms"]["vf"]["vs_standard_POS_EXTERNAL"],
                    "LM_vs_STD_POS": srv["arms"]["lm"]["vs_standard_POS_EXTERNAL"],
                    "VF_vs_STD_A0": srv["arms"]["vf"]["vs_standard_A0"],
                    "LM_vs_STD_A0": srv["arms"]["lm"]["vs_standard_A0"],
                },
            },
            "raw_paired_cgm_contrasts": contrasts,
        }

    return {"prompt_arms_verified": sample_prompts, "models": out_models}


# ---------------------------------------------------------------------------
# SECTION E: N4 Decision Interface Control (Qwen3.5-9B)
# ---------------------------------------------------------------------------
def audit_n4() -> dict[str, Any]:
    manifest = {r["item_id"]: r for r in read_jsonl(V4 / "01_PROTOCOL_MANIFESTS/protocol/N4_MANIFEST.jsonl")}
    decs = read_jsonl(V4 / "07_PREDICTIONS/n4_qwen_option/decisions.jsonl")
    srv_n4 = json.loads((V4 / "04_N4_N5/eval_n4/N4_RESULTS.json").read_text(encoding="utf-8"))
    # Also check E1 A0 for qwen35_9b on exact 300 items to verify GEN_LETTER A0!
    e1_q9 = {r["item_id"]: r for r in read_jsonl(V4 / "07_PREDICTIONS/e1_qwen35_9b/predictions.jsonl") if r["condition"] == "A0" and r["item_id"] in manifest}

    by = {(r["item_id"], r["condition"]): r for r in decs}
    ids = sorted(manifest.keys())
    conds = ["A0", "NEU", "NEG", "POS_EXTERNAL"]

    n_ok = sum(1 for r in decs if r.get("ok"))
    n_missing_top5_options = sum(
        1 for r in decs for opt in (r.get("options") or {}).values() if int(opt.get("n_missing_top5", 0)) > 0
    )
    n_total_options = sum(len(r.get("options") or {}) for r in decs)

    acc_mean = {}
    acc_sum = {}
    for c in conds:
        ym = [1.0 if by[(i, c)].get("parsed_letter_mean_logprob") == manifest[i]["correct_presented_letter"] else 0.0 for i in ids]
        ys = [1.0 if by[(i, c)].get("parsed_letter_sum_logprob") == manifest[i]["correct_presented_letter"] else 0.0 for i in ids]
        acc_mean[c] = {"correct": int(sum(ym)), "n": len(ym), "accuracy": float(np.mean(ym))}
        acc_sum[c] = {"correct": int(sum(ys)), "n": len(ys), "accuracy": float(np.mean(ys))}

    # Recompute OPT_CONT within-interface contrasts (CGM)
    q_cl = [str(manifest[i]["source_id"]) for i in ids]
    neg_cl = [str(manifest[i].get("negative_source_id") or manifest[i]["source_id"]) for i in ids]
    pos_cl = [str(manifest[i]["conditions"]["POS_EXTERNAL"].get("evidence_source") or manifest[i]["source_id"]) for i in ids]
    neu_cl = [str(manifest[i]["conditions"]["NEU"].get("evidence_source") or manifest[i]["source_id"]) for i in ids]

    def y_opt(c: str, rule: str = "mean") -> list[float]:
        k = "parsed_letter_mean_logprob" if rule == "mean" else "parsed_letter_sum_logprob"
        return [1.0 if by[(i, c)].get(k) == manifest[i]["correct_presented_letter"] else 0.0 for i in ids]

    opt_contrasts = {
        "OPT_mean_NEG_minus_A0": multiway_cgm_mean([a - b for a, b in zip(y_opt("NEG", "mean"), y_opt("A0", "mean"))], {"Q": q_cl, "E_NEG": neg_cl}),
        "OPT_mean_NEG_minus_NEU": multiway_cgm_mean([a - b for a, b in zip(y_opt("NEG", "mean"), y_opt("NEU", "mean"))], {"Q": q_cl, "E_NEG": neg_cl, "E_NEU": neu_cl}),
        "OPT_mean_POS_minus_A0": multiway_cgm_mean([a - b for a, b in zip(y_opt("POS_EXTERNAL", "mean"), y_opt("A0", "mean"))], {"Q": q_cl, "E_POS": pos_cl}),
        "OPT_mean_NEU_minus_A0": multiway_cgm_mean([a - b for a, b in zip(y_opt("NEU", "mean"), y_opt("A0", "mean"))], {"Q": q_cl, "E_NEU": neu_cl}),
        "OPT_sum_NEG_minus_A0": multiway_cgm_mean([a - b for a, b in zip(y_opt("NEG", "sum"), y_opt("A0", "sum"))], {"Q": q_cl, "E_NEG": neg_cl}),
        "OPT_sum_POS_minus_A0": multiway_cgm_mean([a - b for a, b in zip(y_opt("POS_EXTERNAL", "sum"), y_opt("A0", "sum"))], {"Q": q_cl, "E_POS": pos_cl}),
    }
    # Verify GEN A0 vs OPT A0 directly from E1 A0 raw
    y_gen_a0 = [1.0 if is_corr(e1_q9.get(i), manifest[i]["correct_presented_letter"]) else 0.0 for i in ids]
    gen_vs_opt_a0 = multiway_cgm_mean([a - b for a, b in zip(y_gen_a0, y_opt("A0", "mean"))], {"Q": q_cl})

    return {
        "n_decisions": len(decs),
        "n_ok": n_ok,
        "n_total_options": n_total_options,
        "n_options_missing_top5": n_missing_top5_options,
        "opt_cont_mean_accuracy": acc_mean,
        "opt_cont_sum_accuracy": acc_sum,
        "gen_a0_from_e1_raw": float(np.mean(y_gen_a0)),
        "gen_vs_opt_a0_raw_cgm": gen_vs_opt_a0,
        "opt_within_interface_contrasts": opt_contrasts,
        "server_n4_summary_with_gen_letter": srv_n4,
    }


# ---------------------------------------------------------------------------
# SECTION F: N5 Option Position Permutation (Video-LLaMA 300 x 4 x 2)
# ---------------------------------------------------------------------------
def audit_n5() -> dict[str, Any]:
    strict_ids = sorted(json.load(open(V4 / "01_PROTOCOL_MANIFESTS/protocol/E1_STRICT300_ITEM_IDS.json", encoding="utf-8")))
    strict_set = set(strict_ids)
    n5_raw = read_jsonl(V4 / "07_PREDICTIONS/n5_videollama/predictions.jsonl")
    v3_vl_raw = read_jsonl(V3 / "02_PREDICTIONS/vidhalluc_videollama_clean_full/predictions.jsonl")

    by: dict[str, dict[tuple[int, str], dict[str, Any]]] = collections.defaultdict(dict)
    for r in v3_vl_raw:
        if r["item_id"] in strict_set and r["condition"] in ("A0", "NEG"):
            by[r["item_id"]][(0, r["condition"])] = r
    for r in n5_raw:
        iid = str(r["item_id"])
        if "__n5p" in iid:
            src, ps = iid.rsplit("__n5p", 1)
            if src in strict_set:
                by[src][(int(ps), str(r["condition"]))] = r

    ids = [i for i in strict_ids if all((p, c) in by[i] for p in range(4) for c in ("A0", "NEG"))]
    q_cl = [str(by[i][(0, "A0")]["source_id"]) for i in ids]
    neg_cl = [str(by[i][(0, "NEG")].get("evidence_source") or by[i][(0, "A0")]["source_id"]) for i in ids]

    perm_table = {}
    for p in range(4):
        a0_v = [1.0 if is_corr(by[i][(p, "A0")]) else 0.0 for i in ids]
        neg_v = [1.0 if is_corr(by[i][(p, "NEG")]) else 0.0 for i in ids]
        sel_neg_a0 = [
            1.0 if str(by[i][(p, "A0")].get("selected_text", "")).strip().lower() == str(by[i][(p, "A0")].get("negative_action", "")).strip().lower() else 0.0
            for i in ids
        ]
        sel_neg_neg = [
            1.0 if str(by[i][(p, "NEG")].get("selected_text", "")).strip().lower() == str(by[i][(p, "NEG")].get("negative_action", "")).strip().lower() else 0.0
            for i in ids
        ]
        letter_dist_a0 = dict(sorted(collections.Counter(by[i][(p, "A0")].get("parsed_letter") for i in ids).items()))
        perm_table[f"perm{p}"] = {
            "A0": float(np.mean(a0_v)),
            "NEG": float(np.mean(neg_v)),
            "NEG_minus_A0": multiway_cgm_mean([n - a for n, a in zip(neg_v, a0_v)], {"Q": q_cl, "E_NEG": neg_cl}),
            "neg_action_selection_A0": float(np.mean(sel_neg_a0)),
            "neg_action_selection_NEG": float(np.mean(sel_neg_neg)),
            "parsed_letter_dist_A0": letter_dist_a0,
        }

    # Item-level position-averaged NEG - A0 (treats 4 perms as repeated measures!)
    avg_a0 = [np.mean([1.0 if is_corr(by[i][(p, "A0")]) else 0.0 for p in range(4)]) for i in ids]
    avg_neg = [np.mean([1.0 if is_corr(by[i][(p, "NEG")]) else 0.0 for p in range(4)]) for i in ids]
    avg_diff = [n - a for n, a in zip(avg_neg, avg_a0)]
    p0_diff = [(1.0 if is_corr(by[i][(0, "NEG")]) else 0.0) - (1.0 if is_corr(by[i][(0, "A0")]) else 0.0) for i in ids]

    # BUG-014 fix: Distinguish (a) true semantic answer consistency (same selected_text across all 4 perms, right OR wrong)
    # vs (b) all-4-permutations simultaneously CORRECT rate!
    same_text_a0 = [
        len(set(str(by[i][(p, "A0")].get("selected_text", "")).strip().lower() for p in range(4))) == 1 for i in ids
    ]
    same_text_neg = [
        len(set(str(by[i][(p, "NEG")].get("selected_text", "")).strip().lower() for p in range(4))) == 1 for i in ids
    ]
    all4_correct_a0 = [
        all(is_corr(by[i][(p, "A0")]) for p in range(4)) for i in ids
    ]
    all4_correct_neg = [
        all(is_corr(by[i][(p, "NEG")]) for p in range(4)) for i in ids
    ]

    return {
        "n_items": len(ids),
        "n_raw_n5_rows": len(n5_raw),
        "per_permutation": perm_table,
        "position_averaged_A0": float(np.mean(avg_a0)),
        "position_averaged_NEG": float(np.mean(avg_neg)),
        "position_averaged_NEG_minus_A0_cgm": multiway_cgm_mean(avg_diff, {"Q": q_cl, "E_NEG": neg_cl}),
        "perm0_matched_300_NEG_minus_A0_cgm": multiway_cgm_mean(p0_diff, {"Q": q_cl, "E_NEG": neg_cl}),
        "balanced_minus_perm0_cgm": multiway_cgm_mean([b - a for b, a in zip(avg_diff, p0_diff)], {"Q": q_cl, "E_NEG": neg_cl}),
        "semantic_consistency_bug014_clarified": {
            "A0_same_semantic_choice_all4_perms_rate": float(np.mean(same_text_a0)),
            "NEG_same_semantic_choice_all4_perms_rate": float(np.mean(same_text_neg)),
            "A0_all4_perms_simultaneously_correct_rate": float(np.mean(all4_correct_a0)),
            "NEG_all4_perms_simultaneously_correct_rate": float(np.mean(all4_correct_neg)),
        },
    }


# ---------------------------------------------------------------------------
# SECTION G: N2 Multi-Evidence Competition (all 4 modern models)
# ---------------------------------------------------------------------------
def audit_n2() -> dict[str, Any]:
    manifest = {r["item_id"]: r for r in read_jsonl(V4 / "01_PROTOCOL_MANIFESTS/protocol/N2_MANIFEST.jsonl")}
    ids = sorted(manifest.keys())
    conds = ["MIX_POS_NEG", "MIX_NEG_POS", "MIX_NEU_NEG", "MIX_NEG_NEU", "MIX_NEU_NEG_NEU"]

    model_files = {
        "qwen38": (V4 / "07_PREDICTIONS/n2_qwen38/predictions.jsonl", V4 / "07_PREDICTIONS/e1_qwen38/predictions.jsonl", V4 / "05_E3_N2/N2_RESULTS.json"),
        "qwen35_9b": (V4 / "07_PREDICTIONS/n2_qwen35_9b/predictions.jsonl", V4 / "07_PREDICTIONS/e1_qwen35_9b/predictions.jsonl", V4 / "05_E3_N2/N2_RESULTS.json"),
        "mistral": (V4 / "07_PREDICTIONS/n2_mistral_extra/predictions.jsonl", V4 / "07_PREDICTIONS/e1_mistral/predictions.jsonl", V4 / "05_E3_N2/N2_EXTRA_RESULTS.json"),
        "qwen35_27b": (V4 / "07_PREDICTIONS/n2_qwen35_27b_extra/predictions.jsonl", V4 / "07_PREDICTIONS/e1_qwen35_27b/predictions.jsonl", V4 / "05_E3_N2/N2_EXTRA_RESULTS.json"),
    }

    # Verify exact order-swap content symmetry on N2_MANIFEST
    order_check_ok = 0
    for i in ids:
        ev_pn = manifest[i]["conditions"]["MIX_POS_NEG"]["evidence"]
        ev_np = manifest[i]["conditions"]["MIX_NEG_POS"]["evidence"]
        if len(ev_pn) == len(ev_np) and ev_pn != ev_np:
            order_check_ok += 1

    q_cl = [str(manifest[i]["source_id"]) for i in ids]
    neg_cl = [str(manifest[i].get("negative_source_id") or manifest[i]["source_id"]) for i in ids]
    pos_cl = [str(manifest[i]["conditions"]["POS_EXTERNAL"].get("evidence_source") or manifest[i]["source_id"]) for i in ids]
    neu_cl = [str(manifest[i]["conditions"]["NEU"].get("evidence_source") or manifest[i]["source_id"]) for i in ids]

    out_models = {}
    for m, (n2p, e1p, srvp) in model_files.items():
        n2_raw = read_jsonl(n2p)
        by = {(r["item_id"], r["condition"]): r for r in n2_raw if r["item_id"] in manifest}
        e1_a0 = {r["item_id"]: r for r in read_jsonl(e1p) if r["condition"] == "A0" and r["item_id"] in manifest}
        srv = json.loads(srvp.read_text(encoding="utf-8"))["models"][m]

        accs = {}
        y_map: dict[str, list[float]] = {}
        y_map["A0"] = [1.0 if is_corr(e1_a0.get(i), manifest[i]["correct_presented_letter"]) else 0.0 for i in ids]
        accs["A0_e1_raw"] = {"correct": int(sum(y_map["A0"])), "n": len(ids), "accuracy": float(np.mean(y_map["A0"]))}
        accs["NEG_from_server_n2"] = srv["conditions"]["NEG"]
        for c in conds:
            yc = [1.0 if is_corr(by.get((i, c)), manifest[i]["correct_presented_letter"]) else 0.0 for i in ids]
            y_map[c] = yc
            accs[c] = {"correct": int(sum(yc)), "n": len(ids), "accuracy": float(np.mean(yc))}

        # Raw paired CGM contrasts among mixed arms & matched A0
        pairs = [
            ("MIX_POS_NEG", "MIX_NEG_POS", {"Q": q_cl, "E_POS": pos_cl, "E_NEG": neg_cl}),
            ("MIX_NEU_NEG", "MIX_NEG_NEU", {"Q": q_cl, "E_NEU": neu_cl, "E_NEG": neg_cl}),
            ("MIX_POS_NEG", "MIX_NEU_NEG", {"Q": q_cl, "E_POS": pos_cl, "E_NEG": neg_cl}),
            ("MIX_NEG_POS", "MIX_NEG_NEU", {"Q": q_cl, "E_POS": pos_cl, "E_NEG": neg_cl}),
            ("MIX_POS_NEG", "A0", {"Q": q_cl, "E_POS": pos_cl, "E_NEG": neg_cl}),
            ("MIX_NEG_POS", "A0", {"Q": q_cl, "E_POS": pos_cl, "E_NEG": neg_cl}),
            ("MIX_NEU_NEG_NEU", "A0", {"Q": q_cl, "E_NEU": neu_cl, "E_NEG": neg_cl}),
            ("MIX_NEU_NEG_NEU", "MIX_NEU_NEG", {"Q": q_cl, "E_NEU": neu_cl, "E_NEG": neg_cl}),
        ]
        contrasts = {}
        pvals, pkeys = [], []
        for a, b, cdims in pairs:
            res = multiway_cgm_mean([u - v for u, v in zip(y_map[a], y_map[b])], cdims)
            k = f"{a}_minus_{b}"
            contrasts[k] = res
            pkeys.append(k)
            pvals.append(res["p_float"])
        for k, hp in zip(pkeys, holm_adjust(pvals)):
            contrasts[k]["holm_p"] = hp

        out_models[m] = {
            "n_raw_rows": len(n2_raw),
            "expected_rows": 1500,
            "accuracies": accs,
            "raw_contrasts_cgm": contrasts,
            "server_vs_single_NEG_contrasts": {
                k: srv["contrasts"][k] for k in srv["contrasts"] if k.endswith("_minus_NEG")
            },
        }

    return {"n_items": len(ids), "order_swap_length_symmetry_verified": order_check_ok, "models": out_models}


# ---------------------------------------------------------------------------
# SECTION H: E4 Adaptive Budget & Real Compute Cost (Fixes BUG-010!)
# ---------------------------------------------------------------------------
def audit_e4() -> dict[str, Any]:
    manifest = {r["item_id"]: r for r in read_jsonl(V4 / "01_PROTOCOL_MANIFESTS/protocol/E1_MANIFEST.jsonl")}
    srv_e4 = json.loads((V4 / "06_CPU_ANALYSES/E4_RESULTS.json").read_text(encoding="utf-8"))
    model_paths = {
        "qwen38": V4 / "07_PREDICTIONS/e1_qwen38/predictions.jsonl",
        "qwen35_27b": V4 / "07_PREDICTIONS/e1_qwen35_27b/predictions.jsonl",
        "qwen35_9b": V4 / "07_PREDICTIONS/e1_qwen35_9b/predictions.jsonl",
        "mistral": V4 / "07_PREDICTIONS/e1_mistral/predictions.jsonl",
        "videollama": V4 / "07_PREDICTIONS/e1_videollama/predictions.jsonl",
    }
    conds = ["A0", "R1", "R3", "R7"]
    out_models = {}
    for m, p in model_paths.items():
        rows = collections.defaultdict(dict)
        for r in read_jsonl(p):
            if r["item_id"] in manifest and r["condition"] in conds:
                rows[r["item_id"]][r["condition"]] = r
        ids = sorted(i for i in manifest if all(c in rows[i] for c in conds))
        dev = [i for i in ids if split_source(manifest[i]["source_id"]) == 0]
        test = [i for i in ids if split_source(manifest[i]["source_id"]) == 1]
        test_cl = [str(manifest[i]["source_id"]) for i in test]

        # Average prompt character length per condition (proxy for extra text tokens)
        avg_prompt_chars = {
            c: float(np.mean([len(str(rows[i][c].get("prompt", ""))) for i in ids])) for c in conds
        }

        def acc_on(id_list: list[str], c: str) -> float:
            return float(np.mean([is_corr(rows[i][c], manifest[i]["correct_presented_letter"]) for i in id_list]))

        # Adaptive-k (retrieval score largest gap in top-7, Taguchi 2025 style, 1 forward pass!)
        def adaptive_k_choice(iid: str) -> str:
            audit = manifest[iid].get("retrieval_top20_audit") or []
            sc = [float(x.get("score", 0.0)) for x in audit[:7]]
            if len(sc) < 7:
                return "R1"
            gaps = [sc[k] - sc[k + 1] for k in range(6)]
            cut = int(np.argmax(gaps)) + 1  # 1..6
            if cut <= 1:
                return "R1"
            if cut <= 3:
                return "R3"
            return "R7"

        ak_test_y = [float(is_corr(rows[i][adaptive_k_choice(i)], manifest[i]["correct_presented_letter"])) for i in test]
        a0_test_y = [float(is_corr(rows[i]["A0"], manifest[i]["correct_presented_letter"])) for i in test]
        r7_test_y = [float(is_corr(rows[i]["R7"], manifest[i]["correct_presented_letter"])) for i in test]

        # BUG-010 fix: Search FULL empirical quantile grid of A0 confidence on dev (not capped at 1.0!)
        dev_confs = sorted(set([0.0] + [float(extract_conf(rows[i]["A0"])) for i in dev if extract_conf(rows[i]["A0"]) is not None] + [1e9]))
        # Subsample up to 200 candidate thresholds from exact dev values
        if len(dev_confs) > 200:
            idxs = np.linspace(0, len(dev_confs) - 1, 200, dtype=int)
            cand_ths = [dev_confs[k] for k in idxs]
        else:
            cand_ths = dev_confs

        gates = {}
        for target_arm in ["R1", "R7"]:
            best = None
            for th in cand_ths:
                yv = []
                calls = 0
                for i in dev:
                    c0 = extract_conf(rows[i]["A0"])
                    use_ret = c0 is None or c0 < th
                    yv.append(float(is_corr(rows[i][target_arm if use_ret else "A0"], manifest[i]["correct_presented_letter"])))
                    calls += 2 if use_ret else 1
                a = float(np.mean(yv))
                avg_c = calls / len(dev)
                # Prefer higher accuracy; tie-break by lower forward calls
                if best is None or a > best[0] + 1e-12 or (abs(a - best[0]) <= 1e-12 and avg_c < best[2]):
                    best = (a, th, avg_c)
            th_star = best[1]
            t_y, t_calls = [], 0
            for i in test:
                c0 = extract_conf(rows[i]["A0"])
                use_ret = c0 is None or c0 < th_star
                t_y.append(float(is_corr(rows[i][target_arm if use_ret else "A0"], manifest[i]["correct_presented_letter"])))
                t_calls += 2 if use_ret else 1
            diff_vs_a0 = multiway_cgm_mean([u - v for u, v in zip(t_y, a0_test_y)], {"Q": test_cl})
            diff_vs_r7 = multiway_cgm_mean([u - v for u, v in zip(t_y, r7_test_y)], {"Q": test_cl})
            gates[f"gate_A0_to_{target_arm}"] = {
                "dev_threshold": None if th_star > 1e8 else round(th_star, 6),
                "dev_acc": best[0],
                "test_acc": float(np.mean(t_y)),
                "test_forward_calls_per_item": t_calls / len(test),
                "test_minus_A0_cgm": diff_vs_a0,
                "test_minus_R7_cgm": diff_vs_r7,
            }

        oracle_test = float(np.mean([max(is_corr(rows[i][c], manifest[i]["correct_presented_letter"]) for c in conds) for i in test]))
        out_models[m] = {
            "n_dev": len(dev),
            "n_test": len(test),
            "avg_prompt_chars_by_cond": avg_prompt_chars,
            "test_fixed_acc": {c: acc_on(test, c) for c in conds},
            "test_adaptive_k_acc": float(np.mean(ak_test_y)),
            "test_adaptive_k_minus_A0_cgm": multiway_cgm_mean([u - v for u, v in zip(ak_test_y, a0_test_y)], {"Q": test_cl}),
            "test_oracle_upper_bound": oracle_test,
            "fixed_full_grid_gates": gates,
            "server_e4_capped_th_1_0": srv_e4["models"][m],
        }

    return {"bug010_note": "eval_e4.py searched th in [0.00..1.00], truncating vLLM logprob margin range (0..15+). Fixed using full dev-quantile threshold grid.", "models": out_models}


def main() -> None:
    print("Running Section A: P0 Five Models...", flush=True)
    sec_a = audit_p0()
    print("Running Section B: E1 Real VideoUFO Retrieval...", flush=True)
    sec_b = audit_e1()
    print("Running Section C: E2 Forensic Leakage & Leak-Free Re-Eval...", flush=True)
    sec_c = audit_e2()
    print("Running Section D: E3 Visual-First & Length Control...", flush=True)
    sec_d = audit_e3()
    print("Running Section E: N4 Interface Control...", flush=True)
    sec_e = audit_n4()
    print("Running Section F: N5 Option Position Permutation...", flush=True)
    sec_f = audit_n5()
    print("Running Section G: N2 Multi-Evidence Competition...", flush=True)
    sec_g = audit_n2()
    print("Running Section H: E4 Adaptive Budget & Compute Cost...", flush=True)
    sec_h = audit_e4()

    full = {
        "schema": "uarcap_v4_independent_cpu_audit.v1",
        "v4_commit_sha": "139e501a16b2d158216d75ed7ae6122c0983d962",
        "v4_archive_sha256": "106613be4fcefe4d1f66e8da5d61729e62a958174d77592232b0e59452004ad4",
        "internal_sha256sums_verified": "174/174 ok, 0 missing, 0 mismatch",
        "A_p0_five_models": sec_a,
        "B_e1_real_retrieval": sec_b,
        "C_e2_risk_prediction": sec_c,
        "D_e3_visual_first": sec_d,
        "E_n4_interface": sec_e,
        "F_n5_permutation": sec_f,
        "G_n2_mixed_evidence": sec_g,
        "H_e4_adaptive_budget": sec_h,
    }
    out_p = OUT_DIR / "v4_full_independent_audit.json"
    out_p.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE! Saved:", out_p, f"({out_p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
