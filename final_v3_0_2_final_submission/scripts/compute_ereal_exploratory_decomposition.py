#!/usr/bin/env python3
"""
Standalone independent CPU verification of the post-hoc exploratory paired
decomposition of E-Real H2 across all 5 frozen models (18,000 raw rows, commit 4037461f):
  G_NEU = 0.5*(R6_NEU_TOP1 + R6_NEU_TOP7) - S1_NEU
  G_NEG = 0.5*(R6_NEG_TOP1 + R6_NEG_TOP7) - S1_NEG
  H2    = G_NEG - G_NEU  (exact algebraic identity; NOT new independent evidence)

Stratifies the 600 items into four mutually exclusive baseline-defined groups
based on (S1_NEU, S1_NEG) correctness: 1->1, 1->0, 0->1, 0->0.
Computes exact within-group rates, overall 600-item weighted contributions,
exact identity residuals vs. frozen formal server H2, and 2-way CGM SE/CIs
(unadjusted exploratory) with cluster-bootstrap envelopes (B=2,000).
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
from collections import defaultdict

import numpy as np
from scipy.stats import norm

ROOT = pathlib.Path(r"D:\Antigravity\UARCap_V3_0_2_Final_Submission")
FORMAL_DIR = pathlib.Path(
    r"D:\Antigravity\UARCap_Package2_Final_Independent_Review\formal_results_repo"
    r"\research\uarcap_pkg2_strengthening\results\formal_20261204"
)
MANIFEST_P = pathlib.Path(
    r"D:\Antigravity\UARCap_Final_Strengthening_Development"
    r"\research\uarcap_pkg2_strengthening\manifests\EREAL_600_MANIFEST.jsonl"
)

manifest = [json.loads(l) for l in MANIFEST_P.read_text(encoding="utf-8").splitlines() if l.strip()]
item_ids = [r["item_id"] for r in manifest]
c_src = [r["source_id"] for r in manifest]
c_clip = [r["ereal_meta"]["top1_real_clip"] for r in manifest]
formal_ereal = json.loads((ROOT / "evidence_inputs" / "EREAL_FORMAL_ANALYSIS.json").read_text(encoding="utf-8"))
assert len(item_ids) == 600


def one_way_var(x: np.ndarray, clusters: list[str]) -> float:
    n = len(x)
    xc = x - x.mean()
    sums = defaultdict(float)
    for xi, cl in zip(xc, clusters):
        sums[cl] += xi
    return float(sum(v * v for v in sums.values()) / (n * n))


def cgm_var_2way(x: np.ndarray, c1: list[str], c2: list[str]) -> float:
    v1 = one_way_var(x, c1)
    v2 = one_way_var(x, c2)
    c12 = [f"{a}||{b}" for a, b in zip(c1, c2)]
    v12 = one_way_var(x, c12)
    return max(v1 + v2 - v12, max(v1, v2))


def cgm_cov_2way(x: np.ndarray, y: np.ndarray, c1: list[str], c2: list[str]) -> float:
    n = len(x)
    xc, yc = x - x.mean(), y - y.mean()
    def cov1(cl):
        sx, sy = defaultdict(float), defaultdict(float)
        for a, b, c in zip(xc, yc, cl):
            sx[c] += a
            sy[c] += b
        return float(sum(sx[k] * sy[k] for k in sx) / (n * n))
    c12 = [f"{a}||{b}" for a, b in zip(c1, c2)]
    return cov1(c1) + cov1(c2) - cov1(c12)


def boot_envelope_2way(x: np.ndarray, c1: list[str], c2: list[str], B: int = 2000, seed: int = 20261204) -> list[float]:
    rng = np.random.default_rng(seed)
    lo_all, hi_all = [], []
    for cl in (c1, c2):
        groups = defaultdict(list)
        for idx, cid in enumerate(cl):
            groups[cid].append(idx)
        keys = list(groups.keys())
        g_sums = np.array([x[groups[k]].sum() for k in keys], dtype=float)
        g_lens = np.array([len(groups[k]) for k in keys], dtype=float)
        K = len(keys)
        draws = rng.integers(0, K, size=(B, K))
        means = g_sums[draws].sum(axis=1) / g_lens[draws].sum(axis=1)
        lo_all.append(float(np.percentile(means, 2.5)))
        hi_all.append(float(np.percentile(means, 97.5)))
    return [round(min(lo_all), 3), round(max(hi_all), 3)]


def summarize_2way(x_pp: np.ndarray, seed: int) -> dict:
    est = float(x_pp.mean())
    var = cgm_var_2way(x_pp, c_src, c_clip)
    se = math.sqrt(max(var, 0.0))
    z = est / se if se > 0 else 0.0
    p = float(2.0 * norm.sf(abs(z))) if se > 0 else 1.0
    return {
        "estimate_raw": round(est, 6),
        "estimate_pp": round(est, 3),
        "se_cgm_pp": round(se, 3),
        "ci95_wald": [round(est - 1.959964 * se, 3), round(est + 1.959964 * se, 3)],
        "ci95_boot_envelope": boot_envelope_2way(x_pp, c_src, c_clip, B=2000, seed=seed),
        "z": round(z, 3),
        "p_unadjusted": p,
    }


MODELS = [
    ("videollama", "Video-LLaMA/EVCap-7B"),
    ("mistral", "Mistral-Small-3.2-24B-FP8"),
    ("qwen35_9b", "Qwen3.5-9B"),
    ("qwen35_27b", "Qwen3.5-27B-FP8"),
    ("qwen38", "Qwen3.8-27B-FP8"),
]

GROUPS = [
    ("1->1", "Both correct in S1", lambda a, b: (a == 100.0) & (b == 100.0)),
    ("1->0", "S1 conflict victim (NEU right, NEG wrong)", lambda a, b: (a == 100.0) & (b == 0.0)),
    ("0->1", "S1 NEG-only right (NEU wrong, NEG right)", lambda a, b: (a == 0.0) & (b == 100.0)),
    ("0->0", "Both wrong in S1", lambda a, b: (a == 0.0) & (b == 0.0)),
]

out_json = {
    "schema": "UARCAP_V3_0_2_EREAL_EXPLORATORY_PAIRED_DECOMPOSITION",
    "analysis_status": "POST_HOC_EXPLORATORY_ALGEBRAIC_DECOMPOSITION",
    "note": (
        "Algebraic re-expression H2 = G_NEG - G_NEU over the frozen 18,000 raw E-Real rows "
        "(commit 4037461f). NOT a new pre-registered primary endpoint and NOT new independent evidence. "
        "R6 uses the frozen equal-weighted average of TOP1 and TOP7, so slot-averaged correct counts "
        "may contain half-integers (0.5) representing items correct at exactly one of the two slots."
    ),
    "models": {},
}

csv_rows = []

for m_idx, (mkey, mlabel) in enumerate(MODELS):
    rows = [
        json.loads(l)
        for l in (FORMAL_DIR / "formal" / f"ereal_{mkey}" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert len(rows) == 3600
    by_c = defaultdict(dict)
    for r in rows:
        by_c[r["condition"]][r["item_id"]] = 100.0 if r["is_correct"] else 0.0

    s1_neu = np.array([by_c["S1_NEU"][i] for i in item_ids])
    s1_neg = np.array([by_c["S1_NEG"][i] for i in item_ids])
    r6_neu_t1 = np.array([by_c["R6_NEU_TOP1"][i] for i in item_ids])
    r6_neu_t7 = np.array([by_c["R6_NEU_TOP7"][i] for i in item_ids])
    r6_neg_t1 = np.array([by_c["R6_NEG_TOP1"][i] for i in item_ids])
    r6_neg_t7 = np.array([by_c["R6_NEG_TOP7"][i] for i in item_ids])
    r6_neu = 0.5 * (r6_neu_t1 + r6_neu_t7)
    r6_neg = 0.5 * (r6_neg_t1 + r6_neg_t7)

    g_neu = r6_neu - s1_neu
    g_neg = r6_neg - s1_neg
    h2 = g_neg - g_neu

    formal_h2_pp_exact = float(formal_ereal["per_model"][mkey]["accuracy_contrasts"]["H2_Delta_dilute_matched"]["estimate_raw"]) * 100.0
    formal_h2_pp_disp = float(formal_ereal["per_model"][mkey]["accuracy_contrasts"]["H2_Delta_dilute_matched"]["estimate"])
    assert abs(float(h2.mean()) - formal_h2_pp_exact) < 5e-4, f"{mkey}: {h2.mean()} vs {formal_h2_pp_exact}"

    v_neu = cgm_var_2way(g_neu, c_src, c_clip)
    v_neg = cgm_var_2way(g_neg, c_src, c_clip)
    cov_cgm = cgm_cov_2way(g_neu, g_neg, c_src, c_clip)
    corr_cgm = cov_cgm / math.sqrt(v_neu * v_neg) if v_neu > 0 and v_neg > 0 else 0.0
    corr_item = float(np.corrcoef(g_neu, g_neg)[0, 1])

    s_gneu = summarize_2way(g_neu, seed=1000 + m_idx * 10 + 1)
    s_gneg = summarize_2way(g_neg, seed=1000 + m_idx * 10 + 2)
    s_h2 = summarize_2way(h2, seed=1000 + m_idx * 10 + 3)

    # Point-estimate shares of H2 = G_NEG + (-G_NEU)
    h2_raw = float(h2.mean())
    share_neg = (float(g_neg.mean()) / h2_raw * 100.0) if abs(h2_raw) > 1e-6 else None
    share_neg_neu = (-float(g_neu.mean()) / h2_raw * 100.0) if abs(h2_raw) > 1e-6 else None

    strata_dict = {}
    sum_n = 0
    sum_c_gneu = 0.0
    sum_c_gneg = 0.0
    sum_c_h2 = 0.0

    for gcode, gdesc, fn in GROUPS:
        mask = fn(s1_neu, s1_neg)
        n_g = int(mask.sum())
        sum_n += n_g
        w_pct = 100.0 * n_g / 600.0
        r6_neu_acc = float(r6_neu[mask].mean()) if n_g > 0 else 0.0
        r6_neg_acc = float(r6_neg[mask].mean()) if n_g > 0 else 0.0
        r6_neu_slot_avg_cnt = float(r6_neu[mask].sum() / 100.0) if n_g > 0 else 0.0
        r6_neg_slot_avg_cnt = float(r6_neg[mask].sum() / 100.0) if n_g > 0 else 0.0
        cond_gneu = float(g_neu[mask].mean()) if n_g > 0 else 0.0
        cond_gneg = float(g_neg[mask].mean()) if n_g > 0 else 0.0
        cond_h2 = float(h2[mask].mean()) if n_g > 0 else 0.0
        c_gneu = float(g_neu[mask].sum() / 600.0)
        c_gneg = float(g_neg[mask].sum() / 600.0)
        c_h2 = float(h2[mask].sum() / 600.0)
        sum_c_gneu += c_gneu
        sum_c_gneg += c_gneg
        sum_c_h2 += c_h2

        strata_dict[gcode] = {
            "description": gdesc,
            "n": n_g,
            "cohort_share_pct": round(w_pct, 2),
            "r6_neu_acc_pct": round(r6_neu_acc, 2),
            "r6_neg_acc_pct": round(r6_neg_acc, 2),
            "r6_neu_slot_avg_correct_count": round(r6_neu_slot_avg_cnt, 1),
            "r6_neg_slot_avg_correct_count": round(r6_neg_slot_avg_cnt, 1),
            "cond_G_NEU_pp": round(cond_gneu, 2),
            "cond_G_NEG_pp": round(cond_gneg, 2),
            "cond_H2_pp": round(cond_h2, 2),
            "weighted_contrib_G_NEU_pp": round(c_gneu, 3),
            "weighted_contrib_G_NEG_pp": round(c_gneg, 3),
            "weighted_contrib_H2_pp": round(c_h2, 3),
        }

        csv_rows.append({
            "model_key": mkey,
            "model_label": mlabel,
            "group": gcode,
            "n": n_g,
            "cohort_share_pct": f"{w_pct:.2f}",
            "r6_neu_acc_pct": f"{r6_neu_acc:.2f}",
            "r6_neg_acc_pct": f"{r6_neg_acc:.2f}",
            "r6_neu_slot_avg_cnt": f"{r6_neu_slot_avg_cnt:.1f}",
            "r6_neg_slot_avg_cnt": f"{r6_neg_slot_avg_cnt:.1f}",
            "cond_G_NEU_pp": f"{cond_gneu:+.2f}",
            "cond_G_NEG_pp": f"{cond_gneg:+.2f}",
            "cond_H2_pp": f"{cond_h2:+.2f}",
            "weighted_contrib_G_NEU_pp": f"{c_gneu:+.3f}",
            "weighted_contrib_G_NEG_pp": f"{c_gneg:+.3f}",
            "weighted_contrib_H2_pp": f"{c_h2:+.3f}",
        })

    assert sum_n == 600
    resid_h2 = abs(sum_c_h2 - float(h2.mean()))
    resid_h2_vs_server = abs(sum_c_h2 - formal_h2_pp_disp)
    resid_gneu = abs(sum_c_gneu - float(g_neu.mean()))
    resid_gneg = abs(sum_c_gneg - float(g_neg.mean()))
    assert resid_h2 < 1e-12 and resid_h2_vs_server < 5e-4 and resid_gneu < 1e-12 and resid_gneg < 1e-12

    out_json["models"][mkey] = {
        "label": mlabel,
        "S1_NEU_pct": round(float(s1_neu.mean()), 3),
        "R6_NEU_avg_pct": round(float(r6_neu.mean()), 3),
        "S1_NEG_pct": round(float(s1_neg.mean()), 3),
        "R6_NEG_avg_pct": round(float(r6_neg.mean()), 3),
        "G_NEU": s_gneu,
        "G_NEG": s_gneg,
        "H2_recomputed": s_h2,
        "H2_formal_server_estimate_pp": formal_h2_pp_disp,
        "H2_formal_server_ci95_boot": formal_ereal["per_model"][mkey]["accuracy_contrasts"]["H2_Delta_dilute_matched"]["ci95_boot_envelope"],
        "H2_formal_server_holm_p": formal_ereal["per_model"][mkey]["accuracy_contrasts"]["H2_Delta_dilute_matched"]["holm_p"],
        "H2_formal_classification": formal_ereal["per_model"][mkey]["outcome_interpretation"]["classification"],
        "algebraic_point_shares_of_H2_pct": {
            "from_G_NEG": round(share_neg, 1) if share_neg is not None else None,
            "from_minus_G_NEU": round(share_neg_neu, 1) if share_neg_neu is not None else None,
        },
        "paired_dependence": {
            "item_pearson_r": round(corr_item, 3),
            "cgm_corr_r": round(corr_cgm, 3),
            "var_ratio_H2_over_sum": round(cgm_var_2way(h2, c_src, c_clip) / (v_neu + v_neg), 3),
        },
        "identity_residuals_pp": {
            "H2_sum_minus_exact_mean": float(f"{resid_h2:.2e}"),
            "H2_sum_minus_server_rounded3dp": round(resid_h2_vs_server, 6),
            "G_NEU_sum_minus_mean": float(f"{resid_gneu:.2e}"),
            "G_NEG_sum_minus_mean": float(f"{resid_gneg:.2e}"),
        },
        "baseline_strata": strata_dict,
    }

json_path = ROOT / "audit" / "EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.json"
csv_path = ROOT / "audit" / "EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.csv"
json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

with csv_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
    w.writeheader()
    w.writerows(csv_rows)

print("SAVED:", json_path.name, "and", csv_path.name)
for mkey, _ in MODELS:
    md = out_json["models"][mkey]
    print(f"\n[{mkey}] G_NEU={md['G_NEU']['estimate_pp']:+.3f} {md['G_NEU']['ci95_boot_envelope']} | G_NEG={md['G_NEG']['estimate_pp']:+.3f} {md['G_NEG']['ci95_boot_envelope']} | H2={md['H2_formal_server_estimate_pp']:+.3f} | resid={md['identity_residuals_pp']['H2_sum_minus_exact_mean']:.1e} | r={md['paired_dependence']['item_pearson_r']:+.3f}/{md['paired_dependence']['cgm_corr_r']:+.3f}")
    if mkey == "qwen35_9b":
        print("  Qwen3.5-9B algebraic shares of H2:", md["algebraic_point_shares_of_H2_pct"])
    for g in ["1->1", "1->0", "0->1", "0->0"]:
        sg = md["baseline_strata"][g]
        print(f"  {g:4s} n={sg['n']:3d} ({sg['cohort_share_pct']:5.2f}%) R6_NEU={sg['r6_neu_acc_pct']:6.2f}% ({sg['r6_neu_slot_avg_correct_count']:5.1f}) R6_NEG={sg['r6_neg_acc_pct']:6.2f}% ({sg['r6_neg_slot_avg_correct_count']:5.1f}) | cond G_NEU={sg['cond_G_NEU_pp']:+6.2f} G_NEG={sg['cond_G_NEG_pp']:+6.2f} | contrib H2={sg['weighted_contrib_H2_pp']:+6.3f}pp")
