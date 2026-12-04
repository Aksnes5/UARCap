#!/usr/bin/env python3
"""
Assemble V3_0_MASTER_VERIFIED_DATA.json directly from frozen read-only sources:
  - Package 2 formal GPU results (commit 4037461fcad554574f040461f40577ec9a5b38b3)
  - Package 2 independent statistical recomputation (Phase 1-3)
  - Frozen G2-CPU retrospective audit (commit 5abffdc85b48ced8c19c66408a5b3f8b20ccfc5a)
  - Frozen B+ provenance inputs (commit 8d1718452052d2ca1776736adc09294b9b2057c6)
Also computes exact paired individual-item transition matrices (n=600 & n=527)
directly from raw 18,000 E-Real JSONL predictions (Section 4.4 compliance).
"""
from __future__ import annotations

import json
import pathlib
import shutil
from collections import Counter, defaultdict

ROOT = pathlib.Path(r"D:\Antigravity\UARCap_V3_0_Package2_Submission")
REV_DIR = pathlib.Path(r"D:\Antigravity\UARCap_Package2_Final_Independent_Review")
FORMAL_DIR = REV_DIR / "formal_results_repo" / "research" / "uarcap_pkg2_strengthening" / "results" / "formal_20261204"
PKG2_DEV = pathlib.Path(r"D:\Antigravity\UARCap_Final_Strengthening_Development\research\uarcap_pkg2_strengthening")
BPLUS_DIR = pathlib.Path(r"D:\Antigravity\UARCap_V2_3_1_BPLUS_Submission")

for sub in ["audit", "evidence_inputs", "figures/data", "latex/figures", "preview_pages", "scripts"]:
    (ROOT / sub).mkdir(parents=True, exist_ok=True)


def load_json(p: pathlib.Path):
    return json.loads(p.read_text(encoding="utf-8"))


def load_jsonl(p: pathlib.Path):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


# 1. Load frozen core JSONs
indep = load_json(REV_DIR / "UARCAP_PKG2_INDEPENDENT_STATISTICAL_RECOMPUTATION.json")
g1_formal = load_json(FORMAL_DIR / "analysis" / "G1_2X2_FORMAL_ANALYSIS.json")
ereal_formal = load_json(FORMAL_DIR / "analysis" / "EREAL_FORMAL_ANALYSIS.json")
g2_cpu = load_json(PKG2_DEV / "results" / "g2_cpu" / "G2_CPU_RETROSPECTIVE_AUDIT.json")
manifest = load_jsonl(PKG2_DEV / "manifests" / "EREAL_600_MANIFEST.jsonl")

# Copy compact read-only snapshots into evidence_inputs/ for standalone reproducibility
for src, dst_name in [
    (REV_DIR / "UARCAP_PKG2_INDEPENDENT_STATISTICAL_RECOMPUTATION.json", "PKG2_INDEPENDENT_RECOMPUTATION.json"),
    (FORMAL_DIR / "analysis" / "G1_2X2_FORMAL_ANALYSIS.json", "G1_2X2_FORMAL_ANALYSIS.json"),
    (FORMAL_DIR / "analysis" / "EREAL_FORMAL_ANALYSIS.json", "EREAL_FORMAL_ANALYSIS.json"),
    (FORMAL_DIR / "delivery" / "FINAL_DELIVERY_STATUS.json", "FINAL_DELIVERY_STATUS.json"),
    (FORMAL_DIR / "analysis" / "OUTPUT_VALIDATION_RECEIPT.json", "OUTPUT_VALIDATION_RECEIPT.json"),
    (PKG2_DEV / "results" / "g2_cpu" / "G2_CPU_RETROSPECTIVE_AUDIT.json", "G2_CPU_RETROSPECTIVE_AUDIT.json"),
    (BPLUS_DIR / "evidence_inputs" / "FINAL_P0_INDEPENDENT_RECOMPUTATION.json", "BPLUS_FINAL_P0_RECOMPUTATION.json"),
    (BPLUS_DIR / "evidence_inputs" / "FINAL_PAPER_NUMBER_PROVENANCE.json", "BPLUS_PAPER_NUMBER_PROVENANCE.json"),
    (BPLUS_DIR / "evidence_inputs" / "V2_CANONICAL_PROVENANCE.json", "BPLUS_V2_CANONICAL_PROVENANCE.json"),
    (BPLUS_DIR / "evidence_inputs" / "v4_full_independent_audit.json", "BPLUS_V4_FULL_AUDIT.json"),
    (BPLUS_DIR / "evidence_inputs" / "val497_paired_contrasts.csv", "BPLUS_val497_paired_contrasts.csv"),
    (BPLUS_DIR / "evidence_inputs" / "val497_top1_churn_downstream.csv", "BPLUS_val497_top1_churn_downstream.csv"),
]:
    shutil.copy2(src, ROOT / "evidence_inputs" / dst_name)

# Copy video6518 frames if needed (read-only)
frames_dst = ROOT / "evidence_inputs" / "frames"
frames_dst.mkdir(exist_ok=True)
for fp in (BPLUS_DIR / "evidence_inputs" / "frames").glob("*.png"):
    shutil.copy2(fp, frames_dst / fp.name)

# 2. Compute exact individual-item outcome category transition matrices from raw E-Real JSONLs
manifest_by_id = {r["item_id"]: r for r in manifest}
n527_ids = {r["item_id"] for r in manifest if r["ereal_meta"].get("distractor_presented_letter") is not None}
assert len(manifest_by_id) == 600 and len(n527_ids) == 527


def classify_pred(row: dict, mitem: dict) -> str:
    pred = row.get("parsed_letter")
    gt = mitem["correct_presented_letter"]
    dist = mitem["ereal_meta"].get("distractor_presented_letter")
    if pred == gt:
        return "GOLD"
    if dist is not None and pred == dist:
        return "DESIGNATED_DISTRACTOR"
    return "OTHER_DISTRACTOR"


model_raw_files = {
    "videollama": FORMAL_DIR / "formal" / "ereal_videollama" / "predictions.jsonl",
    "mistral": FORMAL_DIR / "formal" / "ereal_mistral" / "predictions.jsonl",
    "qwen35_9b": FORMAL_DIR / "formal" / "ereal_qwen35_9b" / "predictions.jsonl",
    "qwen35_27b": FORMAL_DIR / "formal" / "ereal_qwen35_27b" / "predictions.jsonl",
    "qwen38": FORMAL_DIR / "formal" / "ereal_qwen38" / "predictions.jsonl",
}

CATS = ["GOLD", "DESIGNATED_DISTRACTOR", "OTHER_DISTRACTOR"]
CONDS = ["S1_NEU", "S1_NEG", "R6_NEU_TOP1", "R6_NEU_TOP7", "R6_NEG_TOP1", "R6_NEG_TOP7"]
individual_transitions = {}

for mkey, fpath in model_raw_files.items():
    rows = load_jsonl(fpath)
    assert len(rows) == 3600, f"{mkey} expected 3600 got {len(rows)}"
    by_cond = defaultdict(dict)
    for r in rows:
        sid = r["item_id"]
        by_cond[r["condition"]][sid] = classify_pred(r, manifest_by_id[sid])

    m_out = {}
    for denom_label, id_set in [("n600", set(manifest_by_id.keys())), ("n527", n527_ids)]:
        dist_per_cond = {}
        for cond in CONDS:
            c = Counter(by_cond[cond][sid] for sid in id_set)
            dist_per_cond[cond] = {k: c.get(k, 0) for k in CATS}
        trans = {}
        for target_cond in ["R6_NEG_TOP1", "R6_NEG_TOP7"]:
            mat = {a: {b: 0 for b in CATS} for a in CATS}
            for sid in id_set:
                a = by_cond["S1_NEG"][sid]
                b = by_cond[target_cond][sid]
                mat[a][b] += 1
            trans[f"S1_NEG_to_{target_cond}"] = mat
        avg_mat = {
            a: {
                b: 0.5 * (trans["S1_NEG_to_R6_NEG_TOP1"][a][b] + trans["S1_NEG_to_R6_NEG_TOP7"][a][b])
                for b in CATS
            }
            for a in CATS
        }
        trans["S1_NEG_to_R6_NEG_AVG"] = avg_mat
        m_out[denom_label] = {
            "n": len(id_set),
            "distributions": dist_per_cond,
            "transitions": trans,
        }
    individual_transitions[mkey] = m_out

# Verify lexical stratification exact counts (case-insensitive substring match over 6 real captions)
stratum_counts = Counter()
for r in manifest:
    caps = " || ".join(r["ereal_meta"]["r6_real_captions"]).lower()
    ca = r["correct_action"].strip().lower()
    na = r["negative_action"].strip().lower()
    has_g = ca in caps
    has_n = na in caps
    if has_g and has_n:
        stratum_counts["BOTH"] += 1
    elif has_g:
        stratum_counts["GOLD_ONLY"] += 1
    elif has_n:
        stratum_counts["NEG_ONLY"] += 1
    else:
        stratum_counts["NEITHER"] += 1

master = {
    "git_commits": {
        "frozen_bplus": "8d1718452052d2ca1776736adc09294b9b2057c6",
        "pkg2_frozen_code": "5abffdc85b48ced8c19c66408a5b3f8b20ccfc5a",
        "pkg2_formal_results": "4037461fcad554574f040461f40577ec9a5b38b3",
        "route_f_archived": "6004b8846e27dd465d7aae092cf34afac7d5315c",
    },
    "g1_2x2_formal": g1_formal,
    "ereal_formal": ereal_formal,
    "independent_recomputation": indep,
    "g2_cpu_retrospective": g2_cpu,
    "individual_category_transitions": individual_transitions,
    "lexical_stratum_counts_600": dict(stratum_counts),
}

out_path = ROOT / "audit" / "V3_0_MASTER_VERIFIED_DATA.json"
out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

# Print exact summary
print("=== G1-2x2 ARMS (PTB CIDEr x100) ===")
for arm, val in g1_formal["arm_means_cider"].items():
    print(f"  {arm}: {val:.4f}")
print("=== G1-2x2 CONTRASTS ===")
for k, c in g1_formal["contrasts"].items():
    print(f"  {k}: {c}")
print("=== G1-2x2 STRING CHANGES ===")
for k, v in g1_formal["paired_string_vs_cider_breakdowns"].items():
    print(f"  {k}: {v}")

print("\n=== E-REAL ALL 6 CELL ACCURACIES (%) & CONTRASTS ===")
for m in ["videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38"]:
    ef = ereal_formal["models"][m]
    ca = ef["cell_accuracies_pct"]
    print(f"\n[{m}] cells: S1_NEU={ca['S1_NEU']:.2f}, S1_NEG={ca['S1_NEG']:.2f}, R6_NEU_T1={ca['R6_NEU_TOP1']:.2f}, R6_NEU_T7={ca['R6_NEU_TOP7']:.2f}, R6_NEG_T1={ca['R6_NEG_TOP1']:.2f}, R6_NEG_T7={ca['R6_NEG_TOP7']:.2f}")
    for k, c in ef["contrasts"].items():
        print(f"  {k:24s}: est={c['estimate']:+.3f}, wald_ci={c['ci95_wald']}, boot_ci={c['ci95_boot_envelope']}, p={c['p_float']:.4g}, holm={c.get('holm_p','-')}")
    pm = indep["phase3_e_real"]["per_model"][m]
    print(f"  indep_keys: {list(pm.keys())}")
    for extra_k in ["neither_stratum", "r6_strata_h2", "distractor_uptake_n600", "distractor_uptake_n527", "wrapper_s1_minus_p0", "neu_slot_main_effect"]:
        if extra_k in pm:
            print(f"  {extra_k}: {pm[extra_k]}")

print("\n=== E-REAL H4 ===")
print(" ", ereal_formal.get("H4_qwen35_27b_minus_9b_pack", indep["phase3_e_real"]["H4_qwen35_27b_minus_9b_pack_split"]))

print("\n=== VIDEO-LLAMA EXACT INDIVIDUAL TRANSITIONS (S1_NEG -> R6_NEG) ===")
for denom in ["n600", "n527"]:
    d = individual_transitions["videollama"][denom]
    print(f"  Denominator {denom} (n={d['n']}):")
    for cond in ["S1_NEU", "S1_NEG", "R6_NEU_TOP1", "R6_NEU_TOP7", "R6_NEG_TOP1", "R6_NEG_TOP7"]:
        print(f"    {cond:12s}: {d['distributions'][cond]}")
    print("    S1_NEG->T1 :", d["transitions"]["S1_NEG_to_R6_NEG_TOP1"])
    print("    S1_NEG->T7 :", d["transitions"]["S1_NEG_to_R6_NEG_TOP7"])
    print("    S1_NEG->AVG:", d["transitions"]["S1_NEG_to_R6_NEG_AVG"])

print("\n=== LEXICAL STRATA (n=600) ===", dict(stratum_counts))
print("SAVED:", out_path)
