"""Extract exact P0 pairwise interactions, common-A0 flips, and known-wrong rates, then build unified FINAL_PAPER_NUMBER_PROVENANCE.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_stats_lib import exact_two_sided_z_p

V4 = Path(r"D:\Antigravity\UARCap_Final_Submission\v4_archive\extracted\uarcap_v4_24h_delivery")
OLD_PROV = Path(r"D:\Antigravity\uarcap_final_handoff\final_paper_blueprint\FINAL_PAPER_NUMBER_PROVENANCE.json")
AUDIT_V4 = Path(r"D:\Antigravity\UARCap_Final_Submission\audit\v4_full_independent_audit.json")
OUT_PROV = Path(r"D:\Antigravity\UARCap_Final_Submission\audit\FINAL_PAPER_NUMBER_PROVENANCE.json")


def main() -> None:
    old = json.loads(OLD_PROV.read_text(encoding="utf-8"))
    v4a = json.loads(AUDIT_V4.read_text(encoding="utf-8"))
    joint = json.loads((V4 / "02_P0_FIVE_MODEL/FIVE_MODEL_JOINT_RESULTS.json").read_text(encoding="utf-8"))
    n1 = json.loads((V4 / "06_CPU_ANALYSES/N1_RESULTS.json").read_text(encoding="utf-8"))

    # Print exact pairwise NEG-A0 and POS-A0 interactions + known-wrong + common A0
    print("=== P0 Pairwise NEG_minus_A0 Interactions ===")
    pw_neg = {}
    for k, v in joint["pairwise_model_x_condition_interactions"]["NEG_minus_A0"].items():
        z = float(v["z_multi_way_cgm"])
        ex = exact_two_sided_z_p(z)
        pw_neg[k] = {
            "n_common": v["n_frozen_common_items"],
            "model_i_delta": v["model_i_delta"],
            "model_j_delta": v["model_j_delta"],
            "interaction_i_minus_j": v["interaction_i_minus_j"],
            "se_multi_way_cgm": v["se_multi_way_cgm_psd"],
            "z": z,
            "p_display": ex["p_display"],
            "log10_p": ex["log10_p"],
            "holm_p": v["holm_p_pairwise_interaction"],
            "ci95_query_cluster_bootstrap": v["ci95_query_cluster_bootstrap"],
        }
        print(f"  {k:26s}: {v['interaction_i_minus_j']*100:+.2f}pp (SE={v['se_multi_way_cgm_psd']*100:.2f}, Holm={v['holm_p_pairwise_interaction']:.3e}, boot={[round(x*100,2) for x in v['ci95_query_cluster_bootstrap']]})")

    print("\n=== Per-model 5-model P0 summary (conditions + 728 A0 + known_wrong 2487 + no-video) ===")
    p0_models = {}
    for slug in ["qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama"]:
        pm = json.loads((V4 / f"02_P0_FIVE_MODEL/per_model/{slug}/V3_CLEAN_VIDHALLUC_RESULTS.json").read_text(encoding="utf-8"))
        node = pm["primary_model"] if pm.get("primary_model") else pm["secondary_model"]
        conds = node["conditions_frozen_primary"]
        c_prim = node["contrasts_primary_family"]
        kw = node.get("known_wrong_option_selection") or {}
        flips = node.get("conditional_flip_rates") or {}
        nv_raw = pm.get("no_video_diagnostics") or {}
        nv_clean: dict[str, Any] = {}
        if nv_raw:
            nv_clean["arms"] = nv_raw.get("by_diagnostic_frozen") or nv_raw.get("conditions_frozen_primary")
            nv_clean["contrasts"] = {}
            for ck, cv in (nv_raw.get("paired_common_denominator_contrasts") or nv_raw.get("paired_contrasts") or {}).items():
                if isinstance(cv, dict) and "z_multi_way_cgm" in cv:
                    ex = exact_two_sided_z_p(float(cv["z_multi_way_cgm"]))
                    cv = {**cv, "exact_log10_p": ex["log10_p"], "exact_p_display": ex["p_display"]}
                nv_clean["contrasts"][ck] = cv
        p0_models[slug] = {
            "conditions": conds,
            "primary_contrasts": c_prim,
            "conditional_flip_rates": flips,
            "known_wrong_2487": kw,
            "no_video": nv_clean,
        }
        a0_2783 = conds["A0"]["accuracy_frozen_primary"]
        neu_2783 = conds["NEU"]["accuracy_frozen_primary"]
        neg_2783 = conds["NEG"]["accuracy_frozen_primary"]
        pos_728 = conds["POS_EXTERNAL"]["accuracy_frozen_primary"]
        neg_a0 = c_prim["NEG_minus_A0"]
        pos_a0 = c_prim["POS_EXTERNAL_minus_A0"]
        kw_a0 = kw.get("A0", {}).get("rate")
        kw_neg = kw.get("NEG", {}).get("rate")
        fl_rate = flips.get("NEG_wrong_given_A0_correct", {}).get("rate")
        a0_728 = pos_a0.get("b_accuracy")
        print(f"  {slug:11s}: A0={a0_2783*100:.2f}% NEU={neu_2783*100:.2f}% NEG={neg_2783*100:.2f}% (NEG-A0={neg_a0['mean_difference']*100:+.2f}pp, Holm={neg_a0['holm_p_multi_way_cgm_primary']:.2e}) | 728 A0={a0_728*100:.2f}%->POS={pos_728*100:.2f}% (POS-A0={pos_a0['mean_difference']*100:+.2f}pp, Holm={pos_a0['holm_p_multi_way_cgm_primary']:.2e}) | A0c->NEG flip={fl_rate*100:.2f}% | KW_2487: {kw_a0*100:.2f}%->{kw_neg*100:.2f}%")

    # Inspect N1 keys for common A0 correct flips
    print("\n=== N1 extra keys ===")
    for k, v in n1.items():
        if k not in joint:
            print("  N1-only key:", k, str(v)[:300])
    if "common_a0_correct_flips" in joint:
        print("  joint common_a0:", str(joint["common_a0_correct_flips"])[:300])
    # Check where common_a0_correct lives inside joint or n1
    for k in joint:
        if "common" in k.lower() or "flip" in k.lower() or "cross" in k.lower():
            print("  joint key:", k, str(joint[k])[:450])

    # Build unified FINAL_PAPER_NUMBER_PROVENANCE.json
    provenance = {
        "schema": "uarcap_v4.final_paper_number_provenance.v1_0",
        "generated_utc": "2026-12-02T23:45:00+08:00",
        "canonical_commits": {
            "v4_final_24h_delivery_sha": "139e501a16b2d158216d75ed7ae6122c0983d962",
            "v4_archive_sha256": "106613be4fcefe4d1f66e8da5d61729e62a958174d77592232b0e59452004ad4",
            "v3_clean_results_delivery_sha": "659b1ca098f287f01d7521de2cbb11383fe4f131",
            "v3_clean_executed_source_sha": "ebf6cdb9dcda19564da90ab79b12781aa448b97f",
            "v3_five_expansion_source_sha": "9e5dc07752f74c3c5d7e35738dba09f0aa6dcbf5",
            "frozen_vidhalluc_manifest_sha256": "de98339ba89c8bba26698f5450b0d39122e0b8f4796ac19d0e83f121911def40",
            "historical_full_assets_handoff_sha": "61d550a51a08032bec175fff07060b3fb9675332",
        },
        "e2_leakage_detected": True,
        "strict_prohibitions": {
            **old["strict_prohibitions"],
            "e2_server_leaky_auroc_barred": "Server E2 AUROCs (0.9856, 0.9953, 0.9948, 0.9938, 0.9735, 0.9483) are INVALIDATED as pre-retrieval predictors by BUG-009 (leaked R1/R3 post-retrieval consistency + official-label-derived e1_stratum). Only strictly leak-free pre-retrieval numbers are admissible.",
        },
        "part1_v08_natural_retrieval_and_budget": old["part1_v08_natural_retrieval_and_budget"],
        "part2_carebench_cross_system_and_granularity": old["part2_carebench_cross_system_and_granularity"],
        "part3_p0_five_models_vidhalluc_clean": {
            "completion_receipt": v4a["A_p0_five_models"]["p0_completion"],
            "global_interactions": joint["global_model_x_condition_interactions"],
            "pairwise_NEG_minus_A0_interactions": pw_neg,
            "per_model": p0_models,
            "v3_two_model_common_1060_verified": old["part3_v3_clean_vidhalluc_tier_a"]["model_x_condition_interaction"],
        },
        "part4_e1_real_videoufo_retrieval_bridge": v4a["B_e1_real_retrieval"],
        "part5_n4_interface_control": v4a["E_n4_interface"],
        "part6_n5_option_position_permutation": v4a["F_n5_permutation"],
        "part7_e3_visual_first_mitigation": v4a["D_e3_visual_first"],
        "part8_n2_multi_evidence_competition": v4a["G_n2_mixed_evidence"],
        "part9_e2_risk_prediction_leak_free": v4a["C_e2_risk_prediction"],
        "part10_e4_adaptive_budget_fixed_grid": v4a["H_e4_adaptive_budget"],
        "manuscript_consistency_anchors": [
            "1,091,712",
            "69.81", "71.21", "68.27", "+1.40", "−1.54",
            "69.88", "68.62", "68.75",
            "156.39", "151.45", "141.59",
            "45.10", "50.55", "53.71", "+8.61",
            "94.83%", "94.75%", "94.18%", "83.58%", "39.06%",
            "92.89%", "91.70%", "85.52%", "68.20%", "22.28%",
            "−1.94", "−3.05", "−8.66", "−15.38", "−16.78",
            "97.39%", "98.21%", "98.76%", "97.66%", "89.84%",
            "+9.59", "+10.17",
            "−19.58", "−20.67", "50.00%", "33.00%",
            "+5.67", "−0.33", "−6.00", "−11.00", "−12.00",
            "0.7661",
        ],
    }
    OUT_PROV.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nWrote unified provenance JSON:", OUT_PROV, f"({OUT_PROV.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
