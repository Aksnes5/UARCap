"""Print concise, exact, verified tables for all 8 sections of the V4 independent CPU audit."""
import json
from pathlib import Path

V4 = Path(r"D:\Antigravity\UARCap_Final_Submission\v4_archive\extracted\uarcap_v4_24h_delivery")
A = json.loads(Path(r"D:\Antigravity\UARCap_Final_Submission\audit\v4_full_independent_audit.json").read_text(encoding="utf-8"))
J = json.loads((V4 / "02_P0_FIVE_MODEL/FIVE_MODEL_JOINT_RESULTS.json").read_text(encoding="utf-8"))

print("================ SECTION A: P0 FIVE MODELS ================")
print("V3 local SHA check:", A["A_p0_five_models"]["v3_local_raw_sha_check"]["qwen38_local_lf_match"], A["A_p0_five_models"]["v3_local_raw_sha_check"]["videollama_local_lf_match"])
pw_neg = J["pairwise_model_x_condition_interactions"]["NEG_minus_A0"]
print("Pairwise NEG-A0 interactions keys sample:", list(next(iter(pw_neg.values())).keys()))
for k, v in pw_neg.items():
    print(f"  {k:28s}: diff={v.get('diff', v.get('delta'))} se={v.get('se_cluster', v.get('se_multi_way_cgm', v.get('se')))} p={v.get('p_cluster', v.get('p_multi_way_cgm_wald', v.get('p')))} holm={v.get('holm_p')} ci={v.get('ci95_cluster_bootstrap', v.get('ci95_conservative_cluster_envelope'))}")

print("\nPer-model known-wrong (2487) & common-A0-correct:")
for slug in ["qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama"]:
    pm = json.loads((V4 / f"02_P0_FIVE_MODEL/per_model/{slug}/V3_CLEAN_VIDHALLUC_RESULTS.json").read_text(encoding="utf-8"))
    node = pm["primary_model"] if pm.get("primary_model") else pm["secondary_model"]
    kw = node.get("known_wrong_option_selection") or {}
    c728 = node.get("conditions_on_728") or {}
    print(f"  {slug:12s} A0_728={c728.get('A0',{}).get('primary_accuracy')} POS_728={c728.get('POS_EXTERNAL',{}).get('primary_accuracy')} KW={json.dumps(kw)[:180]}")

print("\n================ SECTION B: E1 REAL RETRIEVAL ================")
eb = A["B_e1_real_retrieval"]
print("Overlap/Provenance:", json.dumps(eb["provenance_and_overlap_audit"], indent=2))
for m, info in eb["models"].items():
    cu = info["contrasts_unweighted"]["R7_minus_A0"]
    cw = info["contrasts_weighted"]["R7_minus_A0"]
    c1u = info["contrasts_unweighted"]["R1_minus_A0"]
    c1w = info["contrasts_weighted"]["R1_minus_A0"]
    print(f"  {m:11s} A0={info['accuracy_unweighted']['A0']['accuracy']:.4f} R1={info['accuracy_unweighted']['R1']['accuracy']:.4f} R3={info['accuracy_unweighted']['R3']['accuracy']:.4f} R7={info['accuracy_unweighted']['R7']['accuracy']:.4f} | unW R7-A0={cu['estimate']*100:+.2f}pp (Holm={cu['holm_p']:.3g}) | W R7-A0={cw['estimate']*100:+.2f}pp (Holm={cw['holm_p']:.3g}) | trans={info['transitions_A0_to_R7']} | v3_a0_match={info['a0_agreement_with_v3_clean_of_600']}")

print("\n================ SECTION C: E2 LEAKAGE AUDIT (BUG-009) ================")
ec = A["C_e2_risk_prediction"]
for m, info in ec["per_model_audit"].items():
    print(f"\n  Model {m} (dev={info['n_dev']}, test={info['n_test']}, src_overlap={info['dev_test_source_overlap']}):")
    for tname, tv in info["targets"].items():
        def fmt(x):
            if not isinstance(x, dict) or x.get("auroc") is None:
                return f"N/A({x.get('status','none') if isinstance(x,dict) else ''})"
            ci = x.get("auroc_ci95")
            cis = f"[{ci[0]:.3f},{ci[1]:.3f}]" if ci else ""
            return f"AUC={x['auroc']:.4f}{cis} AP={x['auprc']:.4f} p_perm={x['perm_p_auroc']:.3g}"
        print(f"    {tname:26s} (dev+={tv['n_pos_dev']}, test+={tv['n_pos_test']}):")
        print(f"      LEAKY_SRV : {fmt(tv['server_leaky_reproduction'])}")
        print(f"      PRE_ALL   : {fmt(tv['strict_pre_retrieval_all_LR'])}")
        print(f"      PRE_GEOM  : {fmt(tv['strict_pre_retrieval_geom_only_LR'])}")
        print(f"      PRE_CONF  : {fmt(tv['strict_pre_retrieval_single_low_A0_margin'])}")
        print(f"      POST_3CALL: {fmt(tv['post_retrieval_3call_consistency_only'])}")
print("  VL full 2783 A0-margin -> NEG flip diagnostic:", ec["conditional_diagnostic_full_vl_2783_a0_margin_to_neg_flip"])

print("\n================ SECTION D: E3 VISUAL-FIRST ================")
ed = A["D_e3_visual_first"]
print("Prompts:", json.dumps(ed["prompt_arms_verified"], indent=2))
for m, info in ed["models"].items():
    print(f"\n  Model {m} (std A0 E1 match={info['standard_a0_from_e1_raw_match_check']['exact_match']}):")
    print("    STD:", {k: round(v["accuracy"], 4) for k, v in info["standard_from_server_e3_json"].items()})
    print("    VF :", {k: round(v, 4) for k, v in info["accuracies_raw"]["VF"].items()})
    print("    LM :", {k: round(v, 4) for k, v in info["accuracies_raw"]["LM"].items()})
    print("    Point vs STD:", json.dumps(info["point_summary_vs_standard"]["DID_NEG_VF_minus_STD_point"]),
          "LM_DiD_vs_STD:", info["point_summary_vs_standard"]["DID_NEG_LM_minus_STD_point"],
          "POS_VF_DiD_vs_STD:", info["point_summary_vs_standard"]["DID_POS_VF_minus_STD_point"])
    for ck in ["VF_NEG_minus_VF_A0", "LM_NEG_minus_LM_A0", "DID_NEG_VF_minus_LM", "VF_NEG_minus_LM_NEG", "VF_A0_minus_LM_A0", "DID_POS_VF_minus_LM", "DID_R7_VF_minus_LM", "DID_R7_VF_minus_STD"]:
        c = info["raw_paired_cgm_contrasts"][ck]
        print(f"    {ck:24s}: {c['estimate']*100:+.2f}pp (SE={c['se_cgm']*100:.2f}, p={c['p_display']}, holm6={c.get('holm_p_primary6')}, boot=[{c['ci95_cluster_bootstrap_envelope'][0]*100:+.2f},{c['ci95_cluster_bootstrap_envelope'][1]*100:+.2f}])")

print("\n================ SECTION E: N4 INTERFACE ================")
ee = A["E_n4_interface"]
print(f"  n_dec={ee['n_decisions']}, n_ok={ee['n_ok']}, missing_top5_opts={ee['n_options_missing_top5']}/{ee['n_total_options']}")
print("  OPT mean:", {k: round(v["accuracy"], 4) for k, v in ee["opt_cont_mean_accuracy"].items()})
print("  OPT sum :", {k: round(v["accuracy"], 4) for k, v in ee["opt_cont_sum_accuracy"].items()})
print("  GEN from server N4:", {k: v["gen_letter_accuracy"] for k, v in ee["server_n4_summary_with_gen_letter"]["by_condition"].items()})
for ck, c in ee["opt_within_interface_contrasts"].items():
    print(f"  {ck:24s}: {c['estimate']*100:+.2f}pp (p={c['p_display']}, boot=[{c['ci95_cluster_bootstrap_envelope'][0]*100:+.2f},{c['ci95_cluster_bootstrap_envelope'][1]*100:+.2f}])")

print("\n================ SECTION F: N5 PERMUTATION ================")
ef = A["F_n5_permutation"]
print(f"  n={ef['n_items']}, avg A0={ef['position_averaged_A0']:.4f}, avg NEG={ef['position_averaged_NEG']:.4f}")
for k in ["position_averaged_NEG_minus_A0_cgm", "perm0_matched_300_NEG_minus_A0_cgm", "balanced_minus_perm0_cgm"]:
    c = ef[k]
    print(f"  {k:36s}: {c['estimate']*100:+.2f}pp (p={c['p_display']}, boot=[{c['ci95_cluster_bootstrap_envelope'][0]*100:+.2f},{c['ci95_cluster_bootstrap_envelope'][1]*100:+.2f}])")
print("  Semantic consistency (BUG-014 clarified):", ef["semantic_consistency_bug014_clarified"])
for pk, pv in ef["per_permutation"].items():
    print(f"  {pk}: A0={pv['A0']:.4f}, NEG={pv['NEG']:.4f}, diff={pv['NEG_minus_A0']['estimate']*100:+.2f}pp, neg_sel_A0={pv['neg_action_selection_A0']:.4f}->NEG={pv['neg_action_selection_NEG']:.4f}, letters={pv['parsed_letter_dist_A0']}")

print("\n================ SECTION G: N2 MIXED EVIDENCE ================")
eg = A["G_n2_mixed_evidence"]
print("  order_swap_length_symmetry_verified:", eg["order_swap_length_symmetry_verified"])
for m, info in eg["models"].items():
    accs = {k: round(v["accuracy"], 4) for k, v in info["accuracies"].items()}
    print(f"\n  Model {m}: {accs}")
    for ck in ["MIX_POS_NEG_minus_MIX_NEG_POS", "MIX_NEU_NEG_minus_MIX_NEG_NEU", "MIX_POS_NEG_minus_MIX_NEU_NEG", "MIX_POS_NEG_minus_A0", "MIX_NEU_NEG_NEU_minus_A0"]:
        c = info["raw_contrasts_cgm"][ck]
        print(f"    {ck:32s}: {c['estimate']*100:+.2f}pp (p={c['p_display']}, holm={c['holm_p']:.3g}, boot=[{c['ci95_cluster_bootstrap_envelope'][0]*100:+.2f},{c['ci95_cluster_bootstrap_envelope'][1]*100:+.2f}])")

print("\n================ SECTION H: E4 ADAPTIVE BUDGET (BUG-010 FIXED) ================")
eh = A["H_e4_adaptive_budget"]
for m, info in eh["models"].items():
    g7 = info["fixed_full_grid_gates"]["gate_A0_to_R7"]
    g1 = info["fixed_full_grid_gates"]["gate_A0_to_R1"]
    print(f"  {m:11s} Test: A0={info['test_fixed_acc']['A0']:.4f} R1={info['test_fixed_acc']['R1']:.4f} R3={info['test_fixed_acc']['R3']:.4f} R7={info['test_fixed_acc']['R7']:.4f} | AdapK={info['test_adaptive_k_acc']:.4f} | GateR7={g7['test_acc']:.4f}(th={g7['dev_threshold']},calls={g7['test_forward_calls_per_item']:.3f}) | GateR1={g1['test_acc']:.4f}(th={g1['dev_threshold']},calls={g1['test_forward_calls_per_item']:.3f}) | Oracle={info['test_oracle_upper_bound']:.4f}")
