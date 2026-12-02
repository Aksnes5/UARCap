import json
from pathlib import Path

V4 = Path(r"D:\Antigravity\UARCap_Final_Submission\v4_archive\extracted\uarcap_v4_24h_delivery")
j = json.loads((V4 / "02_P0_FIVE_MODEL/FIVE_MODEL_JOINT_RESULTS.json").read_text(encoding="utf-8"))

print("=== Pairwise NEG_minus_A0 interactions ===")
for k, v in j["pairwise_model_x_condition_interactions"]["NEG_minus_A0"].items():
    print(f"{k:60s} diff={v.get('diff_of_diffs', v.get('delta'))} se={v.get('se_query_cluster', v.get('se'))} holm={v.get('holm_p')} ci={v.get('ci95_cluster_bootstrap', v.get('ci95'))}")

print("\n=== Per-model keys & mechanism diagnostics ===")
for slug in ["qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama"]:
    pm = json.loads((V4 / f"02_P0_FIVE_MODEL/per_model/{slug}/V3_CLEAN_VIDHALLUC_RESULTS.json").read_text(encoding="utf-8"))
    print(f"\n--- {slug} ---")
    for kk, vv in pm.items():
        if kk in ("known_wrong_option_selection", "negative_option_selection", "mechanism_diagnostics", "conditions", "model_x_condition_interaction"):
            print(" ", kk, ":", json.dumps(vv)[:320])
        elif "wrong" in kk.lower() or "flip" in kk.lower() or "common" in kk.lower() or "target" in kk.lower():
            print(" ", kk, ":", json.dumps(vv)[:320])
    if slug == "qwen38":
        print("  ALL KEYS:", list(pm.keys()))
