"""Extend the pinned v3.0.2 master with verified Direction D, E1 and E2 results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "evidence_inputs"
AUDIT = ROOT / "audit"
MASTER = AUDIT / "V3_1_0_MASTER_VERIFIED_DATA.json"
MODELS = {
    "videollama": "Video-LLaMA",
    "mistral": "Mistral-24B",
    "qwen35_9b": "Qwen3.5-9B",
    "qwen35_27b": "Qwen3.5-27B",
    "qwen38": "Qwen3.8-27B",
}
ARMS = {
    "SINGLE": "S1",
    "REAL": "R6",
    "SWAP-COH": "SWAP_COH",
    "SWAP-DISP": "SWAP_DISP",
    "REAL-DISP": "REAL_DISP",
}
J1, J2, J3 = "J1_REAL_minus_COH", "J2_COH_minus_DISP", "J3_DISP_minus_SINGLE"
NEU, NEG = "NEU_REAL_minus_COH", "NEG_REAL_minus_COH"
TB1 = "E2_TB1_D_REAL_DISP_minus_D_REAL"
TB2 = "E2_TB2_interaction_REALDISP_REAL_minus_SWAPDISP_SWAPCOH"
SOURCE_PATHS = {
    "d_caption": "d/TRACK_A_FORMAL_ANALYSIS.json",
    "d_qa": "d/TRACK_B_FORMAL_ANALYSIS.json",
    "e1": "extension/E1_ANALYSIS/E1_TWO_27B_FORMAL_ANALYSIS.json",
    "e1_joint": "extension/E1_ANALYSIS/E1_UNIFIED_5MODEL_SENSITIVITY_ANALYSIS.json",
    "e2_caption": "extension/E2_ANALYSIS/E2_TRACK_A_REAL_DISP_ANALYSIS.json",
    "e2_qa": "extension/E2_ANALYSIS/E2_TRACK_B_REAL_DISP_ANALYSIS.json",
    "matching": "e2_audits/REAL_DISP_MATCHING_AND_DEPENDENCY_AUDIT.json",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def status(contrast, p, margin):
    low, high = contrast["ci95_block_t"]
    if p is not None and p < 0.05:
        return "Positive" if contrast["estimate"] > 0 else "Negative"
    if -margin < low and high < margin:
        return "Equivalent"
    return "Inconclusive"


def estimate(contrast, p=None, margin=2.0):
    return {
        "estimate": contrast["estimate"],
        "estimate_raw": contrast["estimate_raw"],
        "ci": contrast["ci95_block_t"],
        "p_raw": contrast["p_float"],
        "p_holm": p,
        "status": status(contrast, p, margin),
    }


def qa_family(analysis, original=False):
    results = {}
    for model, row in analysis["per_model"].items():
        if original:
            contrasts = {key: row[key]["net_buffering_diff"] for key in (J1, J2, J3)}
            contrasts.update({NEU: row[J1]["neu_accuracy_diff"], NEG: row[J1]["neg_accuracy_diff"]})
            contrasts["H2"] = row["H2_EREAL_reference"]["net_buffering_diff"]
            contrasts["REAL-minus-SWAP-DISP"] = row["J_REAL_minus_DISP_direct"]["net_buffering_diff"]
        else:
            contrasts = {key: row["contrasts"][key] for key in (J1, J2, J3, NEU, NEG)}
            contrasts["H2"] = row["contrasts"]["H2_REAL_minus_SINGLE"]
            contrasts["REAL-minus-SWAP-DISP"] = row["contrasts"]["REAL_minus_DISP"]
        results[model] = {key: estimate(value, value.get("holm_p")) for key, value in contrasts.items()}
    return results


def build():
    master = read_json(AUDIT / "V3_0_MASTER_VERIFIED_DATA.json")
    sources = {key: read_json(INPUTS / path) for key, path in SOURCE_PATHS.items()}
    d_a, e2_a = sources["d_caption"], sources["e2_caption"]
    e2_b = sources["e2_qa"]
    a_means = e2_a["arm_mean_cider"]
    caption_means = dict(zip(ARMS, (a_means[key] for key in (
        "A1_T1V1", "A2_T7V1_REAL", "A3_SWAP_COH", "A4_SWAP_DISP", "A7_REAL_DISP",
    ))))
    direction_contrasts = d_a["primary_contrasts_holm3"]
    c1, c2, c3 = (direction_contrasts[key] for key in (
        "C1_A7_REAL_minus_A7_SWAP_COH", "C2_A7_SWAP_COH_minus_A7_SWAP_DISP",
        "C3_A7_SWAP_DISP_minus_A1",
    ))
    e2_cap = e2_a["extension_holm2_family"]
    later = [
        e2_cap["E2_TA1_REAL_DISP_minus_REAL"],
        e2_cap["E2_TA2_interaction_REALDISP_REAL_minus_SWAPDISP_SWAPCOH"],
    ]
    means, gaps, qa_e2 = {}, {}, {}
    for model, row in e2_b["per_model"].items():
        accuracy = row["regime_means_pct"]
        means[model] = {
            arm: {polarity: accuracy[f"{prefix}_{polarity}"] for polarity in ("NEU", "NEG")}
            for arm, prefix in ARMS.items()
        }
        # The three-decimal means identify unique correct-row counts for the fixed denominators.
        gaps[model] = {}
        for arm, values in means[model].items():
            n_rows = e2_b["n_items"] * (1 if arm == "SINGLE" else 2)
            correct_neu = round(values["NEU"] * n_rows / 100)
            correct_neg = round(values["NEG"] * n_rows / 100)
            gaps[model][arm] = 100 * (correct_neg - correct_neu) / n_rows
    for scope, family in e2_b["holm_families"].items():
        qa_e2[scope] = {}
        for model in family["models"]:
            tests = e2_b["per_model"][model]["extension_contrasts"]
            qa_e2[scope][model] = {
                key: estimate(tests[key], family[key][model]["p_holm"]) for key in (TB1, TB2)
            }
    lexical_key = "excess_novel_word_adoption_over_null_pp"
    master["direction_d_v3_1_0"] = {
        "source_paths_relative_to_evidence_inputs": SOURCE_PATHS,
        "caption": {
            "n": d_a["n_videos"],
            "n_exchange_blocks": d_a["n_exchange_blocks"],
            "means_cider": caption_means,
            "contrasts_cider": {
                label: estimate(row, row.get("holm_p"), margin=1.5)
                for label, row in zip(
                    ("C1", "C2", "C3", "E2 gain", "E2 interaction", "REAL-DISP minus SINGLE"),
                    (c1, c2, c3, *later, e2_a["supplementary_descriptive_contrasts"]["REAL_DISP_minus_T1V1"]),
                )
            },
            "recovered_loss_percent": 100 * later[0]["estimate_raw"] /
            abs(d_a["auxiliary_contrasts"]["total_A7_REAL_minus_A1"]["estimate_raw"]),
            "excess_lexical_adoption_pp": {
                **{label: d_a["lexical_adoption_auxiliary_diagnostic"]["per_arm"][key][lexical_key]
                   for label, key in zip(list(ARMS)[1:4], ("A7_REAL", "A7_SWAP_COH", "A7_SWAP_DISP"))},
                "REAL-DISP": e2_a["lexical_adoption_diagnostics"]["A7_REAL_DISP"][lexical_key],
            },
        },
        "qa": {
            "n": e2_b["n_items"],
            "n_exchange_blocks": e2_b["n_exchange_blocks"],
            "accuracy_pct": means,
            "conflict_gap_pp": gaps,
            "direction_d_original3": qa_family(sources["d_qa"], original=True),
            "e1_extension2": qa_family(sources["e1"]),
            "e1_sensitivity5": qa_family(sources["e1_joint"]),
            "e2": qa_e2,
        },
        "matching": sources["matching"],
    }
    MASTER.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
