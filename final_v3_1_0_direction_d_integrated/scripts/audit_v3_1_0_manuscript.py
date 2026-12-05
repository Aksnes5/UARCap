"""Check frozen provenance, paired estimates, Holm families and the compiled paper."""
import argparse
from hashlib import sha1, sha256
import json
from math import isclose
from pathlib import Path
import re

from build_master_verified_data import (
    ARMS, AUDIT, INPUTS, J1, J2, J3, MASTER, MODELS, NEU, NEG, ROOT, SOURCE_PATHS, TB1, TB2, read_json,
)


def verify_ledger(folder, name, complete=False):
    checked, absent = [], []
    for line in (folder / name).read_text(encoding="utf-8").splitlines():
        expected, relative = line.split(maxsplit=1)
        file = folder / relative
        if not file.is_file():
            absent.append(relative)
            continue
        raw = file.read_bytes()
        assert expected in (sha256(raw).hexdigest(), sha256(raw.replace(b"\r\n", b"\n")).hexdigest()), relative
        checked.append(relative)
    assert not complete or not absent, f"Missing ledger entries: {absent}"
    return {"verified_count": len(checked), "checked_paths": checked, "unpinned_locally": absent}


def verify_pinned_inputs():
    index = read_json(INPUTS / "PINNED_INPUTS.json")
    for relative, source in index["files"].items():
        data = (ROOT / relative).read_bytes()
        normalized = data.replace(b"\r\n", b"\n")
        for raw in (data, normalized):
            blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
            if sha256(raw).hexdigest() == source["sha256"] and sha1(blob).hexdigest() == source["git_blob"]:
                break
        else:
            raise ValueError(f"Pinned input changed: {relative}")
    return len(index["files"])


def holm(rows):
    """Recompute step-down adjusted p-values from the published raw p-values."""
    values = sorted(rows)
    running = 0.0
    for index, (raw, published, key) in enumerate(values):
        running = max(running, min(1.0, (len(values) - index) * raw))
        # The E1 delivery stores Holm values to eight decimal places.
        assert isclose(running, published, rel_tol=0, abs_tol=5.0001e-9), (key, running, published)
    return len(values)


def triplet(row, label):
    return row["p_float"], row["holm_p"], label


def check_data():
    sources = {key: read_json(INPUTS / path) for key, path in SOURCE_PATHS.items()}
    d_a, d_b = sources["d_caption"], sources["d_qa"]
    e1, joint = sources["e1"], sources["e1_joint"]
    e2_a, e2_b = sources["e2_caption"], sources["e2_qa"]
    done = read_json(INPUTS / "extension/FINAL_COMPLETION_RECEIPT.json")
    summary = read_json(INPUTS / "extension/E2_ANALYSIS/E2_UNIFIED_ANALYSIS_SUMMARY.json")
    assert done["status"] == "COMPLETED" and done["exit_code"] == 0
    assert done["available_scoped_analyses"]["complete_5model_claim_permitted"]
    assert summary["overall_complete"] and summary["complete_5model_claim_permitted"]
    assert done["e2_protection_summary"]["verified_e2_formal_rows"] == 14990
    assert read_json(INPUTS / "d/FORMAL_VALIDATION_RECEIPT.json")["overall_passed"]
    assert read_json(INPUTS / "d/FINAL_DELIVERY_STATUS.json")["delivery_status"] == "COMPLETE_VERIFIED"
    assert not (d_a["is_synthetic_mock"] or d_b["is_synthetic_mock"] or e1["is_synthetic_mock"] or
                joint["is_synthetic_mock"] or e2_a["is_mock"] or e2_b["is_mock"])
    assert d_a["n_videos"] == e2_a["n_videos_heldout_test2690"] == 2690
    assert e2_a["n_exchange_blocks"] == d_a["n_exchange_blocks"] == 128
    assert set(e2_b["models_evaluated"]) == set(MODELS)
    assert all(a["n_items"] == 600 and a["n_exchange_blocks"] == 29 for a in (d_b, e1, joint, e2_b))
    assert d_a["additive_identity_check"]["verified"]

    caption_rows = d_a["primary_contrasts_holm3"]
    e2_caption_rows = {k: v for k, v in e2_a["extension_holm2_family"].items() if isinstance(v, dict)}
    groups = {
        "D_C1_C3": holm([triplet(x, k) for k, x in caption_rows.items()]),
        "E2_caption": holm([triplet(x, k) for k, x in e2_caption_rows.items()]),
    }
    original = d_b["per_model"]
    d_rows = {
        m: {J1: x[J1]["net_buffering_diff"], J2: x[J2]["net_buffering_diff"],
            J3: x[J3]["net_buffering_diff"], NEU: x[J1]["neu_accuracy_diff"],
            NEG: x[J1]["neg_accuracy_diff"]}
        for m, x in original.items()
    }
    for tag, rows in (
        ("D_QA_3", d_rows),
        ("E1_QA_2", {m: x["contrasts"] for m, x in e1["per_model"].items()}),
        ("E1_QA_5", {m: x["contrasts"] for m, x in joint["per_model"].items()}),
    ):
        for suffix, keys in (("J1", (J1,)), ("J2_J3", (J2, J3)), ("arms", (NEU, NEG))):
            groups[tag + "_" + suffix] = holm([
                triplet(row[key], f"{model}/{key}") for model, row in rows.items() for key in keys
            ])
        for model, row in rows.items():
            assert isclose(row[NEG]["estimate"] - row[NEU]["estimate"], row[J1]["estimate"],
                           abs_tol=.0011), model
    for scope, family in e2_b["holm_families"].items():
        for key in (TB1, TB2):
            groups[scope + ("/change" if key == TB1 else "/interaction")] = holm([
                (row["p_raw"], row["p_holm"], model) for model, row in family[key].items()
            ])
            for model, row in family[key].items():
                reference = e2_b["per_model"][model]["extension_contrasts"][key]
                assert row["estimate_pp"] == reference["estimate"] and row["p_raw"] == reference["p_float"]

    master = read_json(MASTER)
    current = master.pop("direction_d_v3_1_0")
    assert master == read_json(AUDIT / "V3_0_MASTER_VERIFIED_DATA.json")
    actual_means = current["caption"]["means_cider"]
    assert list(actual_means.values()) == [71.2085, 68.0479, 69.6608, 70.3302, 69.3118]
    assert list(d_a["arm_means_cider"].values()) == list(actual_means.values())[:4]
    assert isclose(actual_means["REAL-DISP"] - actual_means["REAL"], 1.263932, abs_tol=0.0001)
    assert isclose(current["caption"]["recovered_loss_percent"], 40.0, abs_tol=0.1)
    assert list(current["caption"]["excess_lexical_adoption_pp"].values()) == [24.72, 5.17, 4.18, 31.82]
    e2_five = current["qa"]["e2"]["all5_unified_sensitivity_holm"]
    for index, model in enumerate(MODELS):
        assert e2_five[model][TB1]["estimate"] == [0, -2.167, -.917, -.167, .250][index]
        assert round(e2_five[model][TB1]["p_holm"], 6) == [1, .022472, .167677, 1, 1][index]
        assert e2_five[model][TB1]["status"] == ("Negative" if model == "mistral" else "Equivalent")
        qa_row = current["qa"]["accuracy_pct"][model]
        assert set(qa_row) == set(ARMS)
        reference = joint["per_model"][model]["contrasts"]
        assert isclose(sum(reference[j]["estimate"] for j in (J1, J2, J3)),
                       reference["H2_REAL_minus_SINGLE"]["estimate"], abs_tol=.0011)
        for arm in qa_row.values():
            assert all(0 <= value <= 100 for value in arm.values())
        diff = ((qa_row["REAL-DISP"]["NEG"] - qa_row["REAL-DISP"]["NEU"]) -
                (qa_row["REAL"]["NEG"] - qa_row["REAL"]["NEU"]))
        assert isclose(diff, e2_five[model][TB1]["estimate"], abs_tol=.0011)
        gaps = current["qa"]["conflict_gap_pp"][model]
        assert round(gaps["REAL-DISP"] - gaps["REAL"], 3) == e2_five[model][TB1]["estimate"]
    assert [round(d_rows[m][J1]["holm_p"], 4) for m in ("mistral", "qwen35_9b")] == [.0390, .0245]
    assert [round(joint["per_model"][m]["contrasts"][J1]["holm_p"], 8)
            for m in ("mistral", "qwen35_9b")] == [.08329973, .04082291]

    prior = read_json(AUDIT / "EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.json")
    correlations = {m: x["paired_dependence"] for m, x in prior["models"].items()}
    return {"holm_families_verified": groups, "holm_values_verified": sum(groups.values()),
            "all_q_a_conditions_verified": len(MODELS) * len(ARMS) * 2,
            "component_correlations_NEU_vs_NEG": correlations,
            "caption_source_unit": "PTB CIDEr x100 (E2 uses a generic 'pp' field)",
            "q_a_source_unit": "percentage points (display estimate, block-t interval and SE)",
            "caption_recovery_percent": current["caption"]["recovered_loss_percent"]}


def check_pdfs(logs):
    from pypdf import PdfReader

    results = {}
    for stem, filename in (
        ("UARCap_Manuscript_v3.1.0", "UARCap_Manuscript_v3.1.0_Publication.pdf"),
        ("Supplementary_Materials_v3.1.0", "Supplementary_Materials_v3.1.0.pdf"),
    ):
        pdf = PdfReader(ROOT / filename)
        assert all(isclose(float(p.mediabox.width), 595.276, abs_tol=.01)
                   and isclose(float(p.mediabox.height), 793.701, abs_tol=.01) for p in pdf.pages)
        pages = [page.extract_text() for page in pdf.pages]
        assert all(len(page) > 100 and "??" not in page and "[?]" not in page for page in pages)
        log = (logs / (stem + ".log")).read_text(encoding="latin-1")
        assert not re.search(r"Overfull \\[hv]box|(?:Citation|Reference) .+ undefined|"
                             r"There were undefined|multiply defined|Rerun to get", log), stem
        aux = (logs / (stem + ".aux")).read_text(encoding="utf-8")
        labels = re.findall(r"\\newlabel\{([^}]+)\}", aux)
        assert len(labels) == len(set(labels))
        results[filename] = {"pages": len(pages), "labels": len(labels),
                             "overfull_boxes": 0, "unresolved_references": 0}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-direction-d", type=Path)
    parser.add_argument("--full-extension", type=Path)
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    report = {
        "statistics": check_data(),
        "pinned_input_blobs_verified": verify_pinned_inputs(),
        "direction_d_packaged_ledger": verify_ledger(INPUTS / "d", "DELIVERY_SHA256SUMS.txt"),
        "extension_packaged_ledger": verify_ledger(INPUTS / "extension", "SHA256SUMS.txt"),
    }
    for label, folder, ledger in (
        ("direction_d_full_ledger", args.full_direction_d, "DELIVERY_SHA256SUMS.txt"),
        ("extension_full_ledger", args.full_extension, "SHA256SUMS.txt"),
    ):
        if folder:
            report[label] = verify_ledger(folder, ledger, complete=True)
    if args.logs:
        report["pdfs"] = check_pdfs(args.logs)
    (AUDIT / "V3_1_0_QUANTITATIVE_AUDIT_REPORT.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Verified {report['statistics']['holm_values_verified']} Holm entries and all QA arm means.")


if __name__ == "__main__":
    main()
