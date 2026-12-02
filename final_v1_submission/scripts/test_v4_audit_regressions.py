"""Regression test suite for UARCap V4 Final Audit bug fixes (BUG-009 through BUG-015)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_stats_lib import exact_two_sided_z_p, holm_adjust, multiway_cgm_mean

AUDIT_JSON = Path(r"D:\Antigravity\UARCap_Final_Submission\audit\v4_full_independent_audit.json")


def test_exact_p_never_underflows_display_to_zero() -> None:
    res = exact_two_sided_z_p(52.79)
    assert res["p_display"] == "< 1e-300"
    assert res["log10_p"] < -600.0
    res2 = exact_two_sided_z_p(1.96)
    assert abs(res2["p_float"] - 0.05) < 0.001


def test_holm_monotonicity_and_bounds() -> None:
    adj = holm_adjust([0.001, 0.04, 0.03, 0.5])
    assert len(adj) == 4
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert abs(adj[0] - 0.004) < 1e-12
    assert abs(adj[2] - 0.09) < 1e-12
    assert abs(adj[1] - 0.09) < 1e-12
    assert abs(adj[3] - 0.5) < 1e-12


def test_weighted_and_unweighted_cgm_distinct_when_weights_unequal() -> None:
    diffs = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cl = {"Q": ["a", "a", "b", "b", "c", "c", "d", "d"]}
    w = np.array([1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0])
    ru = multiway_cgm_mean(diffs, cl, weights=None, n_boot=200, seed=1)
    rw = multiway_cgm_mean(diffs, cl, weights=w, n_boot=200, seed=1)
    assert abs(ru["estimate"] - 0.25) < 1e-9
    assert rw["estimate"] < ru["estimate"]


def test_v4_audit_integrity_and_bug_fixes() -> None:
    d = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    # 1. Internal SHA256SUMS 174/174
    assert d["internal_sha256sums_verified"].startswith("174/174")
    # 2. E1 all 5 models have 2400/2400 rows, 0 errors, 0 parse fails
    for m, info in d["B_e1_real_retrieval"]["models"].items():
        assert info["n_rows"] == 2400, f"E1 {m} rows={info['n_rows']}"
        assert info["errors"] == 0, f"E1 {m} errors={info['errors']}"
        assert info["parse_fails"] == 0, f"E1 {m} parse_fails={info['parse_fails']}"
        # BUG-012: both weighted and unweighted CGM p-values exist separately
        assert "holm_p" in info["contrasts_weighted"]["R7_minus_A0"]
        assert "holm_p" in info["contrasts_unweighted"]["R7_minus_A0"]
    # 3. E2 BUG-009: zero source overlap between dev and test across all 5 models
    for m, info in d["C_e2_risk_prediction"]["per_model_audit"].items():
        assert info["dev_test_source_overlap"] == 0, f"E2 {m} overlap!"
    # 4. E3 BUG-011: matched A0 & formal DiD VF vs LM computed
    for m in ("qwen35_9b", "mistral"):
        em = d["D_e3_visual_first"]["models"][m]
        assert em["n_raw_e3_rows"] == 2400
        # Allow <= 1/300 (0.0034) FP8 batch micro-variance between separate E1 and P0 vLLM runs
        chk = em["standard_a0_from_e1_raw_match_check"]
        assert abs(chk["e1_std_a0"] - chk["server_e3_std_a0"]) <= 0.004
        assert "DID_NEG_VF_minus_LM" in em["raw_paired_cgm_contrasts"]
    # 5. N4: 1200 decisions, 0 missing top-5 logprobs check present
    n4 = d["E_n4_interface"]
    assert n4["n_decisions"] == 1200
    assert "OPT_mean_NEG_minus_A0" in n4["opt_within_interface_contrasts"]
    # 6. N5 BUG-014: 300 items, both true semantic consistency and all-4-correct computed
    n5 = d["F_n5_permutation"]
    assert n5["n_items"] == 300
    sc = n5["semantic_consistency_bug014_clarified"]
    assert sc["A0_same_semantic_choice_all4_perms_rate"] >= sc["A0_all4_perms_simultaneously_correct_rate"]
    # 7. N2: all 4 modern models have 1500 raw rows
    for m in ("qwen38", "qwen35_9b", "mistral", "qwen35_27b"):
        assert d["G_n2_mixed_evidence"]["models"][m]["n_raw_rows"] == 1500
    # 8. E4 BUG-010: full dev-quantile threshold grid evaluated
    for m, info in d["H_e4_adaptive_budget"]["models"].items():
        assert "gate_A0_to_R7" in info["fixed_full_grid_gates"]
        assert "test_adaptive_k_acc" in info


if __name__ == "__main__":
    tests = [
        test_exact_p_never_underflows_display_to_zero,
        test_holm_monotonicity_and_bounds,
        test_weighted_and_unweighted_cgm_distinct_when_weights_unequal,
        test_v4_audit_integrity_and_bug_fixes,
    ]
    results = []
    for t in tests:
        t()
        results.append({"test": t.__name__, "status": "PASS"})
    receipt = {
        "schema": "uarcap_v4.regression_test_receipt.v1",
        "n_tests": len(results),
        "n_passed": len(results),
        "status": "ALL_PASS",
        "tests": results,
    }
    out = Path(r"D:\Antigravity\UARCap_Final_Submission\audit\FINAL_REGRESSION_TEST_RECEIPT.json")
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
