"""Run All Verified Local CPU Mathematical Audits, Defect Proofs & Prototype Stress Tests.

Outputs `results/critical_audit_results.json` for exact citation in the audit documents.
All synthetic benchmarks are explicitly labeled as local CPU mathematical/structural stress
tests and NEVER represented as real GPU video captioning CIDEr results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROTO_DIR = Path(__file__).resolve().parent
if str(PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(PROTO_DIR))

from v42_variance_audit import run_realistic_scale_phase_diagram, verify_exact_finite_space_unbiasedness_and_variance
from v5_defect_proofs_and_fixes import (
    prove_sc_vrss_non_submodular,
    prove_subword_halving_and_intrusion_detection,
    prove_v5_sentencepiece_tokenization_bug_and_fix,
    prove_vv_abg_2hop_suffix_leakage_and_fix,
)
from visual_residual_retrieval import run_multiscale_did_stress_test


def main() -> None:
    results = {
        "disclaimer": (
            "All numbers below are exact mathematical/finite-space proofs, real PyTorch LlamaForCausalLM "
            "interface proofs, or controlled CPU structural stress-tests. NONE are real GPU captioning CIDEr scores."
        ),
        "exp1_v42_exact_finite_space_audit": verify_exact_finite_space_unbiasedness_and_variance(),
        "exp1b_v42_variance_phase_diagram": run_realistic_scale_phase_diagram(N=2000, K=5, n_trials=1200, seed=42),
        "exp2a_v5_defect_S1_sentencepiece_tokenization": prove_v5_sentencepiece_tokenization_bug_and_fix(),
        "exp2b_v5_defect_S2_vv_abg_2hop_suffix_leak": prove_vv_abg_2hop_suffix_leakage_and_fix(),
        "exp2c_v5_defect_S3_subword_halving_and_usmi": prove_subword_halving_and_intrusion_detection(),
        "exp2d_v5_defect_M1_sc_vrss_non_submodular": prove_sc_vrss_non_submodular(),
        "exp3_multiscale_did_and_gate_overfitting_stress": run_multiscale_did_stress_test(),
    }

    out_dir = PROTO_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "critical_audit_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote verified audit results to {out_path}")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
