"""D11 Non-Executable CPU Fake-Data Limited-Training Contract Tests (D12 Explicitly Deferred)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.training_contract import (
    LIMITED_TRAIN_STEPS,
    TRAINING_EXECUTION_ENABLED,
    DualMultiplierState,
    attempt_execute_limited_training,
    build_limited_training_source_plan_dryrun,
    select_training_arms_from_pilot_result,
    simulate_dual_step_and_checkpoint_contract,
)


def test_d11_non_executable_guard_and_arm_selector_tie_break() -> None:
    assert TRAINING_EXECUTION_ENABLED is False
    with pytest.raises(RuntimeError, match="TRAINING_NOT_AUTHORIZED_D12_DEFERRED"):
        attempt_execute_limited_training()

    # Non-PILOT_PASS rejected
    with pytest.raises(RuntimeError, match="TRAINING_CONTRACT_BLOCKED"):
        select_training_arms_from_pilot_result({"verdict": "SCIENTIFIC_STOP", "mechanism": {"mean_norm2": {"I": 1.0, "R": 2.0}}})

    # Exact tie between I and R -> selects I!
    tie = select_training_arms_from_pilot_result({"verdict": "PILOT_PASS", "mechanism": {"mean_norm2": {"I": 1.5, "R": 1.5}}})
    assert tie["best_ir_control"] == "I" and tie["selected_arms"] == ["P+T", "P+U", "P+I", "q+T"]

    # R strictly smaller -> selects R!
    r_win = select_training_arms_from_pilot_result({"verdict": "PILOT_PASS", "mechanism": {"mean_norm2": {"I": 1.5, "R": 1.2}}})
    assert r_win["best_ir_control"] == "R" and r_win["selected_arms"] == ["P+T", "P+U", "P+R", "q+T"]


def test_d11_source_exclusivity_leakage_rejection_and_dual_step_rollback() -> None:
    cands = [f"clean_src_{i:03d}" for i in range(60)]
    plan = build_limited_training_source_plan_dryrun(
        candidate_clean_sources=cands,
        pilot_sources=["pilot_0"],
        calibration_sources=["calib_0"],
        eval_sources=["eval_0"],
        donor_component_sources=["donor_0"],
    )
    assert plan["executable"] is False
    assert len(plan["train_sources"]) == 32 and len(plan["monitor_sources"]) == 16
    assert not (set(plan["train_sources"]) & set(plan["monitor_sources"]))

    # JSON serialization round-trip (empty-load contract)
    roundtrip = json.loads(json.dumps(plan))
    assert roundtrip["plan_sha256"] == plan["plan_sha256"]

    # Any leakage from pilot/eval/donor -> rejected!
    with pytest.raises(RuntimeError, match="TRAINING_SOURCE_LEAKAGE_DETECTED"):
        build_limited_training_source_plan_dryrun(
            candidate_clean_sources=cands + ["eval_0"],
            pilot_sources=["pilot_0"],
            calibration_sources=["calib_0"],
            eval_sources=["eval_0"],
            donor_component_sources=["donor_0"],
        )

    # Dual multiplier projection, cache invalidation on weight update, step-4 rollback, and step-8 cap!
    st = DualMultiplierState()
    prev_tok = st.cache_generation_token
    for step in range(1, 4):
        out = simulate_dual_step_and_checkpoint_contract(st, j_s0=70.0, j_s_cur=69.0, small_hard_diff=0.2, small_stoch_diff=0.1)
        assert out["action"] == "CONTINUE" and out["cache_flushed"] is True
        assert st.cache_generation_token != prev_tok  # Cache cleared after weight change!
        prev_tok = st.cache_generation_token
    assert st.lam > 0.0

    # Step 4 checkpoint: negative small-corpus hard diff -> ROLLBACK!
    out4 = simulate_dual_step_and_checkpoint_contract(st, j_s0=70.0, j_s_cur=69.5, small_hard_diff=-0.1, small_stoch_diff=0.05)
    assert out4["action"] == "ROLLBACK_TO_ORIGINAL_AT_CHECKPOINT" and st.rolled_back is True

    # Cannot exceed LIMITED_TRAIN_STEPS (8)
    st_end = DualMultiplierState(step=LIMITED_TRAIN_STEPS)
    with pytest.raises(ValueError, match="STEP_LIMIT_EXCEEDED"):
        simulate_dual_step_and_checkpoint_contract(st_end, j_s0=70.0, j_s_cur=70.0, small_hard_diff=0.0, small_stoch_diff=0.0)
