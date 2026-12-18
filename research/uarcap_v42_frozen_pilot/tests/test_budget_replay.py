"""D09 Continuous 4h Budget Ledger & Counterfactual 4-Arm Cost Replay Tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.cost_replay import replay_four_arm_costs
from uarcap_v42_pilot.pilot_runner import PilotResourceGuard, ResourceLimitExceededError
from uarcap_v42_pilot.server_backends import ContinuousBudgetLedger


def test_counterfactual_4arm_cost_replay_r_no_b_prestored_b_key_and_unidentifiable() -> None:
    # Arm slates: T uses {0,1,2,3,4,5} (6 rows), I/R use {0,1,2,3,4,6,7,8,9,10} (10 rows)!
    arm_slates = {
        "T": [(0, 1, 2, 3, 4), (5, 1, 2, 3, 4)],
        "U": [(0, 1, 2, 3, 4), (11, 1, 2, 3, 4)],
        "I": [(0, 1, 2, 3, 4), (6, 7, 8, 9, 10)],
        "R": [(0, 1, 2, 3, 4), (6, 7, 8, 9, 10)],
    }
    per_row_gpu = {r: 0.1 for r in range(12)}
    per_row_wall = {r: 0.2 for r in range(12)}
    # Notice: est_pi collapses to SAME effective key as b ("key_b")!
    slot_outputs = {
        "full_500k_orig": {"effective_input_identity_key": "key_b", "first_decode_gpu_sec": 1.0, "first_decode_wall_sec": 1.2},
        "est_pi": {"effective_input_identity_key": "key_b", "first_decode_gpu_sec": 1.0, "first_decode_wall_sec": 1.2},
        "est_Tpi": {"effective_input_identity_key": "key_T", "first_decode_gpu_sec": 1.0, "first_decode_wall_sec": 1.2},
        "est_Upi": {"effective_input_identity_key": "key_U", "first_decode_gpu_sec": 1.0, "first_decode_wall_sec": 1.2},
        "est_pi2": {"effective_input_identity_key": "key_pi2", "first_decode_gpu_sec": 1.0, "first_decode_wall_sec": 1.2},
    }

    rep = replay_four_arm_costs(
        scan_gpu_sec=2.0,
        scan_wall_sec=2.5,
        shared_tail_vjp_gpu_sec=0.5,
        shared_tail_vjp_wall_sec=0.6,
        per_row_vjp_gpu_sec=per_row_gpu,
        per_row_vjp_wall_sec=per_row_wall,
        sampling_wall_sec=0.05,
        T_table_wall_sec=0.01,
        U_table_wall_sec=0.30,
        scoring_wall_sec_per_slot=0.02,
        io_wall_sec=0.03,
        gpu_sync_wall_sec=0.04,
        arm_slates=arm_slates,
        slot_outputs=slot_outputs,
    )
    assert rep["cost_identifiable"] is True

    # 1. T pays ONLY its 6 rows (0.6s GPU VJP), NOT all 12 rows (1.2s)!
    #    Cold T GPU = scan(2.0) + tail(0.5) + 6*0.1(0.6) + decodes({key_b, key_T} = 2.0) = 5.1!
    assert abs(rep["cold_cache_gpu"]["T"] - 5.1) < 1e-9

    # 2. Pre-stored b seeds `key_b` for T/U/I, so `est_pi` (also `key_b`!) costs 0 decode!
    #    Pre-stored T GPU = scan(2.0) + tail(0.5) + 0.6 + decodes({key_T} = 1.0) = 4.1!
    assert abs(rep["prestored_b_gpu"]["T"] - 4.1) < 1e-9

    # 3. R does NOT bear baseline b in cold OR pre-stored b (pays `{key_b, key_pi2} = 2.0` in both!)
    assert abs(rep["cold_cache_gpu"]["R"] - rep["prestored_b_gpu"]["R"]) < 1e-9
    #    I has 10 rows (1.0s VJP) + {key_b, key_pi2}=2.0 in cold, vs {key_pi2}=1.0 in pre-stored b!
    assert abs(rep["cold_cache_gpu"]["I"] - (2.0 + 0.5 + 1.0 + 2.0)) < 1e-9
    assert abs(rep["prestored_b_gpu"]["I"] - (2.0 + 0.5 + 1.0 + 1.0)) < 1e-9

    # 4. U pays U_table_wall_sec (0.30), T pays T_table_wall_sec (0.01), I/R pay 0 table cost!
    assert rep["cold_cache_wall"]["U"] > rep["cold_cache_wall"]["T"]

    # 5. Missing per-row VJP timing -> cost_identifiable=False (never falsely claims cost win!)
    rep_bad = replay_four_arm_costs(
        scan_gpu_sec=2.0, scan_wall_sec=2.5, shared_tail_vjp_gpu_sec=None, shared_tail_vjp_wall_sec=0.6,
        per_row_vjp_gpu_sec=per_row_gpu, per_row_vjp_wall_sec=per_row_wall,
        sampling_wall_sec=0.05, T_table_wall_sec=0.01, U_table_wall_sec=0.30,
        scoring_wall_sec_per_slot=0.02, io_wall_sec=0.03, gpu_sync_wall_sec=0.04,
        arm_slates=arm_slates, slot_outputs=slot_outputs,
    )
    assert rep_bad["cost_identifiable"] is False


def test_continuous_ledger_never_resets_and_first8_includes_pending_oneshot(tmp_path: Path) -> None:
    t = [5000.0]
    lp = tmp_path / "pilot_budget_ledger.json"
    l1 = ContinuousBudgetLedger(lp, wall_clock_fn=lambda: t[0])
    t[0] += 1000.0
    l1.reserve_physical_attempt()
    l1.mark_failed_attempt()  # Failed attempt STILL consumes physical attempt count!
    l1.save()

    # Restart process -> elapsed MUST stay 1000s, physical_attempts stays 1
    l2 = ContinuousBudgetLedger(lp, wall_clock_fn=lambda: t[0])
    assert abs(l2.elapsed_seconds() - 1000.0) < 1e-6
    assert l2.physical_attempts == 1 and l2.failed_attempts == 1

    # First-8 projection includes pending_oneshot_seconds -> pushes 14350 + 100 = 14450 > 14400 -> ENGINEERING_STOP!
    guard = PilotResourceGuard(budget_ledger=l2, max_elapsed_seconds=14400.0)
    with pytest.raises(ResourceLimitExceededError, match="ENGINEERING_STOP"):
        guard.check_first8_projection(
            completed_sources=8,
            total_sources=128,
            first8_elapsed_seconds=890.0,  # 1000 + 120 * 111.25 = 14350
            pending_oneshot_seconds=100.0,  # + 100 = 14450 > 14400!
        )
