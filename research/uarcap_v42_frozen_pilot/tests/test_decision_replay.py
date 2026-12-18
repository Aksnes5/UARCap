"""D10 Independent Offline Pilot Decision Replay & Boundary Tests."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.pilot_replay import evaluate_local_bidirectional_cross_pairs, replay_pilot_decision_from_ledger
from uarcap_v42_pilot.protocol import (
    VERDICT_INTEGRITY_HOLD,
    VERDICT_PILOT_PASS,
    VERDICT_SCIENTIFIC_STOP,
    VERDICT_UNIDENTIFIED,
)


def _make_source_entry(
    idx: int,
    *,
    covered: bool = True,
    T_non_id: bool = True,
    prior_matched: bool = True,
    d_val: float = 0.50,
    n2_T: float = 0.40,
    n2_ctrl: float = 0.90,
    v_T: float = 0.30,
    v_ctrl: float = 0.80,
    cost_T: float = 2.0,
    cost_ctrl: float = 2.5,
    probe_orig: float = 1.2,
    probe_simple: float = 0.4,
    cost_identifiable: bool = True,
    local_tie: bool = False,
) -> dict:
    return {
        "canonical_source_key": f"src_{idx:03d}",
        "video_id": f"vid_{idx:03d}",
        "T_non_identity": T_non_id,
        "prior_matched": prior_matched,
        "covered": covered,
        "norm2_T": n2_T,
        "norm2_I": n2_ctrl,
        "norm2_R": n2_ctrl,
        "norm2_U": n2_ctrl,
        "d_I": d_val,
        "d_R": d_val,
        "d_U": d_val,
        "v_T": v_T,
        "v_I": v_ctrl,
        "v_R": v_ctrl,
        "v_U": v_ctrl,
        "cost_identifiable": cost_identifiable,
        "arm_cost_gpu_cold": {"T": cost_T, "I": cost_ctrl, "R": cost_ctrl, "U": cost_ctrl},
        "arm_cost_wall_cold": {"T": cost_T, "I": cost_ctrl, "R": cost_ctrl, "U": cost_ctrl},
        "arm_cost_gpu_prestored_b": {"T": cost_T * 0.8, "I": cost_ctrl * 0.9, "R": cost_ctrl, "U": cost_ctrl * 0.9},
        "arm_cost_wall_prestored_b": {"T": cost_T * 0.8, "I": cost_ctrl * 0.9, "R": cost_ctrl, "U": cost_ctrl * 0.9},
        "opportunity_comparable": True,
        "probe_gain_over_orig": probe_orig,
        "probe_gain_over_simple": probe_simple,
        "probe_gain_over_orig_half_a": probe_orig,
        "probe_gain_over_orig_half_b": probe_orig,
        "probe_gain_over_simple_half_a": probe_simple,
        "probe_gain_over_simple_half_b": probe_simple,
        "single_draw_identity_lhs": 0.123456,
        "single_draw_identity_rhs": 0.123456,
        "slots": {
            "cap_local_0_shallow": {"effective_input_identity_key": f"k_sh_{idx}", "score_half_a": 50.0, "score_half_b": 50.0},
            "cap_local_0_deep": {
                "effective_input_identity_key": f"k_dp_{idx}",
                "score_half_a": 50.0 if local_tie else 55.0,
                "score_half_b": 40.0 if local_tie else 53.0,
            },
        },
    }


def test_decision_replay_all_boundaries_32_31_80pct_neg_v_tie_keep_and_missing_log() -> None:
    # 1. Clean 128-source PILOT_PASS (32/128 covered, 80% exact prior match on 40 non-id T!)
    sources_pass = []
    for i in range(128):
        if i < 32:
            sources_pass.append(_make_source_entry(i, covered=True, T_non_id=True, prior_matched=True))
        elif i < 40:
            sources_pass.append(_make_source_entry(i, covered=False, T_non_id=True, prior_matched=False))
        else:
            sources_pass.append(_make_source_entry(i, covered=False, T_non_id=False, prior_matched=False))
    # Allow negative v on 10 individual sources while overall mean v remains positive!
    for i in range(10):
        sources_pass[i]["v_T"] = -0.05
    r_pass = replay_pilot_decision_from_ledger(sources_pass, n_bootstrap=500)
    assert r_pass["verdict"] == VERDICT_PILOT_PASS, r_pass
    assert r_pass["support"]["n_covered"] == 32
    assert abs(r_pass["support"]["prior_match_rate"] - 0.80) < 1e-12

    # 2. Coverage 31 (< 32) -> UNIDENTIFIED (NOT PILOT_PASS!)
    sources_31 = [dict(s) for s in sources_pass]
    sources_31[31]["covered"] = False
    r_31 = replay_pilot_decision_from_ledger(sources_31, n_bootstrap=500)
    assert r_31["verdict"] == VERDICT_UNIDENTIFIED

    # 3. Prior match rate < 80% (31/40 = 77.5%) -> UNIDENTIFIED!
    sources_pm = [dict(s) for s in sources_pass]
    sources_pm[0]["prior_matched"] = False
    r_pm = replay_pilot_decision_from_ledger(sources_pm, n_bootstrap=500)
    assert r_pm["verdict"] == VERDICT_UNIDENTIFIED

    # 4. Identifiable refutation (negative d_m everywhere -> upper CI <= 0) -> SCIENTIFIC_STOP with identifiable_refutation_reasons!
    sources_refute = [_make_source_entry(i, d_val=-0.40, n2_T=1.20, n2_ctrl=0.80) for i in range(128)]
    r_ref = replay_pilot_decision_from_ledger(sources_refute, n_bootstrap=500)
    assert r_ref["verdict"] == VERDICT_SCIENTIFIC_STOP
    assert len(r_ref["identifiable_refutation_reasons"]) == 3

    # 5. Unidentifiable cost -> UNIDENTIFIED!
    sources_nocost = [dict(s, cost_identifiable=False) for s in sources_pass]
    r_nc = replay_pilot_decision_from_ledger(sources_nocost, n_bootstrap=500)
    assert r_nc["verdict"] == VERDICT_UNIDENTIFIED

    # 6. Missing mandatory ledger field -> INTEGRITY_HOLD!
    sources_bad = [dict(s) for s in sources_pass]
    del sources_bad[5]["d_U"]
    r_int = replay_pilot_decision_from_ledger(sources_bad, n_bootstrap=100)
    assert r_int["verdict"] == VERDICT_INTEGRITY_HOLD

    # 7. Bidirectional local cross-eval tie rule: tie on half A picks KEEP (gain_b == 0.0, NOT -10.0)!
    tie_eval = evaluate_local_bidirectional_cross_pairs([_make_source_entry(0, local_tie=True)])
    assert tie_eval["mean_cap_bidirectional_cross_gain"] == 0.0
