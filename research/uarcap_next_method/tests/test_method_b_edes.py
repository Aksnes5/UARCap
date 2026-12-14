"""Method B (EDES) Unit Tests: Candidates, Window Intervention, 4-Cell TF, Training & 15 Arms."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from uarcap_next.common.evcap_bridge import LocalToyGeneratorBridge
from uarcap_next.common.token_budget import load_production_prompt_tokenizer
from uarcap_next.method_b_edes.baselines import ALL_METHOD_B_ARMS, select_arm_evidence
from uarcap_next.method_b_edes.candidates import build_candidate_moves
from uarcap_next.method_b_edes.decision_calibrator import ConservativeGainCalibrator, select_online_move
from uarcap_next.method_b_edes.event_window import build_window_intervention, select_target_and_placebo_windows
from uarcap_next.method_b_edes.four_cell_supervision import compute_four_cell_supervision_for_video
from uarcap_next.method_b_edes.utility_learner import (
    NumpyEDESUtilityNet,
    extract_move_feature_vector,
    train_matched_single_and_double_diff,
)


def _make_video_frames(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # 16 frames x 32 dim; inject a distinct localized event in frames 0..4
    frames = rng.normal(0.0, 0.2, size=(16, 32)).astype(np.float32)
    frames[:4] += 1.5
    return frames


def test_window_intervention_and_artifact_audit() -> None:
    frames = _make_video_frames(7)
    t_win, p_win = select_target_and_placebo_windows(frames, window_len=4)
    assert t_win.window_len == 4 and p_win.window_len == 4
    # Target and placebo windows must be disjoint
    assert t_win.end <= p_win.start or p_win.end <= t_win.start

    v_minus, audit = build_window_intervention(frames, t_win, norm_match=True)
    assert v_minus.shape == frames.shape
    assert abs(audit["post_norm_ratio"] - 1.0) < 1e-4
    assert audit["outside_window_l2_delta"] == 0.0
    assert audit["inside_window_l2_delta"] > 0.0
    assert audit["pos_embedding_applied_post_swap"] is True


def test_four_cell_supervision_cache_and_matched_training_all_15_arms(tmp_path: Path) -> None:
    tok = load_production_prompt_tokenizer(None, allow_local_proxy=True)
    bridge = LocalToyGeneratorBridge(cache_dir=tmp_path / "cache", seed=42)

    base_ev = [
        "a person walks on a sidewalk near buildings",
        "two people talk inside a quiet room",
        "a man holds a camera near a street",
        "someone drives a car down a road",
        "a crowd watches a show on television",
    ]
    indb = [
        {"video_id": "v_self", "caption": "should be excluded self", "sim": 0.99},
        {"video_id": "v_indb1", "caption": "a robot climbs a glass wall", "sim": 0.55},
        {"video_id": "v_indb2", "caption": "a camel walks across sand", "sim": 0.50},
    ]
    crossdb = [
        {"video_id": "ufo_1", "caption": "a small robot climbs vertically", "sim": 0.58},
        {"video_id": "ufo_2", "caption": "a camel walks in desert", "sim": 0.49},
    ]
    v2c = {"v_self": "C_SELF", "v_indb1": "C_1", "v_indb2": "C_2"}

    bundle = build_candidate_moves(
        "v_self", base_ev, indb, crossdb, v2c, tok, top_m_per_pool=20, pool_mode="balanced_dual"
    )
    assert bundle["actionable"] is True
    assert bundle["stats"]["n_indb_candidates_used"] == bundle["stats"]["n_crossdb_candidates_used"]
    for mv in bundle["moves"]:
        assert mv.delta_tokens <= 0
        assert mv.candidate_video_id != "v_self"

    frames = _make_video_frames(11)
    t_win, p_win = select_target_and_placebo_windows(frames, window_len=4)
    refs = ["a small robot climbs up a glass wall", "a robot is climbing a wall"]

    fc1 = compute_four_cell_supervision_for_video(
        "v_self", frames, base_ev, bundle["moves"][:6], refs, t_win, p_win, bridge, tok
    )
    forwards_after_first = bridge.n_tf_forwards
    assert forwards_after_first > 0

    # Verify exact mathematical identity: tau == delta_real - delta_intervened
    for rec in fc1["records"]:
        assert abs(rec.tau - (rec.delta_real - rec.delta_intervened)) < 1e-6
        if rec.pool_source == "noop":
            assert rec.delta_real == 0.0 and rec.tau == 0.0

    # Second identical call MUST hit disk cache 100% (zero new TF forwards!)
    fc2 = compute_four_cell_supervision_for_video(
        "v_self", frames, base_ev, bundle["moves"][:6], refs, t_win, p_win, bridge, tok
    )
    assert bridge.n_tf_forwards == forwards_after_first
    assert len(fc2["records"]) == len(fc1["records"])

    # Build synthetic training batch from multiple moves to test genuine gradient updates
    rng = np.random.default_rng(42)
    x_rows = []
    y_dr = []
    y_tau = []
    y_pl = []
    for k_idx in range(40):
        mv = bundle["moves"][k_idx % len(bundle["moves"])]
        f_k = _make_video_frames(100 + k_idx)
        tw_k, _ = select_target_and_placebo_windows(f_k, window_len=4)
        feat = extract_move_feature_vector(f_k, base_ev, mv, tw_k)
        x_rows.append(feat)
        # Construct smooth learnable targets dependent on feature signals
        dr_val = float(0.4 * feat[4] + 0.3 * feat[11] + rng.normal(0, 0.02))
        tau_val = float(0.6 * feat[4] - 0.2 * feat[19] + 0.3 * feat[2] + rng.normal(0, 0.02))
        pl_val = float(0.05 * feat[4] + rng.normal(0, 0.02))
        y_dr.append(dr_val)
        y_tau.append(tau_val)
        y_pl.append(pl_val)

    x_mat = np.stack(x_rows, axis=0)
    trained = train_matched_single_and_double_diff(
        x_mat,
        np.array(y_dr),
        np.array(y_tau),
        y_tau_placebo=np.array(y_pl),
        hidden_dim=32,
        epochs=25,
        seed=42,
        checkpoint_dir=tmp_path / "ckpts",
        prefer_torch=False,
    )
    assert trained["capacity_matched"] is True
    s_sum = trained["summaries"]["single_diff"]
    d_sum = trained["summaries"]["double_diff"]
    assert s_sum["n_trainable_params"] == d_sum["n_trainable_params"] > 0
    assert d_sum["weight_l2_change"] > 0.0
    assert d_sum["mean_grad_norm_first_epoch"] > 0.0
    assert d_sum["final_loss"] < d_sum["initial_loss"]

    # Verify checkpoint reload produces identical predictions
    reloaded = NumpyEDESUtilityNet.load(d_sum["checkpoint_path"])
    np.testing.assert_allclose(reloaded.predict(x_mat[:5]), trained["double_diff_net"].predict(x_mat[:5]), atol=1e-7)

    # Calibrator & conservative fallback check
    cal_strict = ConservativeGainCalibrator(alpha=0.05)
    cal_strict.fit_oof_residuals(np.array([10.0, 10.0, 10.0]), np.array([0.0, 0.0, 0.0]))
    sel_fallback = select_online_move(
        frames, base_ev, bundle["moves"], t_win, trained["double_diff_net"], cal_strict, allow_fallback=True
    )
    assert sel_fallback["selected_move"].pool_source == "noop"

    # Every single one of the 15 Method B arms must execute cleanly
    cal_norm = ConservativeGainCalibrator(alpha=0.4)
    cal_norm.fit_oof_residuals(trained["double_diff_net"].predict(x_mat), np.array(y_tau))
    for arm in ALL_METHOD_B_ARMS:
        out = select_arm_evidence(
            arm,
            frame_features=frames,
            base_evidence=base_ev,
            candidate_bundle=bundle,
            target_window=t_win,
            models=trained,
            calibrators={"single_diff": cal_norm, "double_diff": cal_norm, "placebo_diff": cal_norm},
        )
        assert out["arm"] == arm
        assert out["selected_move"].delta_tokens <= 0
