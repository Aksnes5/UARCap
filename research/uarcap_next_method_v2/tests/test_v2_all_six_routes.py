"""V2 Method Tests: All 6 Routes (A, C, U, N2, N1/D, N3) Trainable Modules & Scientific Gates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_V2_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _V2_ROOT.parents[1]
for _p in (str(_V2_ROOT / "src"), str(_REPO_ROOT / "research" / "uarcap_next_method" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.evcap_bridge import LocalToyGeneratorBridge
from uarcap_next.common.stats_eval import build_frozen_cider_corpus_idf
from uarcap_next.common.token_budget import load_production_prompt_tokenizer
from uarcap_v2.route_a_lcev.semantic_lcev import (
    evaluate_route_a_counterfactual_claim,
    extract_event_dispute,
    select_semantic_counterfactual_donors,
)
from uarcap_v2.route_c_mrrb.expanded_mrrb import (
    build_expanded_role_binding_pairs,
    build_matched_hard_negative_pairs,
    evaluate_route_c_five_control_verdict,
)
from uarcap_v2.route_n1d_temporal.temporal_retrieval import (
    ALL_N1D_RETRIEVAL_ARMS,
    build_state_change_head,
    compute_camera_motion_drift_score,
    evaluate_route_n1d_gate,
    reduce_temporal_frames_strict,
    retrieve_topk_temporal,
)
from uarcap_v2.route_n2_vgkd.vgkd_distill import (
    ROUTE_N2_SIX_ARMS,
    NumpyVGKDStudentTrainer,
    compute_rare_content_word_coverage,
    compute_vgkd_token_weights,
    evaluate_route_n2_gate,
)
from uarcap_v2.route_n3_ecai.attribution_invariance import (
    NumpyECAITrainer,
    build_multiref_equivalence_groups,
)
from uarcap_v2.route_u_gen_utility.gen_utility import (
    VISUAL_FEATURE_INDICES,
    collect_generation_utility_dataset,
    evaluate_route_u_gate,
    mask_visual_features,
    train_route_u_five_models,
)


def test_route_a_semantic_opposite_event_donors_and_claim_gate() -> None:
    disp = extract_event_dispute("q0", "a man is playing guitar on stage", "a woman is singing opera on stage")
    refs = {
        "t_same_src": ["a woman singing opera on stage"],
        "t_co_mention": ["a man playing guitar while a woman is singing opera"],
        "t_valid_b": ["a woman singing opera on stage", "opera singer performs on stage"],
        "t_unrelated": ["a car driving down a highway"],
    }
    frames = {k: np.ones((16, 8), dtype=np.float32) for k in refs}
    v2c = {"q0": "C_Q", "t_same_src": "C_Q", "t_co_mention": "C_1", "t_valid_b": "C_2", "t_unrelated": "C_3"}
    res = select_semantic_counterfactual_donors("q0", disp, list(refs.keys()), refs, frames, v2c)
    assert res["qualified"] is True
    assert res["donor_ids"] == ["t_valid_b"]

    # If only unrelated videos exist, MUST abstain (never pick adjacent video!)
    res_none = select_semantic_counterfactual_donors("q0", disp, ["t_unrelated"], refs, frames, v2c)
    assert res_none["qualified"] is False and res_none["donors"] == []

    # Revokes counterfactual innovation claim if plain verifier explains all gain
    claim = evaluate_route_a_counterfactual_claim(
        {
            "default_caption": {"mean_cand": 70.0},
            "lcev_local_intervention": {"mean_cand": 71.0},
            "learned_no_intervention": {"mean_cand": 70.95},
            "random_window_intervention": {"mean_cand": 70.2},
            "in_db_two_decode_control": {"mean_cand": 70.3},
        }
    )
    assert claim["plain_verifier_explains_all_gain"] is True
    assert claim["allow_counterfactual_innovation_claim"] is False


def test_route_c_strict_256_gate_and_hard_negative_control() -> None:
    with pytest.raises(ValueError, match="256"):
        build_expanded_role_binding_pairs([], {}, {}, strict_min_sources_gate=200)

    sample_pairs = [
        {"frames_v": np.ones((4, 4)), "frames_u": np.ones((4, 4)) * i, "caption_a": f"a_{i}", "caption_b": f"b_{i}"}
        for i in range(4)
    ]
    hn = build_matched_hard_negative_pairs(sample_pairs, seed=42)
    assert len(hn) == 4
    verdict = evaluate_route_c_five_control_verdict(
        {"unadapted_frozen": 70.0, "plain_caption_ft": 70.2, "hard_negative_ft": 70.3, "mrrb_no_role_loss_ablation": 70.1, "mrrb_role_binding": 71.0},
        mrrb_delta_gain=0.5, hard_neg_delta_gain=0.2, mrrb_weight_change=0.3,
    )
    assert verdict["scientific_passed"] is True


def test_route_u_generation_utility_collection_and_five_models(tmp_path: Path) -> None:
    tok = load_production_prompt_tokenizer(None, allow_local_proxy=True)
    bridge = LocalToyGeneratorBridge(cache_dir=tmp_path / "cache", seed=42)
    topics = ["robot", "camel", "volleyball", "guitar", "bicycle", "kitchen", "tennis", "piano"]
    vids = [f"v{i}" for i in range(8)]
    v2c = {v: f"C{i}" for i, v in enumerate(vids)}
    refs = {v: [f"a person with {topics[i]} outside", f"someone using {topics[i]}"] for i, v in enumerate(vids)}
    idf = build_frozen_cider_corpus_idf(refs, vids)
    base_ext = {v: ["a man walks down an empty street", "two people talk in room", "a car drives on road", "a crowd watches television", "someone holds a bag"] for v in vids}
    indb = {v: [{"video_id": f"o_in_{i}", "caption": f"a person with {topics[i]}", "sim": 0.6}] for i, v in enumerate(vids)}
    crossdb = {v: [{"video_id": f"o_cr_{i}", "caption": f"someone using {topics[i]}", "sim": 0.58}] for i, v in enumerate(vids)}
    rng = np.random.default_rng(7)
    frames = {v: rng.normal(0, 0.4, size=(16, 16)).astype(np.float32) for v in vids}

    ds = collect_generation_utility_dataset(vids, lambda v: frames[v], base_ext, indb, crossdb, refs, v2c, idf, bridge, tok)
    assert ds["x"].shape[0] >= 16 and ds["n_unique_generations"] >= 16
    assert np.all(mask_visual_features(ds["x"])[:, list(VISUAL_FEATURE_INDICES)] == 0.0)

    trained = train_route_u_five_models(
        ds["x"], ds["y_utility"], ds["video_ids"], ds["source_clusters"],
        hidden_dim=16, epochs=12, seed=42, prefer_torch=False, checkpoint_dir=tmp_path / "ckpts",
    )
    assert trained["summaries"]["visual_conditioned_utility"]["weight_l2_change"] > 0.0
    assert trained["summaries"]["text_only_utility"]["weight_l2_change"] > 0.0
    assert trained["summaries"]["oof_calibration"]["is_true_source_grouped_oof"] is True

    g_fail = evaluate_route_u_gate({"original": 70.0, "text_only_utility": 70.6, "visual_conditioned_utility": 70.65, "calibrated_fallback_utility": 70.6, "heuristic_visual_coverage": 70.2})
    assert g_fail["scientific_passed"] is False


def test_route_n2_vgkd_token_weights_six_arms_and_rare_words(tmp_path: Path) -> None:
    w = compute_vgkd_token_weights(
        lp_no_ret=np.array([-2.0, -2.0]),
        lp_in_db=np.array([-0.5, -1.0]),
        lp_cross_db=np.array([-0.5, -1.0]),
        lp_best_ev=np.array([-0.4, -0.9]),
        lp_counterfactual_vis=np.array([-3.0, -0.9]),  # token 0 strongly visually supported; token 1 not!
        ref_supported_mask=[True, False],
    )
    assert w["visual_support_only_kd"][0] > w["visual_support_only_kd"][1]
    assert w["joint_vgkd"][0] > w["joint_vgkd"][1]

    rng = np.random.default_rng(11)
    samples = []
    for i in range(12):
        v = rng.normal(0, 1, size=16)
        p_t = np.full(24, 0.01)
        p_t[i % 24] = 0.77
        p_t /= p_t.sum()
        samples.append({"v": v / np.linalg.norm(v), "target_id": i % 24, "teacher_probs": p_t, "weights": {k: 1.0 for k in ROUTE_N2_SIX_ARMS}})

    tr = NumpyVGKDStudentTrainer(vis_dim=16, vocab_size=24, seed=42)
    s_joint = tr.fit_arm(samples, arm_name="joint_vgkd", steps=20, checkpoint_path=tmp_path / "vgkd.npz")
    assert s_joint.weight_l2_change > 0.0 and s_joint.final_loss < s_joint.initial_loss

    rare = compute_rare_content_word_coverage({"v0": "a camel climbs", "v1": "a man walks"}, {"v0": ["a camel climbs"], "v1": ["a man walks"]}, ["v0", "v1"], rare_doc_freq_max_ratio=0.5)
    assert rare["mean_rare_word_recall"] > 0.5

    g_ok = evaluate_route_n2_gate(
        {"frozen_no_retrieval": 65.0, "plain_caption_ft": 65.5, "unfiltered_kd": 66.0, "stability_only_kd": 66.2, "visual_support_only_kd": 66.7, "joint_vgkd": 67.0},
        {"frozen_no_retrieval": 0.20, "joint_vgkd": 0.22},
    )
    assert g_ok["scientific_passed"] is True


def test_route_n1d_temporal_strict_frames_all_9_arms_and_learned_head() -> None:
    # Refuses 1D/2D pooled features disguised as temporal features!
    with pytest.raises(ValueError, match="Globally pooled"):
        reduce_temporal_frames_strict(np.zeros((2, 16)))

    rng = np.random.default_rng(3)
    bank = {f"v{i}": rng.normal(0, 0.5, size=(16, 12)).astype(np.float32) for i in range(10)}
    v2c = {f"v{i}": f"C{i}" for i in range(10)}
    head = build_state_change_head(12, proj_dim=8, seed=42, prefer_torch=False)
    triplets = [(reduce_temporal_frames_strict(bank[f"v{i}"]), reduce_temporal_frames_strict(bank[f"v{(i+1)%10}"]), reduce_temporal_frames_strict(bank[f"v{i}"])[::-1].copy()) for i in range(6)]
    h_sum = head.fit_triplets(triplets, steps=20)
    assert h_sum.weight_l2_change > 0.0 and h_sum.final_loss < h_sum.initial_loss

    for arm in ALL_N1D_RETRIEVAL_ARMS:
        hits = retrieve_topk_temporal(arm, "v0", bank["v0"], list(bank.keys()), bank, v2c, k=3, learned_head=head)
        assert len(hits) == 3
        assert all(v != "v0" for v, _ in hits)

    assert compute_camera_motion_drift_score(reduce_temporal_frames_strict(bank["v0"])) >= 0.0
    g = evaluate_route_n1d_gate({"global_mean_pool": 70.0, "multigranularity_pyramid_query": 70.5, "n1_state_change_zero_shot": 70.8, "n1_time_reversed_control": 70.1, "n1_random_window_pair_control": 70.0})
    assert g["route_n1_direction_verified"] is True


def test_route_n3_equivalence_groups_and_no_visual_ignoring_shortcut() -> None:
    refs = {
        "v0": ["a man playing guitar on stage", "a guy playing guitar on stage", "a boy playing guitar outside"],
        "v1": ["a woman cooking pasta in kitchen", "a lady cooking pasta in room", "a girl cooking pasta"],
    }
    eg = build_multiref_equivalence_groups(["v0", "v1"], refs, {"v0": "C0", "v1": "C1"}, min_clean_sources_gate=2)
    assert eg["gate_passed"] is True and eg["n_groups"] == 2

    rng = np.random.default_rng(5)
    gt = [{"v": rng.normal(0, 1, size=16), "caps": [rng.normal(0, 1, size=16) for _ in range(3)]} for _ in range(6)]
    tr = NumpyECAITrainer(vis_dim=16, txt_dim=16, seed=42)
    sm = tr.fit_control(gt, control_name="n3_attribution_invariant", steps=25)
    assert sm.weight_l2_change > 0.0
    assert sm.final_loss < sm.initial_loss
    assert sm.visual_ignoring_shortcut_detected is False
