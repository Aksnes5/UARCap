"""Targeted Regression Tests for P0-1..P0-5 & P1-6..P1-8 Execution Fixes (9 Mandatory Checks)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_PKG_ROOT = Path(__file__).resolve().parents[1]
_PKG_SRC = _PKG_ROOT / "src"
for _p in (str(_PKG_ROOT), str(_PKG_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.SERVER_ASSET_PROBE import probe_server_assets, resolve_v3_coordination_paths
from scripts.run_next_method_gpu_stage import (
    assign_source_cluster_halves,
    run_b1_unbiased_probe_core,
    verify_v3_replay_protocol_match,
)
from scripts.run_overnight_next_method import _import_probe_and_stage_helpers, _verify_stage0_cpu
from uarcap_next.common.asset_builders import ensure_frame_qformer_cache, ensure_train_retrieval_top20_pool
from uarcap_next.common.atomic_io import atomic_write_json
from uarcap_next.common.evcap_bridge import LocalToyGeneratorBridge
from uarcap_next.common.gpu_lock import TaskBudgetGuard, wait_for_v3_and_gpu_lock
from uarcap_next.common.stats_eval import (
    build_frozen_cider_corpus_idf,
    compute_cider_d_per_sample,
    evaluate_paired_systems,
)
from uarcap_next.common.token_budget import load_production_prompt_tokenizer
from uarcap_next.method_a_lcev.runner import (
    evaluate_a1_scientific_verdict,
    select_source_isolated_training_donors,
)
from uarcap_next.method_b_edes.decision_calibrator import (
    ConservativeGainCalibrator,
    fit_source_grouped_oof_calibrator,
)
from uarcap_next.method_c_mrrb.trainer import (
    NumpyMRRBProjectionTrainer,
    evaluate_c1_scientific_verdict,
)
from uarcap_next.scheduler.dag_engine import (
    STATE_COMPLETE_VERIFIED,
    STATE_DEFERRED_BY_BUDGET,
    STATE_FAILED_SCIENTIFIC,
    STATE_FAILED_TECHNICAL,
    OvernightDAGEngine,
)


def test_1_cider_single_sample_nonzero_with_frozen_idf_and_strict_scorer() -> None:
    refs = {
        "v0": ["a robot climbs a glass wall", "small robot climbing wall"],
        "v1": ["a camel walks across desert sand", "camel walking in desert"],
        "v2": ["two people play beach volleyball", "volleyball game on sand"],
        "v3": ["a chef cooks pasta in kitchen", "man cooking dinner in pan"],
    }
    # Without frozen_idf, single-video call MUST raise ValueError (never silent 0!)
    with pytest.raises(ValueError, match="log\\(1\\)=0"):
        compute_cider_d_per_sample({"v0": "a robot climbs a glass wall"}, refs, video_ids=["v0"])

    frozen_idf = build_frozen_cider_corpus_idf(refs, list(refs.keys()), corpus_name="train_ref_corpus")
    good_sc = compute_cider_d_per_sample({"v0": "a robot climbs a glass wall"}, refs, video_ids=["v0"], frozen_idf=frozen_idf)["v0"]
    bad_sc = compute_cider_d_per_sample({"v0": "purple paint on television"}, refs, video_ids=["v0"], frozen_idf=frozen_idf)["v0"]
    assert good_sc > 1.0
    assert good_sc - bad_sc > 1.0

    # Strict official scorer mode refuses silent fallback when cocoeval_dir is invalid
    with pytest.raises(RuntimeError, match="silent fallback is prohibited"):
        evaluate_paired_systems(
            {"v0": "purple paint", "v1": "a camel walks"},
            {"v0": "a robot climbs", "v1": "a camel walks"},
            refs,
            ["v0", "v1"],
            {"v0": "C0", "v1": "C1"},
            cocoeval_dir="/nonexistent/pycocoevalcap",
            require_official_scorer=True,
            frozen_idf=frozen_idf,
        )


def test_2_b1_unbiased_same_candidates_and_source_cluster_halves(tmp_path: Path) -> None:
    tok = load_production_prompt_tokenizer(None, allow_local_proxy=True)
    bridge = LocalToyGeneratorBridge(cache_dir=tmp_path / "cache", seed=42)
    vids = [f"v{i}" for i in range(6)]
    # v0 & v1 share cluster C0 -> MUST land in the exact same half!
    v2c = {"v0": "C0", "v1": "C0", "v2": "C1", "v3": "C2", "v4": "C3", "v5": "C4"}
    halves = assign_source_cluster_halves(vids, v2c)
    assert halves["v0"] == halves["v1"]

    topics = ["robot", "camel", "volleyball", "guitar", "bicycle", "kitchen"]
    refs = {v: [f"a person with {topics[i]} outside", f"someone using {topics[i]}"] for i, v in enumerate(vids)}
    frozen_idf = build_frozen_cider_corpus_idf(refs, vids, corpus_name="test_corpus")
    base_ext = {
        v: [
            "a man walks down an empty street in afternoon",
            "two people talk inside a quiet bright room",
            "someone drives a car near tall buildings",
            "a crowd watches a show on television",
            "a person holds a bag near a bench",
        ]
        for v in vids
    }
    indb = {v: [{"video_id": f"other_in_{i}", "caption": f"a person with {topics[i]}", "sim": 0.55}] for i, v in enumerate(vids)}
    crossdb = {v: [{"video_id": f"ufo_{i}", "caption": f"someone using {topics[i]}", "sim": 0.58}] for i, v in enumerate(vids)}
    rng = np.random.default_rng(12)
    frames = {v: rng.normal(0.0, 0.3, size=(16, 16)).astype(np.float32) for v in vids}

    res = run_b1_unbiased_probe_core(
        vids, lambda v: frames[v], base_ext, indb, crossdb, refs, v2c, frozen_idf, bridge, tok, tmp_path / "b1"
    )
    assert res["selection_bias_removed"] is True
    assert res["split_by_source_cluster"] is True
    assert res["same_candidate_set_verified"] is True
    # 3 pre-specified moves per video (in_db_top1, cross_db_top1, random_equal_budget) -> total 18 records
    assert res["n_candidate_records_half0"] + res["n_candidate_records_half1"] == 18


def test_3_and_4_true_source_grouped_oof_calibration_and_frozen_reload(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_clusters = 10
    x_list, y_list, clusters = [], [], []
    for c in range(n_clusters):
        for _ in range(5):
            x = rng.normal(0, 1, size=24).astype(np.float32)
            y = float(0.5 * x[0] - 0.3 * x[1] + rng.normal(0, 0.1))
            x_list.append(x)
            y_list.append(y)
            clusters.append(f"SRC_{c:02d}")
    x_mat = np.stack(x_list, axis=0)
    y_arr = np.array(y_list, dtype=np.float64)

    save_p = tmp_path / "calibrator_double_diff_seed42.json"
    cal, trace = fit_source_grouped_oof_calibrator(
        x_mat, y_arr, clusters, alpha=0.25, n_folds=5, hidden_dim=16, epochs=10,
        seed=42, target_kind="tau", prefer_torch=False, save_path=save_p,
    )
    assert cal.state.is_true_source_grouped_oof is True
    assert cal.state.n_oof_folds == 5
    assert cal.state.n_unique_source_clusters == n_clusters
    assert all(f["cluster_overlap"] == 0 for f in trace["fold_audit"])
    assert save_p.is_file()

    # Exact reload for R1/R2 replication
    reloaded = ConservativeGainCalibrator.load(save_p)
    assert reloaded.state.quantile_margin == cal.state.quantile_margin
    assert reloaded.state.oof_residual_sha256 == cal.state.oof_residual_sha256
    assert reloaded.state.is_true_source_grouped_oof is True


def test_5_c1_real_optimizer_updates_and_honest_verdict(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    pairs = []
    # Realistic shared-background + opposite-role geometry (lexically overlapping captions!)
    for _ in range(12):
        bg_v = rng.normal(0, 1, size=16)
        role_v = rng.normal(0, 0.4, size=16)
        v = bg_v + role_v
        u = bg_v - role_v
        bg_t = rng.normal(0, 1, size=16)
        role_t = rng.normal(0, 0.4, size=16)
        a = bg_t + role_t
        b = bg_t - role_t
        pairs.append({"v": v / np.linalg.norm(v), "u": u / np.linalg.norm(u), "a": a / np.linalg.norm(a), "b": b / np.linalg.norm(b)})

    tr = NumpyMRRBProjectionTrainer(vis_dim=16, txt_dim=16, seed=42)
    s_mrrb = tr.fit_pairs(pairs, steps=20, lambda_role=1.5, margin=1.0, gamma_kl=0.05, mode="mrrb_role_binding", checkpoint_path=tmp_path / "mrrb.npz")
    tr.reset_to_frozen_ref()
    s_plain = tr.fit_pairs(pairs, steps=20, mode="plain_finetune_control", checkpoint_path=tmp_path / "plain.npz")
    assert s_mrrb.weight_l2_change > 0.0 and s_plain.weight_l2_change > 0.0
    assert s_mrrb.final_total_loss < s_mrrb.initial_total_loss
    assert s_mrrb.final_mean_delta > s_mrrb.initial_mean_delta
    assert (s_mrrb.final_mean_delta - s_mrrb.initial_mean_delta) > (s_plain.final_mean_delta - s_plain.initial_mean_delta)

    # Honest verdict fails when plain FT matches MRRB CIDEr
    v_fail = evaluate_c1_scientific_verdict(
        frozen_base_cider=70.0, plain_ft_cider=70.5, mrrb_cider=70.5,
        mrrb_delta_gain=0.4, plain_ft_delta_gain=0.1, mrrb_weight_change=s_mrrb.weight_l2_change,
    )
    assert v_fail["scientific_passed"] is False


def test_6_missing_qformer_triggers_builder_and_rejects_pooled_xclip(tmp_path: Path) -> None:
    cdir = tmp_path / "qformer_cache"
    # Pre-seed v0 with invalid 2D pooled X-CLIP shape -> builder MUST reject and rebuild it!
    cdir.mkdir(parents=True)
    np.save(cdir / "v0.npy", np.zeros((16, 512), dtype=np.float16))

    built_calls: list[str] = []

    def _extract(vid: str) -> np.ndarray:
        built_calls.append(vid)
        return np.ones((16, 4, 8), dtype=np.float16)

    res1 = ensure_frame_qformer_cache(["v0", "v1"], cdir, extract_fn=_extract, expected_shape=(16, 4, 8))
    assert res1["status"] == "COMPLETE"
    assert res1["n_rejected_invalid"] == 1
    assert res1["n_built"] == 2
    assert set(built_calls) == {"v0", "v1"}

    # Second run reuses both caches with zero new extractions
    built_calls.clear()
    res2 = ensure_frame_qformer_cache(["v0", "v1"], cdir, extract_fn=_extract, expected_shape=(16, 4, 8))
    assert res2["status"] == "COMPLETE" and res2["n_reused"] == 2 and res2["n_built"] == 0

    # Top-20 retrieval pool builder excludes self & same-source
    pool_p = tmp_path / "indb_top20.json"
    v2c = {"v0": "C0", "v1": "C0", "v2": "C1", "v3": "C2"}
    q_emb = {"v0": np.array([1.0, 0.0])}
    c_emb = np.array([[1.0, 0.0], [0.99, 0.01], [0.8, 0.2], [0.5, 0.5]], dtype=np.float32)
    c_rec = [{"video_id": f"v{i}", "caption": f"cap {i}"} for i in range(4)]
    p_res = ensure_train_retrieval_top20_pool(["v0"], pool_p, v2c, query_embeddings=q_emb, corpus_embeddings=c_emb, corpus_records=c_rec, top_k=2)
    assert p_res["status"] == "COMPLETE" and p_res["n_built"] == 1


def test_7_v3_busy_waits_safely_and_recovers_plus_bound_config_paths(tmp_path: Path) -> None:
    hold_f = tmp_path / "RESEARCH_HOLD.json"
    gpu_lock_f = tmp_path / "gpu.lock"
    hb_f = tmp_path / "NEXT_METHOD_HEARTBEAT.json"
    fake_t = [0.0]

    def _sleep(sec: float) -> None:
        fake_t[0] += sec
        # Simulate V3 finishing and writing RESEARCH_HOLD.json after 2 wait cycles
        if fake_t[0] >= 2.0 and not hold_f.exists():
            atomic_write_json(hold_f, {"status": "HOLD_ACTIVE"})

    lock, info = wait_for_v3_and_gpu_lock(
        v3_hold_path=hold_f,
        v3_worker_lock_path=None,
        shared_gpu_lock_path=gpu_lock_f,
        heartbeat_path=hb_f,
        task_id="b1_probe_96",
        poll_sec=1.0,
        timeout_sec=10.0,
        sleep_fn=_sleep,
        clock_fn=lambda: fake_t[0],
    )
    assert lock is not None and info["acquired"] is True
    assert info["waited_cycles"] >= 2
    lock.release()
    assert gpu_lock_f.exists()  # Never deleted!

    # Bound runtime_config paths override default_server_path
    v3_resolved = resolve_v3_coordination_paths(
        {"v3_coordination": {"v3_runtime_root_candidates": ["/home/bn/uarcap_v3_runtime"]}},
        {"v3_runtime_root": str(tmp_path)},
    )
    assert v3_resolved["v3_research_hold_path"] == str(tmp_path / "RESEARCH_HOLD.json")


def test_8_direct_cli_imports_stage0_gate_and_a1_training_donors(tmp_path: Path) -> None:
    # Verify direct sibling imports work regardless of CWD
    probe_fn, resolve_fn, exec_fn = _import_probe_and_stage_helpers()
    assert callable(probe_fn) and callable(resolve_fn) and callable(exec_fn)

    # Subprocess invoked from tmp_path (unrelated CWD) must succeed cleanly
    r = subprocess.run(
        [sys.executable, str(_PKG_ROOT / "scripts" / "run_overnight_next_method.py"), "--help"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr

    # A1 source-isolated training prototype donor selection excludes query cluster & evaluates honest verdict
    train_f = {"t0": np.ones((4, 8)), "t1": np.ones((4, 8)) * 2, "t2": np.ones((4, 8)) * 3}
    train_c = {"t0": "robot climbs wall", "t1": "woman plays guitar", "t2": "dog runs outside"}
    v2c = {"q_dev": "C_Q", "t0": "C_Q", "t1": "C_1", "t2": "C_2"}
    _, d_ids = select_source_isolated_training_donors("q_dev", "robot climbs", "woman plays", ["t0", "t1", "t2"], train_c, train_f, v2c, n_donors=2)
    assert "t0" not in d_ids  # Same source cluster excluded!
    assert d_ids[0] == "t1"   # Opposite-side prototype prioritized!

    a1_fail = evaluate_a1_scientific_verdict(
        {
            "default_caption": {"mean_cand": 70.0},
            "lcev_local_intervention": {"mean_cand": 70.1},
            "learned_no_intervention": {"mean_cand": 70.2},
            "random_window_intervention": {"mean_cand": 70.1},
            "in_db_two_decode_control": {"mean_cand": 70.3},
        }
    )
    assert a1_fail["scientific_passed"] is False


def test_9_budget_boundary_saves_progress_and_resumes_cleanly(tmp_path: Path) -> None:
    # Deterministic clock exceeds budget right after 1st video extracted
    calls = [0]

    def _clock() -> float:
        calls[0] += 1
        # Initial start = 0.0, 1st check = 0.1s (< 1.0s), 2nd check = 2.0s (>= 1.0s -> trigger budget deferral!)
        return 0.0 if calls[0] == 1 else (0.1 if calls[0] == 2 else 2.0)

    guard = TaskBudgetGuard(max_gpu_hours=1.0 / 3600.0, clock_fn=_clock)
    cdir = tmp_path / "q_budget"
    res1 = ensure_frame_qformer_cache(
        ["v0", "v1", "v2"],
        cdir,
        extract_fn=lambda _v: np.ones((16, 4, 8), dtype=np.float16),
        expected_shape=(16, 4, 8),
        budget_guard=guard,
    )
    assert res1["status"] == STATE_DEFERRED_BY_BUDGET
    assert res1["budget_exceeded"] is True
    assert res1["n_built"] == 1 and res1["n_remaining"] == 2

    # Resume with fresh budget: reuses v0 and builds only v1, v2!
    res2 = ensure_frame_qformer_cache(
        ["v0", "v1", "v2"],
        cdir,
        extract_fn=lambda _v: np.ones((16, 4, 8), dtype=np.float16),
        expected_shape=(16, 4, 8),
        budget_guard=TaskBudgetGuard(1.0),
    )
    assert res2["status"] == "COMPLETE"
    assert res2["n_reused"] == 1 and res2["n_built"] == 2
