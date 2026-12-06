"""Dedicated regression test suite covering ALL 9 independent review fixes (P0-1..P0-6, P1-1..P1-3)."""

from __future__ import annotations

import contextlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from uarcap_qfes.adaptive_budget import build_adaptive_ext_payload
from uarcap_qfes.analysis_pipeline import collect_and_analyze_v3_results
from uarcap_qfes.atomic_io import (
    append_jsonl_fsync,
    atomic_write_json,
    canonical_model_text_input_fingerprint,
    load_json,
)
from uarcap_qfes.constants import REPO_ROOT, STATE_BLOCKED_BY_ASSET
from uarcap_qfes.dag_builder import build_v3_frozen_artifacts
from uarcap_qfes.eval_adapter import (
    ensure_verified_split_metrics,
    require_split_cider_x100,
    run_evcap_original_inference_loop,
    score_vidhalluc_predictions,
)
from uarcap_qfes.fusion_and_cross_dataset import (
    DecoupledFusionAdapter,
    verify_decoupled_visual_invariance_tensors,
)
from uarcap_qfes.preflight import (
    GATE_DEFERRED_TO_DAG,
    GATE_NOT_RUN,
    inspect_model_ast,
    run_preflight,
)
from uarcap_qfes.qfes_filter import (
    PromptTokenBudgetCounter,
    apply_qfes_method_to_query,
    decompose_caption_rule_based,
    render_evcap_prompt_text,
)
from uarcap_qfes.server_runner import V3TaskDispatcher, acquire_shared_gpu_lock_unconditional
from uarcap_qfes.watchdog import inspect_runtime_health, verify_own_worker_process


# ---------------------------------------------------------------------------
# P0-1: Verified Historical Original Inference Contract & RNG Invariance
# ---------------------------------------------------------------------------

def test_p0_1_original_inference_loop_contract_and_rng_invariance() -> None:
    """Verify exact make_data_loader -> dedup -> rearrange -> encode_img -> prompt_wrap -> BOS -> beam_search flow."""

    class _MockEmbedTokens:
        def __call__(self, bos: np.ndarray) -> np.ndarray:
            return np.ones((bos.shape[0], 1, 8), dtype=np.float32)

    class _MockLlama:
        def __init__(self) -> None:
            self.model = type("_M", (), {"embed_tokens": _MockEmbedTokens()})()

    class _MockTokenizer:
        bos_token_id = 1
        padding_side = "left"

    class _MockEVCap:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.prompt_list = ["<Video><VideoHere></Video>\nThis video shows"]
            self.llama_model = _MockLlama()
            self.encode_calls: list[str] = []

        def encode_img(self, image: Any, image_id: list[str], train_dataset: Any = None, bs: int = 1) -> Any:
            self.encode_calls.append(image_id[0])
            arr = np.ones((1, 4, 8), dtype=np.float32)
            atts = np.ones((1, 4), dtype=np.int64)
            if self.mode == "fusion":
                return arr, atts, np.ones((1, 2, 8), dtype=np.float32)
            return arr, atts

        def prompt_wrap(self, img_embeds: Any, atts: Any, prompt_list: Any, image_id: list[str], video_proj: Any = None) -> Any:
            # Verify no model.generate assumption and exact signature per mode
            if self.mode == "fusion":
                assert video_proj is not None
            return np.full((1, 5, 8), float(len(image_id[0])), dtype=np.float32), np.ones((1, 5), dtype=np.int64)

    # Consecutive duplicate image_id rows matching MSRVTT dataloader behavior
    dl = [
        {"image_id": ["video0"], "text_input": [["gt0a"], ["gt0b"]], "image": np.zeros((1, 2, 3, 4, 4))},
        {"image_id": ["video0"], "text_input": [["gt0a"], ["gt0b"]], "image": np.zeros((1, 2, 3, 4, 4))},
        {"image_id": ["video1"], "text_input": [["gt1"]], "image": np.zeros((1, 2, 3, 4, 4))},
        {"image_id": ["video2"], "text_input": [["gt2"]], "image": np.zeros((1, 2, 3, 4, 4))},
    ]

    for mode in ("textonly", "fusion"):
        m = _MockEVCap(mode)
        assert not hasattr(m, "generate")  # Explicitly has NO model.generate!
        hb_events: list[tuple[int, int, str]] = []

        random.seed(12345)
        rng_before_subset = random.getstate()
        rows_sub = run_evcap_original_inference_loop(
            dataloader=dl,
            model=m,
            tokenizer=_MockTokenizer(),
            beam_search_fn=lambda embeddings, tokenizer, beam_width, model: [f"pred_{embeddings.shape[1]}_{beam_width}"],
            rearrange_fn=lambda img, pat: img.reshape(-1, 3, 4, 4),
            device="cpu",
            beam_width=5,
            mode=mode,
            expected_ids={"video1"},
            heartbeat_fn=lambda d, t, q: hb_events.append((d, t, q)),
            heartbeat_every=1,
            autocast_ctx_fn=contextlib.nullcontext,
            make_bos_fn=lambda bs, ref: np.ones((bs, 1), dtype=np.int64),
            cat_bos_prompt_fn=lambda b, p: np.concatenate([b, p], axis=1),
        )
        # Skipping video0 & video2 must NEVER advance RNG or call encode_img on skipped items!
        assert random.getstate() == rng_before_subset
        assert m.encode_calls == ["video1"]
        assert len(rows_sub) == 1 and rows_sub[0]["image_name"] == "video1"
        assert rows_sub[0]["prediction"] == "pred_6_5"
        assert hb_events == [(1, 1, "video1")]


# ---------------------------------------------------------------------------
# P0-2: Real 5-State Preflight & Non-Trivial AST Inspection
# ---------------------------------------------------------------------------

def test_p0_2_preflight_five_states_and_real_ast_check(tmp_path: Path) -> None:
    k0_prompt = tmp_path / "k0.txt"
    k0_prompt.write_text("<Video><VideoHere></Video>\nThis video shows", encoding="utf-8")

    # Case A: Incompatible prompt_wrap expecting TWO <VideoHere> splits without no_retrieval guard
    bad_model_two_splits = tmp_path / "bad_two.py"
    bad_model_two_splits.write_text(
        "class EVCap:\n"
        "    def prompt_wrap(self, img, atts, pl, ids):\n"
        "        p_before, p_after = pl[0].split('<VideoHere>', 1)\n"
        "        p_middle, p_after = p_after.split('<VideoHere>', 1)\n"
        "        return img, atts\n",
        encoding="utf-8",
    )
    res_bad = inspect_model_ast(bad_model_two_splits, k0_prompt_path=k0_prompt)
    assert res_bad["static_ast_compatible"] is False
    assert any("TWO_VIDEOHERE" in r for r in res_bad["reasons"])

    # Case B: Unsafe cap[0] indexing when captions are empty
    bad_cap0 = tmp_path / "bad_cap0.py"
    bad_cap0.write_text(
        "class EVCap:\n"
        "    def prompt_wrap(self, img, atts, pl, ids):\n"
        "        p_before, p_after = pl[0].split('<VideoHere>', 1)\n"
        "        cap = self.cap[ids[0]][0]\n"
        "        x = cap[0]\n"
        "        return img, atts\n",
        encoding="utf-8",
    )
    res_cap0 = inspect_model_ast(bad_cap0, k0_prompt_path=k0_prompt)
    assert res_cap0["static_ast_compatible"] is False
    assert "UNSAFE_CAP_INDEX_0_ON_EMPTY_CAPTIONS" in res_cap0["reasons"]

    # Case C: Local dry-run preflight MUST NOT report core_launch_gate_pass=True or PASS on server checks!
    pref = run_preflight(mode="local_dry_run", repo_root=REPO_ROOT)
    assert pref["core_launch_gate_pass"] is False
    assert pref["local_static_checks_pass"] is True
    assert pref["per_check_status"]["SP00_VICUNA_TOKENIZER_GATE"]["status"] == GATE_NOT_RUN
    assert pref["per_check_status"]["SP01_TEXTONLY_CKPT_AND_EVALMODE"]["status"] == GATE_NOT_RUN
    assert pref["per_check_status"]["SP07_P2_DEV300_XCLIP_SIGNAL_AND_4TIER_GATES"]["status"] == GATE_DEFERRED_TO_DAG


# ---------------------------------------------------------------------------
# P0-3: Real Full-Prompt Token Budget (Non-Additive Subword Boundary Test)
# ---------------------------------------------------------------------------

def test_p0_3_full_prompt_token_budget_exact_rendering() -> None:
    # Non-additive mock tokenizer where full prompt length includes template + newline merges
    def non_additive_bpe_len(text: str) -> int:
        # Deliberately differs from simple sum of caption words by adding newline & punctuation subword tokens
        return len(text.split()) + text.count("\n") * 2 + text.count(".")

    counter = PromptTokenBudgetCounter(encode_len_fn=non_additive_bpe_len, tokenizer_provenance="mock_bpe_full_prompt")
    caps = [
        "a man plays acoustic guitar on a wooden stage wearing a black jacket",
        "a musician performs guitar music in a crowded hall with bright lights",
        "a guitarist sings a song on stage near a microphone stand",
    ]
    full_tok = counter.count_full_prompt_tokens(caps)
    naive_sum = sum(counter.count_text_tokens(c) for c in caps)
    assert full_tok != naive_sum  # Proves full rendered prompt != naive sum of captions!

    rec = apply_qfes_method_to_query(
        query_id="q1",
        pool_top20_captions=caps,
        original_topk_captions=caps,
        method="f3_consensus_only",
        deletion_ratio=0.25,
        alpha=0.50,
        seed_a=2026120611,
        seed_b=2026120629,
        decompose_fn=decompose_caption_rule_based,
        prompt_counter=counter,
    )
    assert rec["tokenizer_provenance"] == "mock_bpe_full_prompt"
    assert rec["final_prompt_tokens"] == counter.count_full_prompt_tokens(rec["filtered_captions"])
    assert "budget_abs_error_tokens" in rec and "budget_unmatchable" in rec

    # Same PromptTokenBudgetCounter works consistently for P5 Adaptive fixed control
    ext_in = {"q1": [caps, [0.4, 0.35, 0.3], [["c1"], ["c2"], ["c3"]]]}
    _, diag = build_adaptive_ext_payload(
        ["q1"], ext_in, policy="fixed_mean_token_matched_ctrl",
        params={"frozen_mean_target_prompt_tokens": rec["final_prompt_tokens"]},
        prompt_counter=counter,
    )
    assert diag["tokenizer_provenance"] == "mock_bpe_full_prompt"
    assert diag["mean_full_prompt_tokens"] > diag["base_template_tokens"]


# ---------------------------------------------------------------------------
# P0-4: Zero Silent Method Substitution Across P7, P9, & P8-A
# ---------------------------------------------------------------------------

def test_p0_4_no_silent_method_substitution_msvd_vidhalluc_p8a(tmp_path: Path) -> None:
    docs = build_v3_frozen_artifacts(repo_root=REPO_ROOT)
    by_id = {t["task_id"]: t for t in docs["TASK_DAG.json"]["tasks"]}

    # Verify DAG explicitly marks genuine QFES tasks as depends_on_qfes_base_gate=True
    assert by_id["p8a__videoufo_full__qfes_matched_low_red__k7"]["depends_on_qfes_base_gate"] is True
    assert "prep__p2_formal_qfes_assets" in by_id["p8a__videoufo_full__qfes_matched_low_red__k7"]["depends_on"]
    assert by_id["p8a__videoufo_full__high_rel_low_red__k7"]["depends_on_qfes_base_gate"] is False
    assert by_id["p5__videoufo_full__a3_joint_qfes_adaptive"]["depends_on_qfes_base_gate"] is True
    assert by_id["p5__videoufo_full__a1_query_relevance_adaptive"]["depends_on_qfes_base_gate"] is False
    assert by_id["p7__videoufo_full__f5_qfes_joint__k3"]["depends_on_qfes_base_gate"] is True
    assert by_id["p9__vidhalluc__mistral__f5_qfes_span"]["depends_on_qfes_base_gate"] is True
    assert by_id["p9__vidhalluc__mistral__a3_joint_adaptive"]["depends_on_qfes_base_gate"] is True

    # Verify eval_vidhalluc returns BLOCKED_BY_ASSET if arm was NOT genuinely constructed in manifest!
    rt = tmp_path / "rt_p04"
    (rt / "assets" / "p9").mkdir(parents=True)
    atomic_write_json(rt / "assets" / "p9" / "p9_vidhalluc_qfes_manifest.json", {"arms": ["f2a_random_span"], "items": []})
    disp = V3TaskDispatcher(runtime_root=rt, repo_root=REPO_ROOT, mode="server")
    out_vh = disp._execute_task_server_inner(by_id["p9__vidhalluc__mistral__f5_qfes_span"])
    assert out_vh.status == STATE_BLOCKED_BY_ASSET
    assert "SP10_VIDHALLUC_XCLIP_QUERY_SCORER_MISSING" in str(out_vh.reason)

    # Verify eval_msvd_670 returns BLOCKED_BY_ASSET if genuine MSVD f5_qfes_joint pack was NOT built!
    out_msvd = disp._execute_task_server_inner(by_id["p7__videoufo_full__f5_qfes_joint__k3"])
    assert out_msvd.status == STATE_BLOCKED_BY_ASSET
    assert "SP09_MSVD_XCLIP_QUERY_SCORER_MISSING" in str(out_msvd.reason)


# ---------------------------------------------------------------------------
# P0-5: Real Visual Fusion Tensor Invariance Rejects All-Zero Collapse!
# ---------------------------------------------------------------------------

def test_p0_5_real_fusion_tensor_invariance_rejects_all_zero_collapse() -> None:
    class _ZeroCollapseModel:
        def fusion_train(self, vh: Any, vha: Any, image_id: Any, td: Any) -> np.ndarray:
            return np.zeros((1, 32, 768), dtype=np.float32)

    class _LoadedNonZeroModel:
        def __init__(self, scale: float = 1.0) -> None:
            self.scale = scale

        def fusion_train(self, vh: Any, vha: Any, image_id: Any, td: Any) -> np.ndarray:
            return np.full((1, 32, 768), 0.25 * self.scale, dtype=np.float32)

    samples = [
        {"image_id": "video0", "video_hidden": None, "video_hidden_atts": None, "orig_captions": ["full cap in park"], "qfes_captions": ["full cap"]},
    ]

    # Two identical ALL-ZERO tensors MUST FAIL (prevents false PASS when visual features failed to load!)
    z_res = verify_decoupled_visual_invariance_tensors(_ZeroCollapseModel(), _ZeroCollapseModel(), samples)
    assert z_res["passed"] is False
    assert z_res["all_nonzero_visual_loaded"] is False
    assert any("ZERO_VISUAL_TENSOR_DETECTED" in r for r in z_res["reasons"])

    # Two identical NON-ZERO tensors with real text change MUST PASS
    ok_res = verify_decoupled_visual_invariance_tensors(_LoadedNonZeroModel(1.0), _LoadedNonZeroModel(1.0), samples)
    assert ok_res["passed"] is True
    assert ok_res["all_nonzero_visual_loaded"] is True
    assert ok_res["max_abs_diff"] == 0.0

    # Divergent tensors MUST FAIL
    bad_res = verify_decoupled_visual_invariance_tensors(_LoadedNonZeroModel(1.0), _LoadedNonZeroModel(1.2), samples)
    assert bad_res["passed"] is False
    assert any("VISUAL_TENSOR_MISMATCH" in r for r in bad_res["reasons"])


# ---------------------------------------------------------------------------
# P0-6: Full SHA Fingerprint, Reuse CPU Rescoring Recovery, & No 0.0 Fallback
# ---------------------------------------------------------------------------

def test_p0_6_reuse_metrics_recovery_no_zero_fallback_and_full_sha_fingerprint(tmp_path: Path) -> None:
    ext = {"v1": [["a man plays guitar"], [0.5], [["c1"]]]}
    # Short filename instead of cryptographic SHA must be rejected
    with pytest.raises(ValueError, match="cryptographic digest"):
        canonical_model_text_input_fingerprint(ext, k=1, prompt_sha256="p", model_config_id="m", checkpoint_sha256="ckpt.pt")

    fp1 = canonical_model_text_input_fingerprint(ext, k=1, prompt_sha256="p", model_config_id="m", checkpoint_sha256="a" * 64, sample_ids=["v1"], model_config_details={"beam": 5})
    fp2 = canonical_model_text_input_fingerprint(ext, k=1, prompt_sha256="p", model_config_id="m", checkpoint_sha256="b" * 64, sample_ids=["v1"], model_config_details={"beam": 5})
    assert fp1 != fp2

    # Strict extractor raises on missing metrics rather than returning 0.0!
    with pytest.raises(RuntimeError, match="MISSING_METRICS_SPLITS"):
        require_split_cider_x100({"status": "SKIPPED_VALIDATED"}, "dev300")

    # Missing METRICS_SPLITS.json on a valid reused prediction file is automatically rescored on CPU!
    pred_p = tmp_path / "generated_captions.json"
    metrics_p = tmp_path / "METRICS_SPLITS.json"
    atomic_write_json(pred_p, [{"image_name": "v1", "captions": ["a man plays guitar"], "prediction": "a man plays guitar"}])
    ms = ensure_verified_split_metrics(pred_p, metrics_p, refs_by_id=None, split_id_lists={"dev300": ["v1"]}, official_scorer_fn=None)
    assert ms is not None and metrics_p.exists()
    cider_val = require_split_cider_x100({"metrics_splits": ms}, "dev300")
    assert cider_val > 0.0


# ---------------------------------------------------------------------------
# P1-1: Real Unified Analysis Pipeline, P9 Scoring, Figures, & P8-B Downgrade
# ---------------------------------------------------------------------------

def test_p1_1_unified_analysis_pipeline_stats_figures_p9_and_p8b_downgrade(tmp_path: Path) -> None:
    rt = tmp_path / "rt_analysis"
    qids = [f"v{i}" for i in range(20)]

    def _write_run(tid: str, split: str, base_score: float) -> None:
        rdir = rt / "runs" / tid
        rdir.mkdir(parents=True, exist_ok=True)
        ps = {q: base_score + 0.002 * (idx % 5) for idx, q in enumerate(qids)}
        atomic_write_json(
            rdir / "METRICS_SPLITS.json",
            {"prediction_sha256": "x" * 64, "splits": {split: {"CIDEr_x100": round(float(np.mean(list(ps.values()))) * 100.0, 4), "n_queries": len(qids), "per_sample_cider": ps}}},
        )

    _write_run("p0__msrvtt_orig__original__k7", "test2990", 0.71)
    _write_run("p0__msrvtt_orig__original__k5", "test2990", 0.708)
    _write_run("p0__videoufo_full__original__k7", "test2990", 0.685)
    _write_run("p0__videoufo_full__original__k5", "test2990", 0.697)
    _write_run("p0__videoufo_full__original__k1", "test2990", 0.684)
    _write_run("p2__videoufo_full__f5_qfes_joint__k7", "test2990", 0.705)
    _write_run("p2__videoufo_full__f2a_random_span_seedA__k7", "test2990", 0.682)
    _write_run("p2__videoufo_full__f2b_random_span_seedB__k7", "test2990", 0.684)
    _write_run("p2__videoufo_full__f1_whole_budget__k7", "test2990", 0.690)
    _write_run("p5__videoufo_full__a3_joint_qfes_adaptive", "test2990", 0.703)
    _write_run("p6__videoufo_full__f5_qfes_joint__k7", "test2990", 0.725)
    _write_run("p6__videoufo_full__original__k7", "test2990", 0.718)
    _write_run("p7__videoufo_full__f5_qfes_joint__k3", "test670", 1.59)
    _write_run("p7__videoufo_full__original__k3", "test670", 1.56)

    # P8-B downgraded observational audit
    (rt / "assets" / "p8b").mkdir(parents=True)
    atomic_write_json(rt / "assets" / "p8b" / "videoufo_full__audit.json", {"downgraded_to_observational": True, "interpretation_level": "OBSERVATIONAL_STRATIFIED_ANALYSIS"})
    for st, sc in [("high_rel_high_sup", 0.70), ("high_rel_low_sup", 0.69), ("low_rel_high_sup", 0.67), ("low_rel_low_sup", 0.65)]:
        _write_run(f"p8b__videoufo_full__{st}__k5", "test2990", sc)

    # P9 VidHalluc real ground-truth scoring
    gt_p = tmp_path / "ach_gt.json"
    atomic_write_json(gt_p, [{"question_id": "q1", "answer": "A"}, {"question_id": "q2", "answer": "B"}])
    vh_pred = rt / "runs" / "p9__vidhalluc__mistral__f5_qfes_span" / "mistral_f5_qfes_span_predictions.jsonl"
    append_jsonl_fsync(vh_pred, {"question_id": "q1", "condition": "NEG_TOP7", "predicted_answer": "A"})
    append_jsonl_fsync(vh_pred, {"question_id": "q2", "condition": "NEG_TOP7", "predicted_answer": "A"})
    vh_m = score_vidhalluc_predictions(vh_pred, gt_p)
    assert vh_m["overall_accuracy"] == 0.5 and vh_m["n_scored"] == 2
    atomic_write_json(vh_pred.parent / "METRICS_VIDHALLUC.json", vh_m)

    dag_mock = {"dag_status": "ALL_COMPLETE_VERIFIED", "summary": {"verdict": "ALL_COMPLETE_VERIFIED", "state_counts": {"COMPLETE_VERIFIED": 15}}, "tasks": []}
    out = collect_and_analyze_v3_results(rt, dag_mock, repo_root=REPO_ROOT, split_name="test2990", n_boot=200)
    sr = out["stats_report"]
    assert sr["confirmatory_family_size"] >= 5
    assert "CONF_1_FULL_VS_ORIG_K7" in sr["confirmatory_results"]
    assert "CONF_5_QFES_VS_RANDOM_POOLED_FULL_K7" in sr["confirmatory_results"]
    assert "p8b_videoufo_full" in sr["observational_stratified_analyses"]
    assert "EXP_P8B_HH_VS_HL_videoufo_full" not in sr["exploratory_results"]  # Downgraded -> excluded from controlled tests!
    assert len(out["figures_generated"]) == 4
    md_txt = Path(out["final_summary_md"]).read_text(encoding="utf-8")
    assert "CONF_1_FULL_VS_ORIG_K7" in md_txt and "Observational Stratified Analyses" in md_txt and "P9 VidHalluc" in md_txt


# ---------------------------------------------------------------------------
# P1-2: Watchdog Ownership Verification, Bounded Recovery, & Unconditional Lock
# ---------------------------------------------------------------------------

def test_p1_2_watchdog_ownership_verified_bounded_recovery_and_lock(tmp_path: Path) -> None:
    rt = tmp_path / "rt_wd"
    rt.mkdir()
    dag_p = rt / "TASK_DAG_LIVE.json"
    atomic_write_json(
        dag_p,
        {
            "dag_status": "IN_PROGRESS",
            "summary": {"verdict": "IN_PROGRESS"},
            "tasks": [{"task_id": "p0__test__k7", "phase": "P0", "task_type": "eval_2990", "state": "RUNNING", "est_gpu_hours": 1.375}],
        },
    )
    (rt / "worker.pid").write_text("4242\n", encoding="utf-8")
    atomic_write_json(rt / "HEARTBEAT.json", {"epoch": 100.0, "worker_activity": "GPU_INFERENCE_ACTIVE"})

    # 1. Unverified PID belonging to another research project MUST NOT be killed!
    rep_other = inspect_runtime_health(
        dag_p, rt, min_disk_free_gb=0.0, stall_timeout_sec=60.0, now_epoch=5000.0,
        proc_alive_fn=lambda pid: True,
        read_cmdline_fn=lambda pid: "python other_lab_project_train.py",
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 0.0, "mem_used_mb": 0.0},
    )
    assert rep_other["health_status"] == "STALLED_OR_DEADLOCK"
    assert rep_other["recommended_action"] == "REFUSED_KILL_UNVERIFIED_PID"

    # 2. Active GPU compute must NEVER be killed even if heartbeat aged!
    own_cmd = f"python -m uarcap_qfes.server_runner --runtime-root {rt}"
    assert verify_own_worker_process(4242, rt, read_cmdline_fn=lambda pid: own_cmd) is True
    rep_busy = inspect_runtime_health(
        dag_p, rt, min_disk_free_gb=0.0, stall_timeout_sec=60.0, now_epoch=5000.0,
        proc_alive_fn=lambda pid: True, read_cmdline_fn=lambda pid: own_cmd,
        gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 85.0, "mem_used_mb": 20000.0},
    )
    assert rep_busy["recommended_action"] == "WAIT_ACTIVE_GPU_COMPUTE"

    # 3. Verified stalled own worker recovers at most max_stall_recoveries=2 times, then alerts!
    for expected_action in ("BOUNDED_STALL_RECOVERY_OWN_WORKER", "BOUNDED_STALL_RECOVERY_OWN_WORKER", "STALL_RECOVERY_LIMIT_REACHED_ALERT"):
        rep = inspect_runtime_health(
            dag_p, rt, min_disk_free_gb=0.0, stall_timeout_sec=60.0, max_stall_recoveries_per_task=2, now_epoch=5000.0,
            proc_alive_fn=lambda pid: True, read_cmdline_fn=lambda pid: own_cmd,
            gpu_util_fn=lambda: {"available": True, "gpu_util_pct": 0.0, "mem_used_mb": 100.0},
        )
        assert rep["recommended_action"] == expected_action

    # 4. Unconditional task-level shared lock creates/opens lock without ever unlinking it
    shared_lock = tmp_path / "shared_gpu.lock"
    with acquire_shared_gpu_lock_unconditional(shared_lock, rt, "p0__test__k7", timeout_sec=5.0):
        assert shared_lock.exists()
    assert shared_lock.exists()  # Never deleted!


# ---------------------------------------------------------------------------
# P1-3: Combined 4-Way Extreme Stress Test Capacity Honesty
# ---------------------------------------------------------------------------

def test_p1_3_combined_four_way_extreme_stress_capacity_honesty() -> None:
    docs = build_v3_frozen_artifacts(repo_root=REPO_ROOT)
    cap = docs["GPU_BUDGET_ESTIMATE.json"]
    cs = cap["capacity_summary"]
    sc = cap["stress_test_scenarios_gpu_hours"]

    # Strictly independent runs = P0(20) + P1(17) + P4A(12) + P4B(12) + P5_nonA3(12) + P8A_nonQFES(8) + P8B(8) + P10(40) = 129
    assert cs["strictly_independent_new_eval_runs"] == 129
    assert sc["S4b_qfes_gates_1_to_3_all_fail"] < sc["S4_qfes_extension_gate_fails_independent_only"]
    assert sc["S6b_combined_qfes_g13_fail_p6_p7_p9_missing_minus_16_nominal"] >= 120.0
    assert 0.0 < sc["S7_four_way_extreme_2x_speed_qfes_g13_fail_no_p679_minus_16"] < sc["S6b_combined_qfes_g13_fail_p6_p7_p9_missing_minus_16_nominal"]
    assert "strictly independent" in cap["honest_capacity_gap_note"]
