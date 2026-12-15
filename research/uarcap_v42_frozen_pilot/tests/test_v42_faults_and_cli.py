"""Section 9.4: Fault Injection, Recovery, 5-Way Decision, End-to-End Synthetic Pilot, and CLI Gating Tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from uarcap_v42_pilot.atomic_io import atomic_write_json, tie_break_key
from uarcap_v42_pilot.cohort_chain import build_compliant_nested_chain, build_frozen_pilot_cohort
from uarcap_v42_pilot.data_isolation import (
    STATUS_DATA_ISOLATION_BLOCKED,
    run_source_isolation_audit,
    verify_csv_and_e_alignment,
)
from uarcap_v42_pilot.exact_pl_gradient import deterministic_rank_order
from uarcap_v42_pilot.generator_interface import (
    ExactNewlineAwareLocalTokenizer,
    FrozenGeneratorConfig,
    ORIGINAL_PRODUCTION_PROMPT_SHA256,
    ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
    V42GenerationCache,
    validate_v42_cache_record,
)
from uarcap_v42_pilot.pilot_runner import (
    PilotResourceGuard,
    ResourceLimitExceededError,
    evaluate_pilot_decision,
    run_frozen_pilot_execution,
)
from uarcap_v42_pilot.protocol import (
    VERDICT_ENGINEERING_STOP,
    VERDICT_INTEGRITY_HOLD,
    VERDICT_PILOT_PASS,
    VERDICT_SCIENTIFIC_STOP,
    VERDICT_UNIDENTIFIED,
    load_frozen_protocol,
)
from uarcap_v42_pilot.server_ops import (
    GateBlockedError,
    check_frozen_pilot_gate,
    check_gpu_acceptance_gate,
    op_collect_results,
    op_inspect_assets,
    op_validate_assets,
)
from uarcap_v42_pilot.xclip_differentiable import TinyNumpyXCLIPConditioner, standardize_factor_gradient


def test_fault_missing_features_and_nan_inf_and_csv_misalignment(tmp_path: Path) -> None:
    """Missing features, NaN/Inf scores, and CSV/E row misalignment all fail cleanly."""
    # 1. Missing assets reported by inspect-assets
    fake_cfg = tmp_path / "server_paths.json"
    atomic_write_json(
        fake_cfg,
        {
            "xclip": {"checkpoint_path": str(tmp_path / "missing_xclip.pth"), "repo_dir": str(tmp_path), "source_sha256": {}},
            "features": {"q_train_split1683_path": str(tmp_path / "missing_q.npy")},
            "evcap": {"checkpoint_path": str(tmp_path / "missing_evcap.pt")},
        },
    )
    ins = op_inspect_assets(work_dir=tmp_path / "wd", server_paths_json=fake_cfg)
    assert ins["status"] == "ASSETS_MISSING_OR_MISMATCH"
    assert ins["n_missing"] == 3

    # 2. NaN / Inf in retrieval scores
    with pytest.raises(ValueError, match="Non-finite"):
        deterministic_rank_order(np.array([0.5, np.nan, 0.2]), ["a", "b", "c"])
    with pytest.raises(ValueError, match="Non-finite"):
        deterministic_rank_order(np.array([0.5, np.inf, 0.2]), ["a", "b", "c"])

    # 3. CSV vs E row misalignment
    mis = verify_csv_and_e_alignment(
        csv_clip_ids=["aaa11111111.0", "bbb22222222.0"],
        e_ids=["aaa11111111.0", "ccc33333333.0"],
        e_shape=(2, 512),
    )
    assert mis["aligned"] is False
    assert len(mis["mismatched_sample"]) == 1


def test_fault_wrong_protocol_sha_and_legacy_cache_and_config_unfrozen(tmp_path: Path) -> None:
    """Wrong protocol SHA -> INTEGRITY_HOLD; legacy V1/V2 cache -> INCOMPATIBLE_LEGACY_CACHE; unfrozen config -> CONFIG_FREEZE_REQUIRED."""
    # 1. Tampered frozen protocol JSON
    bad_proto = tmp_path / "bad_proto.json"
    atomic_write_json(bad_proto, {"name": "tampered"})
    with pytest.raises(RuntimeError, match="INTEGRITY_HOLD"):
        load_frozen_protocol(bad_proto)

    # 2. Legacy V1/V2 cache rejected
    legacy_rec = {"video_id": "video1", "caption": "old", "evidence_captions": ["a"]}
    with pytest.raises(RuntimeError, match="INCOMPATIBLE_LEGACY_CACHE"):
        validate_v42_cache_record(legacy_rec, "some_key")

    # 3. Unfrozen generator config rejected
    unfrozen = FrozenGeneratorConfig(
        freeze_status="CONFIG_FREEZE_REQUIRED",
        profile_id="original_production_v3_beam5",
        prompt_template=ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
        prompt_template_sha256=ORIGINAL_PRODUCTION_PROMPT_SHA256,
        decoder_engine="evcap_external/search.py:beam_search",
        beam_width=5,
        max_num_frames=16,
        do_sample=False,
        seed=42,
        precision_mode="fp16",
        context_window_tokens=2048,
        decode_reserve_tokens=64,
        visual_tokens=32,
        bos_tokens=1,
        checkpoint_sha256="chk",
        full_model_weights_sha256="full",
        tokenizer_sha256="tok",
        search_py_sha256=None,
    )
    with pytest.raises(RuntimeError, match="CONFIG_FREEZE_REQUIRED"):
        unfrozen.assert_frozen_for_pilot()


def test_fault_timeout_vram_decode_cap_and_first8_projection() -> None:
    """Timeout, >42 GiB VRAM, >1792 physical attempts, and first-8 projection breach -> ENGINEERING_STOP."""
    fake_clock = [0.0]
    guard = PilotResourceGuard(
        max_elapsed_seconds=14400.0,
        max_allocated_gib=42.0,
        max_physical_attempts=3,
        clock_fn=lambda: fake_clock[0],
    )
    # VRAM breach
    with pytest.raises(ResourceLimitExceededError, match="peak VRAM"):
        guard.check_time_and_vram(42.5, context="oom_test")

    # Wall-clock timeout
    guard2 = PilotResourceGuard(max_elapsed_seconds=100.0, clock_fn=lambda: fake_clock[0])
    fake_clock[0] = 105.0
    with pytest.raises(ResourceLimitExceededError, match="wall-clock"):
        guard2.check_time_and_vram(10.0, context="timeout_test")

    # Physical attempt cap (incl. failed attempts!)
    guard3 = PilotResourceGuard(max_physical_attempts=2)
    guard3.record_physical_attempt(failed=True)
    guard3.record_physical_attempt(failed=False)
    with pytest.raises(ResourceLimitExceededError, match="physical generation attempts"):
        guard3.record_physical_attempt(failed=True)

    # First-8 projection > 14400s
    fake_clock[0] = 0.0
    guard4 = PilotResourceGuard(max_elapsed_seconds=14400.0, clock_fn=lambda: fake_clock[0])
    fake_clock[0] = 1200.0
    with pytest.raises(ResourceLimitExceededError, match="first-8 projection"):
        guard4.check_first8_projection(completed_sources=8, total_sources=128, first8_elapsed_seconds=1200.0)


def _make_source_record(
    *,
    norm2_T: float = 0.5,
    norm2_I: float = 1.0,
    norm2_R: float = 1.1,
    norm2_U: float = 1.05,
    cross_dot: float = 0.1,
    covered: bool = True,
    probe_orig: float = 1.2,
    probe_simple: float = 0.4,
    cost_T: float = 2.0,
    cost_ctrl: float = 2.0,
) -> dict:
    return {
        "norm2_T": norm2_T,
        "norm2_I": norm2_I,
        "norm2_R": norm2_R,
        "norm2_U": norm2_U,
        "d_I": norm2_I - norm2_T,
        "d_R": norm2_R - norm2_T,
        "d_U": norm2_U - norm2_T,
        "v_T": norm2_T - cross_dot,
        "v_I": norm2_I - cross_dot,
        "v_R": norm2_R - cross_dot,
        "v_U": norm2_U - cross_dot,
        "delta_diff_T_minus_I": norm2_I - norm2_T,
        "T_non_identity": True,
        "prior_matched": True,
        "covered": covered,
        "arm_cost_gpu_cold": {"T": cost_T, "I": cost_ctrl, "R": cost_ctrl, "U": cost_ctrl},
        "arm_cost_wall_cold": {"T": cost_T, "I": cost_ctrl, "R": cost_ctrl, "U": cost_ctrl},
        "arm_cost_gpu_prestored_b": {"T": cost_T * 0.7, "I": cost_ctrl * 0.7, "R": cost_ctrl, "U": cost_ctrl * 0.7},
        "arm_cost_wall_prestored_b": {"T": cost_T * 0.7, "I": cost_ctrl * 0.7, "R": cost_ctrl, "U": cost_ctrl * 0.7},
        "opportunity_comparable": True,
        "probe_gain_over_orig": probe_orig,
        "probe_gain_over_simple": probe_simple,
        "probe_gain_over_orig_half_a": probe_orig,
        "probe_gain_over_orig_half_b": probe_orig,
        "probe_gain_over_simple_half_a": probe_simple,
        "probe_gain_over_simple_half_b": probe_simple,
    }


def test_five_way_decision_verdicts_and_missing_stats_log() -> None:
    """All 5 exact frozen verdicts: INTEGRITY_HOLD, ENGINEERING_STOP, UNIDENTIFIED, SCIENTIFIC_STOP, PILOT_PASS."""
    # 1. Missing statistical log field -> INTEGRITY_HOLD
    bad_rec = _make_source_record()
    del bad_rec["d_U"]
    res_missing = evaluate_pilot_decision([bad_rec] * 16, expected_n_sources=16, n_bootstrap=200, min_comparable_sources=8, min_opportunity_sources=8)
    assert res_missing["verdict"] == VERDICT_INTEGRITY_HOLD

    # 2. Engineering error -> ENGINEERING_STOP
    res_eng = evaluate_pilot_decision([], engineering_errors=["OOM > 42 GiB"], expected_n_sources=16)
    assert res_eng["verdict"] == VERDICT_ENGINEERING_STOP

    # 3. Insufficient coverage -> UNIDENTIFIED
    recs_unid = [_make_source_record(covered=(i < 4)) for i in range(16)]
    res_unid = evaluate_pilot_decision(recs_unid, expected_n_sources=16, n_bootstrap=200, min_comparable_sources=8, min_opportunity_sources=8)
    assert res_unid["verdict"] == VERDICT_UNIDENTIFIED

    # 4. T strictly worse than controls -> SCIENTIFIC_STOP
    recs_stop = [_make_source_record(norm2_T=1.5, norm2_I=1.0, norm2_R=1.0, norm2_U=1.0) for _ in range(16)]
    res_stop = evaluate_pilot_decision(recs_stop, expected_n_sources=16, n_bootstrap=200, min_comparable_sources=8, min_opportunity_sources=8)
    assert res_stop["verdict"] == VERDICT_SCIENTIFIC_STOP

    # 5. All gates met -> PILOT_PASS
    recs_pass = [_make_source_record() for _ in range(16)]
    res_pass = evaluate_pilot_decision(recs_pass, expected_n_sources=16, n_bootstrap=200, min_comparable_sources=8, min_opportunity_sources=8)
    assert res_pass["verdict"] == VERDICT_PILOT_PASS


def test_end_to_end_synthetic_pilot_time_sliced_execution(tmp_path: Path) -> None:
    """Runs full time-sliced frozen pilot (retrieval+grads -> release -> generation -> stats -> decision) on tiny model."""
    model = TinyNumpyXCLIPConditioner(embed_dim=12, num_heads=3, rank=2, seed=55)
    rng = np.random.Generator(np.random.PCG64(808))
    N_corpus = 90
    E = rng.standard_normal((N_corpus, 12))
    texts = [f"video clip description item {i}" for i in range(N_corpus)]
    tids = [tie_break_key(t) for t in texts]
    small_mask = np.zeros(N_corpus, dtype=bool)
    small_mask[:45] = True

    n_src = 8
    sources = [
        {
            "canonical_source_key": f"YT::SRC{s:08d}",
            "video_id": f"video{s}",
            "frame_features_sha256": f"frame_sha_{s}",
            "I": rng.standard_normal((8, 12)),
            "q": rng.standard_normal(12),
            "references": [f"ref {s} sentence {r}" for r in range(6)],
        }
        for s in range(n_src)
    ]

    released = {"called": False}

    class _RetBackend:
        def score_and_z(self, src, q_override=None):
            q_use = src["q"] if q_override is None else q_override
            sc, z = model.forward_direct(E, src["I"], q_use)
            qn = q_use / np.linalg.norm(q_use)
            return sc, z, qn, 0.05, 1.2

        def vjp_s(self, src, w_s):
            gU, gV = model.vjp_direct(E, src["I"], src["q"], w_s)
            return standardize_factor_gradient(gU, gV)

        def release(self):
            released["called"] = True

    class _GenBackend:
        def generate(self, vid, dual):
            assert released["called"] is True  # proves time-slicing released retrieval before generation!
            cap = f"gen {vid} {dual.effective_text_ids[0][:6] if dual.effective_text_ids else 'empty'}"
            return cap, 0.12, 0.15, 8.5

    def _scorer(vid, pred, refs):
        return 50.0 + float(sum(ord(ch) for ch in pred) % 30)

    tok = ExactNewlineAwareLocalTokenizer()
    fcfg = FrozenGeneratorConfig(
        freeze_status="FROZEN_VERIFIED",
        profile_id="original_production_v3_beam5",
        prompt_template=ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
        prompt_template_sha256=ORIGINAL_PRODUCTION_PROMPT_SHA256,
        decoder_engine="evcap_external/search.py:beam_search",
        beam_width=5,
        max_num_frames=16,
        do_sample=False,
        seed=42,
        precision_mode="fp16_autocast_original_evcap",
        context_window_tokens=2048,
        decode_reserve_tokens=64,
        visual_tokens=32,
        bos_tokens=1,
        checkpoint_sha256="chk_sha",
        full_model_weights_sha256="full_w_sha",
        tokenizer_sha256=tok.tokenizer_sha256,
        search_py_sha256="search_sha",
    )

    rep = run_frozen_pilot_execution(
        sources=sources,
        large_corpus_texts=texts,
        large_corpus_text_ids=tids,
        small_membership_mask=small_mask,
        tau=0.05,
        budget_B=140,
        q_center_mean_unit=np.zeros(12),
        V_factor=model.V,
        generator_config=fcfg,
        tokenizer=tok,
        retrieval_backend=_RetBackend(),
        generation_backend=_GenBackend(),
        scorer_fn=_scorer,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "out",
        n_bootstrap=200,
        min_comparable_sources=2,
        min_opportunity_sources=2,
        first8_gate_count=8,
    )
    assert released["called"] is True
    assert rep["n_source_records"] == n_src
    assert rep["resource_accounting"]["logical_generations"] <= n_src * 14
    assert rep["resource_accounting"]["physical_attempts"] <= rep["resource_accounting"]["logical_generations"]
    assert (tmp_path / "out" / "PILOT_DECISION_SUMMARY.json").exists()


def test_incomplete_isolation_and_cli_gating(tmp_path: Path) -> None:
    """Incomplete isolation blocks validate-assets, gpu-acceptance, and run-frozen-pilot via CLI."""
    wd = tmp_path / "v42_work"
    cli = Path(__file__).resolve().parents[1] / "scripts" / "uarcap_v42_pilot_cli.py"

    # 1. --help works cleanly
    p_help = subprocess.run([sys.executable, str(cli), "--help"], capture_output=True, text=True, check=False)
    assert p_help.returncode == 0
    for cmd in ("inspect-assets", "prepare-isolation", "build-cohort-chain", "validate-assets", "gpu-acceptance", "run-frozen-pilot", "collect-results"):
        assert cmd in p_help.stdout

    # 2a. prepare-isolation --plan-only produces plan receipt (exit 0) without falsely marking audit complete
    p_plan = subprocess.run(
        [sys.executable, str(cli), "prepare-isolation", "--work-dir", str(wd), "--plan-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_plan.returncode == 0
    assert "PLAN_ONLY_COMPLETED" in p_plan.stdout

    # 2b. full prepare-isolation without real server inputs emits DATA_ISOLATION_BLOCKED (exit code 2)
    p_iso = subprocess.run(
        [sys.executable, str(cli), "prepare-isolation", "--work-dir", str(wd)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_iso.returncode == 2
    assert STATUS_DATA_ISOLATION_BLOCKED in p_iso.stdout

    # 3. build-cohort-chain, validate-assets, gpu-acceptance, run-frozen-pilot are ALL blocked!
    p_cc = subprocess.run([sys.executable, str(cli), "build-cohort-chain", "--work-dir", str(wd)], capture_output=True, text=True, check=False)
    assert p_cc.returncode == 3

    p_val = subprocess.run([sys.executable, str(cli), "validate-assets", "--work-dir", str(wd)], capture_output=True, text=True, check=False)
    assert p_val.returncode == 2
    val_out = json.loads(p_val.stdout)
    assert val_out["status"] == "BLOCKED"
    assert any("CONFIG_FREEZE_REQUIRED" in b for b in val_out["blockers"])

    with pytest.raises(GateBlockedError):
        check_gpu_acceptance_gate(work_dir=wd, authorized=False)
    with pytest.raises(GateBlockedError):
        check_frozen_pilot_gate(work_dir=wd, authorized=True)

    # 4. collect-results collects available receipts & writes SHA256SUMS.txt
    col = op_collect_results(work_dir=wd, out_dir=tmp_path / "delivery")
    assert len(col["collected_files"]) >= 2
    assert (tmp_path / "delivery" / "SHA256SUMS.txt").exists()


def test_fault_decode_failure_and_disconnected_gradient_return_engineering_stop(tmp_path: Path) -> None:
    """Decode failure counts toward physical attempts and returns ENGINEERING_STOP; NaN/disconnected grad stops cleanly."""
    model = TinyNumpyXCLIPConditioner(embed_dim=12, num_heads=3, rank=2, seed=66)
    rng = np.random.Generator(np.random.PCG64(909))
    N_corpus = 40
    E = rng.standard_normal((N_corpus, 12))
    texts = [f"item {i} short text" for i in range(N_corpus)]
    tids = [tie_break_key(t) for t in texts]
    small_mask = np.zeros(N_corpus, dtype=bool)
    small_mask[:20] = True
    sources = [
        {
            "canonical_source_key": "YT::FAIL0000001",
            "video_id": "video0",
            "frame_features_sha256": "f0",
            "I": rng.standard_normal((8, 12)),
            "q": rng.standard_normal(12),
            "references": ["ref a", "ref b"],
        }
    ]
    tok = ExactNewlineAwareLocalTokenizer()
    fcfg = FrozenGeneratorConfig(
        freeze_status="FROZEN_VERIFIED",
        profile_id="original_production_v3_beam5",
        prompt_template=ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
        prompt_template_sha256=ORIGINAL_PRODUCTION_PROMPT_SHA256,
        decoder_engine="evcap_external/search.py:beam_search",
        beam_width=5,
        max_num_frames=16,
        do_sample=False,
        seed=42,
        precision_mode="fp16_autocast_original_evcap",
        context_window_tokens=2048,
        decode_reserve_tokens=64,
        visual_tokens=32,
        bos_tokens=1,
        checkpoint_sha256="c",
        full_model_weights_sha256="w",
        tokenizer_sha256=tok.tokenizer_sha256,
        search_py_sha256="s",
    )

    class _RetOK:
        def score_and_z(self, src, q_override=None):
            q_use = src["q"] if q_override is None else q_override
            sc, z = model.forward_direct(E, src["I"], q_use)
            return sc, z, q_use / np.linalg.norm(q_use), 0.01, 1.0

        def vjp_s(self, src, w_s):
            gU, gV = model.vjp_direct(E, src["I"], src["q"], w_s)
            return standardize_factor_gradient(gU, gV)

    class _GenFail:
        def generate(self, vid, dual):
            raise RuntimeError("CUDA beam_search runtime error")

    rep_dec = run_frozen_pilot_execution(
        sources=sources,
        large_corpus_texts=texts,
        large_corpus_text_ids=tids,
        small_membership_mask=small_mask,
        tau=0.05,
        budget_B=140,
        q_center_mean_unit=np.zeros(12),
        V_factor=model.V,
        generator_config=fcfg,
        tokenizer=tok,
        retrieval_backend=_RetOK(),
        generation_backend=_GenFail(),
        scorer_fn=lambda v, p, r: 50.0,
        cache_dir=tmp_path / "c1",
        output_dir=tmp_path / "o1",
        n_bootstrap=50,
        min_comparable_sources=1,
        min_opportunity_sources=1,
    )
    assert rep_dec["verdict"] == VERDICT_ENGINEERING_STOP
    assert rep_dec["resource_accounting"]["physical_attempts"] == 1
    assert rep_dec["resource_accounting"]["failed_attempts"] == 1

    # Disconnected gradient (returns None / raises RuntimeError) -> ENGINEERING_STOP
    class _RetDisconnected(_RetOK):
        def vjp_s(self, src, w_s):
            raise RuntimeError("ENGINEERING_STOP: U gradient disconnected (None)")

    rep_grad = run_frozen_pilot_execution(
        sources=sources,
        large_corpus_texts=texts,
        large_corpus_text_ids=tids,
        small_membership_mask=small_mask,
        tau=0.05,
        budget_B=140,
        q_center_mean_unit=np.zeros(12),
        V_factor=model.V,
        generator_config=fcfg,
        tokenizer=tok,
        retrieval_backend=_RetDisconnected(),
        generation_backend=_GenFail(),
        scorer_fn=lambda v, p, r: 50.0,
        cache_dir=tmp_path / "c2",
        output_dir=tmp_path / "o2",
        n_bootstrap=50,
        min_comparable_sources=1,
        min_opportunity_sources=1,
    )
    assert rep_grad["verdict"] == VERDICT_ENGINEERING_STOP
    assert any("disconnected" in r for r in rep_grad["reasons"])

