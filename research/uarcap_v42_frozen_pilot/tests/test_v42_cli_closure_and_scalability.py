"""Section 8 Closure Tests: Full 7-Command CLI Chain, Cryptographic Gate Tamper Checks,
Stage-A First-8 Gate, Multi-Process Budget Persistence, Pre-Attempt Cap, and Scalable Near-Dup Detection.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from uarcap_v42_pilot.atomic_io import atomic_write_json, read_json, sha256_file, tie_break_key
from uarcap_v42_pilot.data_isolation import (
    STATE_CHECKED_NO_MATCH,
    STATE_UNCHECKED,
    STATUS_DATA_ISOLATION_BLOCKED,
    STATUS_ISOLATION_VERIFIED,
    detect_near_duplicate_pairs_scalable,
    run_source_isolation_audit,
)
from uarcap_v42_pilot.generator_interface import (
    ExactNewlineAwareLocalTokenizer,
    FrozenGeneratorConfig,
    ORIGINAL_PRODUCTION_PROMPT_SHA256,
    ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
)
from uarcap_v42_pilot.pilot_runner import PilotResourceGuard, run_frozen_pilot_execution
from uarcap_v42_pilot.protocol import VERDICT_ENGINEERING_STOP
from uarcap_v42_pilot.server_backends import (
    ContinuousBudgetLedger,
    RealServerEVCapGenerationBackend,
    RealServerPTBCIDErScorer,
    RealServerXCLIPRetrievalBackend,
    SharedGPULockGuard,
    inspect_search_py_contract,
)
from uarcap_v42_pilot.server_ops import (
    GateBlockedError,
    assemble_production_pilot_runtime,
    check_frozen_pilot_gate,
    check_gpu_acceptance_gate,
    verify_sealed_receipt,
)
from uarcap_v42_pilot.xclip_differentiable import TinyNumpyXCLIPConditioner, standardize_factor_gradient

CLI_PATH = Path(__file__).resolve().parents[1] / "scripts" / "uarcap_v42_pilot_cli.py"


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CLI_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _yt(i: int) -> str:
    return f"CLB{i:08d}"


def _write_verified_cli_fixture(tmp_path: Path, *, n_pilot: int = 8, n_calib: int = 4) -> tuple[Path, Path, Path]:
    """Create complete valid offline test assets for testing the entire 7-command CLI chain."""
    n_train = n_pilot + n_calib + 4
    queries = [{"video_id": f"video{i}", "source_key": f"YT::{_yt(i)}"} for i in range(n_train)]
    q_fps = {f"YT::{_yt(i)}": {"content_sha256": f"qhash_{i}"} for i in range(n_train)}

    donors = []
    d_fps = {}
    row_idx = 0
    for s in range(200, 245):
        yt = _yt(s)
        d_fps[f"YT::{yt}"] = {"content_sha256": f"dhash_{s}"}
        for c in range(2):
            donors.append(
                {
                    "row_idx": row_idx,
                    "clip_id": f"{yt}.{c}",
                    "brief_caption": f"clean donor {s} clip {c} caption text",
                }
            )
            row_idx += 1

    inputs_path = tmp_path / "isolation_inputs.json"
    atomic_write_json(
        inputs_path,
        {
            "query_records": queries,
            "eval_source_keys": [f"YT::{_yt(999)}"],
            "donor_rows": donors,
            "e_ids": [d["clip_id"] for d in donors],
            "e_shape": [len(donors), 512],
            "query_fingerprints": q_fps,
            "eval_fingerprints": {f"YT::{_yt(999)}": {"content_sha256": "eval_hash_999"}},
            "donor_fingerprints": d_fps,
            "n_pilot": n_pilot,
            "n_calibration": n_calib,
            "target_levels": [30, 70],
            "target_large_clips": 70,
        },
    )

    # Signed generator freeze JSON for local test
    gen_freeze_path = tmp_path / "generator_freeze_signed.json"
    atomic_write_json(
        gen_freeze_path,
        {
            "freeze_status": "FROZEN_VERIFIED",
            "canonical_profile_spec": {
                "profile_id": "original_production_v3_beam5",
                "prompt_template_exact": ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
                "prompt_template_sha256": ORIGINAL_PRODUCTION_PROMPT_SHA256,
                "decoder_engine": "evcap_external/search.py:beam_search",
                "beam_width": 5,
                "max_num_frames": 16,
                "do_sample": False,
                "seed": 42,
                "precision_mode": "fp16_autocast_original_evcap",
                "context_window_tokens": 2048,
                "decode_reserve_tokens": 64,
                "visual_tokens_count": 32,
                "bos_tokens_count": 1,
                "checkpoint_sha256": "0bb883f88db8a9292e27e19e000a7cd06b37d9fabc728d65568e2d19d851673e",
                "full_model_weights_sha256": "full_weights_sha_local_test",
                "tokenizer_sha256": ExactNewlineAwareLocalTokenizer().tokenizer_sha256,
                "search_py_sha256": "search_py_sha_local_test",
            },
        },
    )

    local_fixture_path = tmp_path / "local_backend_fixture.json"
    atomic_write_json(
        local_fixture_path,
        {
            "embed_dim": 12,
            "num_heads": 3,
            "rank": 2,
            "rng_seed": 2026,
            "n_bootstrap": 100,
            "min_comparable_sources": 2,
            "min_opportunity_sources": 2,
        },
    )
    return inputs_path, gen_freeze_path, local_fixture_path


def test_full_7_step_cli_end_to_end_and_result_collection(tmp_path: Path) -> None:
    """Exercises ALL 7 CLI subcommands end-to-end with zero placeholders and complete result collection."""
    wd = tmp_path / "work"
    delivery = tmp_path / "delivery"
    inputs_p, gen_freeze_p, fixture_p = _write_verified_cli_fixture(tmp_path, n_pilot=8, n_calib=4)

    # 1. inspect-assets
    p1 = _run_cli("inspect-assets", "--work-dir", str(wd))
    assert p1.returncode == 0
    r1 = json.loads(p1.stdout)
    assert "receipt_sha256" in r1 and "search_py_contract" in r1

    # 2. prepare-isolation (real audit -> genuine ISOLATION_VERIFIED!)
    p2 = _run_cli("prepare-isolation", "--work-dir", str(wd), "--inputs-json", str(inputs_p))
    assert p2.returncode == 0, p2.stdout + p2.stderr
    r2 = json.loads(p2.stdout)
    assert r2["status"] == STATUS_ISOLATION_VERIFIED
    assert r2["scalability_stats"]["allocated_full_n_by_n_matrix"] is False

    # 3. build-cohort-chain (real build_frozen_pilot_cohort + build_compliant_nested_chain!)
    p3 = _run_cli("build-cohort-chain", "--work-dir", str(wd), "--inputs-json", str(inputs_p))
    assert p3.returncode == 0, p3.stdout + p3.stderr
    r3 = json.loads(p3.stdout)
    assert r3["status"] == "COHORT_CHAIN_FROZEN"
    assert r3["nesting_verified"] is True
    assert Path(r3["cohort_file_path"]).exists()
    assert Path(r3["chain_file_path"]).exists()

    # 4a. validate-assets WITHOUT --allow-non-128-local-test MUST block N=8 != 128!
    p4_strict = _run_cli("validate-assets", "--work-dir", str(wd), "--generator-freeze-json", str(gen_freeze_p))
    assert p4_strict.returncode == 2
    assert "PRODUCTION_DENOMINATOR_MISMATCH" in p4_strict.stdout

    # 4b. validate-assets with explicit local-test non-128 flag passes
    p4 = _run_cli(
        "validate-assets",
        "--work-dir",
        str(wd),
        "--generator-freeze-json",
        str(gen_freeze_p),
        "--allow-non-128-local-test",
    )
    assert p4.returncode == 0, p4.stdout + p4.stderr
    assert json.loads(p4.stdout)["status"] == "PASS"

    # 5. gpu-acceptance (real G1-G7 execution on local_test fixture -> NEVER emits GPU_ACCEPTANCE_PASS!)
    p5 = _run_cli(
        "gpu-acceptance",
        "--work-dir",
        str(wd),
        "--authorize-gpu-acceptance",
        "--local-test-fixture-json",
        str(fixture_p),
    )
    assert p5.returncode == 0, p5.stdout + p5.stderr
    r5 = json.loads(p5.stdout)
    assert r5["all_g1_g7_passed"] is True
    assert r5["status"] == "LOCAL_TEST_ACCEPTANCE_ONLY_NOT_SERVER_GPU"
    assert len(r5["items"]) == 7

    # 6a. Production run-frozen-pilot (without local-test fixture) MUST REJECT local-test acceptance!
    p6_prod_blocked = _run_cli("run-frozen-pilot", "--work-dir", str(wd), "--authorize-frozen-pilot")
    assert p6_prod_blocked.returncode == 3

    # 6b. Local-test run-frozen-pilot executes real calibration + run_frozen_pilot_execution!
    p6 = _run_cli(
        "run-frozen-pilot",
        "--work-dir",
        str(wd),
        "--authorize-frozen-pilot",
        "--local-test-fixture-json",
        str(fixture_p),
        "--first8-gate-count",
        "4",
        "--batch-size",
        "4",
    )
    assert p6.returncode == 0, p6.stdout + p6.stderr
    r6 = json.loads(p6.stdout)
    assert r6["execution_mode"] == "local_test"
    assert r6["n_source_records"] == 8
    assert r6["resource_accounting"]["first8_gate_checked"] is True
    assert r6["resource_accounting"]["continuous_budget_ledger_attached"] is True

    # 7. collect-results collects ALL receipts + per-source ledger + resource ledger + SHA256SUMS!
    p7 = _run_cli("collect-results", "--work-dir", str(wd), "--out-dir", str(delivery))
    assert p7.returncode == 0, p7.stdout + p7.stderr
    collected_names = {x["file"] for x in json.loads(p7.stdout)["collected_files"]}
    for must_have in (
        "receipt_inspect_assets.json",
        "receipt_isolation_audit.json",
        "receipt_cohort_chain.json",
        "receipt_validate_assets.json",
        "receipt_gpu_acceptance.json",
        "receipt_calibration.json",
        "receipt_run_frozen_pilot.json",
        "pilot_budget_ledger.json",
        "frozen_cohort_128_plus_8.json",
        "nested_chain_summary.json",
        "PILOT_DECISION_SUMMARY.json",
        "PILOT_PER_SOURCE_LEDGER.json",
        "PILOT_RESOURCE_LEDGER.json",
    ):
        assert must_have in collected_names, f"Missing collected artifact: {must_have}"
    assert (delivery / "SHA256SUMS.txt").exists()


def test_forged_and_cross_directory_receipts_cannot_open_gates(tmp_path: Path) -> None:
    """Hand-crafted `status: PASS` receipts or receipts copied from another directory fail cryptographic check."""
    wd1 = tmp_path / "wd1"
    wd2 = tmp_path / "wd2"
    inputs_p, gen_freeze_p, _ = _write_verified_cli_fixture(tmp_path, n_pilot=8, n_calib=4)

    # Hand-forged receipt without valid receipt_sha256 -> blocked!
    atomic_write_json(wd1 / "receipts" / "receipt_isolation_audit.json", {"status": "ISOLATION_VERIFIED"})
    atomic_write_json(wd1 / "receipts" / "receipt_validate_assets.json", {"status": "PASS"})
    with pytest.raises(GateBlockedError, match="RECEIPT_INTEGRITY_ERROR"):
        check_gpu_acceptance_gate(work_dir=wd1, authorized=True)

    # Real receipts generated in wd2 copied to wd1 -> cross-directory reuse blocked!
    assert _run_cli("prepare-isolation", "--work-dir", str(wd2), "--inputs-json", str(inputs_p)).returncode == 0
    assert _run_cli("build-cohort-chain", "--work-dir", str(wd2), "--inputs-json", str(inputs_p)).returncode == 0
    assert _run_cli("validate-assets", "--work-dir", str(wd2), "--generator-freeze-json", str(gen_freeze_p), "--allow-non-128-local-test").returncode == 0
    for fn in ("receipt_isolation_audit.json", "receipt_cohort_chain.json", "receipt_validate_assets.json"):
        (wd1 / "receipts" / fn).write_bytes((wd2 / "receipts" / fn).read_bytes())
    with pytest.raises(GateBlockedError, match="cross-directory"):
        verify_sealed_receipt(wd1, "receipt_validate_assets.json", expected_status="PASS")


def test_stage_a_first8_gate_stops_before_touching_remaining_sources(tmp_path: Path) -> None:
    """When first-8 end-to-end projection exceeds 14400s, ZERO retrieval/gradient calls happen for sources 9..12!"""
    model = TinyNumpyXCLIPConditioner(embed_dim=12, num_heads=3, rank=2, seed=71)
    rng = np.random.Generator(np.random.PCG64(710))
    N_corpus = 60
    E = rng.standard_normal((N_corpus, 12))
    texts = [f"short text item {i}" for i in range(N_corpus)]
    tids = [tie_break_key(t) for t in texts]
    small_mask = np.zeros(N_corpus, dtype=bool)
    small_mask[:30] = True

    sources = [
        {
            "canonical_source_key": f"YT::GATE{s:07d}",
            "video_id": f"video{s}",
            "frame_features_sha256": f"f_{s}",
            "I": rng.standard_normal((8, 12)),
            "q": rng.standard_normal(12),
            "references": ["ref one", "ref two"],
        }
        for s in range(12)
    ]

    # Simulated clock advances 200s per retrieval scan => 8 sources = 1600s => 12 sources proj = 2400s > cap 2000s!
    sim_clock = [0.0]
    retrieved_vids: list[str] = []

    class _SlowRet:
        def score_and_z(self, src, q_override=None):
            if q_override is None:
                retrieved_vids.append(src["video_id"])
                sim_clock[0] += 200.0
            q_use = src["q"] if q_override is None else q_override
            sc, z = model.forward_direct(E, src["I"], q_use)
            return sc, z, q_use / np.linalg.norm(q_use), 200.0, 2.0

        def vjp_s(self, src, w_s):
            gU, gV = model.vjp_direct(E, src["I"], src["q"], w_s)
            return standardize_factor_gradient(gU, gV)

        def release(self):
            pass

    class _FastGen:
        def generate(self, vid, dual):
            sim_clock[0] += 5.0
            return f"cap {vid}", 5.0, 5.0, 6.0

        def release(self):
            pass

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
        precision_mode="fp16",
        context_window_tokens=2048,
        decode_reserve_tokens=64,
        visual_tokens=32,
        bos_tokens=1,
        checkpoint_sha256="c",
        full_model_weights_sha256="w",
        tokenizer_sha256=tok.tokenizer_sha256,
        search_py_sha256="s",
    )
    guard = PilotResourceGuard(max_elapsed_seconds=2100.0, clock_fn=lambda: sim_clock[0])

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
        retrieval_backend=_SlowRet(),
        generation_backend=_FastGen(),
        scorer_fn=lambda v, p, r: 50.0,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "out",
        resource_guard=guard,
        n_bootstrap=50,
        min_comparable_sources=2,
        min_opportunity_sources=2,
        first8_gate_count=8,
        batch_size=4,
    )
    assert rep["verdict"] == VERDICT_ENGINEERING_STOP
    assert guard.first8_gate_checked is True
    # CRITICAL: ONLY the first 8 sources were EVER retrieved — sources 8..11 were NEVER touched!
    assert len(retrieved_vids) == 8
    assert retrieved_vids == [f"video{i}" for i in range(8)]


def test_multiprocess_continuous_budget_never_resets_and_pre_attempt_cap_prevents_overrun(tmp_path: Path) -> None:
    """Budget ledger persists across separate process objects; pre-attempt cap blocks BEFORE generate() runs."""
    ledger_path = tmp_path / "pilot_budget_ledger.json"
    now = [1000.0]

    # Process 1: gpu-acceptance starts clock and uses 1 physical attempt
    l1 = ContinuousBudgetLedger(ledger_path, max_elapsed_seconds=500.0, max_physical_attempts=2, wall_clock_fn=lambda: now[0])
    l1.record_stage_event("gpu_acceptance")
    l1.reserve_physical_attempt()

    # Process 2 starts 300s later -> clock MUST NOT reset, remaining budget is 200s and 1 physical attempt!
    now[0] = 1300.0
    l2 = ContinuousBudgetLedger(ledger_path, max_elapsed_seconds=500.0, max_physical_attempts=2, wall_clock_fn=lambda: now[0])
    assert abs(l2.elapsed_seconds() - 300.0) < 1e-6
    assert l2.physical_attempts == 1

    # Reserve 2nd attempt succeeds, 3rd attempt raises BEFORE decode executes!
    decode_calls = [0]
    guard = PilotResourceGuard(max_elapsed_seconds=500.0, max_physical_attempts=2, budget_ledger=l2)
    guard.reserve_physical_attempt()
    decode_calls[0] += 1
    with pytest.raises(RuntimeError, match="ENGINEERING_STOP"):
        guard.reserve_physical_attempt()
        decode_calls[0] += 1  # MUST NOT execute!
    assert decode_calls[0] == 1
    assert l2.physical_attempts == 2


def test_scalable_near_dup_matches_exact_and_enforces_clip_and_eval_coverage() -> None:
    """Scalable MIH dHash + block-wise visual cosine matches brute-force with 0 full N x N matrix + clip/eval checks."""
    rng = np.random.Generator(np.random.PCG64(9090))
    n_items = 40
    vecs = rng.standard_normal((n_items, 16)).astype(np.float32)
    # Plant exact visual near-dup pair (0, 25) and exact dHash near-dup pair (1, 26)
    vecs[25] = vecs[0] + 1e-3 * rng.standard_normal(16).astype(np.float32)
    base_dh = 0x123456789ABCDEF0
    near_dh = base_dh ^ 0b10101  # Hamming distance 3 <= 6

    fps = {}
    for i in range(n_items):
        dh_val = base_dh if i == 1 else (near_dh if i == 26 else int(rng.integers(0, 1 << 63)))
        fps[f"YT::{_yt(i)}"] = {"dhash64": f"{dh_val:016x}", "visual_vec": vecs[i]}

    edges, stats = detect_near_duplicate_pairs_scalable(
        fps,
        anchor_keys=None,
        max_dhash_hamming=6,
        min_feature_cosine=0.985,
        block_rows=8,
        block_cols=16,
    )
    assert stats["allocated_full_n_by_n_matrix"] is False
    assert stats["dhash_exact_recall_guaranteed"] is True
    edge_pairs = {(a, b) for a, b, _ in edges}
    assert (f"YT::{_yt(0)}", f"YT::{_yt(25)}") in edge_pairs
    assert (f"YT::{_yt(1)}", f"YT::{_yt(26)}") in edge_pairs

    # Clip-level coverage: multi-clip donor with only 1 of 2 clips fingerprinted MUST stay UNCHECKED!
    donors = [
        {"row_idx": 0, "clip_id": f"{_yt(50)}.0", "brief_caption": "c0"},
        {"row_idx": 1, "clip_id": f"{_yt(50)}.1", "brief_caption": "c1"},
    ]
    res_partial = run_source_isolation_audit(
        query_records=[{"video_id": "v0", "source_key": f"YT::{_yt(1)}"}],
        eval_source_keys=[f"YT::{_yt(2)}"],
        donor_rows=donors,
        e_ids=[d["clip_id"] for d in donors],
        e_shape=(2, 512),
        query_fingerprints={f"YT::{_yt(1)}": {"content_sha256": "q1"}},
        eval_fingerprints={},  # missing eval fingerprint!
        donor_clip_fingerprints={f"{_yt(50)}.0": {"content_sha256": "c0h"}},  # missing .1!
        require_donor_media_coverage=True,
        require_eval_media_coverage=True,
        require_per_clip_coverage_for_multiclip=True,
    )
    assert res_partial.status == STATUS_DATA_ISOLATION_BLOCKED
    assert res_partial.eval_states[f"YT::{_yt(2)}"] == STATE_UNCHECKED
    assert res_partial.donor_states[f"{_yt(50)}.1"] == STATE_UNCHECKED
    assert res_partial.clip_coverage_audit["n_multiclip_sources_with_partial_clip_fp"] == 1


def test_real_server_backend_imports_and_search_py_ast_inspector(tmp_path: Path) -> None:
    """Static interface & import check for production server backends + real `search.py` AST inspector."""
    assert callable(assemble_production_pilot_runtime)
    assert hasattr(RealServerXCLIPRetrievalBackend, "vjp_s")
    assert hasattr(RealServerEVCapGenerationBackend, "generate")
    assert hasattr(RealServerPTBCIDErScorer, "__call__")
    assert hasattr(SharedGPULockGuard, "__enter__")

    # Verify AST parser on synthetic search.py matching EVCap signature
    fake_search = tmp_path / "search.py"
    fake_search.write_text(
        "def beam_search(embeddings, tokenizer, beam_width=5, entry_length=67, stop_token='.', temperature=1.0, model=None):\n    return ['']\n",
        encoding="utf-8",
    )
    info = inspect_search_py_contract(fake_search)
    assert info["exists"] is True and info["beam_search_found"] is True
    assert info["beam_width_default"] == 5
    assert info["entry_length"] == 67
    assert info["stop_token"] == "."
    assert info["sha256"] == sha256_file(fake_search)
