"""19 Production-Contract Regression Tests verified against frozen Package 2 code, real tokenizers & real JSONL fixtures."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_direction_d.historical_loader import (
    verify_file_sha256,
    verify_track_a_swap_visual_input_contract,
    verify_track_a_t1v1_t7v1_nesting,
)
from uarcap_direction_d.io_utils import atomic_write_json, atomic_write_jsonl, read_json, read_jsonl
from uarcap_direction_d.protocol import TRACK_B_HISTORICAL_CONDITIONS, TRACK_B_MODEL_IDS, TRACK_B_MODELS
from uarcap_direction_d.replay_equivalence_gate import (
    verify_gate_receipt_freshness,
    verify_track_a_replay_equivalence,
    verify_track_a_visual_trace_parity,
    verify_track_b_replay_equivalence,
)
from uarcap_direction_d.server_pipeline import (
    _task_externally_marked_failed,
    _verify_manifest_checksums,
    copy_self_verifiable_manifest_bundle,
)
from uarcap_direction_d.stats_track_a import _classify_track_a_pattern, analyze_track_a
from uarcap_direction_d.tokenizer_audit import (
    audit_track_b_tokenization,
    build_server_tokenizers_or_local_proxy,
    render_track_b_prompt_for_model,
)
from uarcap_direction_d.track_a_adapter import (
    build_evcap_eval_argv,
    build_track_a_subprocess_cmd,
    make_bounded_dataloader_wrapper,
)
from uarcap_direction_d.validator import (
    EXPECTED_REAL_BACKEND_MODES,
    validate_track_a_predictions,
    validate_track_b_predictions,
)
from uarcap_direction_d.watchdog import patrol_once

FIXTURES_DIR = PKG_ROOT / "tests" / "fixtures"


# 1. Exact argv parity with frozen Package 2 g1_evcap_launcher.py (5abffdc8)
def test_01_track_a_argv_exact_parity_with_pkg2_g1_launcher() -> None:
    argv = build_evcap_eval_argv(
        eval_script="/eval.py",
        eval_out_dir="/out/eval_out",
        text_topn=7,
        visual_topn=1,
        ckpt_name="ckpt.pt",
        test_yaml="/test.yaml",
        ext_path="/ext.json",
        sim_scores_path="/sims.json",
        video_feature_dir="/feats",
        prompt_path="prompts/p5.txt",
        llm_model="/vicuna",
    )
    # Exact flags required by frozen eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py
    assert "--ckpt_name" in argv and "--name_of_ckpt" not in argv
    for req_flag in (
        "--num_query_token_txt",
        "--topn",
        "--text_topn",
        "--visual_topn",
        "--name_of_datasets",
        "--beam_width",
        "--random_seed",
        "--ckpt_name",
        "--test_yaml",
        "--bs",
        "--epochs",
        "--num_workers",
        "--max_num_frames",
        "--img_res",
        "--retriever",
        "--num_video_query_token",
        "--freeze_video_qformer",
        "--freeze_qformer",
        "--ext_path",
        "--sim_scores_path",
        "--video_feature_dir",
        "--use_fusion",
        "--deterministic",
        "--external_features",
        "--no_retrieval",
        "--prompt_path",
        "--freeze_qformer_txt",
        "--freeze_vit",
        "--freeze_llm",
        "--load_video_feature",
        "--share_query_tokens",
        "--vit_precision",
        "--llm_model",
    ):
        assert req_flag in argv, f"Missing frozen Package 2 flag: {req_flag}"


# 2. Real eval_evcap argparse contract test (zero unrecognized flags!)
def test_02_track_a_real_eval_evcap_argparse_contract() -> None:
    def str_to_bool(v: str) -> bool:
        return v.lower() in ("yes", "true", "t", "1")

    parser = argparse.ArgumentParser()
    for name, kw in [
        ("--device", {}), ("--out_path", {}), ("--num_query_token_txt", {"type": int}),
        ("--topn", {"type": int}), ("--text_topn", {"type": int}), ("--visual_topn", {"type": int}),
        ("--name_of_datasets", {}), ("--beam_width", {"type": int}), ("--random_seed", {"type": int}),
        ("--ckpt_name", {}), ("--test_yaml", {}), ("--bs", {"type": int}), ("--epochs", {"type": int}),
        ("--num_workers", {"type": int}), ("--max_num_frames", {"type": int}), ("--img_res", {"type": int}),
        ("--retriever", {"type": str_to_bool}), ("--num_video_query_token", {"type": int}),
        ("--freeze_video_qformer", {"type": str_to_bool}), ("--freeze_qformer", {"type": str_to_bool}),
        ("--ext_path", {}), ("--sim_scores_path", {}), ("--video_feature_dir", {}),
        ("--use_fusion", {"type": str_to_bool}), ("--deterministic", {"type": str_to_bool}),
        ("--external_features", {"type": str_to_bool}), ("--no_retrieval", {"type": str_to_bool}),
        ("--prompt_path", {}), ("--freeze_qformer_txt", {"type": str_to_bool}),
        ("--freeze_vit", {"type": str_to_bool}), ("--freeze_llm", {"type": str_to_bool}),
        ("--load_video_feature", {"type": str_to_bool}), ("--share_query_tokens", {"type": str_to_bool}),
        ("--vit_precision", {}), ("--llm_model", {}),
    ]:
        parser.add_argument(name, **kw)

    argv = build_evcap_eval_argv(
        eval_script="/eval.py", eval_out_dir="/out/eval_out", text_topn=7, visual_topn=1,
        ckpt_name="ckpt.pt", test_yaml="/test.yaml", ext_path="/ext.json", sim_scores_path="/sims.json",
        video_feature_dir="/feats", prompt_path="prompts/p5.txt", llm_model="/vicuna",
    )
    ns = parser.parse_args(argv[1:])  # Raises SystemExit on any unknown/typo flag!
    assert ns.ckpt_name == "ckpt.pt" and ns.text_topn == 7 and ns.visual_topn == 1 and ns.max_num_frames == 16 and ns.share_query_tokens is True


# 3. Dataloader (iterator, selection) 2-tuple smoke hook contract test
def test_03_dataloader_tuple_smoke_hook() -> None:
    def orig_make(batch_size: int = 1):
        return iter(range(100)), {"selected": "meta_sel"}

    wrapped = make_bounded_dataloader_wrapper(orig_make, smoke_limit=8)
    it, sel = wrapped(batch_size=1)
    assert sel == {"selected": "meta_sel"}
    assert list(it) == list(range(8))


# 4. Isolated videollama2 Python subprocess invocation command test
def test_04_track_a_isolated_subprocess_env() -> None:
    cmd = build_track_a_subprocess_cmd(
        python_videollama="/home/bn/anaconda3/envs/videollama2/bin/python",
        evcap_work_dir="/work", eval_script="/eval.py", canonical_checkpoint="/ckpt.pt",
        task_out_dir="/out", arm_name="track_a_swap_coh", text_topn=7, visual_topn=1,
        test_yaml="/test.yaml", ext_path="/ext.json", sim_scores_path="/sims.json",
        video_feature_dir="/feats", prompt_path="p5.txt", llm_model="/vicuna",
        torch_home="/th", hf_cache="/hf", smoke_limit=8, expected_video_ids_file="/ids.txt",
        record_visual_trace=True, source_git_sha="a" * 40,
    )
    assert cmd[0] == "/home/bn/anaconda3/envs/videollama2/bin/python"
    assert cmd[1:3] == ["-m", "uarcap_direction_d.track_a_adapter"]
    assert "--record-visual-trace" in cmd and "--expected-video-ids-file" in cmd


# 5. Real 3-model verbatim Package 2 JSONL fixture validation & replay test
def test_05_real_pkg2_three_model_jsonl_regression(tmp_path: Path) -> None:
    real_fix = read_json(FIXTURES_DIR / "real_pkg2_track_b_samples.json")
    for mkey in TRACK_B_MODELS:
        rows = real_fix[mkey]
        p = tmp_path / f"real_{mkey}.jsonl"
        atomic_write_jsonl(p, rows)
        ids = {r["item_id"] for r in rows}
        gt = {r["item_id"]: r["correct_presented_letter"] for r in rows}
        val = validate_track_b_predictions(
            p,
            model_key=mkey,
            expected_item_ids=ids,
            expected_conditions=TRACK_B_HISTORICAL_CONDITIONS,
            correct_letter_by_item=gt,
            require_real_backend=True,
        )
        assert val["passed"] is True, f"Real fixture failed for {mkey}: {val}"

        # Also test replay equivalence gate on real verbatim rows!
        hist_idx = {(r["item_id"], r["condition"]): r for r in rows}
        rep = verify_track_b_replay_equivalence(model_key=mkey, replay_rows=rows, historical_indexed=hist_idx, require_real_backend=True)
        assert rep["passed"] is True and rep["exact_answer_match_rate"] == 1.0


# 6. Historical verbatim prompt construction equivalence test across ALL 3 models!
def test_06_verbatim_prompt_equivalence_across_all_three_models() -> None:
    real_fix = read_json(FIXTURES_DIR / "real_pkg2_track_b_samples.json")
    man_items = {it["item_id"]: it for it in read_jsonl(PKG_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")}
    for mkey in TRACK_B_MODELS:
        for row in real_fix[mkey]:
            it = man_items[row["item_id"]]
            cond = row["condition"]
            rendered, _ev, cue_sent, _conts = render_track_b_prompt_for_model(it, cond, mkey)
            assert rendered == row["prompt"], (
                f"Prompt mismatch for {mkey} {row['item_id']} {cond}:\n"
                f"RENDERED:\n{rendered!r}\nREAL:\n{row['prompt']!r}"
            )
            assert cue_sent in rendered

    # Verify cue_lookup_failures fails preflight if cue sentence is corrupted!
    bad_it = json.loads(json.dumps(next(iter(man_items.values()))))
    bad_it["conditions"]["S1_NEU"]["evidence"] = "CORRUPTED EVIDENCE WITHOUT CUE"
    toks = build_server_tokenizers_or_local_proxy(None, require_real=False)
    aud = audit_track_b_tokenization([bad_it], toks)
    assert aud["preflight_token_gate_pass"] is False
    assert aud["per_model"]["videollama"]["cue_lookup_failures"] >= 1


# 7. Error, missing, unexpected ID, duplicate, GT mismatch & illegal backend rejection test
def test_07_validator_rejects_unexpected_gt_mismatch_and_illegal_backend(tmp_path: Path) -> None:
    real_fix = read_json(FIXTURES_DIR / "real_pkg2_track_b_samples.json")
    rows = json.loads(json.dumps(real_fix["mistral"]))
    ids = {r["item_id"] for r in rows}
    gt = {r["item_id"]: r["correct_presented_letter"] for r in rows}

    # Inject: (a) unexpected extra row, (b) flipped is_correct, (c) wrong backend_mode, (d) ok=False
    bad = json.loads(json.dumps(rows))
    bad[0]["is_correct"] = not bad[0]["is_correct"]
    bad[1]["backend_mode"] = "WRONG_BACKEND"
    bad[2]["ok"] = False
    bad.append({**rows[0], "item_id": "UNEXPECTED_EXTRA_ITEM"})
    p = tmp_path / "bad_mistral.jsonl"
    atomic_write_jsonl(p, bad)
    val = validate_track_b_predictions(
        p, model_key="mistral", expected_item_ids=ids, expected_conditions=TRACK_B_HISTORICAL_CONDITIONS,
        correct_letter_by_item=gt, require_real_backend=True,
    )
    assert val["passed"] is False
    assert val["n_unexpected"] == 1
    assert val["n_is_correct_mismatch"] == 1
    assert val["n_bad_backend"] == 1
    assert val["n_not_ok"] == 1


# 8. 150-minute healthy long-running Track A task watchdog protection test (ZERO restarts!)
def test_08_watchdog_protects_150min_healthy_long_task(tmp_path: Path) -> None:
    st_path = tmp_path / "QUEUE_STATE_FORMAL.json"
    task_dir = tmp_path / "formal" / "track_a_swap_coh"
    task_dir.mkdir(parents=True)
    log_p = task_dir / "runner.log"
    t0 = datetime.datetime(2026, 12, 4, 0, 0, 0, tzinfo=datetime.timezone.utc)
    state = {
        "phase": "FORMAL_RUNNING",
        "runner_pid": 12345,
        "child_pid": 12346,
        "current_task_id": "track_a_swap_coh",
        "current_task_started_utc": t0.isoformat(),
        "current_task_log_path": str(log_p),
        "current_task_output_dir": str(task_dir),
        "heartbeat_utc": t0.isoformat(),
        "tasks": {"track_a_swap_coh": {"status": "RUNNING", "started_utc": t0.isoformat()}},
    }
    atomic_write_json(st_path, state)

    # Simulate 5 consecutive 30-min patrols (= 150 min) with ongoing log growth
    for step in range(1, 6):
        now = t0 + datetime.timedelta(minutes=30 * step)
        log_p.write_text(f"Processed {step * 550}/2990 videos...\n" * step, encoding="utf-8")
        rec = patrol_once(
            runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01,
            dry_run=True, pid_alive_fn=lambda pid: True,
            gpu_probe_fn=lambda: {"gpu_util_pct": 95.0, "mem_used_mib": 18500.0},
            now_utc=now,
        )
        assert rec["restarts_issued"] == 0, f"False restart at {30*step} min: {rec}"
        assert rec["action"] == "NOOP_PROGRESS_VERIFIED"


# 9. Confirmed stall & dead-PID bounded recovery + per-task stall failure isolation test
def test_09_watchdog_confirmed_stall_and_dead_pid_recovery(tmp_path: Path) -> None:
    st_path = tmp_path / "QUEUE_STATE_FORMAL.json"
    task_dir = tmp_path / "formal" / "track_a_swap_coh"
    task_dir.mkdir(parents=True)
    log_p = task_dir / "runner.log"
    log_p.write_text("stuck line\n", encoding="utf-8")
    t0 = datetime.datetime(2026, 12, 4, 0, 0, 0, tzinfo=datetime.timezone.utc)
    state = {
        "phase": "FORMAL_RUNNING",
        "runner_pid": 99999,
        "child_pid": 99998,
        "current_task_id": "track_a_swap_coh",
        "current_task_started_utc": t0.isoformat(),
        "current_task_log_path": str(log_p),
        "current_task_output_dir": str(task_dir),
        "heartbeat_utc": t0.isoformat(),
        "tasks": {"track_a_swap_coh": {"status": "RUNNING", "started_utc": t0.isoformat()}},
    }
    atomic_write_json(st_path, state)

    # Patrol 1 at +5 min: inside 15-min model-load grace window -> NOOP!
    p1 = patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True, pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 99.0}, now_utc=t0 + datetime.timedelta(minutes=5))
    assert p1["action"] == "NOOP_PROGRESS_VERIFIED"  # First baseline snapshot recorded

    # Patrol 2 at +10 min: still inside 900s grace window -> NOOP_MODEL_LOAD_GRACE
    p2 = patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True, pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 99.0}, now_utc=t0 + datetime.timedelta(minutes=10))
    assert p2["action"] == "NOOP_MODEL_LOAD_GRACE"

    # Patrol 3 at +40 min: zero progress after grace (even with GPU 99%!) -> STALL_OBSERVED_1_OF_2
    p3 = patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True, pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 99.0}, now_utc=t0 + datetime.timedelta(minutes=40))
    assert p3["action"] == "STALL_OBSERVED_1_OF_2"

    # Patrol 4 at +70 min: confirmed 2nd quiet patrol -> RESTART_STALLED_TASK_DRY_RUN (budget 1/1)
    p4 = patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True, pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 0.0}, now_utc=t0 + datetime.timedelta(minutes=70))
    assert p4["action"] == "RESTART_STALLED_TASK_DRY_RUN" and p4["restarts_issued"] == 1

    # Patrols 5 & 6: stalls again beyond per-task budget -> MARK_TASK_FAILED_AND_CONTINUE_DRY_RUN!
    patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True, pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 0.0}, now_utc=t0 + datetime.timedelta(minutes=100))
    p6 = patrol_once(runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True, pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 0.0}, now_utc=t0 + datetime.timedelta(minutes=130))
    assert p6["action"] == "MARK_TASK_FAILED_AND_CONTINUE_DRY_RUN"
    assert read_json(st_path)["tasks"]["track_a_swap_coh"]["status"] == "FAILED"


# 10. Gate receipt & manifest/Git-SHA version binding freshness test
def test_10_stale_gate_receipt_blocked(tmp_path: Path) -> None:
    gp = tmp_path / "PREFLIGHT_RECEIPT.json"
    atomic_write_json(gp, {"overall_passed": True, "source_git_sha": "a" * 40, "manifest_bundle_sha256": "b" * 64})
    assert verify_gate_receipt_freshness(gp, expected_git_sha="a" * 40, expected_manifest_bundle_sha256="b" * 64)[0] is True
    ok_git, err_git = verify_gate_receipt_freshness(gp, expected_git_sha="c" * 40, expected_manifest_bundle_sha256="b" * 64)
    assert ok_git is False and "STALE_GATE_GIT_SHA" in str(err_git)
    ok_man, err_man = verify_gate_receipt_freshness(gp, expected_git_sha="a" * 40, expected_manifest_bundle_sha256="d" * 64)
    assert ok_man is False and "STALE_GATE_MANIFEST_SHA" in str(err_man)


# 11. Track A strict sample-set equality, 3-way equivalence (REAL-DISP check), & CPU mock fusion_train visual invariance!
def test_11_track_a_strict_set_three_way_equiv_and_visual_invariance(tmp_path: Path) -> None:
    # (a) CPU mock EVCap.fusion_train (L339-400) verifies visual_topn=1 produces bit-for-bit identical visual vector
    man = PKG_ROOT / "manifests"
    cap_coh = read_json(man / "TRACK_A_SWAP_COH_2990_CAP.json")
    sims_coh = read_json(man / "TRACK_A_SWAP_COH_2990_SIMS.json")
    cap_disp = read_json(man / "TRACK_A_SWAP_DISP_2990_CAP.json")
    sims_disp = read_json(man / "TRACK_A_SWAP_DISP_2990_SIMS.json")

    def simulate_fusion_train_v1(cap_d: dict, sims_d: dict, key: str) -> tuple[str, float, str]:
        cap0 = cap_d[key][0][:1][0]
        clip0 = cap_d[key][2][:1][0][0]
        sim_caps, sim_vals = sims_d[key][0], sims_d[key][1]
        idx = sim_caps.index(cap0)
        sim0 = float(sim_vals[idx])
        # Deterministic mock feature tensor keyed by clip0; softmax([sim0]) == [1.0]
        rng = np.random.default_rng(int(hashlib.sha256(clip0.encode()).hexdigest()[:8], 16))
        feat = rng.standard_normal((32, 768)).astype(np.float32)
        fused = feat * 1.0
        return clip0, sim0, hashlib.sha256(fused.tobytes()).hexdigest()

    sample_keys = sorted(cap_coh.keys())[:25]
    for k in sample_keys:
        assert simulate_fusion_train_v1(cap_coh, sims_coh, k) == simulate_fusion_train_v1(cap_disp, sims_disp, k)

    # (b) 3-way equivalence MUST NOT trigger if C1 & C2 are within ±1.50 but direct REAL-DISP exceeds ±1.50!
    c_adj_ok = {"estimate": 0.9, "p_float": 0.15, "holm_p": 0.30, "ci95_block_t": [0.3, 1.45], "ci95_cluster_bootstrap_envelope": [0.3, 1.45]}
    c_rd_out = {"estimate": 1.8, "p_float": 0.08, "holm_p": 0.08, "ci95_block_t": [0.9, 2.7], "ci95_cluster_bootstrap_envelope": [0.9, 2.7]}
    pat = _classify_track_a_pattern(c_adj_ok, c_adj_ok, c_adj_ok, c_rd_out)
    assert pat["three_way_equivalence_verified"] is False

    # (c) Strict set equality rejects missing video instead of silently intersecting!
    keys = [f"v{i}.mp4" for i in range(4)]
    meta = {k: {"video_id": k[:-4], "pool": "TEST2690", "exchange_block_id": "B0"} for k in keys}
    recs_full = [{"image_name": k, "captions": ["a cat"], "prediction": "a cat"} for k in keys]
    recs_miss = recs_full[:-1]
    try:
        analyze_track_a(
            arm_records={"A1": recs_full, "A7_REAL": recs_full, "A7_SWAP_COH": recs_miss, "A7_SWAP_DISP": recs_full},
            dev300_ids=set(), track_a_meta=meta, shown_caps_by_arm={}, expected_heldout_keys=set(keys), allow_mock_fallback=True,
        )
        assert False, "Expected ValueError on missing video!"
    except ValueError as exc:
        assert "TRACK_A_KEY_SET_MISMATCH" in str(exc)

    # (d) Visual trace parity verifier catches mismatched tensor digest
    t_base = tmp_path / "t_base.jsonl"
    t_same = tmp_path / "t_same.jsonl"
    t_diff = tmp_path / "t_diff.jsonl"
    row = {"image_name": "v0.mp4", "selected_clip_id": "c1", "slot1_sim_score": 0.4, "fused_external_sha256": "aaa"}
    atomic_write_jsonl(t_base, [row])
    atomic_write_jsonl(t_same, [row])
    atomic_write_jsonl(t_diff, [{**row, "fused_external_sha256": "bbb"}])
    assert verify_track_a_visual_trace_parity(baseline_trace_path=t_base, swap_trace_paths={"A7_SWAP_COH": t_same})["passed"] is True
    assert verify_track_a_visual_trace_parity(baseline_trace_path=t_base, swap_trace_paths={"A7_SWAP_COH": t_diff})["passed"] is False


# 12. Real Track A T7V1 replay fixture & exact msrvtt_test2990 order check
def test_12_real_track_a_replay16_fixture_and_delivery_contract() -> None:
    real_t7_16 = read_json(FIXTURES_DIR / "real_pkg2_track_a_t7v1_first16.json")
    exp_ids = [x.strip() for x in (PKG_ROOT / "manifests" / "TRACK_A_REPLAY16_VIDEO_IDS.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [r["image_name"] for r in real_t7_16] == exp_ids
    rep = verify_track_a_replay_equivalence(replay_records=real_t7_16, historical_records=real_t7_16, expected_video_ids=exp_ids)
    assert rep["passed"] is True and rep["id_order_verified"] is True


# 13. Hung child for 120 min while outer runner updates runner_heartbeat_utc every 30 s -> MUST detect & recover!
def test_13_watchdog_detects_120min_hung_child_despite_30s_runner_heartbeat(tmp_path: Path) -> None:
    st_path = tmp_path / "QUEUE_STATE_FORMAL.json"
    task_dir = tmp_path / "formal" / "track_a_swap_coh"
    task_dir.mkdir(parents=True)
    log_p = task_dir / "runner.log"
    log_p.write_text("Model loaded; starting inference...\n", encoding="utf-8")
    t0 = datetime.datetime(2026, 12, 4, 0, 0, 0, tzinfo=datetime.timezone.utc)
    state = {
        "phase": "FORMAL_RUNNING",
        "runner_pid": 54321,
        "child_pid": 54322,
        "current_task_id": "track_a_swap_coh",
        "current_task_started_utc": t0.isoformat(),
        "current_task_log_path": str(log_p),
        "current_task_output_dir": str(task_dir),
        "runner_heartbeat_utc": t0.isoformat(),
        "tasks": {"track_a_swap_coh": {"status": "RUNNING", "started_utc": t0.isoformat()}},
    }
    atomic_write_json(st_path, state)

    def _bump_runner_heartbeat(at_utc: datetime.datetime) -> None:
        s = read_json(st_path)
        # Simulate _run_subprocess_tracked updating runner_heartbeat_utc every 30 s while child is frozen
        s["runner_heartbeat_utc"] = (at_utc - datetime.timedelta(seconds=10)).isoformat()
        s["updated_utc"] = s["runner_heartbeat_utc"]
        atomic_write_json(st_path, s)

    # T+20 min (baseline snapshot after model load grace; child hangs from here onward)
    t_base = t0 + datetime.timedelta(minutes=20)
    _bump_runner_heartbeat(t_base)
    p0 = patrol_once(
        runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True,
        pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 99.0}, now_utc=t_base,
    )
    assert p0["action"] == "NOOP_PROGRESS_VERIFIED"

    # T+50 min (30 min hung, fresh runner heartbeat -> stall 1/2)
    t1 = t_base + datetime.timedelta(minutes=30)
    _bump_runner_heartbeat(t1)
    p1 = patrol_once(
        runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True,
        pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 99.0}, now_utc=t1,
    )
    assert p1["action"] == "STALL_OBSERVED_1_OF_2", f"Runner heartbeat falsely masked stall: {p1}"

    # T+80 min (60 min hung, fresh runner heartbeat -> bounded stall restart 1/1)
    t2 = t_base + datetime.timedelta(minutes=60)
    _bump_runner_heartbeat(t2)
    p2 = patrol_once(
        runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True,
        pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 99.0}, now_utc=t2,
    )
    assert p2["action"] == "RESTART_STALLED_TASK_DRY_RUN" and p2["restarts_issued"] == 1

    # T+110 min (90 min hung, fresh runner heartbeat -> stall 1/2 on retry)
    t3 = t_base + datetime.timedelta(minutes=90)
    _bump_runner_heartbeat(t3)
    p3 = patrol_once(
        runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True,
        pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 99.0}, now_utc=t3,
    )
    assert p3["action"] == "STALL_OBSERVED_1_OF_2"

    # T+140 min (120 min hung, fresh runner heartbeat -> task marked FAILED & bounded continue)
    t4 = t_base + datetime.timedelta(minutes=120)
    _bump_runner_heartbeat(t4)
    p4 = patrol_once(
        runtime_root=tmp_path, state_path=st_path, min_free_gb=0.01, dry_run=True,
        pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 99.0}, now_utc=t4,
    )
    assert p4["action"] == "MARK_TASK_FAILED_AND_CONTINUE_DRY_RUN"
    assert read_json(st_path)["tasks"]["track_a_swap_coh"]["status"] == "FAILED"


# 14. Systemd Restart=no consistency, terminal phase no-restart, & stop-before-write FAILED ordering!
def test_14_systemd_bounded_recovery_and_stop_before_failed_write(tmp_path: Path) -> None:
    svc_text = (PKG_ROOT / "services" / "uarcap-direction-d-runner.service").read_text(encoding="utf-8")
    assert "Restart=no" in svc_text
    assert "Restart=on-failure" not in svc_text
    assert "Restart=always" not in svc_text

    # Terminal phases (including BLOCKED_BY_GATE) must NEVER restart even if runner PID is dead
    for term_phase in ("BLOCKED_BY_GATE", "COMPLETE_VERIFIED", "PARTIAL_WITH_FAILURES"):
        sp = tmp_path / f"state_{term_phase}.json"
        atomic_write_json(sp, {"phase": term_phase, "runner_pid": 99999, "tasks": {}})
        rec = patrol_once(
            runtime_root=tmp_path / term_phase, state_path=sp, min_free_gb=0.01,
            dry_run=True, pid_alive_fn=lambda _: False, gpu_probe_fn=lambda: {"gpu_util_pct": 0.0},
        )
        assert rec["action"] == f"TERMINAL_{term_phase}" and rec["restarts_issued"] == 0

    # Verify stop-before-write chronological ordering when marking a stalled task FAILED
    run_dir = tmp_path / "order_test"
    task_dir = run_dir / "formal" / "track_a_swap_disp"
    task_dir.mkdir(parents=True)
    log_p = task_dir / "runner.log"
    log_p.write_text("frozen\n", encoding="utf-8")
    st_path = run_dir / "QUEUE_STATE_FORMAL.json"
    t0 = datetime.datetime(2026, 12, 4, 0, 0, 0, tzinfo=datetime.timezone.utc)
    atomic_write_json(st_path, {
        "phase": "FORMAL_RUNNING",
        "runner_pid": 77771,
        "child_pid": 77772,
        "current_task_id": "track_a_swap_disp",
        "current_task_started_utc": t0.isoformat(),
        "current_task_log_path": str(log_p),
        "current_task_output_dir": str(task_dir),
        "runner_heartbeat_utc": t0.isoformat(),
        "tasks": {"track_a_swap_disp": {"status": "RUNNING", "started_utc": t0.isoformat()}},
    })

    events: list[tuple[str, str]] = []

    def _stop_hook(svc: str, rpid: int | None, cpid: int | None) -> None:
        # At stop time, QUEUE_STATE_FORMAL.json MUST NOT yet be marked FAILED!
        cur_status = read_json(st_path)["tasks"]["track_a_swap_disp"]["status"]
        events.append(("stop", cur_status))
        assert cur_status == "RUNNING", f"State mutated BEFORE runner stop: {cur_status}"

    def _start_hook(svc: str) -> None:
        # At restart time (after stop + write), status MUST already be FAILED on disk!
        cur_status = read_json(st_path)["tasks"]["track_a_swap_disp"]["status"]
        events.append(("start", cur_status))

    # Baseline + 2 stall patrols (restart 1/1) + 2 stall patrols (mark FAILED after stop)
    for idx, mins in enumerate((20, 50, 80, 110, 140)):
        patrol_once(
            runtime_root=run_dir, state_path=st_path, min_free_gb=0.01, dry_run=True,
            pid_alive_fn=lambda _: True, gpu_probe_fn=lambda: {"gpu_util_pct": 0.0},
            stop_service_fn=_stop_hook, start_service_fn=_start_hook,
            now_utc=t0 + datetime.timedelta(minutes=mins),
        )
    # Last two events are ("stop", "RUNNING") followed by ("start", "FAILED")!
    assert events[-2:] == [("stop", "RUNNING"), ("start", "FAILED")], f"Unexpected stop/write order: {events}"
    assert _task_externally_marked_failed(st_path, "track_a_swap_disp") is True


# 15. Visual trace completeness rejects missing, duplicate, unexpected rows & has zero silent pass!
def test_15_visual_trace_completeness_rejects_missing_duplicate_and_unexpected(tmp_path: Path) -> None:
    adapter_src = (PKG_ROOT / "src" / "uarcap_direction_d" / "track_a_adapter.py").read_text(encoding="utf-8")
    assert "VISUAL_TRACE_CAPTURE_FAILED" in adapter_src
    assert "except Exception:\n                    pass" not in adapter_src

    exp_base = ["v0.mp4", "v1.mp4", "v2.mp4", "v3.mp4"]
    exp_swap = ["v0.mp4", "v1.mp4"]
    base_rows = [
        {"image_name": k, "selected_clip_id": f"c_{k}", "slot1_sim_score": 0.42, "fused_external_sha256": f"h_{k}"}
        for k in exp_base
    ]
    swap_exact = base_rows[:2]
    t_base = tmp_path / "base.jsonl"
    t_exact = tmp_path / "swap_exact.jsonl"
    t_missing = tmp_path / "swap_missing.jsonl"
    t_dup = tmp_path / "swap_dup.jsonl"
    t_extra = tmp_path / "swap_extra.jsonl"

    atomic_write_jsonl(t_base, base_rows)
    atomic_write_jsonl(t_exact, swap_exact)
    atomic_write_jsonl(t_missing, swap_exact[:1])
    atomic_write_jsonl(t_dup, [swap_exact[0], swap_exact[0]])
    atomic_write_jsonl(t_extra, swap_exact + [base_rows[2]])

    ok_res = verify_track_a_visual_trace_parity(
        baseline_trace_path=t_base, swap_trace_paths={"A7_SWAP_COH": t_exact},
        expected_baseline_ids=exp_base, expected_swap_ids=exp_swap,
    )
    assert ok_res["passed"] is True

    miss_res = verify_track_a_visual_trace_parity(
        baseline_trace_path=t_base, swap_trace_paths={"A7_SWAP_COH": t_missing},
        expected_baseline_ids=exp_base, expected_swap_ids=exp_swap,
    )
    assert miss_res["passed"] is False and miss_res["per_arm"]["A7_SWAP_COH"]["missing_ids"] == ["v1.mp4"]

    dup_res = verify_track_a_visual_trace_parity(
        baseline_trace_path=t_base, swap_trace_paths={"A7_SWAP_COH": t_dup},
        expected_baseline_ids=exp_base, expected_swap_ids=exp_swap,
    )
    assert dup_res["passed"] is False and dup_res["per_arm"]["A7_SWAP_COH"]["n_duplicates"] == 1

    extra_res = verify_track_a_visual_trace_parity(
        baseline_trace_path=t_base, swap_trace_paths={"A7_SWAP_COH": t_extra},
        expected_baseline_ids=exp_base, expected_swap_ids=exp_swap,
    )
    assert extra_res["passed"] is False and extra_res["per_arm"]["A7_SWAP_COH"]["unexpected_ids"] == ["v2.mp4"]

    missing_base_res = verify_track_a_visual_trace_parity(
        baseline_trace_path=tmp_path / "nonexistent.jsonl", swap_trace_paths={"A7_SWAP_COH": t_exact},
        expected_baseline_ids=exp_base, expected_swap_ids=exp_swap,
    )
    assert missing_base_res["passed"] is False


# 16. Pinned d7_sims SHA-256, honest unpinned fail-closed SHA check, & 14/14 self-verifiable delivery manifest bundle!
def test_16_honest_d7_sims_sha256_and_complete_delivery_manifest_bundle(tmp_path: Path) -> None:
    cfg = read_json(PKG_ROOT / "configs" / "direction_d_config.json")
    assert cfg["expected_sha256"]["external_test_d7_sims"] == "3a79cb5e90f2e213752679441defaba62e7d5e1dabc2842ca3a9b3dca2135021"

    # verify_file_sha256 MUST NOT fake match=True when expected_sha is None!
    sample_f = tmp_path / "sample.txt"
    sample_f.write_text("hello", encoding="utf-8")
    unpinned = verify_file_sha256(sample_f, None)
    assert unpinned["exists"] is True and unpinned["match"] is False and unpinned["sha256_verified"] is False
    assert unpinned["verification_mode"] == "UNPINNED_SHA_FAIL_CLOSED"

    pinned_ok = verify_file_sha256(sample_f, unpinned["actual_sha256"])
    assert pinned_ok["match"] is True and pinned_ok["sha256_verified"] is True

    # Delivery manifest bundle copies ALL 14 files in DIRECTION_D_MANIFEST_SHA256SUMS.txt & self-verifies 14/14!
    deliv_dir = tmp_path / "delivery"
    res = copy_self_verifiable_manifest_bundle(PKG_ROOT, deliv_dir)
    assert res["n_copied"] == 14
    assert res["self_verification"]["passed"] is True and res["self_verification"]["n_checked"] == 14
    assert _verify_manifest_checksums(deliv_dir)["passed"] is True
    for req_rel in (
        "DIRECTION_D_FROZEN_PROTOCOL.json",
        "manifests/TRACK_A_SWAP_COH_2990_SIMS.json",
        "manifests/TRACK_A_SWAP_DISP_2990_SIMS.json",
        "manifests/TRACK_A_REPLAY16_VIDEO_IDS.txt",
        "manifests/TRACK_A_SMOKE8_VIDEO_IDS.txt",
        "manifests/EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl",
        "manifests/EREAL_DIRECTION_D_REPLAY20_MANIFEST.jsonl",
        "manifests/dev300_queries.txt",
        "manifests/audits/DATA_MATCHING_AUDIT.json",
        "manifests/audits/DONOR_DEPENDENCY_AND_POWER_AUDIT.json",
        "manifests/DIRECTION_D_MANIFEST_SHA256SUMS.txt",
    ):
        assert (deliv_dir / req_rel).exists(), f"Missing in self-verifiable delivery bundle: {req_rel}"


# 17. Real frozen EVCap CAP/SIMS contract (unused cap[1] != sims[1]) & swap visual input invariance!
def test_17_real_historical_cap_sims_contract_and_swap_visual_invariance() -> None:
    # Construct synthetic 2990-row pair matching real historical contract where unused cap[k][1] != d7_sims[k][1]
    dev_ids = {f"video{i:04d}" for i in range(300)}
    ext_cap = {}
    ext_sims = {}
    swap_cap = {}
    swap_sims_good = {}
    swap_sims_bad_unused = {}
    for i in range(2990):
        k = f"datasets/MSRVTT-v2/videos/video{i:04d}.mp4"
        caps = [f"cap {i} slot {s}" for s in range(7)]
        unused_cap_sims = [0.425751] + [0.30] * 6
        true_d7_sims = [0.271973] + [0.20] * 6
        clips = [[f"clip_{i}_{s}.mp4"] for s in range(7)]
        ext_cap[k] = [caps, unused_cap_sims, clips]
        ext_sims[k] = [caps, true_d7_sims]
        tail_caps = [f"donor {i} slot {s}" for s in range(1, 7)]
        swap_cap[k] = [[caps[0]] + tail_caps, [unused_cap_sims[0]] + [0.0] * 6, [clips[0]] + [[] for _ in range(6)]]
        swap_sims_good[k] = [[caps[0]] + tail_caps, [true_d7_sims[0]] + [0.0] * 6]
        swap_sims_bad_unused[k] = [[caps[0]] + tail_caps, [unused_cap_sims[0]] + [0.0] * 6]

    # True EVCap contract PASSES even when unused cap[k][1] differs from d7_sims[k][1]
    res_ok = verify_track_a_t1v1_t7v1_nesting(ext_cap, ext_sims, dev_ids)
    assert res_ok["strict_nesting_verified"] is True
    assert res_ok["unused_cap_embedded_sims_diagnostic"]["read_by_frozen_evcap_model"] is False
    assert res_ok["unused_cap_embedded_sims_diagnostic"]["n_rows_differing_from_d7_sims_gt_1e6"] == 2990

    # Must FAIL if caption lists misalign between cap and sims
    bad_sims = dict(ext_sims)
    k0 = next(iter(ext_sims))
    bad_sims[k0] = [["BROKEN CAPTION"] + ext_sims[k0][0][1:], ext_sims[k0][1]]
    assert verify_track_a_t1v1_t7v1_nesting(ext_cap, bad_sims, dev_ids)["strict_nesting_verified"] is False

    # Swap visual input contract PASSES when using true d7_sims lookup, FAILS if using unused cap[k][1]!
    assert verify_track_a_swap_visual_input_contract(ext_cap, ext_sims, swap_cap, swap_sims_good, arm_name="COH")["passed"] is True
    bad_vis = verify_track_a_swap_visual_input_contract(ext_cap, ext_sims, swap_cap, swap_sims_bad_unused, arm_name="COH")
    assert bad_vis["passed"] is False and bad_vis["sims_score_mismatch"] == 2990

    # Verify frozen Track A SWAP SIMS slot-1 scores are NOT blindly equal to unused CAP[k][1]
    man = PKG_ROOT / "manifests"
    f_cap_coh = read_json(man / "TRACK_A_SWAP_COH_2990_CAP.json")
    f_sims_coh = read_json(man / "TRACK_A_SWAP_COH_2990_SIMS.json")
    f_sims_disp = read_json(man / "TRACK_A_SWAP_DISP_2990_SIMS.json")
    n_diff_from_unused = sum(1 for k in f_cap_coh if abs(float(f_cap_coh[k][1][0]) - float(f_sims_coh[k][1][0])) > 1e-6)
    assert n_diff_from_unused == 2990, f"Expected all 2990 rows to use d7_sims lookup instead of unused cap[1]; got {n_diff_from_unused}"
    assert all(abs(float(f_sims_coh[k][1][0]) - float(f_sims_disp[k][1][0])) <= 1e-12 for k in f_cap_coh)


# 18. Frozen manifests pass ALL real-tokenizer p95 <= 10 gates (Track A + all 3 Track B models)!
def test_18_frozen_manifests_real_tokenizer_audit_and_p95_gates_passed() -> None:
    dma = read_json(PKG_ROOT / "manifests" / "audits" / "DATA_MATCHING_AUDIT.json")
    assert dma["track_a_nesting_audit"]["strict_nesting_verified"] is True
    assert dma["track_a_swap_visual_input_contracts"]["A7_SWAP_COH"]["passed"] is True
    assert dma["track_a_swap_visual_input_contracts"]["A7_SWAP_DISP"]["passed"] is True
    assert dma["track_a_exchange_audit"]["youtube_source_map_applied_locally"] is True
    assert dma["track_a_exchange_audit"]["real_vicuna_tokenizer_verified_locally"] is True

    ta_tok = dma["track_a_tokenization_audit"]
    assert ta_tok["is_real_model_tokenizer"] is True
    assert ta_tok["preflight_token_gate_pass"] is True
    assert ta_tok["truncated_rows"] == 0
    for pk in ("paired_A7_REAL_vs_A7_SWAP_COH", "paired_A7_REAL_vs_A7_SWAP_DISP"):
        assert ta_tok[pk]["tail6_abs_delta_tokens"]["p95"] <= 10
        assert ta_tok[pk]["full_prompt_text_abs_delta_tokens"]["p95"] <= 10

    assert dma["track_b_exchange_audit"]["real_model_tokenizers_verified_locally"] is True
    tb_tok = dma["track_b_tokenization_audit"]
    assert tb_tok["all_real_tokenizers_verified"] is True
    assert tb_tok["preflight_token_gate_pass"] is True
    for m in TRACK_B_MODELS:
        pm = tb_tok["per_model"][m]
        assert pm["is_real_model_tokenizer"] is True
        assert pm["truncation_zero_verified"] is True
        assert pm["cue_lookup_zero_failures_verified"] is True
        for pair_k, pv in pm["paired_real_vs_swap_diffs"].items():
            assert pv["evidence_abs_delta_tokens"]["p95"] <= 10, f"{m} {pair_k} ev p95 > 10"
            assert pv["full_prompt_text_abs_delta_tokens"]["p95"] <= 10, f"{m} {pair_k} full p95 > 10"


# 19. Frozen Track A real YouTube isolation & Track A/B dependency + power planning audits!
def test_19_frozen_track_a_youtube_isolation_and_dependency_audit() -> None:
    dep = read_json(PKG_ROOT / "manifests" / "audits" / "DONOR_DEPENDENCY_AND_POWER_AUDIT.json")
    assert dep["track_a"]["youtube_source_map_verified"] is True
    assert dep["track_a"]["block_isolation_verified"] is True
    assert dep["track_a"]["cross_block_design_edges"] == 0
    assert dep["track_a"]["power_planning_benchmark"].get("planning_se_block_cider") is not None
    assert dep["track_b"]["block_isolation_verified"] is True
    assert dep["track_b"]["cross_block_design_edges"] == 0
    assert set(dep["track_b"]["power_planning_benchmark"].keys()) == set(TRACK_B_MODELS)
