"""Targeted regression tests for the 5 deployment-hardening fixes:
1. Preflight 6-asset SHA-256 verification + Java/PTBTokenizer/CIDEr gate.
2. G1-2x2 formal sample identity, reference equality, 2004-cluster completeness, and A1/A7 CIDEr reproduction.
3. Finalize runtime-error vs legitimate-invalid separation, backend/model/Git-SHA/mock isolation, partial delivery.
4. Watchdog 30-min progress patrol, model-load grace, stall confirmation, bounded recovery & skip-to-continue.
5. Formal entry gate cross-commit/mock rejection & non-destructive deployment prompt (no rm -rf).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_pkg2 import stats_g1
from uarcap_pkg2.ereal_manifest_builder import EREAL_CONDITIONS
from uarcap_pkg2.finalize import (
    EXPECTED_EREAL_MODEL_IDS,
    EXPECTED_EREAL_REAL_BACKENDS,
    finalize_pkg2_delivery,
    validate_formal_outputs,
)
from uarcap_pkg2.io_utils import atomic_write_json, read_json, read_jsonl, resolve_git_sha, sha256_file
from uarcap_pkg2.preflight import run_preflight
from uarcap_pkg2.queue_runner import verify_formal_entry_gates
from uarcap_pkg2.watchdog import run_watchdog_patrol


def test_preflight_verifies_all_six_historical_shas_and_ptb_gate(tmp_path: Path) -> None:
    """Fix 1: Verify all 6 historical asset SHAs (incl. frame TSV, A1, A7) + Java/PTB/CIDEr gate."""
    base_cfg = read_json(PKG_ROOT / "configs" / "pkg2_config.json")
    cfg = json.loads(json.dumps(base_cfg))

    # Create synthetic files for all 6 historical SHA targets
    files = {}
    for k, content in [
        ("evcap_eval_script", b"eval_script_v1"),
        ("msrvtt_test_yaml", b"yaml_v1"),
        ("evcap_checkpoint", b"ckpt_v1"),
        ("msrvtt_frame_tsv", b"frame_tsv_v1"),
        ("frozen_A1_predictions", b"a1_pred_v1"),
        ("frozen_A7_predictions", b"a7_pred_v1"),
    ]:
        p = tmp_path / f"{k}.dat"
        p.write_bytes(content)
        files[k] = p
        cfg["expected_sha256"][k] = hashlib.sha256(content).hexdigest()

    cfg["bn_paths"]["evcap_eval_script"] = str(files["evcap_eval_script"])
    cfg["bn_paths"]["msrvtt_test_yaml"] = str(files["msrvtt_test_yaml"])
    cfg["bn_paths"]["evcap_checkpoint"] = str(files["evcap_checkpoint"])
    cfg["bn_paths"]["msrvtt_frame_tsv"] = str(files["msrvtt_frame_tsv"])
    cfg["bn_paths"]["frozen_A1_pred_or_zip"] = str(files["frozen_A1_predictions"])
    cfg["bn_paths"]["frozen_A7_pred_or_zip"] = str(files["frozen_A7_predictions"])
    cfg["bn_paths"]["runtime_root"] = str(tmp_path / "rt")
    (tmp_path / "rt").mkdir()

    # Tamper frame TSV and A1 to prove both are actively hashed & caught
    files["msrvtt_frame_tsv"].write_bytes(b"TAMPERED_TSV")
    files["frozen_A1_predictions"].write_bytes(b"TAMPERED_A1")

    cfg_p = tmp_path / "cfg.json"
    atomic_write_json(cfg_p, cfg)
    rec = run_preflight(
        config_path=cfg_p,
        package_root=PKG_ROOT,
        out_receipt_path=tmp_path / "pre.json",
        verify_heavy_sha=True,
    )
    expected_6 = [
        "evcap_eval_script_sha256",
        "msrvtt_test_yaml_sha256",
        "evcap_checkpoint_sha256",
        "msrvtt_frame_tsv_sha256",
        "frozen_A1_predictions_sha256",
        "frozen_A7_predictions_sha256",
    ]
    for k in expected_6:
        assert k in rec["checks"], f"Missing preflight SHA check: {k}"
    assert rec["checks"]["evcap_eval_script_sha256"]["ok"] is True
    assert rec["checks"]["frozen_A7_predictions_sha256"]["ok"] is True
    assert rec["checks"]["msrvtt_frame_tsv_sha256"]["ok"] is False
    assert rec["checks"]["frozen_A1_predictions_sha256"]["ok"] is False
    assert "SHA_MISMATCH: msrvtt_frame_tsv_sha256" in rec["blocking_reasons"]
    assert "SHA_MISMATCH: frozen_A1_predictions_sha256" in rec["blocking_reasons"]
    assert "java_runtime" in rec["checks"]
    assert "ptb_cider_gate" in rec["checks"]


def test_g1_formal_guards_sample_identity_refs_clusters_and_a1_a7_repro(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 2: Strict formal G1 guards forbid silent shrinkage, ref drift, cluster fallback, and A1/A7 mismatch."""
    n_test = 12
    n_clust = 9
    vids = [f"datasets/MSRVTT-v2/videos/video{i}.mp4" for i in range(n_test)]
    cmap = {f"video{i}": f"yt_{i % n_clust}" for i in range(n_test)}

    def _make_arm(name: str, drop_last: bool = False, bad_ref: bool = False) -> Path:
        recs = []
        for idx, v in enumerate(vids[:-1] if drop_last else vids):
            refs = ["a person is running", "someone runs"]
            if bad_ref and idx == 0:
                refs = ["COMPLETELY DIFFERENT REFERENCE"]
            recs.append({"image_name": v, "captions": refs, "prediction": f"{name} caption {idx}"})
        p = tmp_path / f"{name}.json"
        atomic_write_json(p, recs)
        return p

    a1, t7v1, t1v7, a7 = _make_arm("T1V1"), _make_arm("T7V1"), _make_arm("T1V7"), _make_arm("T7V7")

    # Deterministic mock of PTB CIDEr scorer returning exact frozen A1/A7 means
    def _fake_ptb(records, *, allow_mock_fallback=False):
        out = {}
        for r in records:
            pred = r["prediction"]
            if pred.startswith("T1V1"):
                out[r["image_name"]] = 71.2085
            elif pred.startswith("T7V7"):
                out[r["image_name"]] = 68.2740
            elif pred.startswith("T7V1"):
                out[r["image_name"]] = 68.30
            else:
                out[r["image_name"]] = 71.15
        return out

    monkeypatch.setattr(stats_g1, "compute_official_ptb_cider_per_video", _fake_ptb)

    # 1. Clean formal run passes and records historical reproduction OK
    rep = stats_g1.analyze_g1_2x2(
        arm_paths={"T1V1": a1, "T7V1": t7v1, "T1V7": t1v7, "T7V7": a7},
        excluded_dev_ids=set(),
        source_cluster_map=cmap,
        n_boot=20,
        is_synthetic_mock=False,
        expected_n_videos=n_test,
        expected_n_clusters=n_clust,
    )
    assert rep["n_videos"] == n_test
    assert rep["n_source_clusters"] == n_clust
    assert rep["historical_reproduction_check"]["ok"] is True

    # 2. Missing 1 video in T7V1 MUST raise (no silent intersection shrinkage)
    t7v1_short = _make_arm("T7V1_short", drop_last=True)
    with pytest.raises(ValueError, match="G1_SAMPLE_IDENTITY_MISMATCH"):
        stats_g1.analyze_g1_2x2(
            arm_paths={"T1V1": a1, "T7V1": t7v1_short, "T1V7": t1v7, "T7V7": a7},
            excluded_dev_ids=set(),
            source_cluster_map=cmap,
            n_boot=20,
            is_synthetic_mock=False,
            expected_n_videos=n_test,
            expected_n_clusters=n_clust,
        )

    # 3. Reference caption mismatch MUST raise
    t1v7_badref = _make_arm("T1V7_badref", bad_ref=True)
    with pytest.raises(ValueError, match="G1_REFERENCE_CAPTION_MISMATCH"):
        stats_g1.analyze_g1_2x2(
            arm_paths={"T1V1": a1, "T7V1": t7v1, "T1V7": t1v7_badref, "T7V7": a7},
            excluded_dev_ids=set(),
            source_cluster_map=cmap,
            n_boot=20,
            is_synthetic_mock=False,
            expected_n_videos=n_test,
            expected_n_clusters=n_clust,
        )

    # 4. Incomplete YouTube cluster map MUST raise (no silent fallback)
    bad_cmap = {k: v for k, v in cmap.items() if k != "video0"}
    with pytest.raises(ValueError, match="G1_CLUSTER_MAP_INCOMPLETE"):
        stats_g1.analyze_g1_2x2(
            arm_paths={"T1V1": a1, "T7V1": t7v1, "T1V7": t1v7, "T7V7": a7},
            excluded_dev_ids=set(),
            source_cluster_map=bad_cmap,
            n_boot=20,
            is_synthetic_mock=False,
            expected_n_videos=n_test,
            expected_n_clusters=n_clust,
        )

    # 5. Wrong cluster count MUST raise
    with pytest.raises(ValueError, match="G1_CLUSTER_COUNT_MISMATCH"):
        stats_g1.analyze_g1_2x2(
            arm_paths={"T1V1": a1, "T7V1": t7v1, "T1V7": t1v7, "T7V7": a7},
            excluded_dev_ids=set(),
            source_cluster_map=cmap,
            n_boot=20,
            is_synthetic_mock=False,
            expected_n_videos=n_test,
            expected_n_clusters=n_clust + 1,
        )

    # 6. Historical A1/A7 PTB CIDEr drift MUST raise
    def _drifted_ptb(records, *, allow_mock_fallback=False):
        return {r["image_name"]: 50.0 for r in records}

    monkeypatch.setattr(stats_g1, "compute_official_ptb_cider_per_video", _drifted_ptb)
    with pytest.raises(ValueError, match="G1_HISTORICAL_CIDER_REPRODUCTION_FAILED"):
        stats_g1.analyze_g1_2x2(
            arm_paths={"T1V1": a1, "T7V1": t7v1, "T1V7": t1v7, "T7V7": a7},
            excluded_dev_ids=set(),
            source_cluster_map=cmap,
            n_boot=20,
            is_synthetic_mock=False,
            expected_n_videos=n_test,
            expected_n_clusters=n_clust,
        )


def test_finalize_separates_runtime_errors_from_legit_invalid_and_enforces_provenance(tmp_path: Path) -> None:
    """Fix 3: Distinguish runtime errors (disqualifying) from legitimate model invalid/tie (scientific),
    and enforce model_id, backend_mode, Git SHA, and mock isolation while preserving valid models."""
    rt = tmp_path / "rt_val"
    smoke_dir = rt / "smoke"
    items = read_jsonl(PKG_ROOT / "manifests" / "EREAL_SMOKE30_MANIFEST.jsonl")
    real_sha = resolve_git_sha(PKG_ROOT)

    def _write_model(
        mkey: str,
        *,
        runtime_err: bool = False,
        legit_unparseable: bool = False,
        legit_tie: bool = False,
        wrong_sha: bool = False,
        mock_flag: bool = False,
    ) -> None:
        d = smoke_dir / f"ereal_{mkey}"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for idx, it in enumerate(items):
            gold = it["correct_presented_letter"]
            for cond in EREAL_CONDITIONS:
                row = {
                    "item_id": it["item_id"],
                    "condition": cond,
                    "model_id": EXPECTED_EREAL_MODEL_IDS[mkey],
                    "backend_mode": EXPECTED_EREAL_REAL_BACKENDS[mkey],
                    "source_git_sha": ("0" * 40) if wrong_sha else real_sha,
                    "evidence": it["conditions"][cond]["evidence"],
                    "parsed_letter": gold,
                    "is_correct": True,
                    "ok": True,
                }
                if mock_flag and idx == 0 and cond == "S1_NEU":
                    row["is_synthetic_mock"] = True
                if runtime_err and idx == 0 and cond == "S1_NEU":
                    row["ok"] = False
                    row["error"] = "DECODE_FAILED"
                    row["parsed_letter"] = None
                    row["is_correct"] = False
                if legit_unparseable and idx == 0 and cond == "S1_NEU":
                    row["ok"] = True
                    row["parsed_letter"] = None
                    row["is_correct"] = False
                if legit_tie and idx == 0 and cond == "S1_NEU":
                    row["ok"] = True
                    row["tie_detected"] = True
                    row["parsed_letter"] = None
                    row["is_correct"] = False
                rows.append(row)
        (d / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # 3 valid models (including legitimate tie & legitimate unparseable) + 2 disqualified (runtime error, mock+sha)
    _write_model("videollama", legit_tie=True)
    _write_model("mistral", legit_unparseable=True)
    _write_model("qwen35_9b", runtime_err=True)
    _write_model("qwen35_27b", wrong_sha=True, mock_flag=True)
    _write_model("qwen38")

    atomic_write_json(rt / "runtime_state_smoke.json", {"status": "COMPLETED", "git_commit_sha": real_sha, "tasks": {}})
    val = validate_formal_outputs(
        package_root=PKG_ROOT,
        runtime_root=rt,
        run_mode="smoke",
        expect_g1_formal_rows=8,
        expect_g1_heldout_rows=0,
        mock_mode=False,
        expected_git_sha=real_sha,
    )
    assert val["ereal_tasks"]["ereal_videollama"]["valid"] is True
    assert val["ereal_tasks"]["ereal_videollama"]["valid_model_invalid_or_tie_n"] == 1
    assert val["ereal_tasks"]["ereal_videollama"]["runtime_errors_n"] == 0

    assert val["ereal_tasks"]["ereal_mistral"]["valid"] is True
    assert val["ereal_tasks"]["ereal_mistral"]["valid_model_invalid_or_tie_n"] == 1

    assert val["ereal_tasks"]["ereal_qwen35_9b"]["valid"] is False
    assert val["ereal_tasks"]["ereal_qwen35_9b"]["runtime_errors_n"] == 1

    assert val["ereal_tasks"]["ereal_qwen35_27b"]["valid"] is False
    assert val["ereal_tasks"]["ereal_qwen35_27b"]["mock_contamination_n"] == 1
    assert val["ereal_tasks"]["ereal_qwen35_27b"]["git_sha_mismatch_n"] > 0

    assert val["ereal_tasks"]["ereal_qwen38"]["valid"] is True

    # Finalize preserves the 3 valid models and honestly reports PARTIAL_WITH_FAILURES
    deliv = finalize_pkg2_delivery(
        config_path=PKG_ROOT / "configs" / "pkg2_config.json",
        package_root=PKG_ROOT,
        runtime_root=rt,
        run_mode="smoke",
        n_boot=20,
        mock_mode=False,
        include_tarball=False,
        expected_git_sha=real_sha,
    )
    assert deliv["delivery_status"] == "PARTIAL_WITH_FAILURES"
    assert deliv["modules"]["e_real"]["status"] == "PARTIAL_MODELS_ANALYZED"
    assert sorted(deliv["modules"]["e_real"]["complete_models"]) == ["mistral", "qwen38", "videollama"]
    assert sorted(deliv["modules"]["e_real"]["incomplete_models"]) == ["qwen35_27b", "qwen35_9b"]


def test_watchdog_progress_patrol_model_load_grace_stall_recovery_and_skip(tmp_path: Path) -> None:
    """Fix 4: Real progress check respects model-load grace, waits on first stall, recovers on confirmed
    stall, and skips unrecoverable task so remaining independent tasks continue."""
    rt = tmp_path / "rt_prog"
    (rt / "logs").mkdir(parents=True)
    (rt / "formal" / "ereal_qwen38").mkdir(parents=True)
    cfg = PKG_ROOT / "configs" / "pkg2_config.json"

    marker = tmp_path / "restarts.txt"
    stub = tmp_path / "stub_restart.py"
    stub.write_text(
        f"from pathlib import Path\n"
        f"p = Path({str(marker)!r})\n"
        f"p.write_text(str((int(p.read_text()) if p.exists() else 0) + 1))\n",
        encoding="utf-8",
    )
    restart_cmd = [sys.executable, str(stub)]
    idle_gpu = lambda: {"available": True, "gpu_raw": "GPU-x, A6000, 49140 MiB, 1000 MiB, 48000 MiB, 0 %", "active_compute_apps": []}

    # Spawn a harmless sleeping process owned by this test to represent a live runner
    proc1 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        now = datetime.datetime(2026, 12, 4, 2, 0, 0, tzinfo=datetime.timezone.utc)
        t_start = (now - datetime.timedelta(seconds=300)).isoformat()  # 5 min < 15 min grace
        log_f = rt / "logs" / "formal_ereal_qwen38.log"
        log_f.write_text("Loading model shards...\n", encoding="utf-8")
        pred_f = rt / "formal" / "ereal_qwen38" / "predictions.jsonl"

        state = {
            "status": "RUNNING",
            "pid": proc1.pid,
            "current_task_id": "ereal_qwen38",
            "current_task_started_utc": t_start,
            "current_task_log_path": str(log_f),
            "current_task_output_dir": str(rt / "formal" / "ereal_qwen38"),
            "heartbeat_utc": t_start,
            "tasks": {
                "ereal_qwen38": {"status": "RUNNING", "started_utc": t_start, "retries": 0, "last_error": None},
                "ereal_mistral": {"status": "PENDING", "retries": 0, "last_error": None},
            },
        }
        atomic_write_json(rt / "runtime_state_formal.json", state)

        # 1. Inside 15-min model-loading grace -> MUST NOT kill
        p1 = run_watchdog_patrol(
            config_path=cfg, package_root=PKG_ROOT, runtime_root=rt, run_mode="formal",
            restart_cmd=restart_cmd, min_free_disk_gb_override=0.01, gpu_probe_fn=idle_gpu, now_utc=now,
        )
        assert p1["status"] == "HEALTHY"
        assert p1["action"] == "MODEL_LOADING_GRACE_PERIOD"
        assert proc1.poll() is None

        # 2. Past grace (40 min elapsed) WITH prediction growth -> HEALTHY / RUNNER_PROGRESSING
        pred_f.write_text('{"item_id":"1"}\n{"item_id":"2"}\n', encoding="utf-8")
        p2 = run_watchdog_patrol(
            config_path=cfg, package_root=PKG_ROOT, runtime_root=rt, run_mode="formal",
            restart_cmd=restart_cmd, min_free_disk_gb_override=0.01, gpu_probe_fn=idle_gpu,
            now_utc=now + datetime.timedelta(minutes=35),
        )
        assert p2["status"] == "HEALTHY"
        assert p2["action"] == "RUNNER_PROGRESSING"
        assert p2["stalled_patrol_count"] == 0

        # 3. Patrol #1 with zero growth & idle GPU -> WARNING_NO_PROGRESS (wait, do NOT kill yet)
        p3 = run_watchdog_patrol(
            config_path=cfg, package_root=PKG_ROOT, runtime_root=rt, run_mode="formal",
            restart_cmd=restart_cmd, min_free_disk_gb_override=0.01, gpu_probe_fn=idle_gpu,
            now_utc=now + datetime.timedelta(minutes=65),
        )
        assert p3["status"] == "WARNING_NO_PROGRESS"
        assert p3["action"] == "STALL_SUSPECTED_WAIT_NEXT_PATROL"
        assert p3["stalled_patrol_count"] == 1
        assert proc1.poll() is None

        # 4. Patrol #2 with zero growth & idle GPU -> CONFIRMED STALL -> kill owned PID & bounded restart
        p4 = run_watchdog_patrol(
            config_path=cfg, package_root=PKG_ROOT, runtime_root=rt, run_mode="formal",
            restart_cmd=restart_cmd, min_free_disk_gb_override=0.01, gpu_probe_fn=idle_gpu,
            now_utc=now + datetime.timedelta(minutes=95),
        )
        assert p4["status"] == "RECOVERING"
        assert p4["action"] == "STALL_CONFIRMED_RESTART_RUNNER"
        assert p4["stall_restarts_by_task"]["ereal_qwen38"] == 1
        assert int(marker.read_text()) == 1
        proc1.wait(timeout=10)
    finally:
        if proc1.poll() is None:
            proc1.terminate()

    # 5. Simulate second confirmed stall on the SAME task -> mark ONLY ereal_qwen38 FAILED & continue ereal_mistral!
    proc2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        state["pid"] = proc2.pid
        atomic_write_json(rt / "runtime_state_formal.json", state)
        # First no-progress patrol after restart
        run_watchdog_patrol(
            config_path=cfg, package_root=PKG_ROOT, runtime_root=rt, run_mode="formal",
            restart_cmd=restart_cmd, min_free_disk_gb_override=0.01, gpu_probe_fn=idle_gpu,
            now_utc=now + datetime.timedelta(minutes=125),
        )
        # Second confirmed stall -> per-task stall restart cap (1) exhausted -> skip failed task & continue!
        p6 = run_watchdog_patrol(
            config_path=cfg, package_root=PKG_ROOT, runtime_root=rt, run_mode="formal",
            restart_cmd=restart_cmd, min_free_disk_gb_override=0.01, gpu_probe_fn=idle_gpu,
            now_utc=now + datetime.timedelta(minutes=155),
        )
        assert p6["status"] == "RECOVERING"
        assert p6["action"] == "STALL_SKIP_FAILED_TASK_CONTINUE_OTHERS"
        updated_st = read_json(rt / "runtime_state_formal.json")
        assert updated_st["tasks"]["ereal_qwen38"]["status"] == "FAILED"
        assert "WATCHDOG_CONFIRMED_STALL_UNRECOVERABLE" in updated_st["tasks"]["ereal_qwen38"]["last_error"]
        assert updated_st["tasks"]["ereal_mistral"]["status"] == "PENDING"
        assert int(marker.read_text()) == 2
        proc2.wait(timeout=10)
    finally:
        if proc2.poll() is None:
            proc2.terminate()


def test_formal_entry_gates_block_old_commit_or_mock_and_prompt_has_no_rm_rf(tmp_path: Path) -> None:
    """Fix 5: Old-commit or mock receipts cannot pass formal entry gates; deployment prompt forbids rm -rf."""
    prompt_txt = (PKG_ROOT / "SERVER_EXECUTION_MINIMAL_PROMPT.md").read_text(encoding="utf-8")
    code_blocks = prompt_txt.split("```text", 1)[1].split("```", 1)[0]
    for ln in code_blocks.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("Execute ") or s.startswith("1. ") or s.startswith("echo "):
            continue
        assert "rm -rf" not in s and not s.startswith("rm "), f"Destructive rm command found in prompt: {s}"

    rt = tmp_path / "rt_gate"
    gates = rt / "gates"
    gates.mkdir(parents=True)
    cur_sha = "a" * 40
    old_sha = "b" * 40

    # Valid set
    atomic_write_json(gates / "PREFLIGHT_RECEIPT.json", {"status": "PASS", "git_commit_sha": cur_sha})
    atomic_write_json(
        gates / "SMOKE_GATE_RECEIPT.json",
        {"gate_status": "PASS", "git_commit_sha": cur_sha, "is_synthetic_mock": False, "data_authenticity_banner": "REAL_GPU_SMOKE_GATE"},
    )
    atomic_write_json(
        gates / "AUTHOR_FORMAL_APPROVAL.json",
        {"approved": True, "approved_git_sha": cur_sha},
    )
    verify_formal_entry_gates(runtime_root=rt, expected_git_sha=cur_sha, require_author_approval=True)

    # Reject old-commit preflight
    atomic_write_json(gates / "PREFLIGHT_RECEIPT.json", {"status": "PASS", "git_commit_sha": old_sha})
    with pytest.raises(RuntimeError, match="PREFLIGHT_RECEIPT git_commit_sha"):
        verify_formal_entry_gates(runtime_root=rt, expected_git_sha=cur_sha)
    atomic_write_json(gates / "PREFLIGHT_RECEIPT.json", {"status": "PASS", "git_commit_sha": cur_sha})

    # Reject synthetic mock smoke receipt
    atomic_write_json(
        gates / "SMOKE_GATE_RECEIPT.json",
        {"gate_status": "PASS", "git_commit_sha": cur_sha, "is_synthetic_mock": True, "data_authenticity_banner": "CPU_MOCK_SYNTHETIC_NOT_FORMAL"},
    )
    with pytest.raises(RuntimeError, match="synthetic CPU mock"):
        verify_formal_entry_gates(runtime_root=rt, expected_git_sha=cur_sha)

    # Reject old-commit smoke receipt
    atomic_write_json(
        gates / "SMOKE_GATE_RECEIPT.json",
        {"gate_status": "PASS", "git_commit_sha": old_sha, "is_synthetic_mock": False, "data_authenticity_banner": "REAL_GPU_SMOKE_GATE"},
    )
    with pytest.raises(RuntimeError, match="SMOKE_GATE_RECEIPT git_commit_sha"):
        verify_formal_entry_gates(runtime_root=rt, expected_git_sha=cur_sha)
    atomic_write_json(
        gates / "SMOKE_GATE_RECEIPT.json",
        {"gate_status": "PASS", "git_commit_sha": cur_sha, "is_synthetic_mock": False, "data_authenticity_banner": "REAL_GPU_SMOKE_GATE"},
    )

    # Reject old-commit author approval
    atomic_write_json(gates / "AUTHOR_FORMAL_APPROVAL.json", {"approved": True, "approved_git_sha": old_sha})
    with pytest.raises(RuntimeError, match="AUTHOR_FORMAL_APPROVAL approved_git_sha"):
        verify_formal_entry_gates(runtime_root=rt, expected_git_sha=cur_sha)
