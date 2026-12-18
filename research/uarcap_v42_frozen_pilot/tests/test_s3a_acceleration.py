"""Comprehensive Offline Regression Tests for S3a Scientific Validation Acceleration & Recovery.

Verifies:
1. Bit-exact DP equivalence: Fenwick-tree O(W log U) `_solve_strictly_monotonic_1to1` vs
   O(W^2) `_solve_strictly_monotonic_1to1_reference_o_w2` across 80 randomized/tied/reversed inputs.
2. Bit-exact alignment equivalence: exact pruned `_align_single_direction` vs unoptimized
   `_align_single_direction_reference` across 40 adversarial inputs (ties, static, reversed, subclips).
3. Extreme stress performance regressions:
   - Long 8Hz repeating clip (N=600, K=90,000 pairs) `byte_copy` & `h264(d=2)`.
   - High-repetition slideshow clip (N=300, 5 hashes) normal & shuffled-frame stress test.
   - Hot MIH hash bucket stress test verifying 100% recall vs brute-force.
4. `evaluate_cross_source_alarm_proxy`, `evaluate_procedural_true_negatives`, and
   `evaluate_shuffled_frame_order_stress_test` bit-exact parity (`workers=1` vs `workers=2`).
5. End-to-end `run_automatic_scientific_validation` bit-exact parity across `workers=1`, `2`, `4`
   on real H.264 MP4s (identical transform counts, Wilson CIs, negative tests, and verdicts!).
6. Atomic per-clip / per-transform / per-phase checkpoints: interruption recovery with ZERO
   duplicate recomputation + seal-tamper rejection + live progress/ETA/long-tail telemetry.
7. Honest legacy recovery (`S3A_LEGACY_RECOVERY_AUDIT.json`): verified shard reuse, tampered shard
   rejection, and explicit rejection of unsealed legacy temp `.mp4` files (zero forged completions).
8. Persistent S3a CPU budget inheritance (`--prior-s3a-state-json`, `--inherit-prior-wall-seconds`):
   NEVER resets prior consumed wall time and pauses cleanly with `PAUSED_BUDGET_CAP` on cap.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.atomic_io import atomic_write_json, read_json
from uarcap_v42_pilot.media_near_dup_index import (
    _align_single_direction,
    _align_single_direction_reference,
    _solve_strictly_monotonic_1to1,
    _solve_strictly_monotonic_1to1_reference_o_w2,
    build_narrow_mih_index,
    build_wide_mih_index,
    verify_candidate_pair_temporal,
    verify_mih_recall_against_brute_force,
)
from uarcap_v42_pilot.media_pdq_fingerprint import run_sharded_fingerprint_campaign
from uarcap_v42_pilot.media_validation_suite import (
    ALLOWED_S3A_WORKER_COUNTS,
    evaluate_cross_source_alarm_proxy,
    evaluate_procedural_true_negatives,
    evaluate_shuffled_frame_order_stress_test,
    generate_procedural_dynamic_clip_fingerprint,
    parse_prior_s3a_wall_seconds,
    run_automatic_scientific_validation,
    validate_s3a_workers,
)

from test_v42_pdq_isolation_and_compat import _make_rich_synthetic_mp4

CLI_SCRIPT = _ROOT / "scripts" / "uarcap_v42_pilot_cli.py"


def test_s3a_allowed_workers_validation() -> None:
    for w in ALLOWED_S3A_WORKER_COUNTS:
        assert validate_s3a_workers(w) == w
    for bad in (0, -2, 3, 5, 12, 24, 32):
        with pytest.raises(ValueError):
            validate_s3a_workers(bad)


def test_fenwick_dp_bit_exact_against_o_w2_reference() -> None:
    rng = np.random.default_rng(20261219)
    for case_idx in range(80):
        nx = int(rng.integers(4, 24))
        ny = int(rng.integers(4, 24))
        pts_x = np.cumsum(rng.uniform(0.1, 0.8, size=nx))
        pts_y = np.cumsum(rng.uniform(0.1, 0.8, size=ny))
        k = int(rng.integers(1, min(140, nx * ny) + 1))
        raw_pairs = sorted({(int(rng.integers(0, nx)), int(rng.integers(0, ny))) for _ in range(k)})
        pi = np.asarray([p[0] for p in raw_pairs], dtype=np.int32)
        pj = np.asarray([p[1] for p in raw_pairs], dtype=np.int32)
        # Half dense ties (0/2/4) and half full range (0..29)
        pd = (
            rng.choice([0, 2, 4], size=len(raw_pairs)).astype(np.int32)
            if (case_idx % 2 == 0)
            else rng.integers(0, 30, size=len(raw_pairs), dtype=np.int32)
        )
        for inc in (True, False):
            ref = _solve_strictly_monotonic_1to1_reference_o_w2(pi, pj, pd, pts_x, pts_y, increasing_j=inc)
            opt = _solve_strictly_monotonic_1to1(pi, pj, pd, pts_x, pts_y, increasing_j=inc)
            assert opt == ref, f"Fenwick DP mismatch at case={case_idx}, inc={inc}"


def test_align_single_direction_bit_exact_against_reference() -> None:
    rng = np.random.default_rng(987654)
    for case_idx in range(40):
        if case_idx < 15:
            nx = ny = int(rng.integers(6, 18))
        elif case_idx < 28:
            nx = int(rng.integers(6, 14))
            ny = int(rng.integers(nx, 28))
        else:
            nx = ny = int(rng.integers(8, 16))
        pts_x = np.cumsum(rng.uniform(0.15, 0.75, size=nx))
        pts_y = np.cumsum(rng.uniform(0.15, 0.75, size=ny))
        k = int(rng.integers(nx, min(120, nx * ny) + 1))
        pairs = sorted({(int(rng.integers(0, nx)), int(rng.integers(0, ny))) for _ in range(k)})
        pi = np.asarray([p[0] for p in pairs], dtype=np.int32)
        pj = np.asarray([p[1] for p in pairs], dtype=np.int32)
        pd = (
            rng.choice([0, 2], size=len(pairs)).astype(np.int32)
            if case_idx >= 28
            else rng.integers(0, 30, size=len(pairs), dtype=np.int32)
        )

        ref = _align_single_direction_reference(pts_x, pts_y, pi, pj, pd)
        opt = _align_single_direction(pts_x, pts_y, pi, pj, pd)
        assert opt["matches"] == ref["matches"], f"matches mismatch case={case_idx}"
        assert opt["total_hamming"] == ref["total_hamming"], f"total_hamming mismatch case={case_idx}"
        assert abs(opt["slope"] - ref["slope"]) < 1e-12, f"slope mismatch case={case_idx}"
        assert abs(opt["offset"] - ref["offset"]) < 1e-9, f"offset mismatch case={case_idx}"


def test_extreme_long_repeating_slideshow_and_hot_bucket_regressions() -> None:
    rng = np.random.default_rng(4242)

    # 1. Long 8Hz repeating clip (N=600, K=90,000 pairs): must complete in < 5s (originally >65 minutes!)
    base90 = rng.integers(0, 256, size=(90, 32), dtype=np.uint8)
    orig600 = np.stack([base90[i % 90] for i in range(600)], axis=0).copy()
    h264_600 = orig600.copy()
    h264_600[:, 0] ^= 0x03  # exact Hamming=2 across all 600 frames
    mir600 = rng.integers(0, 256, size=(600, 32), dtype=np.uint8)
    pts600 = np.linspace(0.0, 75.0, 600, dtype=np.float32)

    c_orig = {"clip_id": "long600_orig", "duration_sec": 75.0, "pts": pts600, "orig_hashes": orig600, "mirror_hashes": mir600}
    c_bc = {"clip_id": "long600_bc", "duration_sec": 75.0, "pts": pts600, "orig_hashes": orig600.copy(), "mirror_hashes": mir600.copy()}
    c_h264 = {"clip_id": "long600_h264", "duration_sec": 75.0, "pts": pts600, "orig_hashes": h264_600, "mirror_hashes": mir600.copy()}

    t0 = time.perf_counter()
    v_bc = verify_candidate_pair_temporal(c_orig, c_bc)
    dt_bc = time.perf_counter() - t0
    assert v_bc["verdict"] == "STRONG" and v_bc["n_matches"] == 600 and v_bc["total_hamming"] == 0
    assert dt_bc < 5.0, f"Long 8Hz byte_copy regression: took {dt_bc:.2f}s"

    t0 = time.perf_counter()
    v_h264 = verify_candidate_pair_temporal(c_orig, c_h264)
    dt_h264 = time.perf_counter() - t0
    assert v_h264["verdict"] == "STRONG" and v_h264["n_matches"] == 600 and v_h264["total_hamming"] == 1200
    assert dt_h264 < 5.0, f"Long 8Hz h264 regression: took {dt_h264:.2f}s"

    # 2. High-repetition slideshow (N=300, only 5 unique hashes, K=18,000 pairs) + shuffled stress
    base5 = rng.integers(0, 256, size=(5, 32), dtype=np.uint8)
    orig300 = np.stack([base5[i // 60] for i in range(300)], axis=0).copy()
    pts300 = np.linspace(0.0, 150.0, 300, dtype=np.float32)
    c_slide = {"clip_id": "slide_a", "duration_sec": 150.0, "pts": pts300, "orig_hashes": orig300, "mirror_hashes": mir600[:300]}
    perm = rng.permutation(300)
    c_shuf = {"clip_id": "slide_shuf", "duration_sec": 150.0, "pts": pts300, "orig_hashes": orig300[perm], "mirror_hashes": mir600[:300][perm]}
    t0 = time.perf_counter()
    v_shuf = verify_candidate_pair_temporal(c_slide, c_shuf)
    dt_shuf = time.perf_counter() - t0
    assert v_shuf["verdict"] in {"NO_MATCH", "SUSPECT", "STRONG"}
    assert dt_shuf < 10.0, f"Slideshow shuffled regression: took {dt_shuf:.2f}s"

    # 3. Hot MIH hash bucket stress test (1,000 frames hitting the exact same bucket, 100% recall!)
    hot_base = rng.integers(0, 256, size=(32,), dtype=np.uint8)
    db_hot = np.tile(hot_base, (1000, 1))
    # Flip 1 bit on half of them so distances vary within <=29
    db_hot[500:, 31] ^= 0x01
    f2c_hot = np.arange(1000, dtype=np.int32)
    q_hot = np.tile(hot_base, (128, 1))  # 128 identical query frames -> unique dedup collapses to 1!
    q_hot[64:, 31] ^= 0x03

    w_idx = build_wide_mih_index(db_hot, f2c_hot)
    n_idx = build_narrow_mih_index(db_hot, f2c_hot)
    t0 = time.perf_counter()
    bf_w = verify_mih_recall_against_brute_force(w_idx, q_hot[:8])
    bf_n = verify_mih_recall_against_brute_force(n_idx, q_hot[:8])
    cands_w = w_idx.query_clip_candidates(q_hot, q_hot)
    dt_hot = time.perf_counter() - t0
    assert bf_w["passed_100pct_recall"] and bf_n["passed_100pct_recall"]
    assert len(cands_w) == 1000
    assert dt_hot < 5.0, f"Hot MIH bucket regression: took {dt_hot:.2f}s"


def test_negative_alarm_and_shuffle_multiprocess_bit_exact() -> None:
    # Procedural true negatives: workers=1 vs workers=2
    tn_w1 = evaluate_procedural_true_negatives(n_pairs=120, seed=421216, n_frames_per_seq=8, workers=1)
    tn_w2 = evaluate_procedural_true_negatives(n_pairs=120, seed=421216, n_frames_per_seq=8, workers=2)
    assert tn_w1 == tn_w2

    # Build 20 procedural clips with distinct canonical_source_key for cross-source alarm proxy & shuffle stress
    clips = []
    for i in range(20):
        c = generate_procedural_dynamic_clip_fingerprint(i, seed=421216, n_frames=10)
        c["canonical_source_key"] = f"YT::src_{i:06d}"
        clips.append(c)

    al_w1 = evaluate_cross_source_alarm_proxy(clips, n_pairs=150, seed=421216, workers=1)
    al_w2 = evaluate_cross_source_alarm_proxy(clips, n_pairs=150, seed=421216, workers=2)
    assert al_w1 == al_w2
    assert al_w1["n_pairs_evaluated"] == 150

    sh_w1 = evaluate_shuffled_frame_order_stress_test(clips, seed=421216, workers=1)
    sh_w2 = evaluate_shuffled_frame_order_stress_test(clips, seed=421216, workers=2)
    assert sh_w1 == sh_w2
    assert sh_w1["n_clips_tested"] == 20


def _build_real_donor_fixture(base_dir: Path, n_clips: int = 8) -> list[dict]:
    records = []
    for i in range(n_clips):
        dur = 5.0 + float(i) * 1.5  # spans 5.0s..15.5s so both main quartiles and D>=10s subclips exist!
        mp4 = base_dir / f"donor_{i:02d}.mp4"
        _make_rich_synthetic_mp4(mp4, seed=200 + i, duration_sec=dur, fps=6, width=160, height=120)
        records.append(
            {
                "clip_id": f"val_clip_{i:02d}",
                "canonical_source_key": f"YT::valsrc_{i:04d}",
                "raw_source_key": f"YT::valsrc_{i:04d}",
                "duration_sec": dur,
                "file_path": str(mp4),
                "roles": ["donor"],
                "is_protected_anchor": False,
            }
        )
    return records


def test_end_to_end_s3a_workers_1_vs_2_vs_4_bit_exact_and_checkpoint_resume(tmp_path: Path) -> None:
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    records = _build_real_donor_fixture(vid_dir, n_clips=8)

    tfs = ("byte_copy", "h264_crf28_aac", "hflip", "subclip_5s_at_25pct")

    def _strip_volatile(rep: dict) -> dict:
        out = dict(rep)
        out.pop("generated_at_utc", None)
        out.pop("execution_telemetry", None)
        return out

    rep_w1 = run_automatic_scientific_validation(
        records,
        output_dir=tmp_path / "run_w1",
        per_quartile=1,
        subclip_count=2,
        n_synth_neg_pairs=60,
        n_real_alarm_pairs=15,
        transforms_to_run=tfs,
        workers=1,
    )
    rep_w2 = run_automatic_scientific_validation(
        records,
        output_dir=tmp_path / "run_w2",
        per_quartile=1,
        subclip_count=2,
        n_synth_neg_pairs=60,
        n_real_alarm_pairs=15,
        transforms_to_run=tfs,
        workers=2,
    )
    rep_w4 = run_automatic_scientific_validation(
        records,
        output_dir=tmp_path / "run_w4",
        per_quartile=1,
        subclip_count=2,
        n_synth_neg_pairs=60,
        n_real_alarm_pairs=15,
        transforms_to_run=tfs,
        workers=4,
    )

    assert rep_w1["status"] == "VALIDATION_PASS"
    assert _strip_volatile(rep_w1) == _strip_volatile(rep_w2) == _strip_volatile(rep_w4)

    # Verify live progress & atomic checkpoints exist
    prog_p = tmp_path / "run_w2" / "S3A_LIVE_PROGRESS.json"
    assert prog_p.exists()
    prog = read_json(prog_p)
    assert prog["status"] == "VALIDATION_PASS"
    assert prog["transforms"]["completed_tasks"] == prog["transforms"]["total_tasks"]
    assert prog["transforms"]["remaining_tasks"] == 0
    assert prog["dynamic_eta_seconds"] == 0.0

    # Simulate interruption: delete 1 transform checkpoint and tamper 1 other checkpoint -> resume!
    h264_ckpts = sorted((tmp_path / "run_w2" / "checkpoints" / "transforms" / "h264_crf28_aac").glob("*.json"))
    assert len(h264_ckpts) >= 2
    h264_ckpts[0].unlink()
    tampered = read_json(h264_ckpts[1])
    tampered["verdict"] = "TAMPERED_FORGED"
    atomic_write_json(h264_ckpts[1], tampered)  # invalidates checkpoint_sha256!

    rep_resume = run_automatic_scientific_validation(
        records,
        output_dir=tmp_path / "run_w2",
        per_quartile=1,
        subclip_count=2,
        n_synth_neg_pairs=60,
        n_real_alarm_pairs=15,
        transforms_to_run=tfs,
        workers=2,
    )
    assert _strip_volatile(rep_resume) == _strip_volatile(rep_w1)
    rec_sum = rep_resume["execution_telemetry"]["legacy_recovery_summary"]
    # All orig clips reused from checkpoints; exactly 2 transforms recomputed (1 deleted + 1 tampered)
    assert rec_sum["newly_computed_transforms"] == 2
    assert rec_sum["reused_transforms_from_checkpoints"] == (4 + 4 + 4 + 2) - 2


def test_legacy_shard_reuse_honest_temp_rejection_and_budget_inheritance(tmp_path: Path) -> None:
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    records = _build_real_donor_fixture(vid_dir, n_clips=8)

    # Pre-populate verified campaign shards for the first 4 clips
    campaign_dir = tmp_path / "work" / "pdq_campaign"
    run_sharded_fingerprint_campaign(
        items=records[:4],
        output_dir=campaign_dir,
        shard_size=4,
        workers=1,
    )
    shard_dir = campaign_dir / "shards"

    # Drop an unsealed legacy temp .mp4 in isolated_validation_namespace (must NOT be forged into completion!)
    val_dir = tmp_path / "work" / "pdq_validation"
    legacy_tmp = val_dir / "isolated_validation_namespace" / "h264_crf28_aac" / "legacy_inflight.mp4"
    legacy_tmp.parent.mkdir(parents=True, exist_ok=True)
    legacy_tmp.write_bytes(b"corrupt_truncated_inflight_legacy_mp4")

    # Write a mock prior LIVE_EXEC_STATUS.json reporting 12600.0s already consumed in S3a
    prior_state_p = tmp_path / "LIVE_EXEC_STATUS.json"
    atomic_write_json(
        prior_state_p,
        {
            "current_stage": "S3a",
            "stages": {
                "S3a": {
                    "elapsed_wall_seconds": 12600.0,
                }
            },
        },
    )
    eff, info = parse_prior_s3a_wall_seconds(prior_s3a_state_json=prior_state_p, explicit_inherit_wall_seconds=100.0)
    assert eff == 12600.0

    # 1. With max_wall_seconds=12000.0 (< inherited 12600.0s), S3a MUST pause cleanly and NOT reset budget!
    rep_paused = run_automatic_scientific_validation(
        records,
        output_dir=val_dir,
        per_quartile=1,
        subclip_count=2,
        n_synth_neg_pairs=30,
        n_real_alarm_pairs=10,
        transforms_to_run=("byte_copy",),
        workers=2,
        max_wall_seconds=12000.0,
        prior_s3a_state_json=prior_state_p,
        reuse_shard_dir=shard_dir,
    )
    assert rep_paused["status"] == "PAUSED_BUDGET_CAP"
    assert rep_paused["all_gates_passed"] is False
    assert rep_paused["budget_snapshot"]["inherited_prior_wall_seconds"] == 12600.0
    assert rep_paused["budget_snapshot"]["cumulative_wall_seconds"] >= 12600.0

    # Verify legacy recovery audit honestly recorded verified shards reused AND rejected unsealed temp .mp4
    audit = read_json(val_dir / "S3A_LEGACY_RECOVERY_AUDIT.json")
    assert audit["reused_from_verified_campaign_shards"] >= 1
    assert audit["unverifiable_legacy_temp_media_count"] == 1
    assert audit["unverifiable_legacy_temp_media"][0]["disposition"] == "UNVERIFIABLE_LEGACY_TEMP_MEDIA_NOT_REUSED"
    assert not legacy_tmp.exists()  # cleaned up after audit

    # 2. Verify CLI entrypoint end-to-end with inherited wall seconds inside a valid cap (28800s = 8h)
    work_cli = tmp_path / "work_cli"
    manifest_p = tmp_path / "manifest.json"
    atomic_write_json(manifest_p, records)
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "validate-fingerprints",
            "--work-dir",
            str(work_cli),
            "--media-manifest-json",
            str(manifest_p),
            "--per-quartile",
            "1",
            "--subclip-count",
            "2",
            "--n-synth-neg-pairs",
            "40",
            "--n-real-alarm-pairs",
            "10",
            "--transforms",
            "byte_copy",
            "h264_crf28_aac",
            "--workers",
            "2",
            "--max-wall-seconds",
            "28800",
            "--prior-s3a-state-json",
            str(prior_state_p),
            "--reuse-shard-dir",
            str(shard_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: stdout={proc.stdout}\nstderr={proc.stderr}"
    cli_out = json.loads(proc.stdout)
    assert cli_out["status"] == "VALIDATION_PASS"
    assert cli_out["workers"] == 2
    ledger = read_json(work_cli / "pdq_validation" / "cpu_budget_s3a_ledger.json")
    assert ledger["inherited_prior_wall_seconds"] == 12600.0
    assert ledger["cumulative_wall_seconds"] >= 12600.0
    assert ledger["authorized_wall_seconds"] == 28800.0
