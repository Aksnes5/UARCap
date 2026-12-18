"""Comprehensive Offline Regression Tests for V4.2 Multi-Process CPU Acceleration (1..24 workers).

Verifies:
1. Worker count validation `{1, 2, 4, 8, 16, 24}` and per-worker single-thread enforcement.
2. Bit-for-bit identical PDQ256 fingerprints, sampled frames, quality, `.npz` arrays, and `.meta.json`
   records between `workers=1` and `workers=4` on real H.264 MP4s (incl. 8Hz resample, blank, corrupt).
3. Resumable multiprocess shard reuse across different worker counts, all-decode-failure fail-closed,
   soft/hard clip timeout pause, and single-worker segfault crash recovery.
4. S4 streaming MIH + temporal verification multiprocess equivalence (`workers=1` vs `workers=4`
   with both parallel candidate-pair verification and zero-copy shared-memory MIH querying).
5. Auto worker-count selector (`select_optimal_safe_workers`) across scaling, disk plateau/regression,
   iowait saturation, memory ceiling, and bit-mismatch rejection scenarios.
6. End-to-end CLI flow: `benchmark-workers` -> `validate-fingerprints` -> `extract-fingerprints
   --auto-workers-from-receipt` -> `run-pdq-isolation --auto-workers-from-receipt`.
"""

from __future__ import annotations

import json
import os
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

from uarcap_v42_pilot.closure_store import run_sharded_streaming_pdq_isolation
from uarcap_v42_pilot.media_near_dup_index import build_42a_closure_chain
from uarcap_v42_pilot.media_pdq_fingerprint import (
    OldV3HealthWatcher,
    load_fingerprint_shards,
    run_sharded_fingerprint_campaign,
)
from uarcap_v42_pilot.media_validation_suite import generate_procedural_dynamic_clip_fingerprint
from uarcap_v42_pilot.mp_runtime import (
    ALLOWED_WORKER_COUNTS,
    select_optimal_safe_workers,
    validate_workers,
)
from uarcap_v42_pilot.server_ops import _fingerprint_campaign_status

from test_v42_pdq_isolation_and_compat import _make_rich_synthetic_mp4

CLI_SCRIPT = _ROOT / "scripts" / "uarcap_v42_pilot_cli.py"


# Top-level picklable decode hooks for spawn-based multiprocessing fault tests
def _mp_slow_decode(_path: str | Path):
    time.sleep(0.35)
    return [(0.0, 0, np.zeros((64, 64, 3), dtype=np.uint8))], 1.0


def _mp_crash_on_poison_decode(path: str | Path):
    p = Path(path)
    if "poison" in p.name:
        os._exit(139)  # Simulate native libavcodec segfault
    # Return valid rich synthetic frames for healthy clips
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    frames = []
    for k in range(10):
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        img[:, :, 0] = np.clip(127 + 115 * np.sin(xx * (0.04 + 0.01 * k) + yy * 0.03 + k), 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(127 + 115 * np.cos(xx * 0.05 - yy * (0.04 + 0.01 * k)), 0, 255).astype(np.uint8)
        img[:, :, 2] = np.clip(255 * (xx / 128.0), 0, 255).astype(np.uint8)
        img[10 : 40 + k, 15 : 55 + k, :] = [240, 30, 40]
        frames.append((float(k) * 0.5, k, img))
    return frames, 5.0


def _mp_always_fail_decode(_path: str | Path):
    raise RuntimeError("synthetic_mp_decode_failure")


def test_allowed_worker_counts_validation() -> None:
    for w in ALLOWED_WORKER_COUNTS:
        assert validate_workers(w) == w
    for bad in (0, -1, 3, 5, 12, 32, 64):
        with pytest.raises(ValueError):
            validate_workers(bad)


def test_multiprocess_vs_single_process_bit_exact_equivalence_and_resume(tmp_path: Path) -> None:
    items = []
    # 6 normal clips, 1 sparse (triggers 8Hz resample), 1 blank (UNCHECKED), 1 corrupt (DECODE_ERROR)
    for i in range(6):
        vp = _make_rich_synthetic_mp4(tmp_path / f"mp_ok_{i}.mp4", seed=1200 + i, duration_sec=6.0, fps=8)
        items.append({"clip_id": f"mp_ok_{i}", "file_path": str(vp), "source_key": f"MpSrc0000{i:02d}.0", "roles": ["donor"]})

    vp_sparse = _make_rich_synthetic_mp4(tmp_path / "mp_sparse.mp4", seed=1250, duration_sec=6.0, fps=8, blank_fraction=0.72)
    items.append({"clip_id": "mp_sparse", "file_path": str(vp_sparse), "source_key": "MpSrcSparse.0", "roles": ["donor"]})

    vp_blank = _make_rich_synthetic_mp4(tmp_path / "mp_blank.mp4", seed=1251, duration_sec=4.0, fps=8, blank_fraction=1.0)
    items.append({"clip_id": "mp_blank", "file_path": str(vp_blank), "source_key": "MpSrcBlank1.0", "roles": ["donor"]})

    vp_corrupt = tmp_path / "mp_corrupt.mp4"
    vp_corrupt.write_bytes(b"corrupt_not_a_real_mp4_stream")
    items.append({"clip_id": "mp_corrupt", "file_path": str(vp_corrupt), "source_key": "MpSrcBad001.0", "roles": ["donor"]})

    watcher = OldV3HealthWatcher(disk_check_path=tmp_path, min_free_disk_gib=0.01, v3_guard_enabled=False)

    res_1w = run_sharded_fingerprint_campaign(
        items=items, output_dir=tmp_path / "out_1w", shard_size=3, workers=1, watcher=watcher
    )
    res_4w = run_sharded_fingerprint_campaign(
        items=items, output_dir=tmp_path / "out_4w", shard_size=3, workers=4, watcher=watcher
    )

    assert res_1w["complete"] is True and res_4w["complete"] is True
    assert res_4w["workers"] == 4 and res_4w["per_worker_decode_threads"] == 1
    assert res_1w["n_ok"] == res_4w["n_ok"] == 7
    assert res_1w["n_unchecked"] == res_4w["n_unchecked"] == 2
    assert res_1w["n_decode_errors"] == res_4w["n_decode_errors"] == 1
    assert res_1w["n_valid_frames_total"] == res_4w["n_valid_frames_total"]
    assert res_1w["n_shards_total"] == res_4w["n_shards_total"] == 3
    assert res_4w["peak_total_rss_bytes"] > 0

    sh_1w = load_fingerprint_shards(tmp_path / "out_1w" / "shards")
    sh_4w = load_fingerprint_shards(tmp_path / "out_4w" / "shards")

    # Exact deterministic clip order AND bit-for-bit identical per-clip metadata & binary arrays!
    assert [c["clip_id"] for c in sh_1w["clips"]] == [c["clip_id"] for c in sh_4w["clips"]]
    for c1, c4 in zip(sh_1w["clips"], sh_4w["clips"]):
        for key in (
            "clip_id",
            "canonical_source_key",
            "file_sha256",
            "decode_status",
            "fingerprint_status",
            "resampled_8hz",
            "n_sampled_total",
            "n_valid_frames",
            "n_distinct_orig_hashes",
            "fingerprint_digest",
        ):
            assert c1[key] == c4[key], f"Mismatch on {c1['clip_id']} field {key}: {c1[key]} vs {c4[key]}"
    for arr_k in ("orig_hashes", "mirror_hashes", "pts", "frame_idx", "quality", "clip_offsets"):
        assert np.array_equal(sh_1w[arr_k], sh_4w[arr_k]), f"Binary array mismatch on {arr_k}"

    # Cross-worker resume test: 2w partial (max_clips=4) -> 4w resume remaining 5 clips -> identical shards!
    res_p1 = run_sharded_fingerprint_campaign(
        items=items, output_dir=tmp_path / "out_resume", shard_size=3, workers=2, max_clips=4, watcher=watcher
    )
    assert res_p1["complete"] is False and res_p1["n_processed_new"] == 4
    assert "MAX_CLIPS_REACHED" in str(res_p1["stopped_reason"])

    res_p2 = run_sharded_fingerprint_campaign(
        items=items, output_dir=tmp_path / "out_resume", shard_size=3, workers=4, watcher=watcher
    )
    assert res_p2["complete"] is True
    assert res_p2["n_resumed_cached"] == 4 and res_p2["n_processed_new"] == 5
    sh_res = load_fingerprint_shards(tmp_path / "out_resume" / "shards")
    by_id_1w = {c["clip_id"]: c for c in sh_1w["clips"]}
    by_id_res = {c["clip_id"]: c for c in sh_res["clips"]}
    assert set(by_id_1w.keys()) == set(by_id_res.keys())
    for cid in by_id_1w:
        assert by_id_1w[cid]["fingerprint_digest"] == by_id_res[cid]["fingerprint_digest"]
        assert by_id_1w[cid]["fingerprint_status"] == by_id_res[cid]["fingerprint_status"]


def test_multiprocess_faults_timeout_crash_recovery_and_all_decode_fail(tmp_path: Path) -> None:
    watcher = OldV3HealthWatcher(disk_check_path=tmp_path, min_free_disk_gib=0.01, v3_guard_enabled=False)

    # 1. All-decode-failure in multiprocess -> MUST return FAILED_NO_VALID_FINGERPRINTS (never COMPLETE!)
    bad_files = []
    for i in range(4):
        p = tmp_path / f"bad_{i}.mp4"
        p.write_bytes(b"bad_bytes")
        bad_files.append({"clip_id": f"bad_{i}", "file_path": str(p), "source_key": f"BadSrc0000{i}.0"})
    res_fail = run_sharded_fingerprint_campaign(
        items=bad_files,
        output_dir=tmp_path / "mp_all_fail",
        shard_size=4,
        workers=2,
        watcher=watcher,
        decode_fn=_mp_always_fail_decode,
    )
    assert res_fail["n_ok"] == 0 and res_fail["n_decode_errors"] == 4 and res_fail["all_decodes_failed"] is True
    assert _fingerprint_campaign_status(res_fail) == "FAILED_NO_VALID_FINGERPRINTS"

    # 2. Timeout in multiprocess -> clean pause without hanging
    slow_p = tmp_path / "slow_mp.mp4"
    slow_p.write_bytes(b"slow_bytes")
    res_to = run_sharded_fingerprint_campaign(
        items=[{"clip_id": "slow_mp", "file_path": str(slow_p), "source_key": "SlowMp00001.0"}],
        output_dir=tmp_path / "mp_timeout",
        workers=2,
        per_clip_timeout_sec=0.05,
        watcher=watcher,
        decode_fn=_mp_slow_decode,
    )
    assert res_to["complete"] is False and res_to["n_timeouts"] >= 1
    assert "SINGLE_CLIP_TIMEOUT_PAUSE" in str(res_to["stopped_reason"])

    # 3. Single-worker segfault crash recovery: 1 poison clip + 3 healthy clips -> retries poison once,
    #    marks poison UNCHECKED (WORKER_CRASH_EXIT_*), respawns worker, finishes all 3 healthy clips!
    mix_items = []
    for name in ("ok_a.mp4", "poison_crash.mp4", "ok_b.mp4", "ok_c.mp4"):
        fp = tmp_path / name
        fp.write_bytes(f"dummy_{name}".encode("utf-8"))
        mix_items.append({"clip_id": name[:-4], "file_path": str(fp), "source_key": f"MixSrc_{name[:-4]}"})
    res_crash = run_sharded_fingerprint_campaign(
        items=mix_items,
        output_dir=tmp_path / "mp_crash_rec",
        shard_size=4,
        workers=2,
        watcher=watcher,
        decode_fn=_mp_crash_on_poison_decode,
        max_worker_crash_retries=1,
    )
    assert res_crash["complete"] is True
    assert res_crash["worker_failures"] == 2  # Initial crash + 1 retry crash on poison clip
    assert res_crash["n_ok"] == 3 and res_crash["n_unchecked"] == 1 and res_crash["n_decode_errors"] == 1
    sh_c = load_fingerprint_shards(tmp_path / "mp_crash_rec" / "shards")
    by_id_c = {c["clip_id"]: c for c in sh_c["clips"]}
    assert "WORKER_CRASH_EXIT" in by_id_c["poison_crash"]["decode_status"]
    assert by_id_c["poison_crash"]["fingerprint_status"] == "UNCHECKED"
    for ok_id in ("ok_a", "ok_b", "ok_c"):
        assert by_id_c[ok_id]["fingerprint_status"] == "OK"


def test_s4_streaming_pdq_isolation_multiprocess_exact_equivalence(tmp_path: Path) -> None:
    """Verify S4 multiprocess (`workers=4`, with and without shared-memory MIH querying) produces
    100% bit-identical edges, components, 5-state quarantine, and 42-A chains as `workers=1`!
    """
    seqs = [generate_procedural_dynamic_clip_fingerprint(i, seed=20261218, n_frames=12, duration_sec=6.0) for i in range(20)]

    def _suspect_copy(src_s: dict, other_s: dict) -> dict:
        oh = other_s["orig_hashes"].copy()
        mh = other_s["mirror_hashes"].copy()
        oh[2:6] = src_s["orig_hashes"][2:6]
        mh[2:6] = src_s["mirror_hashes"][2:6]
        return {**other_s, "orig_hashes": oh, "mirror_hashes": mh}

    # Build multi-hop strong + reversed + suspect + byte-dup + clean donor graph
    s_eval = seqs[0]
    s_bridge1 = {**seqs[0], "orig_hashes": seqs[0]["orig_hashes"][::-1].copy(), "mirror_hashes": seqs[0]["mirror_hashes"][::-1].copy()}
    s_susp = _suspect_copy(s_bridge1, seqs[2])

    clip_defs = [
        ("eval_0", ["msrvtt_test"], "YT::EvalAnchor1", "sha_e0", "OK", s_eval),
        ("d_strong_rev", ["donor"], "YT::DonorStr001", "sha_d1", "OK", s_bridge1),
        ("d_susp_hop2", ["donor"], "YT::DonorSus002", "sha_d2", "OK", s_susp),
        ("d_same_as_susp", ["donor"], "YT::DonorSus002", "sha_d3", "OK", seqs[3]),
        ("d_byte_dup_a", ["donor"], "YT::CleanDup004", "sha_shared", "OK", seqs[4]),
        ("d_byte_dup_b", ["donor"], "YT::CleanDup005", "sha_shared", "OK", seqs[4]),
        ("d_unchecked", ["donor"], "YT::UnchkSrc006", "sha_d6", "UNCHECKED", seqs[6]),
    ]
    for k in range(7, 20):
        clip_defs.append((f"d_clean_{k:02d}", ["donor"], f"YT::CleanSrc{k:03d}", f"sha_c_{k}", "OK", seqs[k]))

    clips_meta = []
    orig_parts, mir_parts, pts_parts = [], [], []
    offsets = [0]
    for cid, roles, sk, fsha, st, sdata in clip_defs:
        clips_meta.append(
            {
                "clip_id": cid,
                "roles": roles,
                "canonical_source_key": sk,
                "file_sha256": fsha,
                "file_valid": st == "OK",
                "fingerprint_status": st,
                "duration_sec": sdata["duration_sec"],
            }
        )
        orig_parts.append(sdata["orig_hashes"])
        mir_parts.append(sdata["mirror_hashes"])
        pts_parts.append(sdata["pts"])
        offsets.append(offsets[-1] + sdata["orig_hashes"].shape[0])

    orig_arr = np.concatenate(orig_parts, axis=0)
    mir_arr = np.concatenate(mir_parts, axis=0)
    pts_arr = np.concatenate(pts_parts, axis=0)
    co_arr = np.asarray(offsets, dtype=np.int64)

    res_1w = run_sharded_streaming_pdq_isolation(
        clips_meta,
        orig_hashes=orig_arr,
        mirror_hashes=mir_arr,
        pts=pts_arr,
        clip_offsets=co_arr,
        store_db_path=tmp_path / "s4_1w.sqlite",
        db_chunk_frames=72,  # Force multiple DB chunks!
        workers=1,
    )
    res_4w_shm = run_sharded_streaming_pdq_isolation(
        clips_meta,
        orig_hashes=orig_arr,
        mirror_hashes=mir_arr,
        pts=pts_arr,
        clip_offsets=co_arr,
        store_db_path=tmp_path / "s4_4w_shm.sqlite",
        db_chunk_frames=72,
        workers=4,
        parallel_mih_query=True,
    )
    res_4w_seq_mih = run_sharded_streaming_pdq_isolation(
        clips_meta,
        orig_hashes=orig_arr,
        mirror_hashes=mir_arr,
        pts=pts_arr,
        clip_offsets=co_arr,
        store_db_path=tmp_path / "s4_4w_noshm.sqlite",
        db_chunk_frames=72,
        workers=4,
        parallel_mih_query=False,
    )

    assert "parallel_shared_memory_4w" in res_4w_shm["capacity_model"]["mih_query_modes_used"]
    assert "multiprocess_4w" in res_4w_shm["capacity_model"]["temporal_verify_modes_used"]
    assert "single_process" in res_4w_seq_mih["capacity_model"]["mih_query_modes_used"]
    assert "multiprocess_4w" in res_4w_seq_mih["capacity_model"]["temporal_verify_modes_used"]

    ch_1w = build_42a_closure_chain(res_1w, target_small=4, target_large=10)
    for alt in (res_4w_shm, res_4w_seq_mih):
        assert alt["closure_exhausted"] is True
        assert alt["counts"] == res_1w["counts"]
        assert alt["strong_near_dup_edges"] == res_1w["strong_near_dup_edges"]
        assert alt["suspect_edges"] == res_1w["suspect_edges"]
        assert alt["components"] == res_1w["components"]
        assert alt["clips"] == res_1w["clips"]
        ch_alt = build_42a_closure_chain(alt, target_small=4, target_large=10)
        assert ch_alt["small"]["clip_ids"] == ch_1w["small"]["clip_ids"]
        assert ch_alt["large"]["clip_ids"] == ch_1w["large"]["clip_ids"]


def test_auto_worker_selector_handles_scaling_disk_bottleneck_ram_and_errors() -> None:
    def _row(w: int, tps: float, rss_gib: float, iowait: float | None = 5.0, **extra) -> dict:
        base = {
            "workers": w,
            "status": "COMPLETE",
            "n_ok": 500,
            "all_decodes_failed": False,
            "n_timeouts": 0,
            "worker_failures": 0,
            "bit_exact_vs_baseline": True,
            "measured_clips_per_sec": tps,
            "projected_1101712_wall_hours": round(1_101_712 / tps / 3600.0, 2) if tps > 0 else None,
            "peak_total_rss_gib": rss_gib,
            "avg_iowait_pct": iowait,
        }
        base.update(extra)
        return base

    # 1. Clean scaling on 32-core / 93 GiB host -> picks 24
    s1 = select_optimal_safe_workers(
        [
            _row(1, 6.16, 2.3),
            _row(2, 12.1, 2.5),
            _row(4, 23.8, 2.8),
            _row(8, 46.5, 3.4),
            _row(16, 89.0, 4.6),
            _row(24, 126.0, 5.8),
        ],
        host_total_ram_gib=93.0,
        host_cpu_count=32,
    )
    assert s1["selection_status"] == "OPTIMAL_SAFE_SELECTED" and s1["recommended_workers"] == 24

    # 2. Disk bottleneck plateau at 8w (16w only +1.5%, 24w regresses) -> picks 8!
    s2 = select_optimal_safe_workers(
        [
            _row(1, 6.2, 2.3),
            _row(2, 12.0, 2.5),
            _row(4, 23.5, 2.8),
            _row(8, 45.0, 3.4),
            _row(16, 45.6, 4.6),  # +1.3% < 3% efficiency margin
            _row(24, 41.2, 5.8),  # regression
        ],
        host_total_ram_gib=93.0,
        host_cpu_count=32,
    )
    assert s2["recommended_workers"] == 8
    by_w2 = {r["workers"]: r for r in s2["evaluated_configs"]}
    assert by_w2[16]["disk_bottleneck_detected"] is True
    assert by_w2[24]["eligible_for_selection"] is False

    # 3. RAM ceiling exceeded at 24w (52 GiB > 46.5 GiB limit on 93 GiB host) -> picks 16!
    s3 = select_optimal_safe_workers(
        [
            _row(1, 6.2, 2.3),
            _row(8, 46.0, 14.0),
            _row(16, 88.0, 28.0),
            _row(24, 120.0, 52.0),
        ],
        host_total_ram_gib=93.0,
        host_cpu_count=32,
        max_ram_fraction=0.50,
    )
    assert s3["recommended_workers"] == 16
    by_w3 = {r["workers"]: r for r in s3["evaluated_configs"]}
    assert by_w3[24]["memory_safe"] is False and by_w3[24]["eligible_for_selection"] is False

    # 4. Linux iowait saturation at 16w & bit mismatch at 8w -> picks 4!
    s4 = select_optimal_safe_workers(
        [
            _row(1, 6.2, 2.3, iowait=2.0),
            _row(4, 23.0, 2.8, iowait=8.0),
            _row(8, 44.0, 3.4, iowait=12.0, bit_exact_vs_baseline=False),
            _row(16, 70.0, 4.6, iowait=45.0),
        ],
        host_total_ram_gib=93.0,
        host_cpu_count=32,
        max_iowait_pct=35.0,
    )
    assert s4["recommended_workers"] == 4


def test_cli_benchmark_workers_and_auto_workers_from_receipt_end_to_end(tmp_path: Path) -> None:
    vids = []
    for i in range(5):
        vp = _make_rich_synthetic_mp4(tmp_path / f"sw_vid_{i}.mp4", seed=1500 + i, duration_sec=11.0, fps=8)
        vids.append(
            {
                "clip_id": f"sw_vid_{i}",
                "file_path": str(vp),
                "raw_source_key": f"youtube:SwSrc0000{i:02d}",
                "roles": ["msrvtt_test"] if i == 0 else ["donor"],
                "is_protected_anchor": i == 0,
                "duration_sec": 11.0,
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"clips": vids}, indent=2), encoding="utf-8")
    wd = tmp_path / "wd_mp"

    # 1. benchmark-workers across [1, 2] -> seals receipt_benchmark_workers.json
    p_sw = subprocess.run(
        [
            sys.executable, str(CLI_SCRIPT), "benchmark-workers",
            "--work-dir", str(wd), "--media-manifest-json", str(manifest),
            "--worker-counts", "1", "2", "--per-quartile", "1", "--shard-size", "2",
            "--max-ram-fraction", "0.95", "--min-free-ram-gib", "0.1",
            "--min-free-disk-gib", "0.01", "--disable-v3-guard-for-local-test",
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_sw.returncode == 0, p_sw.stderr + p_sw.stdout
    sw_out = json.loads(p_sw.stdout)
    assert sw_out["status"] == "OPTIMAL_SAFE_SELECTED"
    assert sw_out["recommended_workers"] in (1, 2)
    assert sw_out["all_eligible_bit_exact"] is True

    # 2. validate-fingerprints (unit-test scale)
    p_val = subprocess.run(
        [
            sys.executable, str(CLI_SCRIPT), "validate-fingerprints",
            "--work-dir", str(wd), "--media-manifest-json", str(manifest),
            "--per-quartile", "1", "--subclip-count", "2",
            "--n-synth-neg-pairs", "60", "--n-real-alarm-pairs", "10",
            "--transforms", "byte_copy", "hflip", "subclip_5s_at_25pct",
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_val.returncode == 0, p_val.stderr + p_val.stdout

    # 3. extract-fingerprints --auto-workers-from-receipt
    p_ext = subprocess.run(
        [
            sys.executable, str(CLI_SCRIPT), "extract-fingerprints",
            "--work-dir", str(wd), "--media-manifest-json", str(manifest),
            "--authorize-cpu-campaign", "--auto-workers-from-receipt",
            "--max-wall-seconds", "300", "--allow-unit-test-scale",
            "--shard-size", "2", "--min-free-disk-gib", "0.01",
            "--disable-v3-guard-for-local-test",
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_ext.returncode == 0, p_ext.stderr + p_ext.stdout
    ext_out = json.loads(p_ext.stdout)
    assert ext_out["status"] == "COMPLETE"
    assert ext_out["workers"] == sw_out["recommended_workers"]
    assert ext_out["auto_workers_from_receipt"] is True

    # 4. run-pdq-isolation --auto-workers-from-receipt
    p_iso = subprocess.run(
        [
            sys.executable, str(CLI_SCRIPT), "run-pdq-isolation",
            "--work-dir", str(wd), "--media-manifest-json", str(manifest),
            "--auto-workers-from-receipt", "--target-small", "1", "--target-large", "3",
            "--allow-unit-test-scale",
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_iso.returncode == 0, p_iso.stderr + p_iso.stdout
    iso_out = json.loads(p_iso.stdout)
    assert iso_out["status"] == "ISOLATION_VERIFIED"
    assert iso_out["workers"] == sw_out["recommended_workers"]
    assert iso_out["auto_workers_from_receipt"] is True
