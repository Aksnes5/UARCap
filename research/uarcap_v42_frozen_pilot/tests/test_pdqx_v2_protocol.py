"""Comprehensive Tests for Protocol Addendum v2 (`v2_pdqx`: PDQ-X v2 + Motion-Adaptive 4Hz + Narrow 12x22/21 d<=23).

Covers:
1. Pre-frozen Protocol Addendum v2 raw-byte lock & tamper rejection (v1 readonly files untouched).
2. PDQ-X v2 goldens, 0-bit exact hflip equivariance, and frame-level crop_90_resize robustness where v1 fails.
3. Toolchain digest immunity to ephemeral `ffmpeg_bin` PATH changes (fixing server TOOLCHAIN_DIGEST_MISMATCH).
4. Motion-adaptive 4 Hz thinning invariants (2 Hz floor + 16-bit motion trigger + <=8 guard).
5. Vectorized batch MIH exact 100.0% parity vs per-frame & brute force on Wide (d<=29) and Narrow v2 (d<=23).
6. Real ffmpeg H.264 MP4 hard transforms (`center_crop_90_resize`, `speed_0_9x`, `speed_1_1x`, `hflip`, `subclip_5s_at_25pct`).
7. Fail-closed v1/v2 shard & receipt mixing rejection + automatic S3a v1 budget inheritance & evidence archival.
8. End-to-end `v2_pdqx` S3a -> S3b (2w) -> S4 (2w parallel shared-memory MIH) -> `ISOLATION_VERIFIED` catching cropped near-dup!
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.atomic_io import atomic_write_json, read_json, sha256_file
from uarcap_v42_pilot.data_isolation import STATUS_ISOLATION_VERIFIED
from uarcap_v42_pilot.media_near_dup_index import (
    NARROW_V2_MAX_HAMMING,
    NARROW_V2_SEGMENT_BITS,
    NARROW_V2_SEGMENT_RADIUS,
    WIDE_MAX_HAMMING,
    WIDE_SEGMENT_BITS,
    build_narrow_mih_index_for_protocol,
    build_wide_mih_index_for_protocol,
    hamming_256_one_to_many,
    verify_candidate_pair_temporal,
    verify_mih_recall_against_brute_force,
)
from uarcap_v42_pilot.media_pdq_fingerprint import (
    ISOLATION_PROTOCOL_V1,
    ISOLATION_PROTOCOL_V2,
    PDQX_ALGORITHM_VERSION,
    compute_pdq256_orig_and_mirror,
    compute_pdqx256_orig_and_mirror,
    extract_clip_pdq_fingerprint,
    get_media_toolchain_versions,
    get_toolchain_digest_for_protocol,
    is_cached_clip_still_valid,
    load_fingerprint_shards,
    motion_adaptive_thin_frames,
    run_sharded_fingerprint_campaign,
    verify_pdqx_backend_against_goldens,
    write_fingerprint_shard,
)
from uarcap_v42_pilot.media_validation_suite import (
    apply_positive_transform,
    select_validation_cohorts,
)
from uarcap_v42_pilot.protocol import (
    FROZEN_DECISION_SHA256,
    ISOLATION_ADDENDUM_SHA256,
    ISOLATION_ADDENDUM_V2_SHA256,
    default_isolation_addendum_v2_path,
    load_isolation_addendum_v2,
    verify_frozen_protocols_raw_bytes,
)
from uarcap_v42_pilot.server_ops import (
    op_extract_fingerprints,
    op_run_pdq_isolation,
    op_validate_fingerprints,
    op_verify_release,
)


def _has_ffmpeg_and_pyav() -> bool:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        return False
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False


def _make_rich_textured_mp4(path: Path, *, seed: int, duration_sec: float = 10.5, fps: int = 20, w: int = 192, h: int = 144) -> Path:
    """Create a realistic moving textured RGB H.264 MP4 with rich spatial structure & color gradients."""
    import av

    rng = np.random.default_rng(seed)
    n_frames = int(round(duration_sec * fps))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w)
    yn = yy / float(h)

    ang1 = float(rng.uniform(0.0, math.pi))
    ang2 = float(rng.uniform(0.0, math.pi))
    f1 = float(rng.uniform(3.5, 7.5))
    f2 = float(rng.uniform(3.0, 6.5))
    ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
    ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
    # Persistent local high-contrast boxes moving smoothly across the frame
    boxes = [
        (
            float(rng.uniform(0.10, 0.70)),
            float(rng.uniform(0.10, 0.70)),
            float(rng.uniform(0.14, 0.28)),
            float(rng.uniform(0.14, 0.28)),
            float(rng.uniform(-0.18, 0.18)),
            float(rng.uniform(-0.18, 0.18)),
            rng.integers(25, 240, size=3),
        )
        for _ in range(7)
    ]
    cw = rng.uniform(0.35, 1.0, size=(3, 2)).astype(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "22", "preset": "ultrafast"}
        for fi in range(n_frames):
            t_frac = float(fi) / max(1.0, float(n_frames - 1))
            # Scene motion + spatial texture
            u1 = (xn - 0.12 * t_frac) * math.cos(ang1) + (yn + 0.08 * t_frac) * math.sin(ang1)
            u2 = (xn + 0.09 * t_frac) * math.cos(ang2) + (yn - 0.11 * t_frac) * math.sin(ang2)
            w1 = 0.5 + 0.5 * np.sin(2.0 * math.pi * (f1 * u1 + 0.8 * t_frac) + ph1)
            w2 = 0.5 + 0.5 * np.cos(2.0 * math.pi * (f2 * u2 - 0.7 * t_frac) + ph2)
            img = np.zeros((h, w, 3), dtype=np.float32)
            for ch in range(3):
                img[:, :, ch] = 255.0 * np.clip(0.5 * cw[ch, 0] * w1 + 0.5 * cw[ch, 1] * w2, 0.0, 1.0)
            for bx, by, bw, bh, vx, vy, col in boxes:
                x0 = int(((bx + vx * t_frac) % 0.78) * w)
                y0 = int(((by + vy * t_frac) % 0.78) * h)
                x1 = min(w, x0 + max(10, int(bw * w)))
                y1 = min(h, y0 + max(10, int(bh * h)))
                img[y0:y1, x0:x1, :] = col
            rgb = np.clip(img, 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def test_protocol_addendum_v2_raw_byte_lock_and_tamper_rejection(tmp_path: Path) -> None:
    add_v2 = load_isolation_addendum_v2()
    assert add_v2["protocol_id"] == ISOLATION_PROTOCOL_V2
    assert add_v2["cpu_campaign_authorized"] is False
    assert add_v2["execution_authorized"] is False
    assert add_v2["human_labels"] == 0
    assert add_v2["human_arbitration"] == 0
    assert add_v2["fingerprint"]["algorithm_version"] == PDQX_ALGORITHM_VERSION
    assert tuple(add_v2["index"]["narrow"]["segment_bits"]) == NARROW_V2_SEGMENT_BITS
    assert int(add_v2["index"]["narrow"]["max_hamming"]) == NARROW_V2_MAX_HAMMING

    ok = verify_frozen_protocols_raw_bytes(require_v2=True)
    assert ok["verified"] is True
    assert ok["decision_sha256"] == FROZEN_DECISION_SHA256
    assert ok["addendum_sha256"] == ISOLATION_ADDENDUM_SHA256
    assert ok["addendum_v2_sha256"] == ISOLATION_ADDENDUM_V2_SHA256

    tampered = tmp_path / "v2_tampered.json"
    tampered.write_bytes(default_isolation_addendum_v2_path().read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="INTEGRITY_HOLD"):
        verify_frozen_protocols_raw_bytes(addendum_v2_path=tampered, require_v2=True)


def test_pdqx_v2_goldens_exact_mirror_equivariance_and_crop_robustness() -> None:
    from PIL import Image

    g = verify_pdqx_backend_against_goldens()
    assert g["all_passed"] is True
    assert g["isolation_protocol"] == ISOLATION_PROTOCOL_V2
    assert g["goldens"]["asym_240x320"]["mirror_hex"] == g["goldens"]["asym_240x320_hflip"]["orig_hex"]
    assert g["goldens"]["flat_128"]["quality"] == 0

    # Construct rich multi-object natural-like scene where global 16x16 DCT PDQ256 breaks under 90% center crop
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 128 + 65 * np.sin(xx * 0.04 + yy * 0.03) + 25 * np.cos(xx * 0.09 - yy * 0.08)
    img[:, :, 1] = 128 + 55 * np.cos(xx * 0.035 - yy * 0.045) + 25 * np.sin(xx * 0.07 + yy * 0.09)
    img[:, :, 2] = 128 + 60 * np.sin((xx - 160) * 0.025) + 20 * np.cos((yy - 120) * 0.08)
    img[40:120, 55:155, :] = [235, 60, 40]
    img[125:200, 170:265, :] = [40, 210, 230]
    img[80:160, 115:205, :] = [240, 220, 45]
    rgb = np.clip(img, 0, 255).astype(np.uint8)

    cw, ch = int(round(w * 0.90)) // 2 * 2, int(round(h * 0.90)) // 2 * 2
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    cropped = np.asarray(Image.fromarray(rgb[y0 : y0 + ch, x0 : x0 + cw]).resize((w, h), Image.BILINEAR), dtype=np.uint8)

    v1_o, _, q1 = compute_pdq256_orig_and_mirror(rgb)
    v1_c, _, _ = compute_pdq256_orig_and_mirror(cropped)
    d_v1 = int(hamming_256_one_to_many(v1_o, v1_c[None, :])[0])

    v2_o, v2_m, q2 = compute_pdqx256_orig_and_mirror(rgb)
    v2_c, _, _ = compute_pdqx256_orig_and_mirror(cropped)
    v2_hf, _, _ = compute_pdqx256_orig_and_mirror(np.ascontiguousarray(rgb[:, ::-1, :]))
    d_v2 = int(hamming_256_one_to_many(v2_o, v2_c[None, :])[0])
    d_mirror = int(hamming_256_one_to_many(v2_m, v2_hf[None, :])[0])

    assert q1 == q2 >= 50
    assert d_mirror == 0, "PDQ-X v2 must have 0-bit exact horizontal mirror equivariance"
    assert d_v1 > WIDE_MAX_HAMMING, f"Expected v1 PDQ256 to fail 90% crop (got d_v1={d_v1})"
    assert d_v2 <= NARROW_V2_MAX_HAMMING, f"Expected v2 PDQ-X to pass 90% crop inside Narrow<=23 (got d_v2={d_v2})"
    assert d_v2 < d_v1 // 2, f"Expected dramatic crop Hamming reduction: d_v2={d_v2} vs d_v1={d_v1}"


def test_v2_pdqx_toolchain_digest_immune_to_ffmpeg_path_drift() -> None:
    tc_a = get_media_toolchain_versions(isolation_protocol=ISOLATION_PROTOCOL_V2)
    tc_b = dict(tc_a)
    tc_a["ffmpeg_bin"] = "/usr/bin/ffmpeg"
    tc_b["ffmpeg_bin"] = "/home/bn/uarcap_v42_tools/bin/ffmpeg"
    tc_b["ffmpeg_version"] = "ffmpeg version 7.0.2-static"

    # Must match across ephemeral PATH differences
    da = get_toolchain_digest_for_protocol(tc_a, isolation_protocol=ISOLATION_PROTOCOL_V2)
    db = get_toolchain_digest_for_protocol(tc_b, isolation_protocol=ISOLATION_PROTOCOL_V2)
    assert da == db

    # Must change when real decode/algorithm identity changes
    tc_c = dict(tc_a)
    tc_c["pyav_version"] = "99.9.9"
    dc = get_toolchain_digest_for_protocol(tc_c, isolation_protocol=ISOLATION_PROTOCOL_V2)
    assert dc != da


def test_motion_adaptive_thinning_invariants() -> None:
    h_base = np.zeros(32, dtype=np.uint8)
    h_diff = np.full(32, 0xFF, dtype=np.uint8)

    # 1. <= 8 frames untouched
    short_frames = [{"pts": 0.25 * i, "frame_idx": i, "orig_bytes": h_base} for i in range(8)]
    assert len(motion_adaptive_thin_frames(short_frames)) == 8

    # 2. Static 4 Hz (24 frames over 6s) thins to 2 Hz floor (0.50s steps + last frame)
    static_frames = [{"pts": 0.25 * i, "frame_idx": i, "orig_bytes": h_base} for i in range(24)]
    thinned_static = motion_adaptive_thin_frames(static_frames)
    assert len(thinned_static) == 13  # 0,2,4,...,22 + final frame 23
    assert thinned_static[0]["frame_idx"] == 0 and thinned_static[-1]["frame_idx"] == 23

    # 3. High-motion 4 Hz (alternating 256-bit flip >= 16 bits) keeps all 24 frames
    motion_frames = [
        {"pts": 0.25 * i, "frame_idx": i, "orig_bytes": h_base if (i % 2 == 0) else h_diff}
        for i in range(24)
    ]
    thinned_motion = motion_adaptive_thin_frames(motion_frames)
    assert len(thinned_motion) == 24


def test_vectorized_batch_mih_exact_parity_wide_and_narrow_v2() -> None:
    rng = np.random.default_rng(20261219)
    n_db = 1500
    db = rng.integers(0, 256, size=(n_db, 32), dtype=np.uint8)
    # Plant a hot bucket (40 identical hashes) to verify zero hot-bucket truncation
    db[100:140] = db[0]
    f2c = (np.arange(n_db, dtype=np.int32) // 5).astype(np.int32)

    # Plant exact boundary queries at Hamming distances 0, 15, 22, 23, 24, 29, 30
    def _flip_k_bits(row: np.ndarray, k: int) -> np.ndarray:
        bits = np.unpackbits(row, bitorder="big").copy()
        pos = rng.choice(256, size=k, replace=False)
        bits[pos] ^= 1
        return np.packbits(bits, bitorder="big")

    q_list = [db[0]]
    for dist_k in (1, 15, 22, 23, 24, 29, 30, 45):
        q_list.append(_flip_k_bits(db[0], dist_k))
        q_list.append(_flip_k_bits(db[500], dist_k))
    for _ in range(30):
        q_list.append(rng.integers(0, 256, size=32, dtype=np.uint8))
    queries = np.stack(q_list, axis=0)

    for label, idx in (
        ("wide_v2", build_wide_mih_index_for_protocol(db, f2c, isolation_protocol=ISOLATION_PROTOCOL_V2)),
        ("narrow_v2", build_narrow_mih_index_for_protocol(db, f2c, isolation_protocol=ISOLATION_PROTOCOL_V2)),
    ):
        bf = verify_mih_recall_against_brute_force(idx, queries)
        assert bf["passed_100pct_recall"] is True, f"{label} failed brute-force recall: {bf}"

        bq, bfids, bdists = idx.query_frames_batch(queries, q_batch_size=7)
        batch_map: dict[int, set[tuple[int, int]]] = {}
        for qi, fi, di in zip(bq.tolist(), bfids.tolist(), bdists.tolist()):
            batch_map.setdefault(qi, set()).add((fi, di))

        for qi in range(queries.shape[0]):
            sf, sd = idx.query_frame_matches(queries[qi])
            single_set = set(zip(sf.tolist(), sd.tolist()))
            assert batch_map.get(qi, set()) == single_set, f"{label} batch mismatch at q={qi}"

        # Also check clip-level query_clip_candidates vs brute force
        clip_hits = idx.query_clip_candidates(queries[:6], queries[6:12], exclude_clip_idx=0)
        bf_clips: set[int] = set()
        for r in range(12):
            ds = hamming_256_one_to_many(queries[r], db)
            for fid in np.where(ds <= idx.max_hamming)[0]:
                c = int(f2c[fid])
                if c != 0:
                    bf_clips.add(c)
        assert clip_hits == bf_clips


def test_fail_closed_v1_v2_shard_mixing_and_s3a_budget_inheritance(tmp_path: Path) -> None:
    # Build synthetic video file for shard metadata
    dummy_vid = tmp_path / "clip_a.mp4"
    dummy_vid.write_bytes(b"fake_video_bytes_0123456789")
    tc_v1 = get_media_toolchain_versions(isolation_protocol=ISOLATION_PROTOCOL_V1)
    tc_v1["pdq_backend_mode"] = "numpy_locked"
    rec_v1 = {
        "clip_id": "clip_a",
        "canonical_source_key": "SRC::clip_a",
        "raw_source_key": "clip_a",
        "roles": ["donor"],
        "isolation_protocol": ISOLATION_PROTOCOL_V1,
        "pdq_backend_mode": "numpy_locked",
        "toolchain_digest": get_toolchain_digest_for_protocol(tc_v1, isolation_protocol=ISOLATION_PROTOCOL_V1),
        "file_path": str(dummy_vid),
        "file_size_bytes": dummy_vid.stat().st_size,
        "file_mtime": dummy_vid.stat().st_mtime,
        "file_sha256": sha256_file(dummy_vid),
        "duration_sec": 6.0,
        "decode_status": "OK",
        "fingerprint_status": "OK",
        "resampled_8hz": False,
        "n_sampled_total": 12,
        "n_valid_frames": 6,
        "n_distinct_orig_hashes": 6,
        "frames": [
            {
                "pts": float(i),
                "frame_idx": i,
                "orig_bytes": np.full(32, i, dtype=np.uint8),
                "mirror_bytes": np.full(32, i + 10, dtype=np.uint8),
                "quality": 80,
            }
            for i in range(6)
        ],
    }
    shard_dir = tmp_path / "v1_shards"
    write_fingerprint_shard(shard_dir, "shard_00000", [rec_v1], toolchain=tc_v1, isolation_protocol=ISOLATION_PROTOCOL_V1)

    # 1. Loading v1 shards under expected v2_pdqx MUST fail closed!
    with pytest.raises(RuntimeError, match="SHARD_ISOLATION_PROTOCOL_MISMATCH"):
        load_fingerprint_shards(shard_dir, expected_isolation_protocol=ISOLATION_PROTOCOL_V2)

    # 2. Resuming a v2_pdqx campaign into a directory holding v1 shards MUST fail closed!
    v1_camp = tmp_path / "camp_mix"
    (v1_camp / "shards").mkdir(parents=True)
    for f in shard_dir.iterdir():
        shutil.copy2(f, v1_camp / "shards" / f.name)
    with pytest.raises(RuntimeError, match="SHARD_ISOLATION_PROTOCOL_MISMATCH"):
        run_sharded_fingerprint_campaign(
            items=[{"clip_id": "clip_a", "file_path": str(dummy_vid), "roles": ["donor"]}],
            output_dir=v1_camp,
            isolation_protocol=ISOLATION_PROTOCOL_V2,
        )

    # 3. Cached clip validity check MUST reject protocol mismatch!
    ok, reason = is_cached_clip_still_valid(
        rec_v1,
        dummy_vid,
        expected_isolation_protocol=ISOLATION_PROTOCOL_V2,
    )
    assert ok is False and reason is not None and "ISOLATION_PROTOCOL_CHANGED" in reason

    # 4. Disjoint cohort seed check between v1 and v2_pdqx
    fake_donors = [
        {
            "clip_id": f"YT{i:09d}.0",
            "canonical_source_key": f"YT::YT{i:09d}",
            "duration_sec": 3.0 + float(i % 20),
            "is_protected_anchor": False,
        }
        for i in range(600)
    ]
    c_v1 = select_validation_cohorts(fake_donors, per_quartile=10, subclip_count=20, cohort_seed_prefix="iso42-validation|")
    c_v2 = select_validation_cohorts(fake_donors, per_quartile=10, subclip_count=20, cohort_seed_prefix="iso42-validation-v2|")
    ids_v1 = {r["clip_id"] for r in c_v1["main_200"]}
    ids_v2 = {r["clip_id"] for r in c_v2["main_200"]}
    assert ids_v1 != ids_v2


@pytest.mark.skipif(not _has_ffmpeg_and_pyav(), reason="Requires ffmpeg/ffprobe + PyAV")
def test_hard_real_mp4_transforms_and_e2e_v2_pdqx_pipeline(tmp_path: Path) -> None:
    # Build 4 distinct textured 10.5s H.264 MP4 donor clips + 1 protected anchor + 1 cropped near-dup donor!
    media_dir = tmp_path / "media"
    donors_mp4 = [
        _make_rich_textured_mp4(media_dir / f"donor_{i}.mp4", seed=100 + i, duration_sec=10.5)
        for i in range(4)
    ]
    anchor_mp4 = _make_rich_textured_mp4(media_dir / "anchor_0.mp4", seed=999, duration_sec=7.0)
    cropped_dup_mp4 = apply_positive_transform(
        anchor_mp4, media_dir / "donor_cropped_dup.mp4", "center_crop_90_resize", duration_sec=7.0
    )

    # 1. Verify hard transforms directly on donor_0 under v2_pdqx (Wide & Narrow v2)
    orig_fp = extract_clip_pdq_fingerprint(
        clip_id="donor_0", video_path=donors_mp4[0], source_key="SRC::d0", isolation_protocol=ISOLATION_PROTOCOL_V2
    )
    assert orig_fp["fingerprint_status"] == "OK"
    orig_oh = np.stack([f["orig_bytes"] for f in orig_fp["frames"]], axis=0)
    orig_mh = np.stack([f["mirror_bytes"] for f in orig_fp["frames"]], axis=0)
    orig_pts = np.asarray([f["pts"] for f in orig_fp["frames"]], dtype=np.float32)
    orig_view = {
        "clip_id": "donor_0",
        "duration_sec": orig_fp["duration_sec"],
        "pts": orig_pts,
        "orig_hashes": orig_oh,
        "mirror_hashes": orig_mh,
    }
    w_idx = build_wide_mih_index_for_protocol(orig_oh, np.zeros(len(orig_pts), dtype=np.int32), isolation_protocol=ISOLATION_PROTOCOL_V2)
    n_idx = build_narrow_mih_index_for_protocol(orig_oh, np.zeros(len(orig_pts), dtype=np.int32), isolation_protocol=ISOLATION_PROTOCOL_V2)

    for tf_name in ("center_crop_90_resize", "speed_0_9x", "speed_1_1x", "hflip", "subclip_5s_at_25pct"):
        tf_mp4 = apply_positive_transform(
            donors_mp4[0], tmp_path / "tf" / f"{tf_name}.mp4", tf_name, duration_sec=10.5
        )
        tf_fp = extract_clip_pdq_fingerprint(
            clip_id=f"donor_0__{tf_name}",
            video_path=tf_mp4,
            source_key=f"SRC::tf_{tf_name}",
            isolation_protocol=ISOLATION_PROTOCOL_V2,
        )
        assert tf_fp["fingerprint_status"] == "OK"
        tf_oh = np.stack([f["orig_bytes"] for f in tf_fp["frames"]], axis=0)
        tf_mh = np.stack([f["mirror_bytes"] for f in tf_fp["frames"]], axis=0)
        tf_pts = np.asarray([f["pts"] for f in tf_fp["frames"]], dtype=np.float32)
        tf_view = {
            "clip_id": tf_fp["clip_id"],
            "duration_sec": tf_fp["duration_sec"],
            "pts": tf_pts,
            "orig_hashes": tf_oh,
            "mirror_hashes": tf_mh,
        }
        assert 0 in w_idx.query_clip_candidates(tf_oh, tf_mh), f"Wide v2 missed {tf_name}"
        assert 0 in n_idx.query_clip_candidates(tf_oh, tf_mh), f"Narrow v2 missed {tf_name}"
        tv = verify_candidate_pair_temporal(orig_view, tf_view)
        assert tv["verdict"] in {"STRONG", "SUSPECT"}, f"Temporal alignment missed {tf_name}: {tv}"

    # 2. End-to-end S3a -> S3b (2w) -> S4 (2w parallel shared-memory MIH) with v1 prior S3a ledger inheritance!
    wd = tmp_path / "work_e2e"
    # Seed a simulated failed v1 S3a ledger & receipt to verify non-destructive preservation + budget inheritance
    v1_val_dir = wd / "pdq_validation"
    v1_val_dir.mkdir(parents=True)
    atomic_write_json(
        v1_val_dir / "cpu_budget_s3a_ledger.json",
        {
            "schema_version": "uarcap_v42_cpu_budget_ledger_v2",
            "phase": "s3a_scientific_validation",
            "cumulative_wall_seconds": 17595.1709,
        },
    )
    (wd / "receipts").mkdir(parents=True)
    atomic_write_json(
        wd / "receipts" / "receipt_validate_fingerprints.json",
        {"status": "VALIDATION_FAILED_HOLD", "isolation_protocol": ISOLATION_PROTOCOL_V1},
    )

    manifest_records = [
        {
            "clip_id": f"donor_{i}",
            "file_path": str(donors_mp4[i]),
            "raw_source_key": f"SRC::donor_{i}",
            "canonical_source_key": f"SRC::donor_{i}",
            "roles": ["donor"],
            "duration_sec": 10.5,
            "is_protected_anchor": False,
        }
        for i in range(4)
    ] + [
        {
            "clip_id": "anchor_0",
            "file_path": str(anchor_mp4),
            "raw_source_key": "SRC::anchor_0",
            "canonical_source_key": "SRC::anchor_0",
            "roles": ["msrvtt_test"],
            "duration_sec": 7.0,
            "is_protected_anchor": True,
        },
        {
            "clip_id": "donor_cropped_dup",
            "file_path": str(cropped_dup_mp4),
            "raw_source_key": "SRC::unknown_repost_999",
            "canonical_source_key": "SRC::unknown_repost_999",
            "roles": ["donor"],
            "duration_sec": 7.0,
            "is_protected_anchor": False,
        },
    ]
    manifest_path = tmp_path / "manifest.json"
    atomic_write_json(manifest_path, {"clips": manifest_records})

    # S3a under v2_pdqx (2 workers, unit-test scale, all 8 transforms!)
    r_val = op_validate_fingerprints(
        work_dir=wd,
        media_manifest_json=manifest_path,
        per_quartile=1,
        subclip_count=2,
        n_synth_neg_pairs=200,
        n_real_alarm_pairs=10,
        workers=2,
        max_wall_seconds=28800.0,
        isolation_protocol=ISOLATION_PROTOCOL_V2,
    )
    assert r_val["status"] == "VALIDATION_PASS", f"S3a v2 failed: {r_val['failed_gates']}"
    assert r_val["all_gates_passed"] is True
    assert r_val["isolation_protocol"] == ISOLATION_PROTOCOL_V2
    assert r_val["cohort_seed_prefix"] == "iso42-validation-v2|"
    # Verify v1 failed receipt archived untouched AND v1 S3a ledger wall seconds inherited!
    assert (wd / "receipts" / "receipt_validate_fingerprints_v1_failed_archive.json").exists()
    assert (wd / "pdq_validation" / "cpu_budget_s3a_ledger.json").exists()
    v2_ledger = read_json(wd / "pdq_validation_v2_pdqx" / "cpu_budget_s3a_ledger.json")
    assert float(v2_ledger["inherited_prior_wall_seconds"]) == pytest.approx(17595.1709, abs=1e-3)
    assert float(v2_ledger["cumulative_wall_seconds"]) >= 17595.1709

    # S3b under v2_pdqx (2 workers)
    r_ext = op_extract_fingerprints(
        work_dir=wd,
        media_manifest_json=manifest_path,
        authorized=True,
        allow_unit_test_scale=True,
        disable_v3_guard_for_local_test=True,
        workers=2,
        max_wall_seconds=3600.0,
        isolation_protocol=ISOLATION_PROTOCOL_V2,
    )
    assert r_ext["status"] == "COMPLETE"
    assert r_ext["isolation_protocol"] == ISOLATION_PROTOCOL_V2
    assert Path(r_ext["shard_dir"]).parent.name == "pdq_campaign_v2_pdqx"

    # S4 under v2_pdqx (2 workers parallel shared-memory MIH!)
    r_iso_2w = op_run_pdq_isolation(
        work_dir=wd,
        media_manifest_json=manifest_path,
        target_small=2,
        target_large=4,
        allow_unit_test_scale=True,
        workers=2,
        parallel_mih_query=True,
        brute_force_sample_size=16,
        isolation_protocol=ISOLATION_PROTOCOL_V2,
    )
    assert r_iso_2w["status"] == STATUS_ISOLATION_VERIFIED, f"S4 v2 blocked: {r_iso_2w['blockers']}"
    assert r_iso_2w["isolation_protocol"] == ISOLATION_PROTOCOL_V2
    assert r_iso_2w["mih_100pct_recall_verified"] is True

    # Crucial scientific check: the 90%-cropped near-duplicate donor MUST be quarantined (NEVER eligible for 42-A)!
    full_closure = read_json(Path(r_iso_2w["full_closure_path"]))["closure"]
    clip_by_id = {c["clip_id"]: c for c in full_closure["clips"]}
    assert clip_by_id["donor_cropped_dup"]["eligible_for_42a_chain"] is False
    assert len(clip_by_id["donor_cropped_dup"]["quarantine_reasons"]) > 0
    for i in range(4):
        assert clip_by_id[f"donor_{i}"]["eligible_for_42a_chain"] is True

    # Verify S4 1-worker vs 2-worker identical counts
    (wd / "pdq_isolation_store_v2_pdqx.sqlite").unlink(missing_ok=True)
    r_iso_1w = op_run_pdq_isolation(
        work_dir=wd,
        media_manifest_json=manifest_path,
        target_small=2,
        target_large=4,
        allow_unit_test_scale=True,
        workers=1,
        parallel_mih_query=False,
        brute_force_sample_size=16,
        isolation_protocol=ISOLATION_PROTOCOL_V2,
    )
    assert r_iso_1w["counts"] == r_iso_2w["counts"]

    # 3. Verify CLI `--isolation-protocol v2_pdqx` subprocess & fail-closed cross-protocol gate!
    cli = _ROOT / "scripts" / "uarcap_v42_pilot_cli.py"
    p_cli = subprocess.run(
        [
            sys.executable,
            str(cli),
            "validate-fingerprints",
            "--work-dir",
            str(wd),
            "--media-manifest-json",
            str(manifest_path),
            "--per-quartile",
            "1",
            "--subclip-count",
            "2",
            "--n-synth-neg-pairs",
            "200",
            "--n-real-alarm-pairs",
            "10",
            "--workers",
            "2",
            "--max-wall-seconds",
            "28800",
            "--isolation-protocol",
            "v2_pdqx",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cli.returncode == 0, f"CLI v2_pdqx validate-fingerprints failed: {p_cli.stdout}\n{p_cli.stderr}"
    cli_out = json.loads(p_cli.stdout)
    assert cli_out["status"] == "VALIDATION_PASS"
    assert cli_out["isolation_protocol"] == ISOLATION_PROTOCOL_V2

    # Attempting v1_pdq256 extract-fingerprints using a v2_pdqx validation receipt MUST FAIL CLOSED!
    p_cross = subprocess.run(
        [
            sys.executable,
            str(cli),
            "extract-fingerprints",
            "--work-dir",
            str(wd),
            "--media-manifest-json",
            str(manifest_path),
            "--authorize-cpu-campaign",
            "--allow-unit-test-scale",
            "--disable-v3-guard-for-local-test",
            "--max-wall-seconds",
            "3600",
            "--isolation-protocol",
            "v1_pdq256",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cross.returncode == 3, f"Expected GATE_BLOCKED (rc=3), got rc={p_cross.returncode}: {p_cross.stdout}"
    assert "VALIDATION_RECEIPT_PROTOCOL_MISMATCH" in p_cross.stdout

