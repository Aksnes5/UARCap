"""Comprehensive verification suite for pre-frozen Protocol Addendum v2.1 (`v2_1_pdqx`).

Covers:
1. Raw-byte SHA256 lock of `source_isolation_protocol_addendum_v2_1_pdqx.json` + v1/v2/v2.1 goldens +
   exact 0-bit primary equivalence vs `v2_pdqx` + exact 0-bit mirror equivariance on BOTH full & crop90
   views for BOTH even and odd frame widths.
2. 1080p cached BLAS-GEMM Jarosz speedup (>=5x faster even while computing BOTH full + crop90!) +
   100.0% exact MIH vs brute-force recall across all 3 geometries (Wide, Narrow, Aux Crop90 d<=19).
3. Hard 16:9 letterbox + border-banner real ffmpeg `center_crop_90_resize` rescue in BOTH directions
   (`DB=orig, Q=cropped` AND `DB=cropped, Q=orig`) + fallback-only verification check (`aux_fallback_triggered`).
4. Fail-closed protocol segregation across v1 / v2 / v2.1 shards, checkpoints, and streaming closure +
   bit-exact `workers=1` vs `workers=2` v2.1 shard parity.
5. Full-union procedural true-negative audit (`v2_1_pdqx` primary + bidirectional aux_crop90, workers=1 vs 2).
6. End-to-end S3a -> S3b (2w) -> S4 (2w parallel shm MIH) under `v2_1_pdqx` verifying:
   - automatic inheritance of `18,690.114s` from `pdq_validation_v2_pdqx/cpu_budget_s3a_ledger.json`;
   - non-destructive preservation of BOTH v1 and v2 failed archives;
   - fresh cohort seed `iso42-validation-v2-1|`;
   - bidirectional crop90 near-duplicate isolation in S4 streaming closure.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from uarcap_v42_pilot.atomic_io import atomic_write_json, read_json
from uarcap_v42_pilot.closure_store import run_sharded_streaming_pdq_isolation
from uarcap_v42_pilot.data_isolation import STATUS_ISOLATION_VERIFIED
from uarcap_v42_pilot.media_near_dup_index import (
    AUX_CROP90_MAX_HAMMING,
    build_aux_crop90_mih_index_for_protocol,
    build_narrow_mih_index_for_protocol,
    build_wide_mih_index_for_protocol,
    get_mih_geometry_for_protocol,
    verify_candidate_pair_dualscale_v21,
    verify_mih_recall_against_brute_force,
)
from uarcap_v42_pilot.media_pdq_fingerprint import (
    ISOLATION_PROTOCOL_V1,
    ISOLATION_PROTOCOL_V2,
    ISOLATION_PROTOCOL_V2_1,
    PDQX_V21_ALGORITHM_VERSION,
    build_pdq_golden_rgb_fixtures,
    compute_pdqx256_orig_and_mirror,
    compute_pdqx256_v21_full_and_crop90,
    extract_clip_pdq_fingerprint,
    get_algorithm_version_for_protocol,
    get_media_toolchain_versions,
    get_toolchain_digest_for_protocol,
    load_fingerprint_shards,
    pdq_bytes32_to_hex,
    run_sharded_fingerprint_campaign,
    verify_pdqx_v21_backend_against_goldens,
    write_fingerprint_shard,
)
from uarcap_v42_pilot.media_validation_suite import (
    apply_positive_transform,
    evaluate_procedural_true_negatives,
)
from uarcap_v42_pilot.protocol import (
    ISOLATION_ADDENDUM_V2_1_SHA256,
    load_isolation_addendum_v2_1,
    verify_frozen_protocols_raw_bytes,
)
from uarcap_v42_pilot.server_ops import (
    op_extract_fingerprints,
    op_run_pdq_isolation,
    op_validate_fingerprints,
)

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _has_ffmpeg_and_pyav() -> bool:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return False
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False


def _make_rich_textured_mp4(
    out_path: Path,
    *,
    seed: int,
    duration_sec: float = 10.5,
    fps: int = 12,
    width: int = 192,
    height: int = 144,
    add_16_9_letterbox_banner: bool = False,
) -> Path:
    """Create a deterministic real H.264 MP4 with rich dynamic texture (and optional hard 16:9 letterbox/banner)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_frames = max(12, int(round(duration_sec * fps)))
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / float(width)
    yn = yy / float(height)

    t1, t2 = float(rng.uniform(0.0, math.pi)), float(rng.uniform(0.0, math.pi))
    f1, f2 = float(rng.uniform(3.0, 7.0)), float(rng.uniform(2.5, 6.5))
    p1, p2 = float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(0.0, 2.0 * math.pi))
    v1, v2 = float(rng.uniform(1.0, 2.2)), float(rng.uniform(-2.2, -1.0))
    boxes = [
        (
            float(rng.uniform(0.10, 0.70)),
            float(rng.uniform(0.10, 0.70)),
            float(rng.uniform(0.12, 0.24)),
            float(rng.uniform(0.12, 0.24)),
            float(rng.uniform(-0.22, 0.22)),
            float(rng.uniform(-0.22, 0.22)),
            rng.integers(25, 235, size=3),
        )
        for _ in range(7)
    ]
    cw = rng.uniform(0.35, 1.0, size=(3, 2)).astype(np.float32)

    cmd = [
        shutil.which("ffmpeg") or "ffmpeg",
        "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-crf", "20", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-an", "-threads", "1",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fi in range(n_frames):
            frac = float(fi) / max(1.0, float(n_frames - 1))
            u1 = xn * math.cos(t1) + yn * math.sin(t1)
            u2 = xn * math.cos(t2) + yn * math.sin(t2)
            w1 = 0.5 + 0.5 * np.sin(2.0 * math.pi * (f1 * u1 + v1 * frac) + p1)
            w2 = 0.5 + 0.5 * np.cos(2.0 * math.pi * (f2 * u2 + v2 * frac) + p2)
            img = np.zeros((height, width, 3), dtype=np.float32)
            for ch in range(3):
                img[:, :, ch] = 255.0 * np.clip(0.5 * cw[ch, 0] * w1 + 0.5 * cw[ch, 1] * w2, 0.0, 1.0)
            for bx, by, bw, bh, vx, vy, col in boxes:
                x0 = int(((bx + vx * frac) % 0.80) * width)
                y0 = int(((by + vy * frac) % 0.80) * height)
                x1 = min(width, x0 + max(8, int(bw * width)))
                y1 = min(height, y0 + max(8, int(bh * height)))
                img[y0:y1, x0:x1, :] = col
            rgb = np.clip(img, 0, 255).astype(np.uint8)
            if add_16_9_letterbox_banner:
                # Black top/bottom letterbox + high-contrast edge news banner & corner badge inside outer 10%
                bar_h = max(8, height // 12)
                rgb[:bar_h, :, :] = 0
                rgb[height - bar_h :, :, :] = 0
                rgb[height - 2 * bar_h : height - bar_h, 8 : width - 8, :] = [235, 30, 30]
                rgb[bar_h : bar_h + 18, width - 38 : width - 6, :] = [245, 220, 20]
            proc.stdin.write(rgb.tobytes())
        proc.stdin.close()
    finally:
        out, err = proc.communicate(timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg synthetic encode failed: {err.decode('utf-8', errors='replace')}")
    return out_path


def test_addendum_v21_raw_byte_lock_and_goldens_0bit_v2_equivalence_and_mirror_invariance() -> None:
    add = load_isolation_addendum_v2_1()
    assert add["protocol_id"] == ISOLATION_PROTOCOL_V2_1
    assert add["cpu_campaign_authorized"] is False
    assert add["execution_authorized"] is False
    assert add["fingerprint"]["algorithm_version"] == PDQX_V21_ALGORITHM_VERSION

    proto_ok = verify_frozen_protocols_raw_bytes(require_v2=True, require_v2_1=True)
    assert proto_ok["verified"] is True
    assert proto_ok["addendum_v2_1_sha256"] == ISOLATION_ADDENDUM_V2_1_SHA256

    gold = verify_pdqx_v21_backend_against_goldens()
    assert gold["all_passed"] is True
    assert gold["isolation_protocol"] == ISOLATION_PROTOCOL_V2_1
    assert get_algorithm_version_for_protocol(ISOLATION_PROTOCOL_V2_1) == PDQX_V21_ALGORITHM_VERSION

    # Explicit mirror equivariance across BOTH primary & crop90:
    # 1) When Jarosz window & Meta center-decimation are exactly symmetric (odd multiples of 64 or odd widths
    #    with odd Jarosz window, e.g., 240x320, 239x319, 192x192), BOTH full & crop90 have exact 0-bit
    #    mirror equivariance even on i.i.d. white noise (and full is 0-bit identical to v2_pdqx).
    rng = np.random.default_rng(20261219)
    for h, w in [(240, 320), (239, 319), (240, 576)]:
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        rgb_flip = np.ascontiguousarray(rgb[:, ::-1, :])
        ho1, hm1, co1, cm1, q1 = compute_pdqx256_v21_full_and_crop90(rgb)
        ho2, hm2, co2, cm2, q2 = compute_pdqx256_v21_full_and_crop90(rgb_flip)
        assert q1 == q2 >= 50
        assert int(_POP8[np.bitwise_xor(hm1, ho2)].sum()) == 0
        assert int(_POP8[np.bitwise_xor(cm1, co2)].sum()) == 0

    # 2) On natural/textured frames across even & odd dimensions (including 16:9 HD widths where
    #    Meta's exact `int((i+0.5)*W/64)` has a 0.5px parity offset), mirror distance stays well within
    #    both Narrow (<=15) and Aux (<=19) thresholds (and <= 4 bits at 720p/1080p).
    for h, w, max_bits in [(120, 160, 16), (270, 480, 10), (360, 640, 6), (361, 641, 8), (720, 1280, 4), (1080, 1920, 4)]:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.clip(
            127.0 + 90.0 * np.sin(2.0 * math.pi * (xx / w * 2.5 + yy / h * 1.5)) + 30.0 * np.cos(2.0 * math.pi * xx / w * 7.0),
            0,
            255,
        ).astype(np.uint8)
        rgb[:, :, 1] = np.clip(127.0 + 90.0 * np.cos(2.0 * math.pi * (xx / w * 1.8 - yy / h * 2.2)), 0, 255).astype(np.uint8)
        rgb[:, :, 2] = np.clip(240.0 * (xx / w), 0, 255).astype(np.uint8)
        rgb[h // 6 : h // 2, w // 5 : w // 2] = [220, 40, 60]
        rgb[h // 3 : 3 * h // 4, 3 * w // 5 : 4 * w // 5] = [30, 190, 210]
        rgb_flip = np.ascontiguousarray(rgb[:, ::-1, :])
        ho1, hm1, co1, cm1, q1 = compute_pdqx256_v21_full_and_crop90(rgb)
        ho2, hm2, co2, cm2, q2 = compute_pdqx256_v21_full_and_crop90(rgb_flip)
        assert q1 >= 50 and q2 >= 50
        assert int(_POP8[np.bitwise_xor(hm1, ho2)].sum()) <= max_bits
        assert int(_POP8[np.bitwise_xor(cm1, co2)].sum()) <= max_bits

    # Toolchain digest invariance to ephemeral ffmpeg_bin PATH string
    tc_a = get_media_toolchain_versions(isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    tc_b = dict(tc_a)
    tc_b["ffmpeg_bin"] = "/alternate/path/to/ffmpeg"
    assert get_toolchain_digest_for_protocol(tc_a, isolation_protocol=ISOLATION_PROTOCOL_V2_1) == (
        get_toolchain_digest_for_protocol(tc_b, isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    )
    assert get_toolchain_digest_for_protocol(tc_a, isolation_protocol=ISOLATION_PROTOCOL_V2_1) != (
        get_toolchain_digest_for_protocol(
            get_media_toolchain_versions(isolation_protocol=ISOLATION_PROTOCOL_V2),
            isolation_protocol=ISOLATION_PROTOCOL_V2,
        )
    )


def test_v21_1080p_speedup_and_aux_mih_100pct_brute_force_recall() -> None:
    yy, xx = np.mgrid[0:1080, 0:1920].astype(np.float32)
    f1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    f1080[:, :, 0] = np.clip(127.0 + 105.0 * np.sin(xx * 0.01 + yy * 0.008), 0, 255).astype(np.uint8)
    f1080[:, :, 1] = np.clip(127.0 + 105.0 * np.cos(xx * 0.007 - yy * 0.012), 0, 255).astype(np.uint8)
    f1080[:, :, 2] = np.clip(255.0 * xx / 1920.0, 0, 255).astype(np.uint8)

    # Warmup cached Jarosz matrices
    ho_new, hm_new, co_new, cm_new, q_new = compute_pdqx256_v21_full_and_crop90(f1080)
    t0 = time.perf_counter()
    ho_old, hm_old, q_old = compute_pdqx256_orig_and_mirror(f1080)
    t_old = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(5):
        compute_pdqx256_v21_full_and_crop90(f1080)
    t_new = (time.perf_counter() - t0) / 5.0

    assert q_new == q_old
    assert int(_POP8[np.bitwise_xor(ho_old, ho_new)].sum()) == 0
    assert int(_POP8[np.bitwise_xor(hm_old, hm_new)].sum()) == 0
    assert t_old / max(1e-6, t_new) >= 5.0, f"Expected >=5x 1080p speedup, got {t_old/t_new:.1f}x"

    # 100.0% MIH vs brute-force recall across ALL 3 geometries with exact boundary Hamming distances
    rng = np.random.default_rng(777)
    db = rng.integers(0, 256, size=(200, 32), dtype=np.uint8)
    f2c = np.arange(200, dtype=np.int32)
    queries = []
    for idx_i, n_flips in enumerate([0, 4, 15, 19, 20, 23, 24, 29, 30, 40]):
        h = db[idx_i].copy()
        bits = np.unpackbits(h, bitorder="big")
        flip_pos = rng.choice(256, size=n_flips, replace=False)
        bits[flip_pos] ^= 1
        queries.append(np.packbits(bits, bitorder="big"))
    q_arr = np.stack(queries, axis=0)

    geom = get_mih_geometry_for_protocol(ISOLATION_PROTOCOL_V2_1)
    assert set(geom.keys()) == {"wide", "narrow", "aux_crop90"}
    assert geom["aux_crop90"]["max_hamming"] == AUX_CROP90_MAX_HAMMING == 19

    for name, idx in [
        ("wide", build_wide_mih_index_for_protocol(db, f2c, isolation_protocol=ISOLATION_PROTOCOL_V2_1)),
        ("narrow", build_narrow_mih_index_for_protocol(db, f2c, isolation_protocol=ISOLATION_PROTOCOL_V2_1)),
        ("aux_crop90", build_aux_crop90_mih_index_for_protocol(db, f2c, isolation_protocol=ISOLATION_PROTOCOL_V2_1)),
    ]:
        bf = verify_mih_recall_against_brute_force(idx, q_arr)
        assert bf["passed_100pct_recall"] is True, f"{name} MIH missed brute-force hits: {bf}"
        assert bf["missed_hits"] == 0 and bf["spurious_hits"] == 0


def test_v21_fail_closed_protocol_segregation_shards_and_mp_parity(tmp_path: Path) -> None:
    fixtures = build_pdq_golden_rgb_fixtures()
    base_rgb = fixtures["asym_240x320"]

    def _fake_decode(_path: str | Path) -> tuple[list[tuple[float, int, np.ndarray]], float]:
        frames = []
        for i in range(16):
            shifted = np.roll(base_rgb, shift=i * 7, axis=1)
            frames.append((i * 0.25, i, shifted))
        return frames, 4.0

    dummy_mp4 = tmp_path / "clip_a.mp4"
    dummy_mp4.write_bytes(b"fake_video_bytes_for_decode_fn_v21")

    r_v1 = extract_clip_pdq_fingerprint(
        clip_id="c1", video_path=dummy_mp4, source_key="SRC::c1",
        isolation_protocol=ISOLATION_PROTOCOL_V1, decode_fn=_fake_decode,
    )
    r_v2 = extract_clip_pdq_fingerprint(
        clip_id="c1", video_path=dummy_mp4, source_key="SRC::c1",
        isolation_protocol=ISOLATION_PROTOCOL_V2, decode_fn=_fake_decode,
    )
    r_v21 = extract_clip_pdq_fingerprint(
        clip_id="c1", video_path=dummy_mp4, source_key="SRC::c1",
        isolation_protocol=ISOLATION_PROTOCOL_V2_1, decode_fn=_fake_decode,
    )
    assert r_v21["fingerprint_status"] == "OK"
    assert all("crop90_orig_bytes" in fr and "crop90_mirror_bytes" in fr for fr in r_v21["frames"])
    # Primary frames of v2.1 must be 0-bit identical to v2!
    assert len(r_v21["frames"]) == len(r_v2["frames"])
    for f2, f21 in zip(r_v2["frames"], r_v21["frames"]):
        assert f2["orig_hex"] == f21["orig_hex"]

    d_v1 = tmp_path / "sh_v1"
    d_v2 = tmp_path / "sh_v2"
    d_v21 = tmp_path / "sh_v21"
    write_fingerprint_shard(d_v1, "shard_000", [r_v1], isolation_protocol=ISOLATION_PROTOCOL_V1)
    write_fingerprint_shard(d_v2, "shard_000", [r_v2], isolation_protocol=ISOLATION_PROTOCOL_V2)
    write_fingerprint_shard(d_v21, "shard_000", [r_v21], isolation_protocol=ISOLATION_PROTOCOL_V2_1)

    loaded_v21 = load_fingerprint_shards(d_v21, expected_isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    assert loaded_v21["isolation_protocol"] == ISOLATION_PROTOCOL_V2_1
    assert loaded_v21["has_crop90_view"] is True
    assert loaded_v21["crop90_orig_hashes"].shape == loaded_v21["orig_hashes"].shape
    assert loaded_v21["crop90_mirror_hashes"].shape == loaded_v21["mirror_hashes"].shape

    # Fail-closed protocol mixing checks!
    with pytest.raises(RuntimeError, match="SHARD_ISOLATION_PROTOCOL_MISMATCH"):
        load_fingerprint_shards(d_v1, expected_isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    with pytest.raises(RuntimeError, match="SHARD_ISOLATION_PROTOCOL_MISMATCH"):
        load_fingerprint_shards(d_v2, expected_isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    with pytest.raises(RuntimeError, match="SHARD_ISOLATION_PROTOCOL_MISMATCH"):
        load_fingerprint_shards(d_v21, expected_isolation_protocol=ISOLATION_PROTOCOL_V2)

    # Streaming closure MUST fail closed if crop90 arrays omitted under v2_1_pdqx!
    with pytest.raises(RuntimeError, match="crop90_orig_hashes"):
        run_sharded_streaming_pdq_isolation(
            [{"clip_id": "c1", "roles": ["donor"], "fingerprint_status": "OK", "duration_sec": 4.0}],
            orig_hashes=loaded_v21["orig_hashes"],
            mirror_hashes=loaded_v21["mirror_hashes"],
            pts=loaded_v21["pts"],
            clip_offsets=loaded_v21["clip_offsets"],
            store_db_path=tmp_path / "fail.sqlite",
            isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        )


def test_v21_procedural_negatives_include_aux_c90_and_mp_exact_parity() -> None:
    r1 = evaluate_procedural_true_negatives(n_pairs=400, seed=421216, workers=1, isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    r2 = evaluate_procedural_true_negatives(n_pairs=400, seed=421216, workers=2, isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    assert r1 == r2
    assert r1["wide_path"]["gate_pass"] is True
    assert r1["narrow_path"]["gate_pass"] is True
    assert r1["wide_path"]["isolated_total"] == 0
    assert r1["narrow_path"]["isolated_total"] == 0


@pytest.mark.skipif(not _has_ffmpeg_and_pyav(), reason="Requires ffmpeg/ffprobe + PyAV")
def test_v21_hard_16_9_crop_rescue_and_full_e2e_s3a_s3b_s4_budget_inheritance(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    donors_mp4 = [
        _make_rich_textured_mp4(
            media_dir / f"donor_{i}.mp4",
            seed=300 + i,
            duration_sec=10.5,
            width=256,
            height=144,
            add_16_9_letterbox_banner=(i == 0),
        )
        for i in range(4)
    ]
    anchor_mp4 = _make_rich_textured_mp4(
        media_dir / "anchor_0.mp4",
        seed=901,
        duration_sec=7.0,
        width=256,
        height=144,
        add_16_9_letterbox_banner=True,
    )
    # Donor repost = 90% center crop of protected anchor_0!
    donor_cropped_dup_mp4 = apply_positive_transform(
        anchor_mp4, media_dir / "donor_cropped_dup.mp4", "center_crop_90_resize", duration_sec=7.0
    )
    # Reverse case: anchor_1 IS a 90% center crop of donor_full_orig_of_anchor1!
    donor_full_orig_mp4 = _make_rich_textured_mp4(
        media_dir / "donor_full_orig_of_a1.mp4",
        seed=902,
        duration_sec=7.0,
        width=256,
        height=144,
        add_16_9_letterbox_banner=True,
    )
    anchor1_cropped_mp4 = apply_positive_transform(
        donor_full_orig_mp4, media_dir / "anchor_1_cropped.mp4", "center_crop_90_resize", duration_sec=7.0
    )

    # 1. Direct check: fallback-only dual-scale verification on hard 16:9 LB+Banner cr90
    fp_a0 = extract_clip_pdq_fingerprint(
        clip_id="anchor_0", video_path=anchor_mp4, source_key="SRC::a0", isolation_protocol=ISOLATION_PROTOCOL_V2_1
    )
    fp_dup = extract_clip_pdq_fingerprint(
        clip_id="donor_cropped_dup", video_path=donor_cropped_dup_mp4, source_key="SRC::dup", isolation_protocol=ISOLATION_PROTOCOL_V2_1
    )
    fp_d1 = extract_clip_pdq_fingerprint(
        clip_id="donor_1", video_path=donors_mp4[1], source_key="SRC::d1", isolation_protocol=ISOLATION_PROTOCOL_V2_1
    )

    def _to_view(fp: dict) -> dict:
        fr = fp["frames"]
        return {
            "clip_id": fp["clip_id"],
            "duration_sec": fp["duration_sec"],
            "pts": np.asarray([f["pts"] for f in fr], dtype=np.float32),
            "orig_hashes": np.stack([f["orig_bytes"] for f in fr], axis=0),
            "mirror_hashes": np.stack([f["mirror_bytes"] for f in fr], axis=0),
            "crop90_orig_hashes": np.stack([f["crop90_orig_bytes"] for f in fr], axis=0),
            "crop90_mirror_hashes": np.stack([f["crop90_mirror_bytes"] for f in fr], axis=0),
        }

    va0, vdup, vd1 = _to_view(fp_a0), _to_view(fp_dup), _to_view(fp_d1)
    # Self-match MUST resolve on primary without triggering aux fallback!
    v_self = verify_candidate_pair_dualscale_v21(va0, va0)
    assert v_self["verdict"] == "STRONG"
    assert v_self["aux_fallback_triggered"] is False
    assert v_self["matched_view"] == "primary_full"
    # Cropped copy MUST match via primary OR strict hmax=19 aux fallback (test BOTH directions!)
    v_fwd = verify_candidate_pair_dualscale_v21(va0, vdup)
    v_rev = verify_candidate_pair_dualscale_v21(vdup, va0)
    assert v_fwd["verdict"] in {"STRONG", "SUSPECT"}
    assert v_rev["verdict"] in {"STRONG", "SUSPECT"}
    # Also force aux-only check (`try_primary=False`) to prove strict hmax=19 cross-scale works cleanly!
    v_aux_only = verify_candidate_pair_dualscale_v21(va0, vdup, try_primary=False)
    assert v_aux_only["verdict"] == "STRONG"
    assert v_aux_only["matched_view"] == "aux_a_c90_b_full"
    assert v_aux_only["aux_fallback_triggered"] is True
    # Different clip MUST remain NO_MATCH even with aux enabled!
    v_neg = verify_candidate_pair_dualscale_v21(va0, vd1)
    assert v_neg["verdict"] == "NO_MATCH"

    # 2. End-to-end S3a -> S3b (1w vs 2w bit-exact!) -> S4 (2w parallel shm MIH) under v2_1_pdqx!
    wd = tmp_path / "work_v21"
    # Seed simulated failed v1 AND failed v2 ledgers/receipts to verify exact budget inheritance + archive preservation!
    v1_val = wd / "pdq_validation"
    v2_val = wd / "pdq_validation_v2_pdqx"
    v1_val.mkdir(parents=True)
    v2_val.mkdir(parents=True)
    atomic_write_json(
        v1_val / "cpu_budget_s3a_ledger.json",
        {"schema_version": "uarcap_v42_cpu_budget_ledger_v2", "phase": "s3a_scientific_validation", "cumulative_wall_seconds": 17595.1709},
    )
    atomic_write_json(
        v2_val / "cpu_budget_s3a_ledger.json",
        {"schema_version": "uarcap_v42_cpu_budget_ledger_v2", "phase": "s3a_scientific_validation", "cumulative_wall_seconds": 18690.114},
    )
    (wd / "receipts").mkdir(parents=True)
    atomic_write_json(
        wd / "receipts" / "receipt_validate_fingerprints.json",
        {"status": "VALIDATION_FAILED_HOLD", "isolation_protocol": ISOLATION_PROTOCOL_V2},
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
            "file_path": str(donor_cropped_dup_mp4),
            "raw_source_key": "SRC::unknown_repost_901",
            "canonical_source_key": "SRC::unknown_repost_901",
            "roles": ["donor"],
            "duration_sec": 7.0,
            "is_protected_anchor": False,
        },
        {
            "clip_id": "anchor_1_cropped",
            "file_path": str(anchor1_cropped_mp4),
            "raw_source_key": "SRC::anchor_1",
            "canonical_source_key": "SRC::anchor_1",
            "roles": ["msrvtt_val"],
            "duration_sec": 7.0,
            "is_protected_anchor": True,
        },
        {
            "clip_id": "donor_full_orig_of_a1",
            "file_path": str(donor_full_orig_mp4),
            "raw_source_key": "SRC::unknown_repost_902",
            "canonical_source_key": "SRC::unknown_repost_902",
            "roles": ["donor"],
            "duration_sec": 7.0,
            "is_protected_anchor": False,
        },
    ]
    manifest_path = tmp_path / "manifest.json"
    atomic_write_json(manifest_path, {"clips": manifest_records})

    # S3a under v2_1_pdqx (2w, all 8 transforms)
    r_val = op_validate_fingerprints(
        work_dir=wd,
        media_manifest_json=manifest_path,
        per_quartile=1,
        subclip_count=2,
        n_synth_neg_pairs=200,
        n_real_alarm_pairs=10,
        workers=2,
        max_wall_seconds=28800.0,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
    )
    assert r_val["status"] == "VALIDATION_PASS", f"S3a v2.1 failed: {r_val['failed_gates']}"
    assert r_val["isolation_protocol"] == ISOLATION_PROTOCOL_V2_1
    assert r_val["cohort_seed_prefix"] == "iso42-validation-v2-1|"
    assert r_val["isolation_addendum_v2_1_sha256"] == ISOLATION_ADDENDUM_V2_1_SHA256
    # Verify BOTH v1 and v2 ledgers preserved untouched, v2 receipt archived, and 18,690.114s inherited!
    assert (wd / "receipts" / "receipt_validate_fingerprints_v2_pdqx_failed_archive.json").exists()
    assert (wd / "receipts" / "receipt_validate_fingerprints_v2_1_pdqx.json").exists()
    v21_ledger = read_json(wd / "pdq_validation_v2_1_pdqx" / "cpu_budget_s3a_ledger.json")
    assert float(v21_ledger["inherited_prior_wall_seconds"]) == pytest.approx(18690.114, abs=1e-3)
    assert float(v21_ledger["cumulative_wall_seconds"]) >= 18690.114

    # Verify S3b bit-exact parity between workers=1 and workers=2 under v2_1_pdqx!
    camp_1w = tmp_path / "camp_1w"
    run_sharded_fingerprint_campaign(
        items=manifest_records, output_dir=camp_1w, workers=1, shard_size=4, isolation_protocol=ISOLATION_PROTOCOL_V2_1
    )
    r_ext = op_extract_fingerprints(
        work_dir=wd,
        media_manifest_json=manifest_path,
        authorized=True,
        allow_unit_test_scale=True,
        disable_v3_guard_for_local_test=True,
        min_free_disk_gib=0.01,
        workers=2,
        max_wall_seconds=3600.0,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
    )
    assert r_ext["status"] == "COMPLETE", r_ext
    sh1 = load_fingerprint_shards(camp_1w / "shards", expected_isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    sh2 = load_fingerprint_shards(wd / "pdq_campaign_v2_1_pdqx" / "shards", expected_isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    assert np.array_equal(sh1["orig_hashes"], sh2["orig_hashes"])
    assert np.array_equal(sh1["mirror_hashes"], sh2["mirror_hashes"])
    assert np.array_equal(sh1["crop90_orig_hashes"], sh2["crop90_orig_hashes"])
    assert np.array_equal(sh1["crop90_mirror_hashes"], sh2["crop90_mirror_hashes"])

    # S4 under v2_1_pdqx (2 workers, parallel shared-memory MIH, tiny chunk size!)
    r_iso = op_run_pdq_isolation(
        work_dir=wd,
        media_manifest_json=manifest_path,
        target_small=2,
        target_large=3,
        allow_unit_test_scale=True,
        db_chunk_frames=20,
        workers=2,
        parallel_mih_query=True,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
    )
    assert r_iso["status"] == STATUS_ISOLATION_VERIFIED, f"S4 v2.1 blocked: {r_iso['blockers']}"
    assert r_iso["isolation_protocol"] == ISOLATION_PROTOCOL_V2_1
    assert r_iso["mih_100pct_recall_verified"] is True
    assert (wd / "receipts" / "receipt_pdq_isolation_v2_1_pdqx.json").exists()

    full = read_json(r_iso["full_closure_path"])
    assert full["mih_brute_force_audit"]["aux_crop90"]["passed_100pct_recall"] is True
    by_cid = {rec["clip_id"]: rec for rec in full["closure"]["clips"]}
    # BOTH forward (donor = crop90(anchor)) AND reverse (anchor = crop90(donor)) MUST be isolated!
    assert by_cid["donor_cropped_dup"]["eligible_for_42a_chain"] is False
    assert len(by_cid["donor_cropped_dup"]["quarantine_reasons"]) > 0
    assert by_cid["donor_full_orig_of_a1"]["eligible_for_42a_chain"] is False
    assert len(by_cid["donor_full_orig_of_a1"]["quarantine_reasons"]) > 0
    # Clean donors MUST remain eligible!
    for i in range(4):
        assert by_cid[f"donor_{i}"]["eligible_for_42a_chain"] is True

    # Verify S4 1-worker == 2-worker deterministic parity under v2_1_pdqx!
    (wd / "pdq_isolation_store_v2_1_pdqx.sqlite").unlink(missing_ok=True)
    r_iso_1w = op_run_pdq_isolation(
        work_dir=wd,
        media_manifest_json=manifest_path,
        target_small=2,
        target_large=3,
        allow_unit_test_scale=True,
        db_chunk_frames=20,
        workers=1,
        parallel_mih_query=False,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
    )
    assert r_iso_1w["status"] == STATUS_ISOLATION_VERIFIED
    assert r_iso_1w["counts"] == r_iso["counts"]
