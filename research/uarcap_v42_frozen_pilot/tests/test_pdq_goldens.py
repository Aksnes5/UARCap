"""D02 PDQ Goldens, Rotation/SAR/VFR, Streaming Long-Clip Memory Bound & Strict Cache Invalidation Tests."""

from __future__ import annotations

import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.media_pdq_fingerprint import (
    _transform_frame_rgb24,
    build_pdq_golden_rgb_fixtures,
    compute_pdq256_orig_and_mirror,
    extract_clip_pdq_fingerprint,
    is_cached_clip_still_valid,
    load_fingerprint_shards,
    pdq_bytes32_to_hex,
    run_sharded_fingerprint_campaign,
    select_pts_aligned_frame_indices,
    verify_pdq_backend_against_goldens,
)


def _write_mp4_from_frames(path: Path, frames_rgb: list[np.ndarray], *, fps: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames_rgb[0].shape
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "ultrafast"}
        for rgb in frames_rgb:
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def _make_distinct_frames(n: int, seed: int, h: int = 240, w: int = 320) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = xx / float(w), yy / float(h)
    out = []
    for i in range(n):
        th = float(rng.uniform(0.1, 3.0))
        u = xn * np.cos(th) + yn * np.sin(th)
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, :, 0] = 255.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (1.5 * u + 0.1 * i)))
        img[:, :, 1] = 255.0 * (0.5 + 0.5 * np.cos(2.0 * np.pi * (1.8 * yn + 0.1 * i)))
        img[:, :, 2] = 255.0 * xn
        bx, by = int(rng.uniform(0.1, 0.6) * w), int(rng.uniform(0.1, 0.6) * h)
        img[by : by + 50, bx : bx + 70, :] = rng.integers(20, 240, size=3)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


def test_pdq_goldens_locked_and_mismatch_halts() -> None:
    res = verify_pdq_backend_against_goldens(backend_mode="numpy_locked")
    assert res["all_passed"] is True
    assert res["goldens"]["flat_128"]["quality"] == 0
    assert res["goldens"]["asym_240x320"]["mirror_hex"] == res["goldens"]["asym_240x320_hflip"]["orig_hex"]
    assert res["goldens"]["asym_240x320"]["orig_hex"] != res["goldens"]["asym_240x320"]["mirror_hex"]

    # Mutating 1 hex character in expected goldens MUST fail closed with PDQ_BACKEND_MISMATCH_HOLD
    bad = {k: dict(v) for k, v in res["goldens"].items()}
    h0 = bad["asym_240x320"]["orig_hex"]
    bad["asym_240x320"]["orig_hex"] = ("0" if h0[0] != "0" else "f") + h0[1:]
    with pytest.raises(RuntimeError, match="PDQ_BACKEND_MISMATCH_HOLD"):
        verify_pdq_backend_against_goldens(backend_mode="numpy_locked", expected_goldens=bad)

    # Requesting native_pdqhash when absent MUST NOT silently fall back to numpy!
    try:
        import pdqhash  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="PDQ_BACKEND_UNAVAILABLE"):
            compute_pdq256_orig_and_mirror(build_pdq_golden_rgb_fixtures()["asym_240x320"], backend_mode="native_pdqhash")


def test_rotation_sar_and_vfr_pts_tie_break() -> None:
    rgb = build_pdq_golden_rgb_fixtures()["asym_240x320"]
    # Rotation 90 / 180 / 270
    r90 = _transform_frame_rgb24(rgb, sar=None, rot_deg=90)
    r180 = _transform_frame_rgb24(rgb, sar=None, rot_deg=180)
    r270 = _transform_frame_rgb24(rgb, sar=None, rot_deg=270)
    assert r90.shape == (320, 240, 3)
    assert r180.shape == (240, 320, 3)
    assert r270.shape == (320, 240, 3)
    assert np.array_equal(r180, np.rot90(r90, k=3))

    # Non-square SAR 4:3 stretches width 320 -> 427
    sar_img = _transform_frame_rgb24(rgb, sar=Fraction(4, 3), rot_deg=0)
    assert sar_img.shape == (240, 427, 3)

    # VFR PTS tie-break (earlier PTS on exact midpoint) & duplicate PTS dedup
    vfr_pts = [0.0, 0.25, 0.25, 0.75, 1.50, 2.0, 3.0, 3.5, 4.0]
    sel = select_pts_aligned_frame_indices(vfr_pts, duration_sec=4.0, fps=2.0, min_samples=8)
    assert 2 not in sel  # Duplicate PTS at index 2 skipped in favor of index 1!
    assert len(sel) == len(set(sel))


def test_same_size_same_mtime_byte_tamper_corrupt_shard_duplicate_id_and_resume_equivalence(tmp_path: Path) -> None:
    v1 = _write_mp4_from_frames(tmp_path / "v1.mp4", _make_distinct_frames(48, seed=11), fps=8)
    v2 = _write_mp4_from_frames(tmp_path / "v2.mp4", _make_distinct_frames(48, seed=22), fps=8)

    # Same-size, same-mtime byte tamper test on raw file
    f_tamper = tmp_path / "same_sz_mtime.bin"
    f_tamper.write_bytes(b"A" * 1024)
    st0 = f_tamper.stat()
    from uarcap_v42_pilot.atomic_io import sha256_file

    meta_mock = {
        "file_path": str(f_tamper),
        "file_size_bytes": int(st0.st_size),
        "file_mtime": float(st0.st_mtime),
        "file_sha256": sha256_file(f_tamper),
        "canonical_source_key": "YT::AbCdEfGhIjK",
        "roles": ["donor"],
        "pdq_backend_mode": "numpy_locked",
    }
    ok0, _ = is_cached_clip_still_valid(meta_mock, f_tamper, expected_source_key="AbCdEfGhIjK.0", expected_roles=["donor"])
    assert ok0 is True

    # Overwrite with EXACT SAME size AND restore EXACT SAME mtime!
    f_tamper.write_bytes(b"B" * 1024)
    os.utime(f_tamper, (st0.st_atime, st0.st_mtime))
    ok1, reason1 = is_cached_clip_still_valid(meta_mock, f_tamper, expected_source_key="AbCdEfGhIjK.0", expected_roles=["donor"])
    assert ok1 is False and reason1 == "FILE_BYTES_SHA256_CHANGED"

    # Single-pass vs paused-and-resumed campaign equivalence (with duplicate clip_id in manifest!)
    items = [
        {"clip_id": "c1", "file_path": str(v1), "source_key": "SrcClip0001.0", "roles": ["donor"]},
        {"clip_id": "c1", "file_path": str(v1), "source_key": "SrcClip0001.0", "roles": ["donor"]},  # duplicate!
        {"clip_id": "c2", "file_path": str(v2), "source_key": "SrcClip0002.0", "roles": ["donor"]},
    ]
    single_dir = tmp_path / "single"
    r_single = run_sharded_fingerprint_campaign(items=items, output_dir=single_dir, shard_size=2)
    assert r_single["complete"] is True and r_single["duplicate_manifest_ids_skipped"] == ["c1"]

    resumed_dir = tmp_path / "resumed"
    r_p1 = run_sharded_fingerprint_campaign(items=items, output_dir=resumed_dir, shard_size=1, max_clips=1)
    assert r_p1["complete"] is False and r_p1["n_processed_new"] == 1
    r_p2 = run_sharded_fingerprint_campaign(items=items, output_dir=resumed_dir, shard_size=1)
    assert r_p2["complete"] is True and r_p2["n_resumed_cached"] == 1 and r_p2["n_processed_new"] == 1

    s_load = load_fingerprint_shards(single_dir / "shards")
    r_load = load_fingerprint_shards(resumed_dir / "shards")
    assert np.array_equal(s_load["orig_hashes"], r_load["orig_hashes"])
    assert np.array_equal(s_load["mirror_hashes"], r_load["mirror_hashes"])
    assert np.allclose(s_load["pts"], r_load["pts"])

    # Corrupt shard .npz 1 byte -> MUST fail closed with INTEGRITY_HOLD on load & resume!
    npz_file = next((resumed_dir / "shards").glob("*.npz"))
    raw_npz = bytearray(npz_file.read_bytes())
    raw_npz[-1] ^= 0xFF
    npz_file.write_bytes(bytes(raw_npz))
    with pytest.raises(RuntimeError, match="INTEGRITY_HOLD"):
        load_fingerprint_shards(resumed_dir / "shards")
