"""Real Meta PDQ256 Media Fingerprinting, PTS-Aligned CPU Decoding, Sharded Storage & 1024-Clip Benchmark.

Strictly implements `SOURCE_ISOLATION_PROTOCOL_ADDENDUM.json` (commit 9d583c91f669c0e80c4b7883c630a4bcbd4dbc35):
- Exact full-file byte-stream SHA256.
- Real Meta ThreatExchange PDQ256 (exact `pdqhashing.cpp` + `downscaling.cpp` Rec.601 luma,
  2-pass Jarosz box filter, 64x64 center decimation, exact 64x64 image-domain quality metric,
  64x64->16x16 Type-II DCT, exact `dct16OriginalToFlipY` horizontal mirror, Torben lower median,
  big-endian 32-byte/64-hex output; auto-uses native `pdqhash` if installed and records exact version).
  NEVER substitutes dHash or any non-PDQ algorithm!
- Exact PTS-aligned sampling: `n = max(8, ceil(2*D))`, target times `(j + 0.5)*D/n`, nearest real frame
  (tie-break earlier PTS, dedup duplicate PTS), keep `quality >= 50`; if `< 6` valid frames or `< 3`
  distinct orig hashes, resample ONCE at 8 Hz and merge; if still insufficient -> `UNCHECKED`.
- Compact sharded `.npz` + `.meta.json` storage with atomic writes, resume, and file-change invalidation.
- 1024-clip duration-quartile benchmark (`SHA256('iso42|' + clip_id)`, 256/quartile) with reusable shards.
- 60-second read-only old-V3 heartbeat & disk watcher (backs off fingerprint campaign; NEVER touches V3).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

import numpy as np

from .atomic_io import atomic_write_json, read_json, sha256_file, sha256_json, sha256_text, utc_now_iso

PDQ_ALGORITHM_VERSION = "meta_threatexchange_pdq256_v1"
MIN_HASHABLE_DIM = 5
PDQ_MIN_QUALITY = 50
PDQ_MIN_VALID_FRAMES = 6
PDQ_MIN_DISTINCT_ORIG_HASHES = 3
PDQ_BASE_FPS = 2.0
PDQ_MIN_SAMPLES = 8
PDQ_RESAMPLE_HZ = 8.0

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_VIDEOUFO_CLIP_RE = re.compile(r"^([A-Za-z0-9_-]{11})\.(\d+)$")

# Precompute exact Meta ThreatExchange 16x64 DCT matrix (pdqhashing.cpp lines 38-52)
def _build_meta_dct_matrix_64() -> np.ndarray:
    num_rows, num_cols = 16, 64
    scale = math.sqrt(2.0 / float(num_cols))
    i = np.arange(num_rows, dtype=np.float64)[:, None]
    j = np.arange(num_cols, dtype=np.float64)[None, :]
    mat = scale * np.cos((math.pi / (2.0 * num_cols)) * (i + 1.0) * (2.0 * j + 1.0))
    return mat.astype(np.float32)


_META_DCT_64_TO_16 = _build_meta_dct_matrix_64()
_FLIP_Y_SIGNS = np.where((np.arange(16) & 1) == 1, 1.0, -1.0).astype(np.float32)[None, :]


# ---------------------------------------------------------------------------
# 1. Exact Source URL / Platform Canonicalization (Preserving Case!)
# ---------------------------------------------------------------------------

def canonicalize_media_source_identity(raw_key: str | None) -> dict[str, Any]:
    """Canonicalize platform domain and video ID per Codex `fingerprint.identity`.

    - Preserves original video ID case (critical for YouTube 11-char base64url IDs!).
    - Strips clip suffixes (`.0`) and URL timestamp parameters (`t`, `start`, `end`, `time_continue`).
    - Reversible mapping (`raw_key` -> `canonical_source_key`).
    - Unknown/malformed -> `canonical_source_key = None`, `is_known = False`, `state = "UNKNOWN_SOURCE"`.
    """
    if raw_key is None:
        return {"raw_key": None, "canonical_source_key": None, "is_known": False, "state": "UNKNOWN_SOURCE"}
    s = str(raw_key).strip()
    if not s or s.lower() in {"unknown", "none", "null", "nan", "missing", "unk"}:
        return {"raw_key": s, "canonical_source_key": None, "is_known": False, "state": "UNKNOWN_SOURCE"}

    work = s
    if work.startswith("CLUSTER::"):
        work = work[len("CLUSTER::") :]
    if work.startswith("UNKNOWN::") or work.startswith("UNK::"):
        return {"raw_key": s, "canonical_source_key": None, "is_known": False, "state": "UNKNOWN_SOURCE"}

    # Already canonicalized YT::<11>
    if work.startswith("YT::"):
        yt = work[4:].strip()
        if _YT_ID_RE.match(yt):
            return {"raw_key": s, "canonical_source_key": f"YT::{yt}", "is_known": True, "state": "KNOWN"}
        return {"raw_key": s, "canonical_source_key": None, "is_known": False, "state": "UNKNOWN_SOURCE"}

    # VideoUFO clip_id `<yt11>.<idx>`
    m_clip = _VIDEOUFO_CLIP_RE.match(work)
    if m_clip:
        return {"raw_key": s, "canonical_source_key": f"YT::{m_clip.group(1)}", "is_known": True, "state": "KNOWN"}

    # Raw 11-char YouTube ID
    if _YT_ID_RE.match(work):
        return {"raw_key": s, "canonical_source_key": f"YT::{work}", "is_known": True, "state": "KNOWN"}

    # URL parsing (YouTube or generic platform, stripping time query params)
    if "://" in work or "youtube.com" in work.lower() or "youtu.be" in work.lower():
        url_str = work if "://" in work else f"https://{work}"
        parsed = urlparse(url_str)
        host = (parsed.netloc or "").lower().removeprefix("www.").removeprefix("m.")
        qs = parse_qs(parsed.query)
        if host in {"youtube.com", "youtube-nocookie.com"}:
            if "v" in qs and qs["v"] and _YT_ID_RE.match(qs["v"][0]):
                return {"raw_key": s, "canonical_source_key": f"YT::{qs['v'][0]}", "is_known": True, "state": "KNOWN"}
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in {"embed", "shorts", "v", "live"} and _YT_ID_RE.match(parts[1]):
                return {"raw_key": s, "canonical_source_key": f"YT::{parts[1]}", "is_known": True, "state": "KNOWN"}
        if host == "youtu.be":
            parts = [p for p in parsed.path.split("/") if p]
            if parts and _YT_ID_RE.match(parts[0]):
                return {"raw_key": s, "canonical_source_key": f"YT::{parts[0]}", "is_known": True, "state": "KNOWN"}
        # Generic URL: strip timestamp params & fragment, preserve path case
        keep_params = sorted(
            (k, v[0]) for k, v in qs.items() if k.lower() not in {"t", "start", "end", "time_continue", "feature", "si"} and v
        )
        q_suffix = ("?" + "&".join(f"{k}={v}" for k, v in keep_params)) if keep_params else ""
        if host:
            return {
                "raw_key": s,
                "canonical_source_key": f"URL::{host}{parsed.path}{q_suffix}",
                "is_known": True,
                "state": "KNOWN",
            }

    if work.startswith("SRC::"):
        body = work[5:].strip()
        if not body or body.lower() in {"unknown", "none", "null"}:
            return {"raw_key": s, "canonical_source_key": None, "is_known": False, "state": "UNKNOWN_SOURCE"}
        return {"raw_key": s, "canonical_source_key": f"SRC::{body}", "is_known": True, "state": "KNOWN"}

    return {"raw_key": s, "canonical_source_key": f"SRC::{work}", "is_known": True, "state": "KNOWN"}


# ---------------------------------------------------------------------------
# 2. Exact Meta ThreatExchange PDQ256 Implementation (Bit-Faithful!)
# ---------------------------------------------------------------------------

def _compute_jarosz_window(old_dim: int, new_dim: int) -> int:
    """Exact `computeJaroszFilterWindowSize` from Meta `downscaling.cpp:265`."""
    return (int(old_dim) + 2 * int(new_dim) - 1) // (2 * int(new_dim))


def _box_1d_along_axis(arr: np.ndarray, window_size: int, axis: int) -> np.ndarray:
    """Exact 4-phase truncated-window 1D box filter matching Meta `downscaling.cpp` `box1DFloat`."""
    w = int(window_size)
    if w <= 1:
        return arr.copy()
    n = arr.shape[axis]
    half_l = (w - 1) // 2
    half_r = w // 2
    # Pad with one zero slice at start for exact prefix sums
    pad_shape = list(arr.shape)
    pad_shape[axis] = 1
    zero_pad = np.zeros(pad_shape, dtype=np.float64)
    cs = np.concatenate([zero_pad, np.cumsum(arr.astype(np.float64), axis=axis)], axis=axis)

    idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(0, idx - half_l)
    hi = np.minimum(n, idx + half_r + 1)
    counts = (hi - lo).astype(np.float64)

    if axis == 1:
        out = (cs[:, hi] - cs[:, lo]) / counts[None, :]
    else:
        out = (cs[hi, :] - cs[lo, :]) / counts[:, None]
    return out.astype(np.float32)


def _jarosz_downsample_64x64(luma: np.ndarray) -> np.ndarray:
    """Exact 2-pass Jarosz tent filter + center decimation to 64x64 (`downscaling.cpp`)."""
    num_rows, num_cols = int(luma.shape[0]), int(luma.shape[1])
    if num_rows == 64 and num_cols == 64:
        return np.ascontiguousarray(luma, dtype=np.float32)

    w_rows = _compute_jarosz_window(num_cols, 64)
    w_cols = _compute_jarosz_window(num_rows, 64)
    buf = np.ascontiguousarray(luma, dtype=np.float32)
    for _ in range(2):  # PDQ_NUM_JAROSZ_XY_PASSES = 2
        buf = _box_1d_along_axis(buf, w_rows, axis=1)
        buf = _box_1d_along_axis(buf, w_cols, axis=0)

    # Exact target-center decimation (`decimateFloat`, downscaling.cpp:146-152)
    ri = ((np.arange(64, dtype=np.float64) + 0.5) * num_rows / 64.0).astype(np.int64)
    ci = ((np.arange(64, dtype=np.float64) + 0.5) * num_cols / 64.0).astype(np.int64)
    ri = np.clip(ri, 0, num_rows - 1)
    ci = np.clip(ci, 0, num_cols - 1)
    return np.ascontiguousarray(buf[np.ix_(ri, ci)], dtype=np.float32)


def _pdq_image_domain_quality_metric(buf64: np.ndarray) -> int:
    """Exact `pdqImageDomainQualityMetric` from Meta `pdqhashing.cpp:314-341`."""
    # C++ `(int)(((u - v) * 100) / 255)` truncates toward zero!
    dv = np.trunc(((buf64[:-1, :] - buf64[1:, :]) * 100.0) / 255.0).astype(np.int64)
    dh = np.trunc(((buf64[:, :-1] - buf64[:, 1:]) * 100.0) / 255.0).astype(np.int64)
    grad_sum = int(np.sum(np.abs(dv)) + np.sum(np.abs(dh)))
    quality = grad_sum // 90
    return int(min(100, quality))


def _dct16_to_pdq_bytes32_be(dct16: np.ndarray) -> np.ndarray:
    """Pack 16x16 DCT coefficients (> Torben lower median) into 32-byte big-endian PDQ256 array.

    Bit order matches Meta `Hash256::format()` big-endian hex string:
    bit index `k = i*16 + j` (`0..255`), where `k=255` is the MSB of byte 0 and `k=0` is LSB of byte 31,
    so standard big-endian bit slicing matches `pdqhash` & Meta `Hash256` hex strings verbatim!
    """
    flat = np.asarray(dct16, dtype=np.float32).reshape(256)
    # Exact Torben median on even N=256 returns the lower median (128th smallest = index 127)
    median = float(np.partition(flat, 127)[127])
    bits_lsb_first = (flat > median).astype(np.uint8)  # bit k at index k
    # Reverse so bit 255 is index 0 (MSB of byte 0), matching Hash256::format() big-endian hex!
    bits_be = bits_lsb_first[::-1]
    return np.packbits(bits_be, bitorder="big")


def pdq_bytes32_to_hex(arr: np.ndarray) -> str:
    return bytes(np.asarray(arr, dtype=np.uint8).reshape(32)).hex()


def pdq_hex_to_bytes32(hex_str: str) -> np.ndarray:
    b = bytes.fromhex(str(hex_str).strip())
    if len(b) != 32:
        raise ValueError(f"Expected 32-byte (64-hex) PDQ256 hash, got {len(b)} bytes")
    return np.frombuffer(b, dtype=np.uint8).copy()


def _detect_native_pdqhash() -> tuple[Any | None, str]:
    try:
        import pdqhash  # type: ignore

        ver = getattr(pdqhash, "__version__", "installed")
        return pdqhash, f"native_pdqhash:{ver}"
    except ImportError:
        return None, f"{PDQ_ALGORITHM_VERSION}:numpy_exact_meta_cpp_port"


_NATIVE_PDQ, PDQ_BACKEND_TAG = _detect_native_pdqhash()


def compute_pdq256_orig_and_mirror(
    rgb24: np.ndarray,
    *,
    force_numpy_impl: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact Meta PDQ256 `(orig_bytes32, mirror_bytes32, quality_int)` from an `[H, W, 3]` RGB24 uint8 frame."""
    img = np.asarray(rgb24)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB24 [H, W, 3] frame, got shape {img.shape}")
    h, w = int(img.shape[0]), int(img.shape[1])
    if h < MIN_HASHABLE_DIM or w < MIN_HASHABLE_DIM:
        z = np.zeros(32, dtype=np.uint8)
        return z, z.copy(), 0

    if _NATIVE_PDQ is not None and not force_numpy_impl:
        hashes, quality = _NATIVE_PDQ.compute_dihedral(np.ascontiguousarray(img, dtype=np.uint8))
        # pdqhash.compute_dihedral returns (orig, rot90, rot180, rot270, flipx, flipy, flip+1, flip-1)
        orig_bits = np.asarray(hashes[0], dtype=np.uint8).reshape(256)
        flipy_bits = np.asarray(hashes[5], dtype=np.uint8).reshape(256)
        return np.packbits(orig_bits, bitorder="big"), np.packbits(flipy_bits, bitorder="big"), int(quality)

    img_f = img.astype(np.float32)
    luma = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
    buf64 = _jarosz_downsample_64x64(luma)
    quality = _pdq_image_domain_quality_metric(buf64)
    dct16_orig = (_META_DCT_64_TO_16 @ buf64) @ _META_DCT_64_TO_16.T
    dct16_flipy = dct16_orig * _FLIP_Y_SIGNS  # Exact horizontal mirror (`dct16OriginalToFlipY`)
    return _dct16_to_pdq_bytes32_be(dct16_orig), _dct16_to_pdq_bytes32_be(dct16_flipy), int(quality)


# ---------------------------------------------------------------------------
# 3. Exact PTS-Aligned Video Decoding & Low-Quality 8 Hz Resampling
# ---------------------------------------------------------------------------

def get_media_toolchain_versions() -> dict[str, Any]:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffmpeg_ver = "missing"
    if ffmpeg_bin:
        try:
            out = subprocess.check_output([ffmpeg_bin, "-version"], text=True, stderr=subprocess.STDOUT, timeout=5)
            ffmpeg_ver = out.splitlines()[0].strip() if out else "unknown"
        except Exception:
            ffmpeg_ver = "error"
    av_ver = "missing"
    try:
        import av  # type: ignore

        av_ver = getattr(av, "__version__", "installed")
    except ImportError:
        pass
    return {
        "pdq_backend": PDQ_BACKEND_TAG,
        "pdq_algorithm_version": PDQ_ALGORITHM_VERSION,
        "ffmpeg_bin": ffmpeg_bin,
        "ffmpeg_version": ffmpeg_ver,
        "pyav_version": av_ver,
        "decode_threads": 1,
        "hwaccel": "disabled_cpu_only",
    }


def select_pts_aligned_frame_indices(
    frame_pts_list: Sequence[float],
    duration_sec: float,
    *,
    fps: float = PDQ_BASE_FPS,
    min_samples: int = PDQ_MIN_SAMPLES,
) -> list[int]:
    """Exact Codex `fingerprint.decode` sampling rule.

    - Assumes `frame_pts_list` is sorted ascending (deduplicates duplicate PTS, keeping earliest index).
    - `n = max(min_samples, ceil(fps * D))`, targets `(j + 0.5) * D / n` relative to `t0 = frame_pts_list[0]`.
    - Picks nearest real frame index (tie-break earlier PTS; deduplicates repeated selections).
    """
    if not frame_pts_list or duration_sec <= 0.0 or not math.isfinite(duration_sec):
        return []
    # Deduplicate identical PTS keeping earliest frame
    dedup_indices: list[int] = []
    dedup_pts: list[float] = []
    seen_pts: set[float] = set()
    for idx, pts in enumerate(frame_pts_list):
        pf = round(float(pts), 6)
        if pf not in seen_pts:
            seen_pts.add(pf)
            dedup_indices.append(idx)
            dedup_pts.append(float(pts))
    if not dedup_pts:
        return []

    pts_arr = np.asarray(dedup_pts, dtype=np.float64)
    t0 = float(pts_arr[0])
    n = max(int(min_samples), int(math.ceil(float(fps) * float(duration_sec))))
    selected: list[int] = []
    seen_sel: set[int] = set()
    for j in range(n):
        target = t0 + ((j + 0.5) * float(duration_sec)) / float(n)
        pos = int(np.searchsorted(pts_arr, target, side="left"))
        if pos == 0:
            best_local = 0
        elif pos >= pts_arr.size:
            best_local = pts_arr.size - 1
        else:
            d_left = abs(target - pts_arr[pos - 1])
            d_right = abs(pts_arr[pos] - target)
            # Tie-break: earlier PTS (`<=`)
            best_local = (pos - 1) if d_left <= d_right else pos
        real_idx = dedup_indices[best_local]
        if real_idx not in seen_sel:
            seen_sel.add(real_idx)
            selected.append(real_idx)
    return selected


def decode_video_frames_with_pts_pyav(video_path: str | Path) -> tuple[list[tuple[float, int, np.ndarray]], float]:
    """Single-threaded CPU decode via PyAV, applying display rotation, SAR, and RGB24 conversion."""
    import av  # type: ignore

    frames_out: list[tuple[float, int, np.ndarray]] = []
    with av.open(str(video_path)) as container:
        vstreams = [s for s in container.streams if s.type == "video"]
        if not vstreams:
            raise RuntimeError("No video stream found")
        stream = vstreams[0]
        stream.thread_type = "NONE"
        stream.thread_count = 1
        tb = float(stream.time_base) if stream.time_base else (1.0 / 30.0)
        avg_fps = float(stream.average_rate) if stream.average_rate else 30.0
        default_dur = 1.0 / max(1.0, avg_fps)

        # Check rotation metadata if present
        rot = 0
        try:
            rot_meta = stream.metadata.get("rotate")
            if rot_meta is not None:
                rot = int(rot_meta) % 360
        except Exception:
            rot = 0

        sar = stream.sample_aspect_ratio
        last_end_pts = 0.0
        for f_idx, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise RuntimeError(f"Missing PTS on frame {f_idx}")
            pts_sec = float(frame.pts) * tb
            fdur = (float(frame.duration) * tb) if (frame.duration is not None and frame.duration > 0) else default_dur
            last_end_pts = max(last_end_pts, pts_sec + fdur)
            rgb = frame.to_ndarray(format="rgb24")
            # Apply SAR if non-square pixel aspect ratio
            if sar is not None and sar.numerator and sar.denominator and sar.numerator != sar.denominator:
                from PIL import Image

                new_w = max(MIN_HASHABLE_DIM, int(round(rgb.shape[1] * (sar.numerator / sar.denominator))))
                rgb = np.asarray(Image.fromarray(rgb).resize((new_w, rgb.shape[0]), Image.BILINEAR), dtype=np.uint8)
            if rot == 90:
                rgb = np.rot90(rgb, k=3)
            elif rot == 180:
                rgb = np.rot90(rgb, k=2)
            elif rot == 270:
                rgb = np.rot90(rgb, k=1)
            frames_out.append((pts_sec, f_idx, np.ascontiguousarray(rgb, dtype=np.uint8)))

    if not frames_out:
        raise RuntimeError("Decoded 0 video frames")
    frames_out.sort(key=lambda x: (x[0], x[1]))
    duration_sec = max(0.0, last_end_pts - frames_out[0][0])
    if duration_sec <= 0.0:
        raise RuntimeError(f"Invalid non-positive duration {duration_sec}")
    return frames_out, float(duration_sec)


def extract_clip_pdq_fingerprint(
    *,
    clip_id: str,
    video_path: str | Path,
    source_key: str | None = None,
    decode_fn: Callable[[str | Path], tuple[list[tuple[float, int, np.ndarray]], float]] | None = None,
) -> dict[str, Any]:
    """Extract full-file SHA256 + PTS-aligned PDQ256 (orig + mirror + quality) with 8 Hz low-quality resample rule."""
    vp = Path(video_path)
    src_info = canonicalize_media_source_identity(source_key if source_key is not None else clip_id)
    if not vp.exists() or not vp.is_file():
        return {
            "clip_id": str(clip_id),
            "canonical_source_key": src_info["canonical_source_key"],
            "raw_source_key": src_info["raw_key"],
            "file_path": str(vp),
            "exists": False,
            "file_size_bytes": 0,
            "file_mtime": 0.0,
            "file_sha256": None,
            "duration_sec": 0.0,
            "decode_status": "MISSING_FILE",
            "fingerprint_status": "UNCHECKED",
            "resampled_8hz": False,
            "n_sampled_total": 0,
            "n_valid_frames": 0,
            "n_distinct_orig_hashes": 0,
            "frames": [],
        }

    st = vp.stat()
    file_sha = sha256_file(vp)
    dec = decode_fn or decode_video_frames_with_pts_pyav
    try:
        all_frames, duration_sec = dec(vp)
    except Exception as exc:
        return {
            "clip_id": str(clip_id),
            "canonical_source_key": src_info["canonical_source_key"],
            "raw_source_key": src_info["raw_key"],
            "file_path": str(vp),
            "exists": True,
            "file_size_bytes": int(st.st_size),
            "file_mtime": float(st.st_mtime),
            "file_sha256": file_sha,
            "duration_sec": 0.0,
            "decode_status": f"DECODE_ERROR:{exc}",
            "fingerprint_status": "UNCHECKED",
            "resampled_8hz": False,
            "n_sampled_total": 0,
            "n_valid_frames": 0,
            "n_distinct_orig_hashes": 0,
            "frames": [],
        }

    pts_list = [f[0] for f in all_frames]
    sel_2hz = select_pts_aligned_frame_indices(pts_list, duration_sec, fps=PDQ_BASE_FPS, min_samples=PDQ_MIN_SAMPLES)

    computed_by_idx: dict[int, dict[str, Any]] = {}

    def _compute_indices(indices: Sequence[int]) -> None:
        for idx in indices:
            if idx in computed_by_idx:
                continue
            pts_val, frame_num, rgb = all_frames[idx]
            h_orig, h_mir, qual = compute_pdq256_orig_and_mirror(rgb)
            computed_by_idx[idx] = {
                "pts": float(pts_val),
                "frame_idx": int(frame_num),
                "orig_bytes": h_orig,
                "mirror_bytes": h_mir,
                "orig_hex": pdq_bytes32_to_hex(h_orig),
                "quality": int(qual),
            }

    _compute_indices(sel_2hz)
    valid = [v for v in computed_by_idx.values() if v["quality"] >= PDQ_MIN_QUALITY]
    distinct_orig = {v["orig_hex"] for v in valid}

    resampled_8hz = False
    if len(valid) < PDQ_MIN_VALID_FRAMES or len(distinct_orig) < PDQ_MIN_DISTINCT_ORIG_HASHES:
        resampled_8hz = True
        sel_8hz = select_pts_aligned_frame_indices(pts_list, duration_sec, fps=PDQ_RESAMPLE_HZ, min_samples=PDQ_MIN_SAMPLES)
        _compute_indices(sel_8hz)
        valid = [v for v in computed_by_idx.values() if v["quality"] >= PDQ_MIN_QUALITY]
        distinct_orig = {v["orig_hex"] for v in valid}

    valid.sort(key=lambda r: (r["pts"], r["frame_idx"]))
    passed = (len(valid) >= PDQ_MIN_VALID_FRAMES) and (len(distinct_orig) >= PDQ_MIN_DISTINCT_ORIG_HASHES)
    fp_status = "OK" if passed else "UNCHECKED"

    return {
        "clip_id": str(clip_id),
        "canonical_source_key": src_info["canonical_source_key"],
        "raw_source_key": src_info["raw_key"],
        "file_path": str(vp),
        "exists": True,
        "file_size_bytes": int(st.st_size),
        "file_mtime": float(st.st_mtime),
        "file_sha256": file_sha,
        "duration_sec": float(duration_sec),
        "decode_status": "OK",
        "fingerprint_status": fp_status,
        "resampled_8hz": resampled_8hz,
        "n_sampled_total": len(computed_by_idx),
        "n_valid_frames": len(valid),
        "n_distinct_orig_hashes": len(distinct_orig),
        "frames": valid,
        "fingerprint_digest": sha256_json([(v["pts"], v["orig_hex"], v["quality"]) for v in valid]),
    }


# ---------------------------------------------------------------------------
# 4. Compact Sharded Storage with Resume & File-Change Invalidation
# ---------------------------------------------------------------------------

def write_fingerprint_shard(
    shard_dir: str | Path,
    shard_name: str,
    clip_records: Sequence[Mapping[str, Any]],
    *,
    toolchain: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write compact binary `.npz` + `.meta.json` atomically (~65 bytes/frame)."""
    sd = Path(shard_dir)
    sd.mkdir(parents=True, exist_ok=True)
    tc = dict(toolchain or get_media_toolchain_versions())

    orig_list: list[np.ndarray] = []
    mir_list: list[np.ndarray] = []
    pts_list: list[float] = []
    fidx_list: list[int] = []
    qual_list: list[int] = []
    offsets: list[int] = [0]
    meta_clips: list[dict[str, Any]] = []

    for rec in clip_records:
        frames = rec.get("frames", [])
        for fr in frames:
            orig_list.append(np.asarray(fr["orig_bytes"], dtype=np.uint8).reshape(32))
            mir_list.append(np.asarray(fr["mirror_bytes"], dtype=np.uint8).reshape(32))
            pts_list.append(float(fr["pts"]))
            fidx_list.append(int(fr["frame_idx"]))
            qual_list.append(int(fr["quality"]))
        offsets.append(len(orig_list))
        meta_clips.append(
            {
                "clip_id": rec["clip_id"],
                "canonical_source_key": rec["canonical_source_key"],
                "raw_source_key": rec["raw_source_key"],
                "file_path": rec["file_path"],
                "file_size_bytes": rec["file_size_bytes"],
                "file_mtime": rec["file_mtime"],
                "file_sha256": rec["file_sha256"],
                "duration_sec": rec["duration_sec"],
                "decode_status": rec["decode_status"],
                "fingerprint_status": rec["fingerprint_status"],
                "resampled_8hz": rec["resampled_8hz"],
                "n_sampled_total": rec["n_sampled_total"],
                "n_valid_frames": rec["n_valid_frames"],
                "n_distinct_orig_hashes": rec["n_distinct_orig_hashes"],
                "fingerprint_digest": rec.get("fingerprint_digest"),
            }
        )

    npz_path = sd / f"{shard_name}.npz"
    tmp_npz = sd / f".tmp_{shard_name}.npz"
    n_fr = len(orig_list)
    np.savez(
        tmp_npz,
        orig_hashes=np.stack(orig_list, axis=0) if n_fr else np.zeros((0, 32), dtype=np.uint8),
        mirror_hashes=np.stack(mir_list, axis=0) if n_fr else np.zeros((0, 32), dtype=np.uint8),
        pts=np.asarray(pts_list, dtype=np.float32),
        frame_idx=np.asarray(fidx_list, dtype=np.int32),
        quality=np.asarray(qual_list, dtype=np.uint8),
        clip_offsets=np.asarray(offsets, dtype=np.int32),
    )
    os.replace(tmp_npz, npz_path)
    npz_sha = sha256_file(npz_path)

    meta_payload = {
        "schema_version": "uarcap_v42_pdq_shard_v1",
        "generated_at_utc": utc_now_iso(),
        "shard_name": shard_name,
        "toolchain": tc,
        "npz_file": npz_path.name,
        "npz_sha256": npz_sha,
        "n_clips": len(meta_clips),
        "n_valid_frames_total": n_fr,
        "clips": meta_clips,
    }
    meta_path = sd / f"{shard_name}.meta.json"
    atomic_write_json(meta_path, meta_payload)
    return meta_payload


def load_fingerprint_shards(shard_dir: str | Path) -> dict[str, Any]:
    """Load and concatenate compact `.npz` + `.meta.json` shards with file-change verification."""
    sd = Path(shard_dir)
    meta_files = sorted(sd.glob("*.meta.json"))
    all_clips: list[dict[str, Any]] = []
    orig_parts: list[np.ndarray] = []
    mir_parts: list[np.ndarray] = []
    pts_parts: list[np.ndarray] = []
    fidx_parts: list[np.ndarray] = []
    qual_parts: list[np.ndarray] = []
    offsets: list[int] = [0]
    cur_off = 0

    for mf in meta_files:
        meta = read_json(mf)
        npz_path = sd / meta["npz_file"]
        if sha256_file(npz_path) != meta["npz_sha256"]:
            raise RuntimeError(f"INTEGRITY_HOLD: shard npz SHA256 mismatch for {npz_path}")
        with np.load(npz_path) as z:
            orig_parts.append(np.array(z["orig_hashes"], copy=True))
            mir_parts.append(np.array(z["mirror_hashes"], copy=True))
            pts_parts.append(np.array(z["pts"], copy=True))
            fidx_parts.append(np.array(z["frame_idx"], copy=True))
            qual_parts.append(np.array(z["quality"], copy=True))
            co = np.array(z["clip_offsets"], copy=True)
        for i, cmeta in enumerate(meta["clips"]):
            n_f = int(co[i + 1] - co[i])
            cur_off += n_f
            offsets.append(cur_off)
            all_clips.append(cmeta)

    return {
        "clips": all_clips,
        "orig_hashes": np.concatenate(orig_parts, axis=0) if orig_parts else np.zeros((0, 32), dtype=np.uint8),
        "mirror_hashes": np.concatenate(mir_parts, axis=0) if mir_parts else np.zeros((0, 32), dtype=np.uint8),
        "pts": np.concatenate(pts_parts, axis=0) if pts_parts else np.zeros((0,), dtype=np.float32),
        "frame_idx": np.concatenate(fidx_parts, axis=0) if fidx_parts else np.zeros((0,), dtype=np.int32),
        "quality": np.concatenate(qual_parts, axis=0) if qual_parts else np.zeros((0,), dtype=np.uint8),
        "clip_offsets": np.asarray(offsets, dtype=np.int64),
    }


def is_cached_clip_still_valid(cached_meta: Mapping[str, Any], current_video_path: str | Path) -> bool:
    """Codex `fingerprint.record`: invalidate & rebuild if file size or mtime changed."""
    p = Path(current_video_path)
    if not p.exists() or not p.is_file():
        return False
    st = p.stat()
    return (
        int(st.st_size) == int(cached_meta.get("file_size_bytes", -1))
        and abs(float(st.st_mtime) - float(cached_meta.get("file_mtime", -1.0))) < 1e-3
    )


# ---------------------------------------------------------------------------
# 5. 60-Second Read-Only Old-V3 Heartbeat & Resource Watcher
# ---------------------------------------------------------------------------

class OldV3HealthWatcher:
    """Read-only watcher checking old V3 heartbeat & disk headroom every 60s.

    Backs off/pauses THIS CPU fingerprint campaign on conflict; NEVER pauses or touches old V3.
    """

    def __init__(
        self,
        *,
        heartbeat_path: str | Path | None = None,
        disk_check_path: str | Path = ".",
        check_interval_sec: float = 60.0,
        min_free_disk_gib: float = 10.0,
        max_heartbeat_stale_sec: float = 600.0,
    ) -> None:
        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path else None
        self.disk_check_path = Path(disk_check_path)
        self.check_interval_sec = float(check_interval_sec)
        self.min_free_disk_gib = float(min_free_disk_gib)
        self.max_heartbeat_stale_sec = float(max_heartbeat_stale_sec)
        self._last_check = 0.0

    def check_now(self, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if not force and (now - self._last_check) < self.check_interval_sec:
            return {"checked": False, "should_pause": False, "reason": None}
        self._last_check = now

        # 1. Disk headroom check
        free_gib = shutil.disk_usage(str(self.disk_check_path)).free / (1024.0**3)
        if free_gib < self.min_free_disk_gib:
            return {
                "checked": True,
                "should_pause": True,
                "reason": f"LOW_DISK_HEADROOM:{free_gib:.2f}GiB<{self.min_free_disk_gib:.2f}GiB",
            }

        # 2. Read-only old V3 heartbeat inspection (if file exists)
        if self.heartbeat_path is not None and self.heartbeat_path.exists():
            try:
                hb = read_json(self.heartbeat_path)
                status = str(hb.get("health_status") or hb.get("status") or hb.get("worker_activity") or "")
                if any(tok in status.upper() for tok in ("ALERT", "STALL", "ERROR", "IO_CONTENTION")):
                    return {"checked": True, "should_pause": True, "reason": f"OLD_V3_ALERT:{status}"}
                age = time.time() - self.heartbeat_path.stat().st_mtime
                if age > self.max_heartbeat_stale_sec and str(hb.get("worker_activity", "")).upper() == "GPU_INFERENCE_ACTIVE":
                    return {"checked": True, "should_pause": True, "reason": f"OLD_V3_HEARTBEAT_STALE:{age:.1f}s"}
            except Exception:
                # Never crash if V3 is atomically replacing heartbeat; pause conservatively
                return {"checked": True, "should_pause": True, "reason": "OLD_V3_HEARTBEAT_READ_RETRY"}

        return {"checked": True, "should_pause": False, "reason": None, "free_disk_gib": round(free_gib, 3)}


# ---------------------------------------------------------------------------
# 6. 1024-Clip Duration-Quartile Stratified Benchmark & Sharded Campaign Runner
# ---------------------------------------------------------------------------

def select_1024_benchmark_clips(
    donor_items: Sequence[Mapping[str, Any]],
    *,
    per_quartile: int = 256,
) -> list[dict[str, Any]]:
    """Exact Codex `cpu_preparation.budget` selection:
    4 duration quartiles, each sorted by ascending `SHA256('iso42|' + clip_id)`, taking first 256 (1024 total).
    """
    valid = [dict(x) for x in donor_items if float(x.get("duration_sec", 0.0)) > 0.0]
    if not valid:
        raise ValueError("No donor items with positive duration_sec for stratified benchmark")
    durs = np.asarray([float(x["duration_sec"]) for x in valid], dtype=np.float64)
    q25, q50, q75 = np.quantile(durs, [0.25, 0.50, 0.75])

    quartiles: list[list[dict[str, Any]]] = [[], [], [], []]
    for item in valid:
        d = float(item["duration_sec"])
        if d <= q25:
            q_idx = 0
        elif d <= q50:
            q_idx = 1
        elif d <= q75:
            q_idx = 2
        else:
            q_idx = 3
        item["duration_quartile"] = q_idx
        item["iso42_rank_hash"] = sha256_text(f"iso42|{item['clip_id']}")
        quartiles[q_idx].append(item)

    selected: list[dict[str, Any]] = []
    for q_idx in range(4):
        quartiles[q_idx].sort(key=lambda r: (r["iso42_rank_hash"], str(r["clip_id"])))
        selected.extend(quartiles[q_idx][: int(per_quartile)])
    return selected


def run_sharded_fingerprint_campaign(
    *,
    items: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    shard_size: int = 1024,
    max_wall_seconds: float | None = None,
    max_clips: int | None = None,
    watcher: OldV3HealthWatcher | None = None,
    decode_fn: Callable[[str | Path], tuple[list[tuple[float, int, np.ndarray]], float]] | None = None,
    total_corpus_size_for_projection: int | None = None,
) -> dict[str, Any]:
    """Resumable, single-process, low-memory sharded fingerprint campaign with 60s old-V3 guard."""
    out = Path(output_dir)
    shards_dir = out / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    tc = get_media_toolchain_versions()

    # Load existing valid cached clip records from already completed shards for resume!
    cached_by_id: dict[str, dict[str, Any]] = {}
    existing_shard_count = 0
    for mf in sorted(shards_dir.glob("*.meta.json")):
        existing_shard_count += 1
        meta = read_json(mf)
        for c in meta.get("clips", []):
            if is_cached_clip_still_valid(c, c["file_path"]):
                cached_by_id[str(c["clip_id"])] = c

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    bytes_read = 0
    processed_new = 0
    skipped_cached = 0
    n_ok = 0
    n_unchecked = 0
    n_frames_total = 0
    stopped_reason: str | None = None

    pending_batch: list[dict[str, Any]] = []
    shard_idx = existing_shard_count

    for item in items:
        cid = str(item["clip_id"])
        if cid in cached_by_id:
            skipped_cached += 1
            if cached_by_id[cid].get("fingerprint_status") == "OK":
                n_ok += 1
            else:
                n_unchecked += 1
            n_frames_total += int(cached_by_id[cid].get("n_valid_frames", 0))
            continue

        if watcher is not None:
            w_res = watcher.check_now()
            if w_res["should_pause"]:
                stopped_reason = f"PAUSED_BY_OLD_V3_OR_RESOURCE_WATCHER:{w_res['reason']}"
                break

        if max_wall_seconds is not None and (time.perf_counter() - t_wall0) >= float(max_wall_seconds):
            stopped_reason = f"CPU_WALL_BUDGET_REACHED:{max_wall_seconds}s"
            break

        if max_clips is not None and processed_new >= int(max_clips):
            stopped_reason = f"MAX_CLIPS_REACHED:{max_clips}"
            break

        rec = extract_clip_pdq_fingerprint(
            clip_id=cid,
            video_path=item["file_path"],
            source_key=item.get("source_key") or item.get("raw_source_key") or item.get("canonical_source_key"),
            decode_fn=decode_fn,
        )
        bytes_read += int(rec["file_size_bytes"])
        processed_new += 1
        if rec["fingerprint_status"] == "OK":
            n_ok += 1
        else:
            n_unchecked += 1
        n_frames_total += int(rec["n_valid_frames"])
        pending_batch.append(rec)

        if len(pending_batch) >= int(shard_size):
            write_fingerprint_shard(shards_dir, f"shard_{shard_idx:05d}", pending_batch, toolchain=tc)
            shard_idx += 1
            pending_batch = []

    if pending_batch:
        write_fingerprint_shard(shards_dir, f"shard_{shard_idx:05d}", pending_batch, toolchain=tc)
        shard_idx += 1

    wall_sec = max(1e-6, time.perf_counter() - t_wall0)
    cpu_sec = max(0.0, time.process_time() - t_cpu0)
    proj = None
    if total_corpus_size_for_projection and processed_new > 0:
        sec_per_clip = wall_sec / float(processed_new)
        proj = {
            "target_clips": int(total_corpus_size_for_projection),
            "measured_wall_sec_per_clip": round(sec_per_clip, 6),
            "projected_total_wall_hours_single_process": round((sec_per_clip * total_corpus_size_for_projection) / 3600.0, 3),
            "projected_total_frames": int(round((n_frames_total / max(1, processed_new + skipped_cached)) * total_corpus_size_for_projection)),
            "projected_compact_shard_gib": round(((n_frames_total / max(1, processed_new + skipped_cached)) * total_corpus_size_for_projection * 69.0) / (1024.0**3), 3),
        }

    summary = {
        "schema_version": "uarcap_v42_pdq_campaign_summary_v1",
        "generated_at_utc": utc_now_iso(),
        "complete": (stopped_reason is None) and ((processed_new + skipped_cached) == len(items)),
        "stopped_reason": stopped_reason,
        "toolchain": tc,
        "n_requested": len(items),
        "n_processed_new": processed_new,
        "n_resumed_cached": skipped_cached,
        "n_ok": n_ok,
        "n_unchecked": n_unchecked,
        "n_valid_frames_total": n_frames_total,
        "n_shards_total": shard_idx,
        "wall_seconds": round(wall_sec, 4),
        "cpu_seconds": round(cpu_sec, 4),
        "bytes_read": bytes_read,
        "disk_mb_per_sec": round((bytes_read / (1024.0 * 1024.0)) / wall_sec, 3),
        "projection": proj,
    }
    atomic_write_json(out / "CAMPAIGN_SUMMARY.json", summary)
    return summary
