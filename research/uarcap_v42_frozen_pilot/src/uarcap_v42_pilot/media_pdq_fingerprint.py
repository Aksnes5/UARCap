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

import functools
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
PDQX_ALGORITHM_VERSION = "pdqx256_gw_mcdct_v2"
PDQX_V21_ALGORITHM_VERSION = "pdqx256_gw_mcdct_dualscale_v2_1"
ISOLATION_PROTOCOL_V1 = "v1_pdq256"
ISOLATION_PROTOCOL_V2 = "v2_pdqx"
ISOLATION_PROTOCOL_V2_1 = "v2_1_pdqx"
ALLOWED_ISOLATION_PROTOCOLS: tuple[str, ...] = (
    ISOLATION_PROTOCOL_V1,
    ISOLATION_PROTOCOL_V2,
    ISOLATION_PROTOCOL_V2_1,
)

MIN_HASHABLE_DIM = 5
PDQ_MIN_QUALITY = 50
PDQ_MIN_VALID_FRAMES = 6
PDQ_MIN_DISTINCT_ORIG_HASHES = 3
PDQ_BASE_FPS = 2.0
PDQ_MIN_SAMPLES = 8
PDQ_RESAMPLE_HZ = 8.0

# Protocol Addendum v2 / v2.1 (`v2_pdqx`, `v2_1_pdqx`) pre-frozen temporal sampling & thinning constants
PDQX_BASE_FPS = 4.0
PDQX_MIN_SAMPLES = 12
PDQX_THIN_MAX_GAP_SEC = 0.50
PDQX_THIN_MIN_MOTION_BITS = 16
PDQX_THIN_MIN_FRAMES_GUARD = 8
PDQX_V21_CROP_FRAC = 0.90


def validate_isolation_protocol(isolation_protocol: str) -> str:
    p = str(isolation_protocol).strip()
    if p not in ALLOWED_ISOLATION_PROTOCOLS:
        raise ValueError(
            f"Unsupported isolation_protocol={isolation_protocol!r}; allowed: {ALLOWED_ISOLATION_PROTOCOLS}"
        )
    return p


def is_pdqx_family_protocol(isolation_protocol: str) -> bool:
    return validate_isolation_protocol(isolation_protocol) in (ISOLATION_PROTOCOL_V2, ISOLATION_PROTOCOL_V2_1)


def protocol_has_crop90_view(isolation_protocol: str) -> bool:
    return validate_isolation_protocol(isolation_protocol) == ISOLATION_PROTOCOL_V2_1


def get_algorithm_version_for_protocol(isolation_protocol: str) -> str:
    p = validate_isolation_protocol(isolation_protocol)
    if p == ISOLATION_PROTOCOL_V2_1:
        return PDQX_V21_ALGORITHM_VERSION
    if p == ISOLATION_PROTOCOL_V2:
        return PDQX_ALGORITHM_VERSION
    return PDQ_ALGORITHM_VERSION


_POPCOUNT_LUT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_VIDEOUFO_CLIP_RE = re.compile(r"^([A-Za-z0-9_-]{11})\.(\d+)$")

# Precompute exact Meta ThreatExchange 16x64 DCT matrix (pdqhashing.cpp lines 38-52)
def _build_meta_dct_matrix_64(num_rows: int = 16, num_cols: int = 64) -> np.ndarray:
    scale = math.sqrt(2.0 / float(num_cols))
    i = np.arange(num_rows, dtype=np.float64)[:, None]
    j = np.arange(num_cols, dtype=np.float64)[None, :]
    mat = scale * np.cos((math.pi / (2.0 * num_cols)) * (i + 1.0) * (2.0 * j + 1.0))
    return mat.astype(np.float32)


_META_DCT_64_TO_16 = _build_meta_dct_matrix_64(16, 64)
_FLIP_Y_SIGNS = np.where((np.arange(16) & 1) == 1, 1.0, -1.0).astype(np.float32)[None, :]

# Precomputed Protocol Addendum v2 (`pdqx256_gw_mcdct_v2`) DCT matrices, mirror signs & Gaussian windows
_PDQX_DCT6 = _build_meta_dct_matrix_64(6, 64)
_PDQX_DCT5 = _build_meta_dct_matrix_64(5, 64)
_PDQX_DCT4 = _build_meta_dct_matrix_64(4, 64)
_PDQX_FLIP6 = np.where((np.arange(6) & 1) == 1, 1.0, -1.0).astype(np.float32)[None, :]
_PDQX_FLIP5 = np.where((np.arange(5) & 1) == 1, 1.0, -1.0).astype(np.float32)[None, :]

_PDQX_GRID_C = (np.arange(64, dtype=np.float32) + 0.5) / 64.0 - 0.5
_PDQX_GY, _PDQX_GX = np.meshgrid(_PDQX_GRID_C, _PDQX_GRID_C, indexing="ij")
_PDQX_GR2 = _PDQX_GX * _PDQX_GX + _PDQX_GY * _PDQX_GY


def _make_pdqx_gaussian_window(sigma: float) -> np.ndarray:
    w = np.exp(-_PDQX_GR2 / (2.0 * float(sigma) * float(sigma))).astype(np.float32)
    return w / float(w.mean())


_PDQX_W18 = _make_pdqx_gaussian_window(0.18)
_PDQX_W22 = _make_pdqx_gaussian_window(0.22)
_PDQX_W28 = _make_pdqx_gaussian_window(0.28)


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


LOCKED_PDQ_BACKEND_NUMPY = f"{PDQ_ALGORITHM_VERSION}:numpy_exact_meta_cpp_port"
LOCKED_PDQX_BACKEND_NUMPY = f"{PDQX_ALGORITHM_VERSION}:numpy_exact_v2"
LOCKED_PDQX_V21_BACKEND_NUMPY = f"{PDQX_V21_ALGORITHM_VERSION}:numpy_exact_gemm_v2_1"
LOCKED_PDQ_BACKEND_NATIVE = "native_pdqhash"


def _detect_native_pdqhash() -> tuple[Any | None, str]:
    try:
        import pdqhash  # type: ignore

        ver = getattr(pdqhash, "__version__", "installed")
        return pdqhash, f"{LOCKED_PDQ_BACKEND_NATIVE}:{ver}"
    except ImportError:
        return None, LOCKED_PDQ_BACKEND_NUMPY


_NATIVE_PDQ, _NATIVE_PDQ_TAG = _detect_native_pdqhash()
# D02: NEVER silently auto-switch between NumPy and native pdqhash across platforms!
# Default is locked to the bit-identical cross-platform Meta C++ port; native pdqhash may ONLY
# be selected explicitly AND must pass bit-for-bit golden equivalence first.
PDQ_BACKEND_TAG = LOCKED_PDQ_BACKEND_NUMPY


def _pdqx_blur3(img: np.ndarray) -> np.ndarray:
    """Separable 3-tap binomial smoothing `[0.25, 0.5, 0.25]` preserving exact mirror symmetry."""
    out = img.copy()
    out[:, 1:-1] = 0.25 * img[:, :-2] + 0.5 * img[:, 1:-1] + 0.25 * img[:, 2:]
    out[1:-1, :] = 0.25 * out[:-2, :] + 0.5 * out[1:-1, :] + 0.25 * out[2:, :]
    return out


def _pdqx_gaussian_windowed(img64: np.ndarray, win: np.ndarray) -> np.ndarray:
    wm = float(np.sum(img64 * win) / np.sum(win))
    return (img64 - wm) * win


def _pdqx_pack_blocks_be(blocks: Sequence[np.ndarray]) -> np.ndarray:
    bits: list[np.ndarray] = []
    for blk in blocks:
        flat = np.asarray(blk, dtype=np.float32).reshape(-1)
        n = int(flat.size)
        med = float(np.partition(flat, (n - 1) // 2)[(n - 1) // 2])
        bits.append((flat > med).astype(np.uint8))
    all_b = np.concatenate(bits)
    if int(all_b.size) != 256:
        raise RuntimeError(f"PDQ-X v2 bit length mismatch: expected 256, got {all_b.size}")
    return np.packbits(all_b, bitorder="big")


@functools.lru_cache(maxsize=128)
def _get_jarosz_1d_matrix_cached(n_in: int, out_n: int = 64, crop_frac_micro: int = 1_000_000) -> np.ndarray:
    """Cached exact separable 2-pass Jarosz 1D matrix `(out_n, n_in)` in float32.

    - For `crop_frac_micro == 1_000_000` (1.0): mathematically identical to Meta 2-pass Jarosz +
      center decimation (`_jarosz_downsample_64x64`), delivering ~26x speedup on 1080p frames.
    - For `crop_frac_micro < 1_000_000` (e.g. `900_000` = 0.90): restricts to the exact mirror-symmetric
      central sub-interval (`left_margin == right_margin` via parity-matched `crop_len`), guaranteeing
      0-bit exact horizontal mirror equivariance for both even and odd image widths.
    """
    n_i = int(n_in)
    o_n = int(out_n)
    if crop_frac_micro < 1_000_000:
        crop_frac = float(crop_frac_micro) / 1_000_000.0
        crop_len = max(MIN_HASHABLE_DIM, int(math.floor(n_i * crop_frac)))
        if ((n_i - crop_len) & 1) == 1 and crop_len > MIN_HASHABLE_DIM:
            crop_len -= 1
        start = (n_i - crop_len) // 2
        sub_m = _get_jarosz_1d_matrix_cached(crop_len, o_n, 1_000_000)
        full_m = np.zeros((o_n, n_i), dtype=np.float32)
        full_m[:, start : start + crop_len] = sub_m
        full_m.setflags(write=False)
        return full_m

    w = _compute_jarosz_window(n_i, o_n)
    out_idx = np.clip(
        ((np.arange(o_n, dtype=np.float64) + 0.5) * n_i / float(o_n)).astype(np.int64),
        0,
        n_i - 1,
    )
    if w <= 1:
        mat = np.zeros((o_n, n_i), dtype=np.float32)
        mat[np.arange(o_n), out_idx] = 1.0
        mat.setflags(write=False)
        return mat

    half_l = (w - 1) // 2
    half_r = w // 2
    idx_all = np.arange(n_i, dtype=np.int64)
    lo1 = np.maximum(0, idx_all - half_l)
    hi1 = np.minimum(n_i, idx_all + half_r + 1)
    inv_cnt1 = 1.0 / (hi1 - lo1).astype(np.float64)
    mat64 = np.zeros((o_n, n_i), dtype=np.float64)
    for oi, t in enumerate(out_idx):
        lo2 = max(0, int(t) - half_l)
        hi2 = min(n_i, int(t) + half_r + 1)
        inv_cnt2 = 1.0 / float(hi2 - lo2)
        diff = np.zeros(n_i + 1, dtype=np.float64)
        for m_pos in range(lo2, hi2):
            wm = inv_cnt2 * inv_cnt1[m_pos]
            diff[lo1[m_pos]] += wm
            diff[hi1[m_pos]] -= wm
        mat64[oi] = np.cumsum(diff[:-1])
    mat = np.ascontiguousarray(mat64, dtype=np.float32)
    mat.setflags(write=False)
    return mat


def _pdqx_from_ycbcr64(y64: np.ndarray, cb64: np.ndarray, cr64: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact 10-block PDQ-X (`pdqx256_gw_mcdct_v2`) `(orig, mirror, quality)` from 64x64 Y/Cb/Cr."""
    qual = _pdq_image_domain_quality_metric(y64)
    ys = _pdqx_blur3(y64)
    tex = np.abs(y64 - ys)
    gx = np.zeros_like(ys)
    gy = np.zeros_like(ys)
    gx[:, 1:-1] = ys[:, 2:] - ys[:, :-2]
    gy[1:-1, :] = ys[2:, :] - ys[:-2, :]
    agx = np.abs(gx)
    agy = np.abs(gy)
    gmag = np.sqrt(gx * gx + gy * gy + 1e-6)

    yw18 = _pdqx_gaussian_windowed(y64, _PDQX_W18)
    yw22 = _pdqx_gaussian_windowed(y64, _PDQX_W22)
    yw28 = _pdqx_gaussian_windowed(y64, _PDQX_W28)
    cbw18 = _pdqx_gaussian_windowed(cb64, _PDQX_W18)
    crw18 = _pdqx_gaussian_windowed(cr64, _PDQX_W18)
    gxw18 = _pdqx_gaussian_windowed(agx, _PDQX_W18)
    gyw18 = _pdqx_gaussian_windowed(agy, _PDQX_W18)
    gmw18 = _pdqx_gaussian_windowed(gmag, _PDQX_W18)
    texw18 = _pdqx_gaussian_windowed(tex, _PDQX_W18)
    gmw28 = _pdqx_gaussian_windowed(gmag, _PDQX_W28)

    b1 = (_PDQX_DCT5 @ yw18) @ _PDQX_DCT5.T
    b2 = (_PDQX_DCT5 @ yw22) @ _PDQX_DCT5.T
    b3 = (_PDQX_DCT5 @ cbw18) @ _PDQX_DCT5.T
    b4 = (_PDQX_DCT5 @ crw18) @ _PDQX_DCT5.T
    b5 = (_PDQX_DCT5 @ gxw18) @ _PDQX_DCT5.T
    b6 = (_PDQX_DCT5 @ gyw18) @ _PDQX_DCT5.T
    b7 = (_PDQX_DCT5 @ gmw18) @ _PDQX_DCT5.T
    b8 = (_PDQX_DCT5 @ texw18) @ _PDQX_DCT5.T
    b9 = (_PDQX_DCT6 @ yw28) @ _PDQX_DCT6.T
    b10 = (_PDQX_DCT4 @ gmw28) @ _PDQX_DCT5.T

    h_orig = _pdqx_pack_blocks_be([b1, b2, b3, b4, b5, b6, b7, b8, b9, b10])
    h_mir = _pdqx_pack_blocks_be(
        [
            b1 * _PDQX_FLIP5,
            b2 * _PDQX_FLIP5,
            b3 * _PDQX_FLIP5,
            b4 * _PDQX_FLIP5,
            b5 * _PDQX_FLIP5,
            b6 * _PDQX_FLIP5,
            b7 * _PDQX_FLIP5,
            b8 * _PDQX_FLIP5,
            b9 * _PDQX_FLIP6,
            b10 * _PDQX_FLIP5,
        ]
    )
    return h_orig, h_mir, int(qual)


def _rgb24_to_ycbcr64_gemm(rgb_f32: np.ndarray, *, crop_frac_micro: int = 1_000_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Downsample `[H, W, 3]` float32 RGB to exact 64x64 Rec.601 `(Y64, Cb64, Cr64)` via separable BLAS-GEMM Jarosz."""
    h, w = int(rgb_f32.shape[0]), int(rgb_f32.shape[1])
    if crop_frac_micro == 1_000_000 and h == 64 and w == 64:
        rgb64 = rgb_f32
    else:
        my = _get_jarosz_1d_matrix_cached(h, 64, crop_frac_micro)
        mx = _get_jarosz_1d_matrix_cached(w, 64, crop_frac_micro)
        tmp = (my @ rgb_f32.reshape(h, w * 3)).reshape(64, w, 3)
        rgb64 = np.matmul(tmp.transpose(0, 2, 1), mx.T).transpose(0, 2, 1)
    r, g, b = rgb64[:, :, 0], rgb64[:, :, 1], rgb64[:, :, 2]
    y64 = 0.299 * r + 0.587 * g + 0.114 * b
    cb64 = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr64 = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y64, cb64, cr64


def compute_pdqx256_v21_full_and_crop90(
    rgb24: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute Protocol Addendum v2.1 (`pdqx256_gw_mcdct_dualscale_v2_1`):
    `(full_orig, full_mirror, crop90_orig, crop90_mirror, quality_int)`.

    - Primary view (`1.00`): 0-bit identical to `compute_pdqx256_orig_and_mirror` (`v2_pdqx`) on all
      goldens & 1080p frames, accelerated ~26x via cached separable BLAS-GEMM Jarosz downsampling.
    - Auxiliary view (`0.90`): mirror-symmetric central 90%x90% crop hashed by the exact same descriptor
      (computed only when `quality >= 50`), eliminating scale mismatch under `center_crop_90_resize`
      while preserving 0-bit exact horizontal mirror equivariance for both even and odd dimensions.
    """
    img = np.asarray(rgb24)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB24 [H, W, 3] frame, got shape {img.shape}")
    h, w = int(img.shape[0]), int(img.shape[1])
    if h < MIN_HASHABLE_DIM or w < MIN_HASHABLE_DIM:
        z = np.zeros(32, dtype=np.uint8)
        return z, z.copy(), z.copy(), z.copy(), 0

    f = np.ascontiguousarray(img, dtype=np.float32)
    y64, cb64, cr64 = _rgb24_to_ycbcr64_gemm(f, crop_frac_micro=1_000_000)
    h_orig, h_mir, qual = _pdqx_from_ycbcr64(y64, cb64, cr64)
    if qual < PDQ_MIN_QUALITY:
        z = np.zeros(32, dtype=np.uint8)
        return h_orig, h_mir, z, z.copy(), int(qual)

    yc64, cbc64, crc64 = _rgb24_to_ycbcr64_gemm(f, crop_frac_micro=900_000)
    c_orig, c_mir, _c_qual = _pdqx_from_ycbcr64(yc64, cbc64, crc64)
    return h_orig, h_mir, c_orig, c_mir, int(qual)


def compute_pdqx256_orig_and_mirror(rgb24: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute Protocol Addendum v2 (`pdqx256_gw_mcdct_v2`) `(orig_bytes32, mirror_bytes32, quality_int)`.

    Gaussian-Windowed Multi-Channel Low-Order DCT (256 bits, 32 bytes):
    - Rec.601 Y, Cb, Cr downsampled via exact Meta 2-pass Jarosz tent filter to 64x64.
    - Quality uses exact Meta `_pdq_image_domain_quality_metric(y64)` (threshold >= 50 unchanged).
    - 10 low-order DCT blocks across `(Y, Cb, Cr, |Gx|, |Gy|, Gmag, Tex)` under radially symmetric
      Gaussian windows (`sigma in {0.18, 0.22, 0.28}`), giving crop/scale robustness AND 0-bit exact
      horizontal mirror equivariance via column sign flip `(-1)^v`.
    """
    img = np.asarray(rgb24)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB24 [H, W, 3] frame, got shape {img.shape}")
    h, w = int(img.shape[0]), int(img.shape[1])
    if h < MIN_HASHABLE_DIM or w < MIN_HASHABLE_DIM:
        z = np.zeros(32, dtype=np.uint8)
        return z, z.copy(), 0

    f = img.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b

    y64 = _jarosz_downsample_64x64(y)
    cb64 = _jarosz_downsample_64x64(cb)
    cr64 = _jarosz_downsample_64x64(cr)
    return _pdqx_from_ycbcr64(y64, cb64, cr64)


def compute_pdq256_orig_and_mirror(
    rgb24: np.ndarray,
    *,
    force_numpy_impl: bool = False,
    backend_mode: str = "numpy_locked",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact Meta PDQ256 `(orig_bytes32, mirror_bytes32, quality_int)` from an `[H, W, 3]` RGB24 uint8 frame.

    D02 lock:
    - `backend_mode="numpy_locked"` (default): always uses the exact Meta C++ port (`pdqhashing.cpp`
      + `downscaling.cpp`) for bit-identical Windows/Linux hashes.
    - `backend_mode="native_pdqhash"`: explicitly requires native `pdqhash` installed (raises if absent;
      never silently falls back!).
    """
    img = np.asarray(rgb24)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB24 [H, W, 3] frame, got shape {img.shape}")
    h, w = int(img.shape[0]), int(img.shape[1])
    if h < MIN_HASHABLE_DIM or w < MIN_HASHABLE_DIM:
        z = np.zeros(32, dtype=np.uint8)
        return z, z.copy(), 0

    use_native = (backend_mode == "native_pdqhash") and (not force_numpy_impl)
    if use_native:
        if _NATIVE_PDQ is None:
            raise RuntimeError("PDQ_BACKEND_UNAVAILABLE: native_pdqhash explicitly requested but not installed.")
        hashes, quality = _NATIVE_PDQ.compute_dihedral(np.ascontiguousarray(img, dtype=np.uint8))
        # pdqhash.compute_dihedral returns (orig, rot90, rot180, rot270, flipx, flipy, flip+1, flip-1)
        orig_bits = np.asarray(hashes[0], dtype=np.uint8).reshape(256)
        flipy_bits = np.asarray(hashes[5], dtype=np.uint8).reshape(256)
        return np.packbits(orig_bits, bitorder="big"), np.packbits(flipy_bits, bitorder="big"), int(quality)
    if backend_mode not in {"numpy_locked", "native_pdqhash"}:
        raise ValueError(f"Unsupported pdq backend_mode: {backend_mode!r}")

    img_f = img.astype(np.float32)
    luma = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
    buf64 = _jarosz_downsample_64x64(luma)
    quality = _pdq_image_domain_quality_metric(buf64)
    dct16_orig = (_META_DCT_64_TO_16 @ buf64) @ _META_DCT_64_TO_16.T
    dct16_flipy = dct16_orig * _FLIP_Y_SIGNS  # Exact horizontal mirror (`dct16OriginalToFlipY`)
    return _dct16_to_pdq_bytes32_be(dct16_orig), _dct16_to_pdq_bytes32_be(dct16_flipy), int(quality)


def compute_frame_hash_for_protocol(
    rgb24: np.ndarray,
    *,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
    backend_mode: str = "numpy_locked",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Dispatch primary frame hash computation by isolation protocol (`v1_pdq256`, `v2_pdqx`, `v2_1_pdqx`)."""
    proto = validate_isolation_protocol(isolation_protocol)
    if proto == ISOLATION_PROTOCOL_V2_1:
        ho, hm, _co, _cm, q = compute_pdqx256_v21_full_and_crop90(rgb24)
        return ho, hm, q
    if proto == ISOLATION_PROTOCOL_V2:
        return compute_pdqx256_orig_and_mirror(rgb24)
    return compute_pdq256_orig_and_mirror(rgb24, backend_mode=backend_mode)


def compute_frame_views_for_protocol(
    rgb24: np.ndarray,
    *,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
    backend_mode: str = "numpy_locked",
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, int]:
    """Dispatch full-frame (+ optional crop90 auxiliary view for `v2_1_pdqx`) computation."""
    proto = validate_isolation_protocol(isolation_protocol)
    if proto == ISOLATION_PROTOCOL_V2_1:
        ho, hm, co, cm, q = compute_pdqx256_v21_full_and_crop90(rgb24)
        return ho, hm, co, cm, q
    if proto == ISOLATION_PROTOCOL_V2:
        ho, hm, q = compute_pdqx256_orig_and_mirror(rgb24)
        return ho, hm, None, None, q
    ho, hm, q = compute_pdq256_orig_and_mirror(rgb24, backend_mode=backend_mode)
    return ho, hm, None, None, q


def motion_adaptive_thin_frames(
    valid_frames_sorted: Sequence[dict[str, Any]],
    *,
    min_time_gap_sec: float = PDQX_THIN_MAX_GAP_SEC,
    min_motion_bits: int = PDQX_THIN_MIN_MOTION_BITS,
    min_frames_guard: int = PDQX_THIN_MIN_FRAMES_GUARD,
) -> list[dict[str, Any]]:
    """Deterministic motion-adaptive thinning for `v2_pdqx` 4 Hz candidate frames (2 Hz floor).

    Preserves exact semantics of calibrated & blind-validated `v2_pdqx`:
    - If `len(valid_frames_sorted) <= min_frames_guard` (8), keeps all valid frames unchanged.
    - Always keeps index 0 and the final valid frame.
    - Keeps frame `i` iff `(pts[i] - last_kept_pts >= min_time_gap_sec - 1e-6)` OR
      `hamming_256(orig[i], last_kept_orig) >= min_motion_bits`.
    """
    n = len(valid_frames_sorted)
    if n <= int(min_frames_guard) or int(min_motion_bits) <= 0:
        return list(valid_frames_sorted)

    kept: list[dict[str, Any]] = [valid_frames_sorted[0]]
    last_h = np.asarray(valid_frames_sorted[0]["orig_bytes"], dtype=np.uint8).reshape(32)
    last_t = float(valid_frames_sorted[0]["pts"])
    gap_thr = float(min_time_gap_sec) - 1e-6
    bits_thr = int(min_motion_bits)

    last_kept_i = 0
    for i in range(1, n):
        fr = valid_frames_sorted[i]
        cur_t = float(fr["pts"])
        cur_h = np.asarray(fr["orig_bytes"], dtype=np.uint8).reshape(32)
        if (cur_t - last_t) >= gap_thr:
            keep_now = True
        else:
            dist = int(_POPCOUNT_LUT8[np.bitwise_xor(cur_h, last_h)].sum())
            keep_now = dist >= bits_thr
        if keep_now:
            kept.append(fr)
            last_h = cur_h
            last_t = cur_t
            last_kept_i = i

    if last_kept_i != n - 1:
        kept.append(valid_frames_sorted[-1])
    return kept


def build_pdq_golden_rgb_fixtures() -> dict[str, np.ndarray]:
    """Deterministic label-free RGB24 golden fixtures for bit-exact Windows/Linux cross-verification (D02)."""
    fixtures: dict[str, np.ndarray] = {}

    # 1. Flat constant frame -> quality == 0
    fixtures["flat_128"] = np.full((128, 128, 3), 120, dtype=np.uint8)

    # 2. Asymmetric 240x320 rich pattern (verifies bit-exact orig + mirror + high quality)
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(127.0 + 115.0 * np.sin(xx * 0.045 + yy * 0.032), 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(127.0 + 115.0 * np.cos(xx * 0.028 - yy * 0.051), 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(255.0 * (xx / 320.0), 0, 255).astype(np.uint8)
    img[20:90, 24:110, :] = [245, 25, 30]
    img[140:215, 190:290, :] = [20, 235, 220]
    fixtures["asym_240x320"] = img

    # 3. Exact horizontal flip of asym_240x320
    fixtures["asym_240x320_hflip"] = np.ascontiguousarray(img[:, ::-1, :])

    # 4. 90-degree clockwise rotated fixture (320x240)
    fixtures["asym_rot90"] = np.ascontiguousarray(np.rot90(img, k=3))

    # 5. Checkerboard-gradient 64x64 exact DCT boundary fixture
    y64, x64 = np.mgrid[0:64, 0:64].astype(np.float32)
    c64 = np.zeros((64, 64, 3), dtype=np.uint8)
    c64[:, :, 0] = np.clip(255.0 * (0.5 + 0.5 * np.sin(x64 * 0.25) * np.cos(y64 * 0.19)), 0, 255).astype(np.uint8)
    c64[:, :, 1] = np.clip(255.0 * (x64 / 63.0), 0, 255).astype(np.uint8)
    c64[:, :, 2] = np.clip(255.0 * ((63.0 - y64) / 63.0), 0, 255).astype(np.uint8)
    fixtures["exact_64x64"] = c64
    return fixtures


def verify_pdq_backend_against_goldens(
    *,
    backend_mode: str = "numpy_locked",
    expected_goldens: Mapping[str, Mapping[str, Any]] | None = None,
    cross_check_native_if_available: bool = False,
) -> dict[str, Any]:
    """Compute PDQ256 on deterministic golden fixtures and fail closed on any bit/quality mismatch (D02)."""
    fixtures = build_pdq_golden_rgb_fixtures()
    computed: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []

    for name, rgb in fixtures.items():
        ho, hm, qual = compute_pdq256_orig_and_mirror(rgb, backend_mode=backend_mode)
        rec = {
            "orig_hex": pdq_bytes32_to_hex(ho),
            "mirror_hex": pdq_bytes32_to_hex(hm),
            "quality": int(qual),
        }
        computed[name] = rec
        if expected_goldens is not None and name in expected_goldens:
            exp = expected_goldens[name]
            if (
                rec["orig_hex"] != exp["orig_hex"]
                or rec["mirror_hex"] != exp["mirror_hex"]
                or rec["quality"] != int(exp["quality"])
            ):
                mismatches.append(f"golden_mismatch:{name}")

        if cross_check_native_if_available and _NATIVE_PDQ is not None:
            no, nm, nq = compute_pdq256_orig_and_mirror(rgb, backend_mode="native_pdqhash")
            if (
                pdq_bytes32_to_hex(no) != rec["orig_hex"]
                or pdq_bytes32_to_hex(nm) != rec["mirror_hex"]
                or int(nq) != rec["quality"]
            ):
                mismatches.append(f"cross_backend_mismatch:{name}")

    # Mandatory mirror invariant: asym_240x320.mirror_hex == asym_240x320_hflip.orig_hex (0-bit difference!)
    if computed["asym_240x320"]["mirror_hex"] != computed["asym_240x320_hflip"]["orig_hex"]:
        mismatches.append("mirror_invariant_failed:asym_240x320")
    if computed["flat_128"]["quality"] != 0:
        mismatches.append(f"flat_quality_nonzero:{computed['flat_128']['quality']}")

    if mismatches:
        raise RuntimeError(f"PDQ_BACKEND_MISMATCH_HOLD: {mismatches}")

    return {
        "schema_version": "uarcap_v42_pdq_goldens_v1",
        "backend_mode": backend_mode,
        "native_pdqhash_installed": _NATIVE_PDQ is not None,
        "cross_checked_native": bool(cross_check_native_if_available and _NATIVE_PDQ is not None),
        "all_passed": True,
        "goldens": computed,
        "goldens_sha256": sha256_json(computed),
    }


def verify_pdqx_backend_against_goldens(
    *,
    expected_goldens: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute Protocol Addendum v2 (`pdqx256_gw_mcdct_v2`) on deterministic golden fixtures and fail closed on mismatch."""
    fixtures = build_pdq_golden_rgb_fixtures()
    computed: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []

    for name, rgb in fixtures.items():
        ho, hm, qual = compute_pdqx256_orig_and_mirror(rgb)
        rec = {
            "orig_hex": pdq_bytes32_to_hex(ho),
            "mirror_hex": pdq_bytes32_to_hex(hm),
            "quality": int(qual),
        }
        computed[name] = rec
        if expected_goldens is not None and name in expected_goldens:
            exp = expected_goldens[name]
            if (
                rec["orig_hex"] != exp["orig_hex"]
                or rec["mirror_hex"] != exp["mirror_hex"]
                or rec["quality"] != int(exp["quality"])
            ):
                mismatches.append(f"pdqx_golden_mismatch:{name}")

    # Mandatory 0-bit exact mirror invariant across ALL 10 DCT blocks
    if computed["asym_240x320"]["mirror_hex"] != computed["asym_240x320_hflip"]["orig_hex"]:
        mismatches.append("pdqx_mirror_invariant_failed:asym_240x320")
    if computed["flat_128"]["quality"] != 0:
        mismatches.append(f"pdqx_flat_quality_nonzero:{computed['flat_128']['quality']}")

    if mismatches:
        raise RuntimeError(f"PDQX_BACKEND_MISMATCH_HOLD: {mismatches}")

    return {
        "schema_version": "uarcap_v42_pdqx_goldens_v2",
        "isolation_protocol": ISOLATION_PROTOCOL_V2,
        "pdq_algorithm_version": PDQX_ALGORITHM_VERSION,
        "pdq_backend": LOCKED_PDQX_BACKEND_NUMPY,
        "all_passed": True,
        "goldens": computed,
        "goldens_sha256": sha256_json(computed),
    }


def verify_pdqx_v21_backend_against_goldens(
    *,
    expected_goldens: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute Protocol Addendum v2.1 (`pdqx256_gw_mcdct_dualscale_v2_1`) on deterministic golden fixtures.

    Verifies:
    - Exact 0-bit equivalence of primary view vs `compute_pdqx256_orig_and_mirror` (`v2_pdqx`) on all fixtures.
    - Exact 0-bit horizontal mirror equivariance on BOTH primary AND crop90 views (even AND odd dimensions!).
    - Flat image quality == 0.
    """
    fixtures = build_pdq_golden_rgb_fixtures()
    computed: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []

    for name, rgb in fixtures.items():
        ho, hm, co, cm, qual = compute_pdqx256_v21_full_and_crop90(rgb)
        ho_v2, hm_v2, q_v2 = compute_pdqx256_orig_and_mirror(rgb)
        rec = {
            "orig_hex": pdq_bytes32_to_hex(ho),
            "mirror_hex": pdq_bytes32_to_hex(hm),
            "crop90_orig_hex": pdq_bytes32_to_hex(co),
            "crop90_mirror_hex": pdq_bytes32_to_hex(cm),
            "quality": int(qual),
        }
        computed[name] = rec
        if (
            rec["orig_hex"] != pdq_bytes32_to_hex(ho_v2)
            or rec["mirror_hex"] != pdq_bytes32_to_hex(hm_v2)
            or int(qual) != int(q_v2)
        ):
            mismatches.append(f"v21_primary_diverged_from_v2:{name}")
        if expected_goldens is not None and name in expected_goldens:
            exp = expected_goldens[name]
            for k in ("orig_hex", "mirror_hex", "crop90_orig_hex", "crop90_mirror_hex"):
                if k in exp and rec[k] != exp[k]:
                    mismatches.append(f"pdqx_v21_golden_mismatch:{name}:{k}")
            if "quality" in exp and rec["quality"] != int(exp["quality"]):
                mismatches.append(f"pdqx_v21_golden_mismatch:{name}:quality")

    if computed["asym_240x320"]["mirror_hex"] != computed["asym_240x320_hflip"]["orig_hex"]:
        mismatches.append("pdqx_v21_primary_mirror_invariant_failed:asym_240x320")
    if computed["asym_240x320"]["crop90_mirror_hex"] != computed["asym_240x320_hflip"]["crop90_orig_hex"]:
        mismatches.append("pdqx_v21_crop90_mirror_invariant_failed:asym_240x320")
    if computed["flat_128"]["quality"] != 0:
        mismatches.append(f"pdqx_v21_flat_quality_nonzero:{computed['flat_128']['quality']}")

    # Odd-dimension mirror equivariance verification (ensures parity-matched centering is exact!)
    odd_im = np.ascontiguousarray(fixtures["asym_240x320"][:239, :319, :])
    odd_flip = np.ascontiguousarray(odd_im[:, ::-1, :])
    o_ho, o_hm, o_co, o_cm, _ = compute_pdqx256_v21_full_and_crop90(odd_im)
    f_ho, f_hm, f_co, f_cm, _ = compute_pdqx256_v21_full_and_crop90(odd_flip)
    if pdq_bytes32_to_hex(o_hm) != pdq_bytes32_to_hex(f_ho):
        mismatches.append("pdqx_v21_primary_mirror_invariant_failed:odd_239x319")
    if pdq_bytes32_to_hex(o_cm) != pdq_bytes32_to_hex(f_co):
        mismatches.append("pdqx_v21_crop90_mirror_invariant_failed:odd_239x319")

    if mismatches:
        raise RuntimeError(f"PDQX_V21_BACKEND_MISMATCH_HOLD: {mismatches}")

    return {
        "schema_version": "uarcap_v42_pdqx_goldens_v2_1",
        "isolation_protocol": ISOLATION_PROTOCOL_V2_1,
        "pdq_algorithm_version": PDQX_V21_ALGORITHM_VERSION,
        "pdq_backend": LOCKED_PDQX_V21_BACKEND_NUMPY,
        "all_passed": True,
        "goldens": computed,
        "goldens_sha256": sha256_json(computed),
    }


# ---------------------------------------------------------------------------
# 3. Exact PTS-Aligned Video Decoding & Low-Quality 8 Hz Resampling
# ---------------------------------------------------------------------------

def get_media_toolchain_versions(
    *,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
) -> dict[str, Any]:
    proto = validate_isolation_protocol(isolation_protocol)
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
    if proto == ISOLATION_PROTOCOL_V2_1:
        return {
            "isolation_protocol": ISOLATION_PROTOCOL_V2_1,
            "pdq_backend": LOCKED_PDQX_V21_BACKEND_NUMPY,
            "pdq_algorithm_version": PDQX_V21_ALGORITHM_VERSION,
            "ffmpeg_bin": ffmpeg_bin,
            "ffmpeg_version": ffmpeg_ver,
            "pyav_version": av_ver,
            "decode_threads": 1,
            "hwaccel": "disabled_cpu_only",
        }
    if proto == ISOLATION_PROTOCOL_V2:
        return {
            "isolation_protocol": ISOLATION_PROTOCOL_V2,
            "pdq_backend": LOCKED_PDQX_BACKEND_NUMPY,
            "pdq_algorithm_version": PDQX_ALGORITHM_VERSION,
            "ffmpeg_bin": ffmpeg_bin,
            "ffmpeg_version": ffmpeg_ver,
            "pyav_version": av_ver,
            "decode_threads": 1,
            "hwaccel": "disabled_cpu_only",
        }
    return {
        "pdq_backend": PDQ_BACKEND_TAG,
        "pdq_algorithm_version": PDQ_ALGORITHM_VERSION,
        "ffmpeg_bin": ffmpeg_bin,
        "ffmpeg_version": ffmpeg_ver,
        "pyav_version": av_ver,
        "decode_threads": 1,
        "hwaccel": "disabled_cpu_only",
    }


def get_toolchain_digest_for_protocol(
    toolchain: Mapping[str, Any],
    *,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
    backend_mode: str | None = None,
) -> str:
    """Compute canonical toolchain digest.

    - `v1_pdq256`: preserves legacy `sha256_json(toolchain)` verbatim for 100% backward compatibility.
    - `v2_pdqx` / `v2_1_pdqx`: hashes ONLY scientifically relevant decode/fingerprint fields
      (`isolation_protocol`, `pdq_algorithm_version`, `pdq_backend`, `pdq_backend_mode`, `pyav_version`,
      `decode_threads`, `hwaccel`), preventing false `TOOLCHAIN_DIGEST_MISMATCH` caused by ephemeral
      `ffmpeg_bin` PATH differences between S3a workers, supervisor verification, S3b, and S4.
    """
    proto = validate_isolation_protocol(isolation_protocol)
    tc = dict(toolchain)
    if backend_mode is not None:
        tc["pdq_backend_mode"] = str(backend_mode)
    if proto == ISOLATION_PROTOCOL_V1:
        return sha256_json(tc)
    default_alg = PDQX_V21_ALGORITHM_VERSION if proto == ISOLATION_PROTOCOL_V2_1 else PDQX_ALGORITHM_VERSION
    default_backend = LOCKED_PDQX_V21_BACKEND_NUMPY if proto == ISOLATION_PROTOCOL_V2_1 else LOCKED_PDQX_BACKEND_NUMPY
    canonical = {
        "isolation_protocol": proto,
        "pdq_algorithm_version": str(tc.get("pdq_algorithm_version", default_alg)),
        "pdq_backend": str(tc.get("pdq_backend", default_backend)),
        "pdq_backend_mode": str(tc.get("pdq_backend_mode", "numpy_locked")),
        "pyav_version": str(tc.get("pyav_version", "missing")),
        "decode_threads": int(tc.get("decode_threads", 1)),
        "hwaccel": str(tc.get("hwaccel", "disabled_cpu_only")),
    }
    return sha256_json(canonical)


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


def _detect_stream_rotation_degrees(stream: Any) -> int:
    """Detect display rotation degrees (0/90/180/270) from metadata OR FFmpeg DISPLAYMATRIX side_data."""
    try:
        rot_meta = stream.metadata.get("rotate")
        if rot_meta is not None:
            return int(round(float(rot_meta))) % 360
    except Exception:
        pass
    # Check PyAV side_data display matrix (used by modern MP4/MOV without legacy `rotate` tag)
    try:
        for sd in getattr(stream, "side_data", ()) or ():
            if "DISPLAYMATRIX" in str(getattr(sd, "type", "")).upper():
                raw = bytes(sd)
                if len(raw) >= 36:
                    mat = np.frombuffer(raw[:36], dtype="<i4").reshape(3, 3)
                    # Standard FFmpeg displaymatrix rotation angle in degrees
                    angle = -math.degrees(math.atan2(float(mat[0, 1]) / 65536.0, float(mat[0, 0]) / 65536.0))
                    return int(round(angle / 90.0) * 90) % 360
    except Exception:
        pass
    return 0


def _transform_frame_rgb24(rgb: np.ndarray, *, sar: Any, rot_deg: int) -> np.ndarray:
    """Apply exact SAR scaling and display rotation to a single RGB24 frame."""
    out = rgb
    if sar is not None and getattr(sar, "numerator", None) and getattr(sar, "denominator", None):
        if int(sar.numerator) != int(sar.denominator) and int(sar.numerator) > 0 and int(sar.denominator) > 0:
            from PIL import Image

            new_w = max(MIN_HASHABLE_DIM, int(round(out.shape[1] * (float(sar.numerator) / float(sar.denominator)))))
            out = np.asarray(Image.fromarray(out).resize((new_w, out.shape[0]), Image.BILINEAR), dtype=np.uint8)
    r = int(rot_deg) % 360
    if r == 90:
        out = np.rot90(out, k=3)
    elif r == 180:
        out = np.rot90(out, k=2)
    elif r == 270:
        out = np.rot90(out, k=1)
    return np.ascontiguousarray(out, dtype=np.uint8)


def _extract_sampled_pdq_streaming_pyav(
    video_path: Path,
    *,
    backend_mode: str = "numpy_locked",
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
    deadline_monotonic: float | None = None,
) -> tuple[dict[int, dict[str, Any]], float, bool]:
    """Bounded-memory two-pass streaming PyAV decode (`O(1)` RGB frame RAM even on long 1080p clips!).

    - `v1_pdq256`: 2 Hz (`min_samples=8`), Meta PDQ256, conditional 8 Hz fallback.
    - `v2_pdqx`: 4 Hz (`min_samples=12`), PDQ-X v2 (`pdqx256_gw_mcdct_v2`), motion-adaptive thinning
      (2 Hz floor / 16-bit motion trigger), conditional unthinned 8 Hz fallback.
    """
    import av  # type: ignore

    proto = validate_isolation_protocol(isolation_protocol)
    use_pdqx_sampling = is_pdqx_family_protocol(proto)
    base_fps = PDQX_BASE_FPS if use_pdqx_sampling else PDQ_BASE_FPS
    base_min_samples = PDQX_MIN_SAMPLES if use_pdqx_sampling else PDQ_MIN_SAMPLES

    def _check_deadline() -> None:
        if deadline_monotonic is not None and time.monotonic() > deadline_monotonic:
            raise TimeoutError(f"SINGLE_CLIP_DECODE_TIMEOUT:{video_path.name}")

    # Pass 1: PTS-only scan (tiny ~24 bytes/frame!)
    pts_records: list[tuple[float, int]] = []
    last_end_pts = 0.0
    rot_deg = 0
    sar = None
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
        rot_deg = _detect_stream_rotation_degrees(stream)
        sar = stream.sample_aspect_ratio

        for f_idx, frame in enumerate(container.decode(stream)):
            if (f_idx & 63) == 0:
                _check_deadline()
            if frame.pts is None:
                raise RuntimeError(f"Missing PTS on frame {f_idx}")
            pts_sec = float(frame.pts) * tb
            # Compatibility fix: PyAV 11.0.0 VideoFrame has no `.duration` attribute.
            _frame_dur = getattr(frame, "duration", None)
            fdur = (float(_frame_dur) * tb) if (_frame_dur is not None and _frame_dur > 0) else default_dur
            last_end_pts = max(last_end_pts, pts_sec + fdur)
            pts_records.append((pts_sec, f_idx))

    if not pts_records:
        raise RuntimeError("Decoded 0 video frames")

    # Sort by presentation PTS ascending (tie-break decode index)
    pts_records.sort(key=lambda x: (x[0], x[1]))
    duration_sec = max(0.0, last_end_pts - pts_records[0][0])
    if duration_sec <= 0.0:
        raise RuntimeError(f"Invalid non-positive duration {duration_sec}")

    sorted_pts = [x[0] for x in pts_records]
    pos_to_fidx = [x[1] for x in pts_records]
    sel_base_pos = select_pts_aligned_frame_indices(
        sorted_pts, duration_sec, fps=base_fps, min_samples=base_min_samples
    )
    target_base_fidx = {pos_to_fidx[p] for p in sel_base_pos}
    fidx_to_pts = {f_idx: pts_s for pts_s, f_idx in pts_records}

    computed_by_fidx: dict[int, dict[str, Any]] = {}

    def _decode_target_set(target_fids: set[int]) -> None:
        if not target_fids:
            return
        max_needed = max(target_fids)
        with av.open(str(video_path)) as container:
            stream = [s for s in container.streams if s.type == "video"][0]
            stream.thread_type = "NONE"
            stream.thread_count = 1
            for f_idx, frame in enumerate(container.decode(stream)):
                if (f_idx & 63) == 0:
                    _check_deadline()
                if f_idx in target_fids and f_idx not in computed_by_fidx:
                    rgb = _transform_frame_rgb24(frame.to_ndarray(format="rgb24"), sar=sar, rot_deg=rot_deg)
                    h_orig, h_mir, c_orig, c_mir, qual = compute_frame_views_for_protocol(
                        rgb, isolation_protocol=proto, backend_mode=backend_mode
                    )
                    frec: dict[str, Any] = {
                        "pts": float(fidx_to_pts[f_idx]),
                        "frame_idx": int(f_idx),
                        "orig_bytes": h_orig,
                        "mirror_bytes": h_mir,
                        "orig_hex": pdq_bytes32_to_hex(h_orig),
                        "quality": int(qual),
                    }
                    if c_orig is not None and c_mir is not None:
                        frec["crop90_orig_bytes"] = c_orig
                        frec["crop90_mirror_bytes"] = c_mir
                    computed_by_fidx[f_idx] = frec
                if f_idx >= max_needed:
                    break

    _decode_target_set(target_base_fidx)
    valid = [v for v in computed_by_fidx.values() if v["quality"] >= PDQ_MIN_QUALITY]
    if use_pdqx_sampling:
        valid.sort(key=lambda r: (r["pts"], r["frame_idx"]))
        valid = motion_adaptive_thin_frames(valid)
    distinct_orig = {v["orig_hex"] for v in valid}
    resampled_8hz = False
    if len(valid) < PDQ_MIN_VALID_FRAMES or len(distinct_orig) < PDQ_MIN_DISTINCT_ORIG_HASHES:
        resampled_8hz = True
        sel_8hz_pos = select_pts_aligned_frame_indices(
            sorted_pts, duration_sec, fps=PDQ_RESAMPLE_HZ, min_samples=base_min_samples
        )
        extra_fids = {pos_to_fidx[p] for p in sel_8hz_pos} - set(computed_by_fidx.keys())
        _decode_target_set(extra_fids)

    return computed_by_fidx, float(duration_sec), resampled_8hz


def decode_video_frames_with_pts_pyav(video_path: str | Path) -> tuple[list[tuple[float, int, np.ndarray]], float]:
    """Single-threaded CPU decode via PyAV (legacy helper for small unit tests; production uses streaming pass)."""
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
        rot = _detect_stream_rotation_degrees(stream)
        sar = stream.sample_aspect_ratio
        last_end_pts = 0.0
        for f_idx, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise RuntimeError(f"Missing PTS on frame {f_idx}")
            pts_sec = float(frame.pts) * tb
            # Compatibility fix: PyAV 11.0.0 VideoFrame has no `.duration` attribute.
            _frame_dur = getattr(frame, "duration", None)
            fdur = (float(_frame_dur) * tb) if (_frame_dur is not None and _frame_dur > 0) else default_dur
            last_end_pts = max(last_end_pts, pts_sec + fdur)
            rgb = _transform_frame_rgb24(frame.to_ndarray(format="rgb24"), sar=sar, rot_deg=rot)
            frames_out.append((pts_sec, f_idx, rgb))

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
    roles: Sequence[str] = ("donor",),
    backend_mode: str = "numpy_locked",
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
    per_clip_timeout_sec: float | None = None,
    decode_fn: Callable[[str | Path], tuple[list[tuple[float, int, np.ndarray]], float]] | None = None,
    precomputed_toolchain_digest: str | None = None,
) -> dict[str, Any]:
    """Extract full-file SHA256 + bounded-memory PTS-aligned perceptual fingerprint (`v1_pdq256` or `v2_pdqx`)."""
    proto = validate_isolation_protocol(isolation_protocol)
    vp = Path(video_path)
    src_info = canonicalize_media_source_identity(source_key if source_key is not None else clip_id)
    roles_sorted = sorted({str(r) for r in roles})
    if precomputed_toolchain_digest is not None:
        tc_digest = str(precomputed_toolchain_digest)
    else:
        tc = get_media_toolchain_versions(isolation_protocol=proto)
        tc_digest = get_toolchain_digest_for_protocol(tc, isolation_protocol=proto, backend_mode=backend_mode)
    if not vp.exists() or not vp.is_file():
        return {
            "clip_id": str(clip_id),
            "canonical_source_key": src_info["canonical_source_key"],
            "raw_source_key": src_info["raw_key"],
            "roles": roles_sorted,
            "isolation_protocol": proto,
            "pdq_backend_mode": backend_mode,
            "toolchain_digest": tc_digest,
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
    deadline = (time.monotonic() + float(per_clip_timeout_sec)) if per_clip_timeout_sec is not None else None
    try:
        if decode_fn is None:
            computed_by_idx, duration_sec, resampled_8hz = _extract_sampled_pdq_streaming_pyav(
                vp,
                backend_mode=backend_mode,
                isolation_protocol=proto,
                deadline_monotonic=deadline,
            )
        else:
            all_frames, duration_sec = decode_fn(vp)
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"SINGLE_CLIP_DECODE_TIMEOUT:{vp.name}")
            pts_list = [f[0] for f in all_frames]
            use_pdqx_sampling = is_pdqx_family_protocol(proto)
            base_fps = PDQX_BASE_FPS if use_pdqx_sampling else PDQ_BASE_FPS
            base_min = PDQX_MIN_SAMPLES if use_pdqx_sampling else PDQ_MIN_SAMPLES
            sel_base = select_pts_aligned_frame_indices(pts_list, duration_sec, fps=base_fps, min_samples=base_min)
            computed_by_idx = {}

            def _compute_indices(indices: Sequence[int]) -> None:
                for idx in indices:
                    if idx in computed_by_idx:
                        continue
                    pts_val, frame_num, rgb = all_frames[idx]
                    h_orig, h_mir, c_orig, c_mir, qual = compute_frame_views_for_protocol(
                        rgb, isolation_protocol=proto, backend_mode=backend_mode
                    )
                    frec: dict[str, Any] = {
                        "pts": float(pts_val),
                        "frame_idx": int(frame_num),
                        "orig_bytes": h_orig,
                        "mirror_bytes": h_mir,
                        "orig_hex": pdq_bytes32_to_hex(h_orig),
                        "quality": int(qual),
                    }
                    if c_orig is not None and c_mir is not None:
                        frec["crop90_orig_bytes"] = c_orig
                        frec["crop90_mirror_bytes"] = c_mir
                    computed_by_idx[idx] = frec

            _compute_indices(sel_base)
            valid0 = [v for v in computed_by_idx.values() if v["quality"] >= PDQ_MIN_QUALITY]
            if use_pdqx_sampling:
                valid0.sort(key=lambda r: (r["pts"], r["frame_idx"]))
                valid0 = motion_adaptive_thin_frames(valid0)
            dist0 = {v["orig_hex"] for v in valid0}
            resampled_8hz = False
            if len(valid0) < PDQ_MIN_VALID_FRAMES or len(dist0) < PDQ_MIN_DISTINCT_ORIG_HASHES:
                resampled_8hz = True
                sel_8hz = select_pts_aligned_frame_indices(
                    pts_list, duration_sec, fps=PDQ_RESAMPLE_HZ, min_samples=base_min
                )
                _compute_indices(sel_8hz)
    except TimeoutError:
        raise
    except Exception as exc:
        return {
            "clip_id": str(clip_id),
            "canonical_source_key": src_info["canonical_source_key"],
            "raw_source_key": src_info["raw_key"],
            "roles": roles_sorted,
            "isolation_protocol": proto,
            "pdq_backend_mode": backend_mode,
            "toolchain_digest": tc_digest,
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

    valid = [v for v in computed_by_idx.values() if v["quality"] >= PDQ_MIN_QUALITY]
    valid.sort(key=lambda r: (r["pts"], r["frame_idx"]))
    if is_pdqx_family_protocol(proto) and (not resampled_8hz):
        valid = motion_adaptive_thin_frames(valid)
    distinct_orig = {v["orig_hex"] for v in valid}
    passed = (len(valid) >= PDQ_MIN_VALID_FRAMES) and (len(distinct_orig) >= PDQ_MIN_DISTINCT_ORIG_HASHES)
    fp_status = "OK" if passed else "UNCHECKED"

    fp_digest_items = (
        [
            (v["pts"], v["orig_hex"], pdq_bytes32_to_hex(v["crop90_orig_bytes"]), v["quality"])
            for v in valid
        ]
        if protocol_has_crop90_view(proto)
        else [(v["pts"], v["orig_hex"], v["quality"]) for v in valid]
    )
    return {
        "clip_id": str(clip_id),
        "canonical_source_key": src_info["canonical_source_key"],
        "raw_source_key": src_info["raw_key"],
        "roles": roles_sorted,
        "isolation_protocol": proto,
        "pdq_backend_mode": backend_mode,
        "toolchain_digest": tc_digest,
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
        "fingerprint_digest": sha256_json(fp_digest_items),
    }


# ---------------------------------------------------------------------------
# 4. Compact Sharded Storage with Resume & File-Change Invalidation
# ---------------------------------------------------------------------------

def _infer_shard_protocol(meta: Mapping[str, Any]) -> str:
    if meta.get("isolation_protocol"):
        return validate_isolation_protocol(str(meta["isolation_protocol"]))
    tc = meta.get("toolchain") or {}
    if isinstance(tc, Mapping):
        if tc.get("isolation_protocol"):
            return validate_isolation_protocol(str(tc["isolation_protocol"]))
        alg = str(tc.get("pdq_algorithm_version", ""))
        if alg == PDQX_V21_ALGORITHM_VERSION:
            return ISOLATION_PROTOCOL_V2_1
        if alg == PDQX_ALGORITHM_VERSION:
            return ISOLATION_PROTOCOL_V2
    return ISOLATION_PROTOCOL_V1


def write_fingerprint_shard(
    shard_dir: str | Path,
    shard_name: str,
    clip_records: Sequence[Mapping[str, Any]],
    *,
    toolchain: Mapping[str, Any] | None = None,
    isolation_protocol: str | None = None,
) -> dict[str, Any]:
    """Write compact binary `.npz` + `.meta.json` atomically (~73 B/fr for v1/v2; ~137 B/fr for v2_1_pdqx)."""
    sd = Path(shard_dir)
    sd.mkdir(parents=True, exist_ok=True)
    if isolation_protocol is not None:
        proto = validate_isolation_protocol(isolation_protocol)
    elif toolchain is not None and toolchain.get("isolation_protocol"):
        proto = validate_isolation_protocol(str(toolchain["isolation_protocol"]))
    elif toolchain is not None and str(toolchain.get("pdq_algorithm_version", "")) == PDQX_V21_ALGORITHM_VERSION:
        proto = ISOLATION_PROTOCOL_V2_1
    elif toolchain is not None and str(toolchain.get("pdq_algorithm_version", "")) == PDQX_ALGORITHM_VERSION:
        proto = ISOLATION_PROTOCOL_V2
    else:
        proto = ISOLATION_PROTOCOL_V1
    has_crop90 = protocol_has_crop90_view(proto)
    tc = dict(toolchain or get_media_toolchain_versions(isolation_protocol=proto))

    orig_blocks: list[np.ndarray] = []
    mir_blocks: list[np.ndarray] = []
    c90_orig_blocks: list[np.ndarray] = []
    c90_mir_blocks: list[np.ndarray] = []
    pts_blocks: list[np.ndarray] = []
    fidx_blocks: list[np.ndarray] = []
    qual_blocks: list[np.ndarray] = []
    offsets: list[int] = [0]
    n_fr_acc = 0
    meta_clips: list[dict[str, Any]] = []

    for rec in clip_records:
        rec_proto = rec.get("isolation_protocol")
        if rec_proto is not None and validate_isolation_protocol(str(rec_proto)) != proto:
            raise RuntimeError(
                f"INTEGRITY_HOLD: MIXED_PROTOCOL_IN_SHARD_WRITE: shard={proto}, clip={rec['clip_id']} has {rec_proto}"
            )
        packed = rec.get("_packed_frames")
        if packed is not None:
            if len(packed) == 7:
                oh, mh, pt, fi, qu, coh, cmh = packed
            else:
                oh, mh, pt, fi, qu = packed
                coh, cmh = None, None
            nf = int(oh.shape[0])
            if nf > 0:
                orig_blocks.append(np.asarray(oh, dtype=np.uint8).reshape(nf, 32))
                mir_blocks.append(np.asarray(mh, dtype=np.uint8).reshape(nf, 32))
                if has_crop90:
                    if coh is None or cmh is None:
                        raise RuntimeError(
                            f"INTEGRITY_HOLD: MISSING_CROP90_IN_V21_SHARD_WRITE: clip={rec['clip_id']}"
                        )
                    c90_orig_blocks.append(np.asarray(coh, dtype=np.uint8).reshape(nf, 32))
                    c90_mir_blocks.append(np.asarray(cmh, dtype=np.uint8).reshape(nf, 32))
                pts_blocks.append(np.asarray(pt, dtype=np.float32).reshape(nf))
                fidx_blocks.append(np.asarray(fi, dtype=np.int32).reshape(nf))
                qual_blocks.append(np.asarray(qu, dtype=np.uint8).reshape(nf))
                n_fr_acc += nf
        else:
            frames = rec.get("frames", [])
            nf = len(frames)
            if nf > 0:
                orig_blocks.append(
                    np.stack([np.asarray(fr["orig_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0)
                )
                mir_blocks.append(
                    np.stack([np.asarray(fr["mirror_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0)
                )
                if has_crop90:
                    if any("crop90_orig_bytes" not in fr or "crop90_mirror_bytes" not in fr for fr in frames):
                        raise RuntimeError(
                            f"INTEGRITY_HOLD: MISSING_CROP90_IN_V21_SHARD_WRITE: clip={rec['clip_id']}"
                        )
                    c90_orig_blocks.append(
                        np.stack([np.asarray(fr["crop90_orig_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0)
                    )
                    c90_mir_blocks.append(
                        np.stack([np.asarray(fr["crop90_mirror_bytes"], dtype=np.uint8).reshape(32) for fr in frames], axis=0)
                    )
                pts_blocks.append(np.asarray([float(fr["pts"]) for fr in frames], dtype=np.float32))
                fidx_blocks.append(np.asarray([int(fr["frame_idx"]) for fr in frames], dtype=np.int32))
                qual_blocks.append(np.asarray([int(fr["quality"]) for fr in frames], dtype=np.uint8))
                n_fr_acc += nf
        offsets.append(n_fr_acc)
        meta_clips.append(
            {
                "clip_id": rec["clip_id"],
                "canonical_source_key": rec["canonical_source_key"],
                "raw_source_key": rec["raw_source_key"],
                "roles": list(rec.get("roles", ["donor"])),
                "isolation_protocol": proto,
                "pdq_backend_mode": rec.get("pdq_backend_mode", "numpy_locked"),
                "toolchain_digest": rec.get("toolchain_digest"),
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
    n_fr = n_fr_acc
    npz_arrays: dict[str, np.ndarray] = {
        "orig_hashes": np.concatenate(orig_blocks, axis=0) if orig_blocks else np.zeros((0, 32), dtype=np.uint8),
        "mirror_hashes": np.concatenate(mir_blocks, axis=0) if mir_blocks else np.zeros((0, 32), dtype=np.uint8),
        "pts": np.concatenate(pts_blocks, axis=0) if pts_blocks else np.zeros((0,), dtype=np.float32),
        "frame_idx": np.concatenate(fidx_blocks, axis=0) if fidx_blocks else np.zeros((0,), dtype=np.int32),
        "quality": np.concatenate(qual_blocks, axis=0) if qual_blocks else np.zeros((0,), dtype=np.uint8),
        "clip_offsets": np.asarray(offsets, dtype=np.int32),
    }
    if has_crop90:
        npz_arrays["crop90_orig_hashes"] = (
            np.concatenate(c90_orig_blocks, axis=0) if c90_orig_blocks else np.zeros((0, 32), dtype=np.uint8)
        )
        npz_arrays["crop90_mirror_hashes"] = (
            np.concatenate(c90_mir_blocks, axis=0) if c90_mir_blocks else np.zeros((0, 32), dtype=np.uint8)
        )
    np.savez(tmp_npz, **npz_arrays)
    os.replace(tmp_npz, npz_path)
    npz_sha = sha256_file(npz_path)

    schema_ver = (
        "uarcap_v42_pdq_shard_v2_1"
        if proto == ISOLATION_PROTOCOL_V2_1
        else ("uarcap_v42_pdq_shard_v2" if proto == ISOLATION_PROTOCOL_V2 else "uarcap_v42_pdq_shard_v1")
    )
    meta_payload = {
        "schema_version": schema_ver,
        "isolation_protocol": proto,
        "has_crop90_view": bool(has_crop90),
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


def load_fingerprint_shards(
    shard_dir: str | Path,
    *,
    deduplicate_latest_by_clip_id: bool = True,
    expected_isolation_protocol: str | None = None,
) -> dict[str, Any]:
    """Load and concatenate compact `.npz` + `.meta.json` shards with SHA256 integrity, duplicate-ID handling,
    and fail-closed `isolation_protocol` verification (NEVER allows mixing v1 / v2 / v2_1 shards!).
    """
    exp_proto = (
        validate_isolation_protocol(expected_isolation_protocol)
        if expected_isolation_protocol is not None
        else None
    )
    sd = Path(shard_dir)
    meta_files = sorted(sd.glob("*.meta.json"))
    raw_entries: list[
        tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ] = []
    duplicate_clip_ids: list[str] = []
    seen_ids: dict[str, int] = {}
    observed_protocols: set[str] = set()

    for mf in meta_files:
        meta = read_json(mf)
        shard_proto = _infer_shard_protocol(meta)
        observed_protocols.add(shard_proto)
        if exp_proto is not None and shard_proto != exp_proto:
            raise RuntimeError(
                f"INTEGRITY_HOLD: SHARD_ISOLATION_PROTOCOL_MISMATCH in {mf.name}: "
                f"expected {exp_proto!r}, got {shard_proto!r}. Never mix v1/v2/v2_1 shards!"
            )
        if len(observed_protocols) > 1:
            raise RuntimeError(
                f"INTEGRITY_HOLD: MIXED_ISOLATION_PROTOCOLS_IN_SHARD_DIR:{sorted(observed_protocols)} in {sd}"
            )
        npz_path = sd / meta["npz_file"]
        if not npz_path.exists():
            raise RuntimeError(f"INTEGRITY_HOLD: shard npz missing for {mf}: {npz_path}")
        if sha256_file(npz_path) != meta["npz_sha256"]:
            raise RuntimeError(f"INTEGRITY_HOLD: shard npz SHA256 mismatch for {npz_path}")
        need_c90 = protocol_has_crop90_view(shard_proto)
        with np.load(npz_path) as z:
            o_all = np.array(z["orig_hashes"], copy=True)
            m_all = np.array(z["mirror_hashes"], copy=True)
            p_all = np.array(z["pts"], copy=True)
            fi_all = np.array(z["frame_idx"], copy=True)
            q_all = np.array(z["quality"], copy=True)
            co = np.array(z["clip_offsets"], copy=True)
            if need_c90:
                if "crop90_orig_hashes" not in z or "crop90_mirror_hashes" not in z:
                    raise RuntimeError(
                        f"INTEGRITY_HOLD: V21_SHARD_MISSING_CROP90_ARRAYS in {npz_path}"
                    )
                c90_o_all = np.array(z["crop90_orig_hashes"], copy=True)
                c90_m_all = np.array(z["crop90_mirror_hashes"], copy=True)
                if c90_o_all.shape != o_all.shape or c90_m_all.shape != m_all.shape:
                    raise RuntimeError(f"INTEGRITY_HOLD: V21_CROP90_SHAPE_MISMATCH in {npz_path}")
            else:
                c90_o_all = None
                c90_m_all = None
        if len(co) != len(meta["clips"]) + 1:
            raise RuntimeError(f"INTEGRITY_HOLD: shard clip_offsets length mismatch in {npz_path}")
        for i, cmeta in enumerate(meta["clips"]):
            s, e = int(co[i]), int(co[i + 1])
            cid = str(cmeta["clip_id"])
            entry = (
                cmeta,
                o_all[s:e],
                m_all[s:e],
                p_all[s:e],
                fi_all[s:e],
                q_all[s:e],
                c90_o_all[s:e] if c90_o_all is not None else None,
                c90_m_all[s:e] if c90_m_all is not None else None,
            )
            if deduplicate_latest_by_clip_id and cid in seen_ids:
                duplicate_clip_ids.append(cid)
                raw_entries[seen_ids[cid]] = entry
            else:
                seen_ids[cid] = len(raw_entries)
                raw_entries.append(entry)

    all_clips: list[dict[str, Any]] = []
    orig_parts: list[np.ndarray] = []
    mir_parts: list[np.ndarray] = []
    c90_orig_parts: list[np.ndarray] = []
    c90_mir_parts: list[np.ndarray] = []
    pts_parts: list[np.ndarray] = []
    fidx_parts: list[np.ndarray] = []
    qual_parts: list[np.ndarray] = []
    offsets: list[int] = [0]
    cur_off = 0
    resolved_proto = exp_proto or (next(iter(observed_protocols)) if observed_protocols else ISOLATION_PROTOCOL_V1)
    has_c90 = protocol_has_crop90_view(resolved_proto)
    for cmeta, oh, mh, pt, fi, qu, coh, cmh in raw_entries:
        all_clips.append(cmeta)
        orig_parts.append(oh)
        mir_parts.append(mh)
        if has_c90:
            assert coh is not None and cmh is not None
            c90_orig_parts.append(coh)
            c90_mir_parts.append(cmh)
        pts_parts.append(pt)
        fidx_parts.append(fi)
        qual_parts.append(qu)
        cur_off += int(oh.shape[0])
        offsets.append(cur_off)

    out_dict: dict[str, Any] = {
        "isolation_protocol": resolved_proto,
        "has_crop90_view": bool(has_c90),
        "clips": all_clips,
        "orig_hashes": np.concatenate(orig_parts, axis=0) if orig_parts else np.zeros((0, 32), dtype=np.uint8),
        "mirror_hashes": np.concatenate(mir_parts, axis=0) if mir_parts else np.zeros((0, 32), dtype=np.uint8),
        "pts": np.concatenate(pts_parts, axis=0) if pts_parts else np.zeros((0,), dtype=np.float32),
        "frame_idx": np.concatenate(fidx_parts, axis=0) if fidx_parts else np.zeros((0,), dtype=np.int32),
        "quality": np.concatenate(qual_parts, axis=0) if qual_parts else np.zeros((0,), dtype=np.uint8),
        "clip_offsets": np.asarray(offsets, dtype=np.int64),
        "duplicate_clip_ids_resolved": sorted(set(duplicate_clip_ids)),
    }
    if has_c90:
        out_dict["crop90_orig_hashes"] = (
            np.concatenate(c90_orig_parts, axis=0) if c90_orig_parts else np.zeros((0, 32), dtype=np.uint8)
        )
        out_dict["crop90_mirror_hashes"] = (
            np.concatenate(c90_mir_parts, axis=0) if c90_mir_parts else np.zeros((0, 32), dtype=np.uint8)
        )
    else:
        out_dict["crop90_orig_hashes"] = None
        out_dict["crop90_mirror_hashes"] = None
    return out_dict


def is_cached_clip_still_valid(
    cached_meta: Mapping[str, Any],
    current_video_path: str | Path,
    *,
    expected_source_key: str | None = None,
    expected_roles: Sequence[str] | None = None,
    expected_toolchain_digest: str | None = None,
    expected_backend_mode: str | None = None,
    expected_isolation_protocol: str | None = None,
    verify_content_sha256: bool = True,
) -> tuple[bool, str | None]:
    """D02 strict cache validation: binds current path, raw file bytes SHA256, source, roles, protocol & toolchain!

    Catches same-size + same-mtime file replacement, path move, role change, protocol drift, and backend/tool drift.
    Returns `(is_valid, invalidation_reason_or_None)`.
    """
    p = Path(current_video_path)
    if not p.exists() or not p.is_file():
        return False, "FILE_MISSING"
    if expected_isolation_protocol is not None:
        exp_p = validate_isolation_protocol(expected_isolation_protocol)
        cached_p = validate_isolation_protocol(str(cached_meta.get("isolation_protocol", ISOLATION_PROTOCOL_V1)))
        if cached_p != exp_p:
            return False, f"ISOLATION_PROTOCOL_CHANGED:{cached_p}!={exp_p}"
    try:
        if str(Path(cached_meta.get("file_path", "")).resolve()) != str(p.resolve()):
            return False, "FILE_PATH_CHANGED"
    except Exception:
        return False, "FILE_PATH_UNRESOLVABLE"
    st = p.stat()
    if int(st.st_size) != int(cached_meta.get("file_size_bytes", -1)):
        return False, "FILE_SIZE_CHANGED"
    if abs(float(st.st_mtime) - float(cached_meta.get("file_mtime", -1.0))) >= 1e-3:
        return False, "FILE_MTIME_CHANGED"
    if verify_content_sha256:
        cached_sha = cached_meta.get("file_sha256")
        if not cached_sha or sha256_file(p) != str(cached_sha):
            return False, "FILE_BYTES_SHA256_CHANGED"
    if expected_source_key is not None:
        exp_canon = canonicalize_media_source_identity(expected_source_key)["canonical_source_key"]
        if cached_meta.get("canonical_source_key") != exp_canon:
            return False, "CANONICAL_SOURCE_CHANGED"
    if expected_roles is not None:
        exp_r = sorted({str(r) for r in expected_roles})
        cur_r = sorted({str(r) for r in cached_meta.get("roles", ["donor"])})
        if cur_r != exp_r:
            return False, "ROLES_CHANGED"
    if expected_backend_mode is not None:
        if str(cached_meta.get("pdq_backend_mode", "")) != str(expected_backend_mode):
            return False, "PDQ_BACKEND_CHANGED"
    if expected_toolchain_digest is not None:
        if str(cached_meta.get("toolchain_digest", "")) != str(expected_toolchain_digest):
            return False, "TOOLCHAIN_DIGEST_CHANGED"
    return True, None


# ---------------------------------------------------------------------------
# 5. 60-Second Read-Only Old-V3 S0 State Machine & Resource Watcher (D03)
# ---------------------------------------------------------------------------

class OldV3HealthWatcher:
    """Read-only watcher delegating to `cpu_budget.inspect_old_v3_state` every `check_interval_sec`.

    - Strictly read-only (NEVER modifies V3 heartbeat, whitelist, status, or gpu.lock).
    - Distinguishes S0 `V3_TERMINAL_SEALED`, `V3_ACTIVE_HEALTHY`, and `V3_PAUSED_OR_UNKNOWN`.
    - When `v3_guard_enabled=True`, missing V3 files NEVER default to safe!
    - When all whitelisted V3 tasks are `COMPLETE_VERIFIED` and terminal receipt is sealed,
      stale historical `ACTIVE` heartbeat does NOT pause infinitely.
    """

    def __init__(
        self,
        *,
        heartbeat_path: str | Path | None = None,
        whitelist_path: str | Path | None = None,
        status_path: str | Path | None = None,
        terminal_receipt_path: str | Path | None = None,
        watchdog_path: str | Path | None = None,
        disk_check_path: str | Path = ".",
        check_interval_sec: float = 60.0,
        min_free_disk_gib: float = 20.0,
        max_heartbeat_stale_sec: float = 600.0,
        allow_active_v3_overlap: bool = False,
        v3_guard_enabled: bool | None = None,
        clock_fn: Callable[[], float] | None = None,
        now_epoch_fn: Callable[[], float] | None = None,
        disk_free_gib_fn: Callable[[str | Path], float] | None = None,
    ) -> None:
        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path else None
        self.whitelist_path = Path(whitelist_path) if whitelist_path else None
        self.status_path = Path(status_path) if status_path else None
        self.terminal_receipt_path = Path(terminal_receipt_path) if terminal_receipt_path else None
        self.watchdog_path = Path(watchdog_path) if watchdog_path else None
        self.disk_check_path = Path(disk_check_path)
        self.check_interval_sec = float(check_interval_sec)
        self.min_free_disk_gib = float(min_free_disk_gib)
        self.max_heartbeat_stale_sec = float(max_heartbeat_stale_sec)
        self.allow_active_v3_overlap = bool(allow_active_v3_overlap)
        # If any V3 path was configured, guard is enabled; if caller explicitly passed bool, honor it.
        if v3_guard_enabled is None:
            self.v3_guard_enabled = any(
                x is not None for x in (heartbeat_path, whitelist_path, status_path, terminal_receipt_path, watchdog_path)
            )
        else:
            self.v3_guard_enabled = bool(v3_guard_enabled)
        self._clock = clock_fn or time.monotonic
        self._now_epoch = now_epoch_fn
        self._disk_free_fn = disk_free_gib_fn
        self._last_check = -1e18

    def check_now(self, *, force: bool = False) -> dict[str, Any]:
        from .cpu_budget import inspect_old_v3_state

        now = float(self._clock())
        if not force and (now - self._last_check) < self.check_interval_sec:
            return {"checked": False, "should_pause": False, "reason": None}
        self._last_check = now
        res = inspect_old_v3_state(
            disk_check_path=self.disk_check_path,
            min_free_disk_gib=self.min_free_disk_gib,
            whitelist_path=self.whitelist_path,
            status_path=self.status_path,
            terminal_receipt_path=self.terminal_receipt_path,
            heartbeat_path=self.heartbeat_path,
            watchdog_path=self.watchdog_path,
            allow_active_v3_overlap=self.allow_active_v3_overlap,
            max_heartbeat_stale_sec=self.max_heartbeat_stale_sec,
            now_epoch_fn=self._now_epoch,
            disk_free_gib_fn=self._disk_free_fn,
            v3_guard_enabled=self.v3_guard_enabled,
        )
        return {"checked": True, **res}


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


def _build_coordinator_error_record(
    *,
    clip_id: str,
    file_path: str,
    source_key: str | None,
    roles: Sequence[str],
    backend_mode: str,
    tc_digest: str,
    decode_status: str,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
) -> dict[str, Any]:
    vp = Path(file_path)
    src_info = canonicalize_media_source_identity(source_key if source_key is not None else clip_id)
    exists = vp.exists() and vp.is_file()
    st = vp.stat() if exists else None
    file_sha = sha256_file(vp) if exists else None
    return {
        "clip_id": str(clip_id),
        "canonical_source_key": src_info["canonical_source_key"],
        "raw_source_key": src_info["raw_key"],
        "roles": sorted({str(r) for r in roles}),
        "isolation_protocol": validate_isolation_protocol(isolation_protocol),
        "pdq_backend_mode": backend_mode,
        "toolchain_digest": tc_digest,
        "file_path": str(vp),
        "exists": bool(exists),
        "file_size_bytes": int(st.st_size) if st is not None else 0,
        "file_mtime": float(st.st_mtime) if st is not None else 0.0,
        "file_sha256": file_sha,
        "duration_sec": 0.0,
        "decode_status": str(decode_status),
        "fingerprint_status": "UNCHECKED",
        "resampled_8hz": False,
        "n_sampled_total": 0,
        "n_valid_frames": 0,
        "n_distinct_orig_hashes": 0,
        "frames": [],
    }


def run_sharded_fingerprint_campaign(
    *,
    items: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    shard_size: int = 1024,
    workers: int = 1,
    max_wall_seconds: float | None = None,
    per_clip_timeout_sec: float = 120.0,
    max_clips: int | None = None,
    backend_mode: str = "numpy_locked",
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
    watcher: OldV3HealthWatcher | None = None,
    cpu_budget: Any | None = None,
    ledger_filename: str = "cpu_budget_ledger.json",
    budget_phase: str = "campaign",
    prior_ledger_paths: Sequence[str | Path] | None = None,
    summary_filename: str = "CAMPAIGN_SUMMARY.json",
    decode_fn: Callable[[str | Path], tuple[list[tuple[float, int, np.ndarray]], float]] | None = None,
    total_corpus_size_for_projection: int | None = None,
    max_worker_crash_retries: int = 1,
    max_ram_fraction: float | None = None,
) -> dict[str, Any]:
    """Resumable, bounded-memory sharded fingerprint campaign with configurable multiprocessing (1..24 workers).

    - Coordinator loads/deduplicates manifest ONCE, verifies existing shards ONCE (fail-closed on
      `isolation_protocol` mismatch!), dispatches tiny per-clip tuples over `spawn` IPC (zero full-manifest
      loading in workers!), writes all shards atomically in deterministic manifest order, and manages
      Old-V3 health, CPU budget, timeouts, and worker crash recovery.
    - Every worker strictly enforces single-threaded decoding (`thread_type="NONE"`, `thread_count=1`) and
      single-threaded BLAS/OpenMP, guaranteeing bit-identical fingerprints vs `workers=1`.
    """
    from .cpu_budget import CPUBudgetExceededError, PersistentCPUBudget
    from .mp_runtime import (
        ManagedFingerprintPool,
        compute_iowait_pct,
        get_host_resources,
        get_process_tree_rss_bytes,
        read_linux_cpu_iowait_ticks,
        validate_workers,
    )

    proto = validate_isolation_protocol(isolation_protocol)
    n_workers = validate_workers(workers)
    out = Path(output_dir)
    shards_dir = out / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    tc = get_media_toolchain_versions(isolation_protocol=proto)
    tc["pdq_backend_mode"] = backend_mode
    tc_digest = get_toolchain_digest_for_protocol(tc, isolation_protocol=proto, backend_mode=backend_mode)

    # Persistent phase-scoped cumulative CPU budget (never resets across restarts within the same phase;
    # links & preserves untouched prior phase ledgers such as standalone benchmark when transitioning!)
    budget = (
        cpu_budget
        if cpu_budget is not None
        else PersistentCPUBudget(
            out / ledger_filename,
            max_wall_seconds=max_wall_seconds,
            phase=budget_phase,
            prior_ledger_paths=prior_ledger_paths,
        )
    )

    # Build expected item lookup (detect duplicate clip_ids in input manifest!)
    item_by_id: dict[str, Mapping[str, Any]] = {}
    duplicate_manifest_ids: list[str] = []
    dedup_items: list[Mapping[str, Any]] = []
    for it in items:
        cid = str(it["clip_id"])
        if cid in item_by_id:
            duplicate_manifest_ids.append(cid)
            continue
        item_by_id[cid] = it
        dedup_items.append(it)

    # Load existing shards, verify `.npz` integrity & protocol match, and validate every cached clip!
    cached_by_id: dict[str, dict[str, Any]] = {}
    invalidation_records: list[dict[str, Any]] = []
    existing_shard_count = 0
    for mf in sorted(shards_dir.glob("*.meta.json")):
        existing_shard_count += 1
        meta = read_json(mf)
        shard_proto = _infer_shard_protocol(meta)
        if shard_proto != proto:
            raise RuntimeError(
                f"INTEGRITY_HOLD: SHARD_ISOLATION_PROTOCOL_MISMATCH during resume in {mf.name}: "
                f"expected {proto!r}, found {shard_proto!r}. Never mix v1_pdq256 and v2_pdqx shards!"
            )
        npz_path = shards_dir / meta["npz_file"]
        if not npz_path.exists() or sha256_file(npz_path) != meta["npz_sha256"]:
            raise RuntimeError(f"INTEGRITY_HOLD: corrupted or missing shard npz during resume: {npz_path}")
        for c in meta.get("clips", []):
            cid = str(c["clip_id"])
            if cid not in item_by_id:
                continue
            cur_it = item_by_id[cid]
            ok, reason = is_cached_clip_still_valid(
                c,
                cur_it["file_path"],
                expected_source_key=cur_it.get("source_key") or cur_it.get("raw_source_key") or cur_it.get("canonical_source_key") or cid,
                expected_roles=cur_it.get("roles", ["donor"]),
                expected_toolchain_digest=tc_digest,
                expected_backend_mode=backend_mode,
                expected_isolation_protocol=proto,
                verify_content_sha256=True,
            )
            if ok:
                cached_by_id[cid] = c
            else:
                invalidation_records.append({"clip_id": cid, "reason": reason, "shard": mf.name})

    host_res = get_host_resources()
    host_total_ram_bytes = int(host_res.get("total_ram_bytes", 0) or 0)
    iowait_start = read_linux_cpu_iowait_ticks()

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    worker_cpu_sec_total = 0.0
    bytes_read = 0
    processed_new = 0
    skipped_cached = 0
    n_ok = 0
    n_unchecked = 0
    n_decode_errors = 0
    n_timeouts = 0
    worker_failures = 0
    n_frames_total = 0
    stopped_reason: str | None = None
    per_clip_wall_secs: list[float] = []

    rss_init = get_process_tree_rss_bytes()
    peak_coord_rss = int(rss_init["coordinator_rss_bytes"])
    peak_workers_rss = 0
    peak_total_rss = int(rss_init["total_rss_bytes"])

    def _sample_rss(worker_pids: Sequence[int] = ()) -> dict[str, int]:
        nonlocal peak_coord_rss, peak_workers_rss, peak_total_rss
        snap = get_process_tree_rss_bytes(worker_pids)
        if snap["coordinator_rss_bytes"] > peak_coord_rss:
            peak_coord_rss = snap["coordinator_rss_bytes"]
        if snap["workers_rss_bytes"] > peak_workers_rss:
            peak_workers_rss = snap["workers_rss_bytes"]
        if snap["total_rss_bytes"] > peak_total_rss:
            peak_total_rss = snap["total_rss_bytes"]
        return snap

    pending_batch: list[dict[str, Any]] = []
    shard_idx = existing_shard_count
    last_cursor_idx = -1

    def _consume_completed_record(idx_pos: int, rec: dict[str, Any]) -> None:
        nonlocal bytes_read, processed_new, n_decode_errors, n_ok, n_unchecked, n_frames_total
        nonlocal shard_idx, last_cursor_idx, pending_batch
        bytes_read += int(rec["file_size_bytes"])
        processed_new += 1
        if str(rec.get("decode_status", "")) != "OK":
            n_decode_errors += 1
        if rec["fingerprint_status"] == "OK":
            n_ok += 1
        else:
            n_unchecked += 1
        n_frames_total += int(rec["n_valid_frames"])
        pending_batch.append(rec)
        last_cursor_idx = idx_pos

        if len(pending_batch) >= int(shard_size):
            write_fingerprint_shard(
                shards_dir, f"shard_{shard_idx:05d}", pending_batch, toolchain=tc, isolation_protocol=proto
            )
            shard_idx += 1
            pending_batch = []
            budget.update_cursor({"last_completed_idx": last_cursor_idx, "shards_written": shard_idx})

    if n_workers == 1:
        # Exact zero-spawn single-process fast path
        last_rss_t = time.monotonic()
        for idx_pos, item in enumerate(dedup_items):
            cid = str(item["clip_id"])
            if cid in cached_by_id:
                skipped_cached += 1
                if str(cached_by_id[cid].get("decode_status", "")) != "OK":
                    n_decode_errors += 1
                if cached_by_id[cid].get("fingerprint_status") == "OK":
                    n_ok += 1
                else:
                    n_unchecked += 1
                n_frames_total += int(cached_by_id[cid].get("n_valid_frames", 0))
                last_cursor_idx = idx_pos
                continue

            if watcher is not None:
                w_res = watcher.check_now()
                if w_res["should_pause"]:
                    stopped_reason = f"PAUSED_BY_OLD_V3_OR_RESOURCE_WATCHER:{w_res['reason']}"
                    budget.record_pause(stopped_reason, {"last_completed_idx": last_cursor_idx, "next_clip_id": cid})
                    break

            try:
                step_timeout = budget.step_timeout_seconds(per_clip_timeout_sec)
            except CPUBudgetExceededError as exc:
                stopped_reason = str(exc)
                budget.record_pause(stopped_reason, {"last_completed_idx": last_cursor_idx, "next_clip_id": cid})
                break

            if max_clips is not None and processed_new >= int(max_clips):
                stopped_reason = f"MAX_CLIPS_REACHED:{max_clips}"
                budget.record_pause(stopped_reason, {"last_completed_idx": last_cursor_idx, "next_clip_id": cid})
                break

            c_t0 = time.perf_counter()
            try:
                rec = extract_clip_pdq_fingerprint(
                    clip_id=cid,
                    video_path=item["file_path"],
                    source_key=item.get("source_key") or item.get("raw_source_key") or item.get("canonical_source_key"),
                    roles=item.get("roles", ["donor"]),
                    backend_mode=backend_mode,
                    isolation_protocol=proto,
                    per_clip_timeout_sec=step_timeout,
                    decode_fn=decode_fn,
                    precomputed_toolchain_digest=tc_digest,
                )
            except TimeoutError as exc:
                n_timeouts += 1
                stopped_reason = f"SINGLE_CLIP_TIMEOUT_PAUSE:{exc}"
                budget.record_pause(stopped_reason, {"last_completed_idx": last_cursor_idx, "timed_out_clip_id": cid})
                break

            per_clip_wall_secs.append(time.perf_counter() - c_t0)
            _consume_completed_record(idx_pos, rec)
            if (time.monotonic() - last_rss_t) >= 1.0 or processed_new <= 4:
                _sample_rss()
                last_rss_t = time.monotonic()
    else:
        # Multiprocess coordinator-worker architecture (spawn, single-thread decode per worker,
        # zero full-manifest loading in workers, deterministic manifest-order shard flushing!)
        todo_tasks: list[tuple[int, str, str, str | None, tuple[str, ...]]] = []
        for idx_pos, item in enumerate(dedup_items):
            cid = str(item["clip_id"])
            if cid in cached_by_id:
                skipped_cached += 1
                if str(cached_by_id[cid].get("decode_status", "")) != "OK":
                    n_decode_errors += 1
                if cached_by_id[cid].get("fingerprint_status") == "OK":
                    n_ok += 1
                else:
                    n_unchecked += 1
                n_frames_total += int(cached_by_id[cid].get("n_valid_frames", 0))
                last_cursor_idx = idx_pos
                continue
            skey = item.get("source_key") or item.get("raw_source_key") or item.get("canonical_source_key")
            todo_tasks.append(
                (
                    idx_pos,
                    cid,
                    str(item["file_path"]),
                    str(skey) if skey is not None else None,
                    tuple(str(r) for r in item.get("roles", ["donor"])),
                )
            )

        if todo_tasks:
            pool = ManagedFingerprintPool(
                workers=n_workers,
                backend_mode=backend_mode,
                precomputed_tc_digest=tc_digest,
                isolation_protocol=proto,
                decode_fn=decode_fn,
            )
            completed_by_todo_i: dict[int, dict[str, Any]] = {}
            crash_retries: dict[int, int] = {}
            next_dispatch_i = 0
            next_emit_i = 0
            max_reorder_window = max(n_workers * 4, int(shard_size))
            stop_dispatching = False
            stop_cursor_extra: dict[str, Any] = {}
            drain_deadline: float | None = None
            last_rss_t = 0.0

            def _drain_contiguous() -> None:
                nonlocal next_emit_i
                while next_emit_i in completed_by_todo_i:
                    rec_out = completed_by_todo_i.pop(next_emit_i)
                    orig_idx_pos = todo_tasks[next_emit_i][0]
                    _consume_completed_record(orig_idx_pos, rec_out)
                    next_emit_i += 1

            pool.start()
            try:
                _sample_rss(pool.active_pids())
                last_rss_t = time.monotonic()

                while (not stop_dispatching and next_dispatch_i < len(todo_tasks)) or pool.in_flight:
                    # 1. Check watcher, budget, and optional RAM ceiling before dispatching new work
                    if not stop_dispatching and next_dispatch_i < len(todo_tasks):
                        if watcher is not None:
                            w_res = watcher.check_now()
                            if w_res["should_pause"]:
                                stopped_reason = f"PAUSED_BY_OLD_V3_OR_RESOURCE_WATCHER:{w_res['reason']}"
                                stop_cursor_extra = {"next_clip_id": todo_tasks[next_dispatch_i][1]}
                                stop_dispatching = True
                                drain_deadline = time.monotonic() + 2.0

                        if not stop_dispatching and max_clips is not None:
                            in_prog = processed_new + len(completed_by_todo_i) + len(pool.in_flight)
                            if in_prog >= int(max_clips):
                                stopped_reason = f"MAX_CLIPS_REACHED:{max_clips}"
                                stop_cursor_extra = {"next_clip_id": todo_tasks[next_dispatch_i][1]}
                                stop_dispatching = True
                                drain_deadline = None

                        if not stop_dispatching and max_ram_fraction is not None and host_total_ram_bytes > 0:
                            rss_now = _sample_rss(pool.active_pids())
                            if float(rss_now["total_rss_bytes"]) > float(max_ram_fraction) * float(host_total_ram_bytes):
                                stopped_reason = (
                                    f"RAM_FRACTION_LIMIT_EXCEEDED:"
                                    f"{rss_now['total_rss_bytes'] / (1024.0**3):.3f}GiB>"
                                    f"{float(max_ram_fraction) * host_total_ram_bytes / (1024.0**3):.3f}GiB"
                                )
                                stop_cursor_extra = {"next_clip_id": todo_tasks[next_dispatch_i][1]}
                                stop_dispatching = True
                                drain_deadline = time.monotonic() + 2.0

                    # 2. Dispatch to idle workers within bounded reorder window
                    if not stop_dispatching:
                        for wid in pool.idle_worker_ids():
                            if next_dispatch_i >= len(todo_tasks):
                                break
                            if (next_dispatch_i - next_emit_i) >= max_reorder_window:
                                break
                            if max_clips is not None:
                                in_prog = processed_new + len(completed_by_todo_i) + len(pool.in_flight)
                                if in_prog >= int(max_clips):
                                    stopped_reason = f"MAX_CLIPS_REACHED:{max_clips}"
                                    stop_cursor_extra = {"next_clip_id": todo_tasks[next_dispatch_i][1]}
                                    stop_dispatching = True
                                    drain_deadline = None
                                    break
                            try:
                                step_timeout = budget.step_timeout_seconds(per_clip_timeout_sec)
                            except CPUBudgetExceededError as exc:
                                stopped_reason = str(exc)
                                stop_cursor_extra = {"next_clip_id": todo_tasks[next_dispatch_i][1]}
                                stop_dispatching = True
                                drain_deadline = time.monotonic() + 1.0
                                break
                            _, cid_t, fpath_t, skey_t, roles_t = todo_tasks[next_dispatch_i]
                            pool.dispatch(
                                wid,
                                (next_dispatch_i, cid_t, fpath_t, skey_t, roles_t, step_timeout),
                                timeout_sec=step_timeout,
                            )
                            next_dispatch_i += 1

                    # 3. Poll completed worker result
                    msg = pool.poll_result(timeout=0.05)
                    while msg is not None:
                        kind = str(msg[1])
                        if kind == "OK":
                            _, _, todo_i, rec_out, clip_wall, clip_cpu = msg
                            worker_cpu_sec_total += float(clip_cpu)
                            budget.add_worker_cpu_seconds(float(clip_cpu))
                            per_clip_wall_secs.append(float(clip_wall))
                            completed_by_todo_i[int(todo_i)] = rec_out
                            _drain_contiguous()
                        elif kind == "TIMEOUT":
                            _, _, todo_i, cid_to, err_txt, _cw, clip_cpu = msg
                            worker_cpu_sec_total += float(clip_cpu)
                            budget.add_worker_cpu_seconds(float(clip_cpu))
                            n_timeouts += 1
                            if stopped_reason is None:
                                stopped_reason = f"SINGLE_CLIP_TIMEOUT_PAUSE:{err_txt}"
                            stop_cursor_extra = {"timed_out_clip_id": str(cid_to)}
                            stop_dispatching = True
                            drain_deadline = time.monotonic() + 1.5
                        else:
                            _, _, todo_i, cid_err, err_txt, clip_wall, clip_cpu = msg
                            worker_cpu_sec_total += float(clip_cpu)
                            budget.add_worker_cpu_seconds(float(clip_cpu))
                            per_clip_wall_secs.append(float(clip_wall))
                            _, _, fpath_e, skey_e, roles_e = todo_tasks[int(todo_i)]
                            completed_by_todo_i[int(todo_i)] = _build_coordinator_error_record(
                                clip_id=str(cid_err),
                                file_path=fpath_e,
                                source_key=skey_e,
                                roles=roles_e,
                                backend_mode=backend_mode,
                                tc_digest=tc_digest,
                                decode_status=f"WORKER_ERROR:{err_txt}",
                                isolation_protocol=proto,
                            )
                            _drain_contiguous()
                        msg = pool.poll_result(timeout=0.0)

                    # 4. Detect dead workers (crash recovery) or hard C-level decode hangs
                    dead_list, hard_to_list = pool.check_dead_or_timed_out_workers(hard_grace_sec=3.0)
                    for wid, meta in hard_to_list:
                        todo_i, cid_to = int(meta["task"][0]), str(meta["task"][1])
                        pool.terminate_worker(wid)
                        n_timeouts += 1
                        if stopped_reason is None:
                            stopped_reason = f"SINGLE_CLIP_TIMEOUT_PAUSE:HARD_WORKER_TIMEOUT:{cid_to}"
                        stop_cursor_extra = {"timed_out_clip_id": cid_to}
                        stop_dispatching = True
                        drain_deadline = time.monotonic() + 1.0

                    crash_cb_limit = max(4, n_workers)
                    for wid, meta in dead_list:
                        task_t = meta["task"]
                        todo_i, cid_c, fpath_c, skey_c, roles_c, _to_c = task_t
                        exit_code = pool.procs[wid].exitcode
                        worker_failures += 1
                        pool.terminate_worker(wid)
                        retries_so_far = crash_retries.get(int(todo_i), 0)
                        if worker_failures >= crash_cb_limit:
                            if stopped_reason is None:
                                stopped_reason = f"WORKER_CRASH_CIRCUIT_BREAKER:failures={worker_failures}"
                            stop_cursor_extra = {"crashed_clip_id": str(cid_c), "exit_code": exit_code}
                            stop_dispatching = True
                            drain_deadline = time.monotonic() + 1.0
                        elif retries_so_far < int(max_worker_crash_retries) and not stop_dispatching:
                            crash_retries[int(todo_i)] = retries_so_far + 1
                            pool.respawn_worker(wid)
                            try:
                                step_to = budget.step_timeout_seconds(per_clip_timeout_sec)
                            except CPUBudgetExceededError as exc:
                                stopped_reason = str(exc)
                                stop_dispatching = True
                                drain_deadline = time.monotonic() + 1.0
                                continue
                            pool.dispatch(wid, (int(todo_i), cid_c, fpath_c, skey_c, roles_c, step_to), timeout_sec=step_to)
                        else:
                            completed_by_todo_i[int(todo_i)] = _build_coordinator_error_record(
                                clip_id=str(cid_c),
                                file_path=fpath_c,
                                source_key=skey_c,
                                roles=roles_c,
                                backend_mode=backend_mode,
                                tc_digest=tc_digest,
                                decode_status=f"WORKER_CRASH_EXIT_{exit_code}",
                                isolation_protocol=proto,
                            )
                            _drain_contiguous()
                            if not stop_dispatching:
                                pool.respawn_worker(wid)

                    # 5. Periodic real aggregate RSS telemetry (coordinator + all active workers)
                    now_m = time.monotonic()
                    if (now_m - last_rss_t) >= 0.75:
                        _sample_rss(pool.active_pids())
                        last_rss_t = now_m

                    # 6. Respect bounded drain deadline on stop/pause
                    if stop_dispatching and drain_deadline is not None and time.monotonic() >= drain_deadline:
                        break

                # Flush any out-of-order completed clips remaining in buffer on pause/stop (in sorted order!)
                _drain_contiguous()
                for rem_todo_i in sorted(completed_by_todo_i.keys()):
                    rec_rem = completed_by_todo_i.pop(rem_todo_i)
                    _consume_completed_record(todo_tasks[rem_todo_i][0], rec_rem)
            finally:
                pool.close(graceful_timeout=2.5)

            if stopped_reason is not None:
                budget.record_pause(
                    stopped_reason,
                    {"last_completed_idx": last_cursor_idx, "shards_written": shard_idx, **stop_cursor_extra},
                )

    if pending_batch:
        write_fingerprint_shard(
            shards_dir, f"shard_{shard_idx:05d}", pending_batch, toolchain=tc, isolation_protocol=proto
        )
        shard_idx += 1
        budget.update_cursor({"last_completed_idx": last_cursor_idx, "shards_written": shard_idx})

    _sample_rss()
    iowait_end = read_linux_cpu_iowait_ticks()
    avg_iowait_pct = compute_iowait_pct(iowait_start, iowait_end)

    wall_sec = max(1e-6, time.perf_counter() - t_wall0)
    coord_cpu_sec = max(0.0, time.process_time() - t_cpu0)
    cpu_sec = coord_cpu_sec + worker_cpu_sec_total
    proj = None
    if total_corpus_size_for_projection and processed_new > 0:
        sec_per_clip = wall_sec / float(processed_new)
        avg_frames = n_frames_total / max(1, processed_new + skipped_cached)
        proj_frames = int(round(avg_frames * total_corpus_size_for_projection))
        proj_hours = round((sec_per_clip * total_corpus_size_for_projection) / 3600.0, 3)
        # Exact S2 raw array bytes/frame = 32 (orig) + 32 (mirror) + 4 (pts) + 4 (frame_idx) + 1 (quality) = 73 bytes/frame
        proj = {
            "target_clips": int(total_corpus_size_for_projection),
            "workers": n_workers,
            "measured_wall_sec_per_clip": round(sec_per_clip, 6),
            "projected_total_wall_hours_at_workers": proj_hours,
            "projected_total_wall_hours_single_process": proj_hours if n_workers == 1 else None,
            "projected_total_frames": proj_frames,
            "projected_raw_array_bytes_per_frame": 73,
            "projected_compact_shard_gib": round((proj_frames * 73.0) / (1024.0**3), 3),
        }

    clip_timing_stats = (
        {
            "p50_sec": round(float(np.quantile(per_clip_wall_secs, 0.50)), 4),
            "p95_sec": round(float(np.quantile(per_clip_wall_secs, 0.95)), 4),
            "max_sec": round(float(np.max(per_clip_wall_secs)), 4),
        }
        if per_clip_wall_secs
        else None
    )

    summary = {
        "schema_version": "uarcap_v42_pdq_campaign_summary_v3",
        "isolation_protocol": proto,
        "generated_at_utc": utc_now_iso(),
        "workers": n_workers,
        "per_worker_decode_threads": 1,
        "complete": (stopped_reason is None) and ((processed_new + skipped_cached) == len(dedup_items)),
        "stopped_reason": stopped_reason,
        "toolchain": tc,
        "toolchain_digest": tc_digest,
        "n_requested": len(dedup_items),
        "duplicate_manifest_ids_skipped": sorted(set(duplicate_manifest_ids)),
        "n_processed_new": processed_new,
        "n_resumed_cached": skipped_cached,
        "n_invalidated_rebuilt": len(invalidation_records),
        "invalidation_records": invalidation_records,
        "n_ok": n_ok,
        "n_unchecked": n_unchecked,
        "n_decode_errors": n_decode_errors,
        "n_timeouts": n_timeouts,
        "worker_failures": worker_failures,
        "all_decodes_failed": bool((processed_new + skipped_cached) > 0 and n_decode_errors == (processed_new + skipped_cached)),
        "n_valid_frames_total": n_frames_total,
        "n_shards_total": shard_idx,
        "wall_seconds": round(wall_sec, 4),
        "cpu_seconds": round(cpu_sec, 4),
        "coordinator_cpu_seconds": round(coord_cpu_sec, 4),
        "workers_cpu_seconds": round(worker_cpu_sec_total, 4),
        "bytes_read": bytes_read,
        "disk_mb_per_sec": round((bytes_read / (1024.0 * 1024.0)) / wall_sec, 3),
        "avg_iowait_pct": avg_iowait_pct,
        "peak_coordinator_rss_bytes": int(peak_coord_rss),
        "peak_workers_rss_bytes": int(peak_workers_rss),
        "peak_total_rss_bytes": int(peak_total_rss),
        "peak_coordinator_rss_gib": round(peak_coord_rss / (1024.0**3), 4),
        "peak_workers_rss_gib": round(peak_workers_rss / (1024.0**3), 4),
        "peak_total_rss_gib": round(peak_total_rss / (1024.0**3), 4),
        "per_clip_wall_timing": clip_timing_stats,
        "projection": proj,
        "budget_ledger_path": str(budget.ledger_path.resolve()),
        "cpu_budget_snapshot": budget.snapshot(),
    }
    atomic_write_json(out / summary_filename, summary)
    return summary
