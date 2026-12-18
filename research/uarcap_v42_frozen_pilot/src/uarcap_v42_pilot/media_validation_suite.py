"""Automatic Scientific Validation Suite for PDQ256 Near-Duplicate Isolation.

Strictly implements `validation` in `SOURCE_ISOLATION_PROTOCOL_ADDENDUM.json`
(commit 9d583c91f669c0e80c4b7883c630a4bcbd4dbc35):
- 200 stratified non-protected donor clips (duration quartiles, 50 distinct sources per quartile,
  ordered by `SHA256('iso42-validation|' + clip_id)`), frozen on raw manifest (no replacement on failure).
- Separate 200 non-protected donor clips (`duration >= 10s`, distinct sources) for 5s local subclip test.
- 8 specified positive transforms via single-threaded CPU ffmpeg in an isolated namespace:
  1. byte_copy
  2. h264_crf28_aac
  3. scale_240p_15fps
  4. hflip
  5. center_crop_90_resize
  6. speed_0_9x
  7. speed_1_1x
  8. subclip_5s_at_25pct
- 10,000 disjoint traceable procedural dynamic graphic true-negative pairs (`seed=421216`).
- 10,000 cross-source real-video alarm-rate proxy pairs (explicitly NOT claimed true negative).
- Shuffled-frame order stress test (reported separately, NOT counted as true negative).
- Exact Wilson 95% confidence intervals and hard frozen gates:
  * byte_copy == 100%
  * wide path (strong + suspect) >= 95% per class
  * narrow path (strong + suspect) >= 90% per class
  * synthetic true-neg strong <= 1/10000, strong+suspect <= 10/10000 (both paths)
- Any failure halts with `VALIDATION_FAILED_HOLD` (zero threshold auto-tuning, zero sample dropping).
"""

from __future__ import annotations

import hashlib
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, sha256_file, sha256_json, utc_now_iso
from .media_near_dup_index import (
    NARROW_MAX_HAMMING,
    WIDE_MAX_HAMMING,
    build_narrow_mih_index,
    build_wide_mih_index,
    verify_candidate_pair_temporal,
)
from .media_pdq_fingerprint import (
    PDQ_MIN_QUALITY,
    compute_pdq256_orig_and_mirror,
    extract_clip_pdq_fingerprint,
    get_media_toolchain_versions,
    pdq_bytes32_to_hex,
)

VALIDATION_SEED = 421216
WILSON_Z_95 = 1.959963984540054

POSITIVE_TRANSFORMS_MAIN = (
    "byte_copy",
    "h264_crf28_aac",
    "scale_240p_15fps",
    "hflip",
    "center_crop_90_resize",
    "speed_0_9x",
    "speed_1_1x",
)
POSITIVE_TRANSFORM_SUBCLIP = "subclip_5s_at_25pct"
ALL_POSITIVE_TRANSFORMS = POSITIVE_TRANSFORMS_MAIN + (POSITIVE_TRANSFORM_SUBCLIP,)

# Frozen validation gates (NEVER auto-adjusted)
GATE_BYTE_COPY_EXACT = 1.00
GATE_WIDE_ISOLATION_MIN = 0.95
GATE_NARROW_ISOLATION_MIN = 0.90
GATE_SYNTH_NEG_STRONG_MAX = 1.0 / 10_000.0
GATE_SYNTH_NEG_ISOLATED_MAX = 10.0 / 10_000.0


# ---------------------------------------------------------------------------
# 1. Wilson 95% Confidence Interval
# ---------------------------------------------------------------------------

def wilson_ci_95(successes: int, total: int) -> dict[str, float]:
    """Exact Wilson score 95% confidence interval for binomial proportion `k / n`."""
    if total <= 0:
        return {"rate": 0.0, "low_95": 0.0, "high_95": 1.0}
    p = float(successes) / float(total)
    z = WILSON_Z_95
    z2 = z * z
    denom = 1.0 + z2 / float(total)
    center = (p + z2 / (2.0 * float(total))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(total))) / float(total))) / denom
    return {
        "rate": p,
        "low_95": max(0.0, center - half),
        "high_95": min(1.0, center + half),
    }


# ---------------------------------------------------------------------------
# 2. Deterministic Stratified Validation Cohort Selection
# ---------------------------------------------------------------------------

def _val_hash(clip_id: str) -> str:
    return hashlib.sha256(f"iso42-validation|{clip_id}".encode("utf-8")).hexdigest()


def select_validation_cohorts(
    non_protected_donor_records: Sequence[Mapping[str, Any]],
    *,
    per_quartile: int = 50,
    subclip_count: int = 200,
    min_subclip_duration_sec: float = 10.0,
) -> dict[str, Any]:
    """Select frozen 200 main stratified clips (50/quartile, distinct sources) and 200 D>=10s subclip clips.

    NEVER reads evaluation clips, captions, or labels.
    Frozen on raw manifest (never drops clips on downstream fingerprint failure).
    """
    valid = [
        dict(r)
        for r in non_protected_donor_records
        if r.get("canonical_source_key")
        and r.get("duration_sec") is not None
        and float(r["duration_sec"]) > 0.0
        and not r.get("is_protected_anchor", False)
    ]
    if not valid:
        return {"main_200": [], "subclip_200": [], "quartile_boundaries": []}

    durs = np.asarray([float(r["duration_sec"]) for r in valid], dtype=np.float64)
    q25, q50, q75 = np.quantile(durs, [0.25, 0.50, 0.75])
    buckets: list[list[dict[str, Any]]] = [[], [], [], []]
    for r in valid:
        d = float(r["duration_sec"])
        if d <= q25:
            q = 0
        elif d <= q50:
            q = 1
        elif d <= q75:
            q = 2
        else:
            q = 3
        item = dict(r)
        item["duration_quartile"] = q
        item["val_hash"] = _val_hash(str(r["clip_id"]))
        buckets[q].append(item)

    main_selected: list[dict[str, Any]] = []
    used_sources_main: set[str] = set()
    for q in range(4):
        buckets[q].sort(key=lambda x: (x["val_hash"], str(x["clip_id"])))
        picked = 0
        for item in buckets[q]:
            src = str(item["canonical_source_key"])
            if src in used_sources_main:
                continue
            used_sources_main.add(src)
            main_selected.append(item)
            picked += 1
            if picked >= per_quartile:
                break

    # Separate 200 clips with D >= 10s, distinct canonical sources
    long_cands = [
        dict(r, val_hash=_val_hash(str(r["clip_id"])))
        for r in valid
        if float(r["duration_sec"]) >= float(min_subclip_duration_sec)
    ]
    long_cands.sort(key=lambda x: (x["val_hash"], str(x["clip_id"])))
    subclip_selected: list[dict[str, Any]] = []
    used_sources_sub: set[str] = set()
    for item in long_cands:
        src = str(item["canonical_source_key"])
        if src in used_sources_sub:
            continue
        used_sources_sub.add(src)
        subclip_selected.append(item)
        if len(subclip_selected) >= subclip_count:
            break

    return {
        "quartile_boundaries": [float(q25), float(q50), float(q75)],
        "main_200": main_selected,
        "subclip_200": subclip_selected,
        "main_count": len(main_selected),
        "subclip_count": len(subclip_selected),
    }


# ---------------------------------------------------------------------------
# 3. Single-Threaded CPU FFmpeg 8 Positive Transforms
# ---------------------------------------------------------------------------

def _probe_video_dimensions_and_duration(video_path: Path) -> tuple[int, int, float]:
    """Query exact (width, height, duration_sec) via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height:format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE, timeout=30).strip().splitlines()
    w = int(out[0])
    h = int(out[1])
    dur = float(out[2]) if len(out) >= 3 and out[2] != "N/A" else 0.0
    return w, h, dur


def apply_positive_transform(
    src_video: str | Path,
    dst_video: str | Path,
    transform_name: str,
    *,
    duration_sec: float | None = None,
) -> Path:
    """Create transformed video in isolated validation namespace using single-threaded CPU ffmpeg."""
    src = Path(src_video)
    dst = Path(dst_video)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if transform_name == "byte_copy":
        shutil.copy2(src, dst)
        return dst

    w, h, probed_dur = _probe_video_dimensions_and_duration(src)
    dur = float(duration_sec) if (duration_sec is not None and duration_sec > 0) else probed_dur

    base = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-threads", "1"]

    if transform_name == "h264_crf28_aac":
        cmd = base + [
            "-i", str(src),
            "-c:v", "libx264", "-crf", "28", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k",
            "-threads", "1",
            str(dst),
        ]
    elif transform_name == "scale_240p_15fps":
        # Proportional short side to 240px, even dimensions, 15fps
        if w <= h:
            vf = "scale=240:-2,fps=15"
        else:
            vf = "scale=-2:240,fps=15"
        cmd = base + [
            "-i", str(src),
            "-vf", vf,
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-an", "-threads", "1",
            str(dst),
        ]
    elif transform_name == "hflip":
        cmd = base + [
            "-i", str(src),
            "-vf", "hflip",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-an", "-threads", "1",
            str(dst),
        ]
    elif transform_name == "center_crop_90_resize":
        cw = max(16, int(round(w * 0.90)) // 2 * 2)
        ch = max(16, int(round(h * 0.90)) // 2 * 2)
        vf = f"crop={cw}:{ch}:(iw-{cw})/2:(ih-{ch})/2,scale={w}:{h}"
        cmd = base + [
            "-i", str(src),
            "-vf", vf,
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-an", "-threads", "1",
            str(dst),
        ]
    elif transform_name == "speed_0_9x":
        # 0.9x speed -> slower -> PTS / 0.9
        cmd = base + [
            "-i", str(src),
            "-vf", "setpts=PTS/0.9",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-an", "-threads", "1",
            str(dst),
        ]
    elif transform_name == "speed_1_1x":
        # 1.1x speed -> faster -> PTS / 1.1
        cmd = base + [
            "-i", str(src),
            "-vf", "setpts=PTS/1.1",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-an", "-threads", "1",
            str(dst),
        ]
    elif transform_name == "subclip_5s_at_25pct":
        start_sec = max(0.0, 0.25 * dur)
        cmd = base + [
            "-ss", f"{start_sec:.3f}",
            "-i", str(src),
            "-t", "5.0",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-an", "-threads", "1",
            str(dst),
        ]
    else:
        raise ValueError(f"Unknown positive transform: {transform_name}")

    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    return dst


# ---------------------------------------------------------------------------
# 4. Disjoint Procedural Dynamic Graphic Sequences (True Negatives, seed=421216)
# ---------------------------------------------------------------------------

def generate_procedural_dynamic_clip_fingerprint(
    seq_id: int,
    *,
    seed: int = VALIDATION_SEED,
    n_frames: int = 12,
    duration_sec: float = 6.0,
    width: int = 128,
    height: int = 128,
) -> dict[str, Any]:
    """Generate a traceable, disjoint dynamic graphic sequence and compute real Meta PDQ256.

    Each `seq_id` uses an independent RNG derived from `SHA256(f"{seed}|proc_seq|{seq_id}")`,
    drawing distinct high-contrast moving geometric patterns (bars, diagonal stripes,
    rectangles, concentric rings, multi-frequency waves) so PDQ quality >= 50 and zero frames
    are ever shared between distinct `seq_id`s.
    """
    digest = hashlib.sha256(f"{seed}|proc_seq|{seq_id}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / float(width)
    yn = yy / float(height)

    # Sequence-specific structural parameters (disjoint per seq_id)
    theta1 = float(rng.uniform(0.0, math.pi))
    theta2 = float(rng.uniform(0.0, math.pi))
    freq1 = float(rng.uniform(3.0, 9.0))
    freq2 = float(rng.uniform(2.5, 8.5))
    phase1 = float(rng.uniform(0.0, 2.0 * math.pi))
    phase2 = float(rng.uniform(0.0, 2.0 * math.pi))
    vel1 = float(rng.uniform(0.8, 2.4))
    vel2 = float(rng.uniform(-2.4, -0.8))
    n_boxes = int(rng.integers(5, 10))
    box_params = [
        (
            float(rng.uniform(0.05, 0.75)),
            float(rng.uniform(0.05, 0.75)),
            float(rng.uniform(0.10, 0.28)),
            float(rng.uniform(0.10, 0.28)),
            float(rng.uniform(-0.25, 0.25)),
            float(rng.uniform(-0.25, 0.25)),
            rng.integers(20, 235, size=3),
        )
        for _ in range(n_boxes)
    ]
    c_weights = rng.uniform(0.3, 1.0, size=(3, 2)).astype(np.float32)

    pts_arr = np.linspace(0.25, duration_sec - 0.25, n_frames, dtype=np.float32)
    orig_list: list[np.ndarray] = []
    mir_list: list[np.ndarray] = []
    valid_pts: list[float] = []

    for f_i, t in enumerate(pts_arr):
        u1 = xn * math.cos(theta1) + yn * math.sin(theta1)
        u2 = xn * math.cos(theta2) + yn * math.sin(theta2)
        w1 = 0.5 + 0.5 * np.sin(2.0 * math.pi * (freq1 * u1 + vel1 * float(t) / duration_sec) + phase1)
        w2 = 0.5 + 0.5 * np.cos(2.0 * math.pi * (freq2 * u2 + vel2 * float(t) / duration_sec) + phase2)

        img = np.zeros((height, width, 3), dtype=np.float32)
        for ch in range(3):
            img[:, :, ch] = 255.0 * np.clip(0.5 * c_weights[ch, 0] * w1 + 0.5 * c_weights[ch, 1] * w2, 0.0, 1.0)

        # Overlay moving crisp geometric boxes for strong PDQ image-domain gradients
        frac = float(f_i) / max(1.0, float(n_frames - 1))
        for bx, by, bw, bh, vx, vy, col in box_params:
            x0 = int(((bx + vx * frac) % 0.85) * width)
            y0 = int(((by + vy * frac) % 0.85) * height)
            x1 = min(width, x0 + max(6, int(bw * width)))
            y1 = min(height, y0 + max(6, int(bh * height)))
            img[y0:y1, x0:x1, :] = col

        rgb = np.clip(img, 0, 255).astype(np.uint8)
        h_o, h_m, qual = compute_pdq256_orig_and_mirror(rgb)
        if qual >= PDQ_MIN_QUALITY:
            orig_list.append(h_o)
            mir_list.append(h_m)
            valid_pts.append(float(t))

    orig_arr = np.stack(orig_list, axis=0) if orig_list else np.zeros((0, 32), dtype=np.uint8)
    mir_arr = np.stack(mir_list, axis=0) if mir_list else np.zeros((0, 32), dtype=np.uint8)
    distinct = len({pdq_bytes32_to_hex(x) for x in orig_list})
    return {
        "clip_id": f"proc_neg_{seed}_{seq_id:06d}",
        "duration_sec": float(duration_sec),
        "pts": np.asarray(valid_pts, dtype=np.float32),
        "orig_hashes": orig_arr,
        "mirror_hashes": mir_arr,
        "n_valid_frames": len(valid_pts),
        "n_distinct_orig_hashes": distinct,
        "fingerprint_status": "OK" if (len(valid_pts) >= 6 and distinct >= 3) else "UNCHECKED",
    }


def evaluate_procedural_true_negatives(
    n_pairs: int = 10_000,
    *,
    seed: int = VALIDATION_SEED,
    n_frames_per_seq: int = 10,
) -> dict[str, Any]:
    """Construct `n_pairs` disjoint procedural dynamic graphic pairs and test BOTH Wide & Narrow paths.

    To scale cleanly to 10,000 pairs on CPU in seconds while preserving zero shared frames between
    any two clips in a pair, we synthesize `m` independent sequences (`m * (m - 1) / 2 >= n_pairs`,
    e.g. `m = 145` yields `10,440` unique unordered pairs of completely disjoint sequences!) and build
    real Wide & Narrow MIH indices over all sequences before testing exact `n_pairs` disjoint pairs!
    """
    # Compute minimum m such that m*(m-1)//2 >= n_pairs
    m = max(2, int(math.ceil((1.0 + math.sqrt(1.0 + 8.0 * float(n_pairs))) / 2.0)))
    seqs = [
        generate_procedural_dynamic_clip_fingerprint(i, seed=seed, n_frames=n_frames_per_seq)
        for i in range(m)
    ]

    # Build Wide & Narrow MIH indices over all synthesized sequences
    frame_chunks = []
    f2c_chunks = []
    for idx, s in enumerate(seqs):
        if s["orig_hashes"].shape[0] > 0:
            frame_chunks.append(s["orig_hashes"])
            f2c_chunks.append(np.full(s["orig_hashes"].shape[0], idx, dtype=np.int32))
    all_orig = np.concatenate(frame_chunks, axis=0) if frame_chunks else np.zeros((0, 32), dtype=np.uint8)
    all_f2c = np.concatenate(f2c_chunks, axis=0) if f2c_chunks else np.zeros((0,), dtype=np.int32)
    wide_idx = build_wide_mih_index(all_orig, all_f2c)
    narrow_idx = build_narrow_mih_index(all_orig, all_f2c)

    # Precompute index candidate pairs (symmetric)
    wide_hit_pairs: set[tuple[int, int]] = set()
    narrow_hit_pairs: set[tuple[int, int]] = set()
    for i, s in enumerate(seqs):
        if s["orig_hashes"].shape[0] == 0:
            continue
        for j in wide_idx.query_clip_candidates(s["orig_hashes"], s["mirror_hashes"], exclude_clip_idx=i):
            a, b = (i, j) if i < j else (j, i)
            wide_hit_pairs.add((a, b))
        for j in narrow_idx.query_clip_candidates(s["orig_hashes"], s["mirror_hashes"], exclude_clip_idx=i):
            a, b = (i, j) if i < j else (j, i)
            narrow_hit_pairs.add((a, b))

    # Deterministic selection of exact `n_pairs` disjoint unordered pairs
    rng = np.random.default_rng(seed)
    all_pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
    perm = rng.permutation(len(all_pairs))[:n_pairs]
    chosen_pairs = [all_pairs[int(k)] for k in perm]

    wide_counts = {"index_hits": 0, "strong": 0, "suspect": 0, "no_match": 0}
    narrow_counts = {"index_hits": 0, "strong": 0, "suspect": 0, "no_match": 0}
    verdict_cache: dict[tuple[int, int], str] = {}

    for a, b in chosen_pairs:
        in_w = (a, b) in wide_hit_pairs
        in_n = (a, b) in narrow_hit_pairs
        if in_w or in_n:
            if (a, b) not in verdict_cache:
                verdict_cache[(a, b)] = verify_candidate_pair_temporal(seqs[a], seqs[b])["verdict"]
            v = verdict_cache[(a, b)]
        else:
            v = "NO_MATCH"

        if in_w:
            wide_counts["index_hits"] += 1
            if v == "STRONG":
                wide_counts["strong"] += 1
            elif v == "SUSPECT":
                wide_counts["suspect"] += 1
            else:
                wide_counts["no_match"] += 1
        else:
            wide_counts["no_match"] += 1

        if in_n:
            narrow_counts["index_hits"] += 1
            if v == "STRONG":
                narrow_counts["strong"] += 1
            elif v == "SUSPECT":
                narrow_counts["suspect"] += 1
            else:
                narrow_counts["no_match"] += 1
        else:
            narrow_counts["no_match"] += 1

    def _gate_eval(cnt: dict[str, int]) -> dict[str, Any]:
        isolated = cnt["strong"] + cnt["suspect"]
        strong_ci = wilson_ci_95(cnt["strong"], n_pairs)
        iso_ci = wilson_ci_95(isolated, n_pairs)
        strong_ok = (float(cnt["strong"]) / float(max(1, n_pairs))) <= GATE_SYNTH_NEG_STRONG_MAX + 1e-12
        iso_ok = (float(isolated) / float(max(1, n_pairs))) <= GATE_SYNTH_NEG_ISOLATED_MAX + 1e-12
        return {
            "n_pairs": n_pairs,
            **cnt,
            "isolated_total": isolated,
            "strong_rate_wilson_95": strong_ci,
            "isolated_rate_wilson_95": iso_ci,
            "gate_strong_pass": strong_ok,
            "gate_isolated_pass": iso_ok,
            "gate_pass": bool(strong_ok and iso_ok),
        }

    return {
        "seed": seed,
        "n_distinct_sequences": m,
        "n_sequences_fp_ok": sum(1 for s in seqs if s["fingerprint_status"] == "OK"),
        "n_pairs": n_pairs,
        "wide_path": _gate_eval(wide_counts),
        "narrow_path": _gate_eval(narrow_counts),
    }


# ---------------------------------------------------------------------------
# 5. Cross-Source Real-Video Alarm Proxy & Shuffled-Frame Order Stress Test
# ---------------------------------------------------------------------------

def evaluate_cross_source_alarm_proxy(
    fingerprinted_clips: Sequence[Mapping[str, Any]],
    *,
    n_pairs: int = 10_000,
    seed: int = VALIDATION_SEED,
) -> dict[str, Any]:
    """Measure cross-source real-video alarm rate proxy (explicitly NOT claimed true negative!)."""
    ok_clips = [c for c in fingerprinted_clips if c.get("fingerprint_status") == "OK" and c.get("canonical_source_key")]
    if len(ok_clips) < 2:
        return {
            "claimed_true_negative": False,
            "note": "Cross-source real-video pairs are an alarm-rate proxy ONLY; real cross-source pairs may contain genuine reposts.",
            "n_pairs_evaluated": 0,
            "wide_strong": 0,
            "wide_suspect": 0,
            "narrow_strong": 0,
            "narrow_suspect": 0,
        }

    frame_chunks = []
    f2c_chunks = []
    for idx, c in enumerate(ok_clips):
        oh = np.asarray(c["orig_hashes"], dtype=np.uint8).reshape(-1, 32)
        if oh.shape[0] > 0:
            frame_chunks.append(oh)
            f2c_chunks.append(np.full(oh.shape[0], idx, dtype=np.int32))
    all_orig = np.concatenate(frame_chunks, axis=0)
    all_f2c = np.concatenate(f2c_chunks, axis=0)
    wide_idx = build_wide_mih_index(all_orig, all_f2c)
    narrow_idx = build_narrow_mih_index(all_orig, all_f2c)

    rng = np.random.default_rng(seed + 1)
    pairs: set[tuple[int, int]] = set()
    max_attempts = max(n_pairs * 20, 1000)
    n_ok = len(ok_clips)
    for _ in range(max_attempts):
        if len(pairs) >= n_pairs:
            break
        i = int(rng.integers(0, n_ok))
        j = int(rng.integers(0, n_ok))
        if i == j:
            continue
        if ok_clips[i]["canonical_source_key"] == ok_clips[j]["canonical_source_key"]:
            continue
        a, b = (i, j) if i < j else (j, i)
        pairs.add((a, b))

    chosen = sorted(pairs)
    w_strong = w_suspect = n_strong = n_suspect = 0
    for a, b in chosen:
        ca, cb = ok_clips[a], ok_clips[b]
        oa = np.asarray(ca["orig_hashes"], dtype=np.uint8).reshape(-1, 32)
        ma = np.asarray(ca["mirror_hashes"], dtype=np.uint8).reshape(-1, 32)
        in_w = b in wide_idx.query_clip_candidates(oa, ma, exclude_clip_idx=a)
        in_n = b in narrow_idx.query_clip_candidates(oa, ma, exclude_clip_idx=a)
        if in_w or in_n:
            v = verify_candidate_pair_temporal(ca, cb)["verdict"]
            if in_w:
                if v == "STRONG":
                    w_strong += 1
                elif v == "SUSPECT":
                    w_suspect += 1
            if in_n:
                if v == "STRONG":
                    n_strong += 1
                elif v == "SUSPECT":
                    n_suspect += 1

    total = len(chosen)
    return {
        "claimed_true_negative": False,
        "note": "Cross-source real-video pairs are an alarm-rate proxy ONLY (real datasets contain genuine cross-source reposts).",
        "n_pairs_requested": n_pairs,
        "n_pairs_evaluated": total,
        "wide_strong": w_strong,
        "wide_suspect": w_suspect,
        "wide_alarm_wilson_95": wilson_ci_95(w_strong + w_suspect, total),
        "narrow_strong": n_strong,
        "narrow_suspect": n_suspect,
        "narrow_alarm_wilson_95": wilson_ci_95(n_strong + n_suspect, total),
    }


def evaluate_shuffled_frame_order_stress_test(
    fingerprinted_clips: Sequence[Mapping[str, Any]],
    *,
    seed: int = VALIDATION_SEED,
) -> dict[str, Any]:
    """Randomly permute frame order of each clip and verify temporal alignment (reported separately, NOT true negative)."""
    rng = np.random.default_rng(seed + 2)
    tested = 0
    strong = 0
    suspect = 0
    no_match = 0

    for c in fingerprinted_clips:
        if c.get("fingerprint_status") != "OK":
            continue
        oh = np.asarray(c["orig_hashes"], dtype=np.uint8).reshape(-1, 32)
        mh = np.asarray(c["mirror_hashes"], dtype=np.uint8).reshape(-1, 32)
        pts = np.asarray(c["pts"], dtype=np.float32)
        n_f = oh.shape[0]
        if n_f < 6:
            continue
        perm = rng.permutation(n_f)
        # Ensure permutation is not identity or exact reversal
        if np.array_equal(perm, np.arange(n_f)) or np.array_equal(perm, np.arange(n_f - 1, -1, -1)):
            perm = np.roll(perm, max(1, n_f // 2))
        shuffled_clip = {
            "clip_id": f"{c['clip_id']}__shuffled",
            "duration_sec": float(c["duration_sec"]),
            "pts": pts,  # Same timestamps, permuted frame content!
            "orig_hashes": oh[perm],
            "mirror_hashes": mh[perm],
        }
        v = verify_candidate_pair_temporal(c, shuffled_clip)["verdict"]
        tested += 1
        if v == "STRONG":
            strong += 1
        elif v == "SUSPECT":
            suspect += 1
        else:
            no_match += 1

    return {
        "counted_as_true_negative": False,
        "note": "Shuffled-frame order stress test reported separately per Codex protocol; NOT counted as true negative.",
        "seed": seed + 2,
        "n_clips_tested": tested,
        "strong": strong,
        "suspect": suspect,
        "no_match": no_match,
        "strong_rate_wilson_95": wilson_ci_95(strong, tested),
    }


# ---------------------------------------------------------------------------
# 6. Full End-to-End Automatic Scientific Validation Harness
# ---------------------------------------------------------------------------

def _fp_record_to_clip_view(rec: Mapping[str, Any]) -> dict[str, Any]:
    frames = rec.get("frames", [])
    if frames:
        orig = np.stack([np.asarray(f["orig_bytes"], dtype=np.uint8).reshape(32) for f in frames], axis=0)
        mir = np.stack([np.asarray(f["mirror_bytes"], dtype=np.uint8).reshape(32) for f in frames], axis=0)
        pts = np.asarray([float(f["pts"]) for f in frames], dtype=np.float32)
    else:
        orig = np.zeros((0, 32), dtype=np.uint8)
        mir = np.zeros((0, 32), dtype=np.uint8)
        pts = np.zeros((0,), dtype=np.float32)
    return {
        "clip_id": str(rec["clip_id"]),
        "canonical_source_key": rec.get("canonical_source_key"),
        "duration_sec": float(rec.get("duration_sec", 0.0)),
        "file_sha256": rec.get("file_sha256"),
        "fingerprint_status": rec.get("fingerprint_status", "UNCHECKED"),
        "pts": pts,
        "orig_hashes": orig,
        "mirror_hashes": mir,
    }


def run_automatic_scientific_validation(
    non_protected_donor_records: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    per_quartile: int = 50,
    subclip_count: int = 200,
    n_synth_neg_pairs: int = 10_000,
    n_real_alarm_pairs: int = 10_000,
    transforms_to_run: Sequence[str] = ALL_POSITIVE_TRANSFORMS,
    keep_temp_videos: bool = False,
) -> dict[str, Any]:
    """Execute complete automatic scientific validation with frozen gates and Wilson 95% CIs.

    Halt-on-failure: if ANY frozen gate fails, returns `status = "VALIDATION_FAILED_HOLD"`
    and `all_gates_passed = False`. NEVER auto-tunes thresholds or drops failing clips!
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ns = out_dir / "isolated_validation_namespace"
    tmp_ns.mkdir(parents=True, exist_ok=True)

    cohorts = select_validation_cohorts(
        non_protected_donor_records,
        per_quartile=per_quartile,
        subclip_count=subclip_count,
    )
    main_cohort = cohorts["main_200"]
    sub_cohort = cohorts["subclip_200"]

    # Extract original fingerprints for both frozen cohorts (without dropping failures!)
    orig_cache: dict[str, dict[str, Any]] = {}
    for rec in list(main_cohort) + list(sub_cohort):
        cid = str(rec["clip_id"])
        if cid not in orig_cache:
            fp = extract_clip_pdq_fingerprint(
                clip_id=cid,
                video_path=rec["file_path"],
                source_key=rec.get("raw_source_key") or rec.get("canonical_source_key"),
            )
            orig_cache[cid] = _fp_record_to_clip_view(fp)

    # Build Wide & Narrow MIH indices over all valid original validation clips
    all_orig_views = list(orig_cache.values())
    cid_to_idx = {c["clip_id"]: idx for idx, c in enumerate(all_orig_views)}
    frame_chunks = []
    f2c_chunks = []
    for idx, c in enumerate(all_orig_views):
        if c["fingerprint_status"] == "OK" and c["orig_hashes"].shape[0] > 0:
            frame_chunks.append(c["orig_hashes"])
            f2c_chunks.append(np.full(c["orig_hashes"].shape[0], idx, dtype=np.int32))
    db_orig = np.concatenate(frame_chunks, axis=0) if frame_chunks else np.zeros((0, 32), dtype=np.uint8)
    db_f2c = np.concatenate(f2c_chunks, axis=0) if f2c_chunks else np.zeros((0,), dtype=np.int32)
    wide_idx = build_wide_mih_index(db_orig, db_f2c)
    narrow_idx = build_narrow_mih_index(db_orig, db_f2c)

    # Evaluate each positive transform class
    transform_reports: dict[str, Any] = {}
    failed_gates: list[str] = []

    for tf_name in transforms_to_run:
        cohort = sub_cohort if tf_name == POSITIVE_TRANSFORM_SUBCLIP else main_cohort
        denom = len(cohort)
        w_idx_hits = w_strong = w_suspect = w_miss = w_fail = 0
        n_idx_hits = n_strong = n_suspect = n_miss = n_fail = 0
        byte_exact_hits = 0

        for rec in cohort:
            cid = str(rec["clip_id"])
            orig_view = orig_cache[cid]
            target_idx = cid_to_idx[cid]
            dst_path = tmp_ns / tf_name / f"{cid}_{tf_name}.mp4"
            try:
                apply_positive_transform(rec["file_path"], dst_path, tf_name, duration_sec=rec.get("duration_sec"))
            except Exception:
                w_fail += 1
                n_fail += 1
                continue

            if tf_name == "byte_copy":
                dst_sha = sha256_file(dst_path)
                if orig_view.get("file_sha256") and dst_sha == orig_view["file_sha256"]:
                    byte_exact_hits += 1

            tf_fp = extract_clip_pdq_fingerprint(
                clip_id=f"{cid}__{tf_name}",
                video_path=dst_path,
                source_key=f"val_ns_{tf_name}_{cid}",
            )
            tf_view = _fp_record_to_clip_view(tf_fp)
            if not keep_temp_videos:
                try:
                    dst_path.unlink(missing_ok=True)
                except OSError:
                    pass

            if orig_view["fingerprint_status"] != "OK" or tf_view["fingerprint_status"] != "OK":
                w_fail += 1
                n_fail += 1
                continue

            in_w = target_idx in wide_idx.query_clip_candidates(tf_view["orig_hashes"], tf_view["mirror_hashes"])
            in_n = target_idx in narrow_idx.query_clip_candidates(tf_view["orig_hashes"], tf_view["mirror_hashes"])
            verdict = verify_candidate_pair_temporal(orig_view, tf_view)["verdict"] if (in_w or in_n) else "NO_MATCH"

            if in_w:
                w_idx_hits += 1
                if verdict == "STRONG":
                    w_strong += 1
                elif verdict == "SUSPECT":
                    w_suspect += 1
                else:
                    w_miss += 1
            else:
                w_miss += 1

            if in_n:
                n_idx_hits += 1
                if verdict == "STRONG":
                    n_strong += 1
                elif verdict == "SUSPECT":
                    n_suspect += 1
                else:
                    n_miss += 1
            else:
                n_miss += 1

        w_iso = w_strong + w_suspect
        n_iso = n_strong + n_suspect
        w_ci = wilson_ci_95(w_iso, denom)
        n_ci = wilson_ci_95(n_iso, denom)

        if tf_name == "byte_copy":
            byte_pass = (denom > 0) and (byte_exact_hits == denom)
            if not byte_pass:
                failed_gates.append(f"byte_copy_exact_hit:{byte_exact_hits}/{denom}")
        else:
            byte_pass = None

        w_pass = (denom > 0) and (w_ci["rate"] >= GATE_WIDE_ISOLATION_MIN - 1e-12)
        n_pass = (denom > 0) and (n_ci["rate"] >= GATE_NARROW_ISOLATION_MIN - 1e-12)
        if not w_pass:
            failed_gates.append(f"wide_{tf_name}:{w_iso}/{denom}")
        if not n_pass:
            failed_gates.append(f"narrow_{tf_name}:{n_iso}/{denom}")

        transform_reports[tf_name] = {
            "denominator": denom,
            "byte_exact_hits": byte_exact_hits if tf_name == "byte_copy" else None,
            "byte_exact_gate_pass": byte_pass,
            "wide_path": {
                "index_recall_hits": w_idx_hits,
                "strong": w_strong,
                "suspect": w_suspect,
                "isolated_total": w_iso,
                "missed": w_miss,
                "failed_or_unchecked": w_fail,
                "isolation_wilson_95": w_ci,
                "gate_pass": w_pass,
            },
            "narrow_path": {
                "index_recall_hits": n_idx_hits,
                "strong": n_strong,
                "suspect": n_suspect,
                "isolated_total": n_iso,
                "missed": n_miss,
                "failed_or_unchecked": n_fail,
                "isolation_wilson_95": n_ci,
                "gate_pass": n_pass,
            },
        }

    # Procedural true negatives (10,000 pairs)
    synth_neg = evaluate_procedural_true_negatives(n_pairs=n_synth_neg_pairs, seed=VALIDATION_SEED)
    if not synth_neg["wide_path"]["gate_pass"]:
        failed_gates.append("synthetic_true_neg_wide")
    if not synth_neg["narrow_path"]["gate_pass"]:
        failed_gates.append("synthetic_true_neg_narrow")

    # Real cross-source alarm proxy (reported, NOT claimed true negative)
    alarm_proxy = evaluate_cross_source_alarm_proxy(all_orig_views, n_pairs=n_real_alarm_pairs, seed=VALIDATION_SEED)

    # Shuffled-frame order stress test (reported separately)
    order_stress = evaluate_shuffled_frame_order_stress_test(all_orig_views, seed=VALIDATION_SEED)

    tc = get_media_toolchain_versions()
    all_passed = len(failed_gates) == 0
    report = {
        "schema_version": "uarcap_v42_pdq_scientific_validation_v2",
        "generated_at_utc": utc_now_iso(),
        "status": "VALIDATION_PASS" if all_passed else "VALIDATION_FAILED_HOLD",
        "all_gates_passed": all_passed,
        "failed_gates": failed_gates,
        "threshold_note": "All validation thresholds are pre-specified admission gates from Codex addendum 9d583c91, NOT a corpus-wide false-negative guarantee. No threshold auto-tuning or sample filtering is permitted.",
        "toolchain": tc,
        "toolchain_digest": sha256_json(tc),
        "cohorts": {
            "main_count": len(main_cohort),
            "subclip_count": len(sub_cohort),
            "quartile_boundaries": cohorts["quartile_boundaries"],
            "main_clip_ids_digest": sha256_json([c["clip_id"] for c in main_cohort]),
            "subclip_clip_ids_digest": sha256_json([c["clip_id"] for c in sub_cohort]),
        },
        "positive_transforms": transform_reports,
        "synthetic_true_negatives": synth_neg,
        "real_cross_source_alarm_proxy": alarm_proxy,
        "shuffled_frame_order_stress_test": order_stress,
    }
    atomic_write_json(out_dir / "PDQ_VALIDATION_REPORT.json", report)
    return report


def verify_validation_report_strict(
    report: Mapping[str, Any],
    *,
    require_full_protocol_scale: bool = True,
    expected_toolchain_digest: str | None = None,
) -> dict[str, Any]:
    """D04 strict independent re-verification of a PDQ scientific validation report.

    Re-checks every single Codex gate & denominator (200/200, >=190/200 wide, >=180/200 narrow,
    <=1/10000 strong neg, <=10/10000 isolated neg, 10000 alarm proxy, shuffled stress >0,
    toolchain digest). Refuses any shrunk/partial validation when `require_full_protocol_scale=True`!
    """
    violations: list[str] = []
    if report.get("status") != "VALIDATION_PASS" or not bool(report.get("all_gates_passed")):
        violations.append(f"REPORT_STATUS_NOT_PASS:{report.get('status')}")
    if report.get("failed_gates"):
        violations.append(f"REPORT_HAS_FAILED_GATES:{report.get('failed_gates')}")

    if expected_toolchain_digest is not None:
        rep_tc = report.get("toolchain_digest") or sha256_json(report.get("toolchain", {}))
        if str(rep_tc) != str(expected_toolchain_digest):
            violations.append(f"TOOLCHAIN_DIGEST_MISMATCH:{rep_tc}!={expected_toolchain_digest}")

    cohorts = report.get("cohorts", {})
    if require_full_protocol_scale:
        if int(cohorts.get("main_count", 0)) != 200:
            violations.append(f"MAIN_COHORT_DENOM_MISMATCH:{cohorts.get('main_count')}!=200")
        if int(cohorts.get("subclip_count", 0)) != 200:
            violations.append(f"SUBCLIP_COHORT_DENOM_MISMATCH:{cohorts.get('subclip_count')}!=200")

    tfs = report.get("positive_transforms", {})
    req_tfs = ALL_POSITIVE_TRANSFORMS if require_full_protocol_scale else tuple(tfs.keys())
    if not req_tfs:
        violations.append("NO_POSITIVE_TRANSFORMS_PRESENT")
    for tf_name in req_tfs:
        if tf_name not in tfs:
            violations.append(f"MISSING_TRANSFORM:{tf_name}")
            continue
        tr = tfs[tf_name]
        denom = int(tr.get("denominator", 0))
        if denom <= 0:
            violations.append(f"ZERO_DENOM:{tf_name}")
            continue
        if require_full_protocol_scale and denom != 200:
            violations.append(f"SHRUNK_DENOM:{tf_name}:{denom}!=200")
        if tf_name == "byte_copy":
            if int(tr.get("byte_exact_hits", -1)) != denom:
                violations.append(f"BYTE_COPY_NOT_100PCT:{tr.get('byte_exact_hits')}/{denom}")
        w_iso = int(tr.get("wide_path", {}).get("isolated_total", 0))
        n_iso = int(tr.get("narrow_path", {}).get("isolated_total", 0))
        if (float(w_iso) / float(denom)) < GATE_WIDE_ISOLATION_MIN - 1e-12:
            violations.append(f"WIDE_GATE_FAILED:{tf_name}:{w_iso}/{denom}")
        if (float(n_iso) / float(denom)) < GATE_NARROW_ISOLATION_MIN - 1e-12:
            violations.append(f"NARROW_GATE_FAILED:{tf_name}:{n_iso}/{denom}")

    sneg = report.get("synthetic_true_negatives", {})
    n_sn = int(sneg.get("n_pairs", 0))
    if n_sn <= 0 or (require_full_protocol_scale and n_sn != 10_000):
        violations.append(f"SYNTH_NEG_PAIRS_MISMATCH:{n_sn}")
    else:
        for pk in ("wide_path", "narrow_path"):
            st = int(sneg.get(pk, {}).get("strong", n_sn))
            iso = int(sneg.get(pk, {}).get("isolated_total", n_sn))
            if (float(st) / float(n_sn)) > GATE_SYNTH_NEG_STRONG_MAX + 1e-12:
                violations.append(f"SYNTH_NEG_STRONG_EXCEEDED:{pk}:{st}/{n_sn}")
            if (float(iso) / float(n_sn)) > GATE_SYNTH_NEG_ISOLATED_MAX + 1e-12:
                violations.append(f"SYNTH_NEG_ISOLATED_EXCEEDED:{pk}:{iso}/{n_sn}")

    alarm = report.get("real_cross_source_alarm_proxy", {})
    if require_full_protocol_scale and int(alarm.get("n_pairs_evaluated", 0)) != 10_000:
        violations.append(f"REAL_ALARM_PROXY_MISMATCH:{alarm.get('n_pairs_evaluated')}!=10000")

    shuf = report.get("shuffled_frame_order_stress_test", {})
    if int(shuf.get("n_clips_tested", 0)) <= 0:
        violations.append("SHUFFLED_ORDER_STRESS_MISSING_OR_EMPTY")

    return {
        "verified": len(violations) == 0,
        "require_full_protocol_scale": bool(require_full_protocol_scale),
        "violations": violations,
    }
