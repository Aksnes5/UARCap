"""Automatic Scientific Validation Suite for PDQ256 Near-Duplicate Isolation (Accelerated S3a).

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

S3a Acceleration & Resumability Architecture (100% scientifically bit-identical to single-process):
- Configurable `spawn` multiprocessing across `{1, 2, 4, 8, 16}` workers (single-thread decode/BLAS per worker).
- Exact per-clip, per-transform, and per-phase cryptographically sealed atomic checkpoints (`checkpoint_sha256`).
- Honest legacy recovery audit (`S3A_LEGACY_RECOVERY_AUDIT.json`): reuses ONLY cryptographically verified
  sharded original fingerprints & sealed checkpoints; never forges completion from unsealed leftover temp files.
- Persistent S3a CPU budget inheritance (`cpu_budget_s3a_ledger.json`): inherits prior consumed wall time and
  never resets budget on code upgrades; pauses cleanly at cap preserving all completed checkpoints.
- Real-time queue progress, throughput, dynamic ETA, latency percentiles, and long-tail monitor
  (`S3A_LIVE_PROGRESS.json`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import math
import multiprocessing
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, read_json, sha256_file, sha256_json, utc_now_iso
from .cpu_budget import CPUBudgetExceededError, PersistentCPUBudget
from .media_near_dup_index import (
    AUX_CROP90_MAX_HAMMING,
    NARROW_MAX_HAMMING,
    WIDE_MAX_HAMMING,
    build_aux_crop90_mih_index_for_protocol,
    build_narrow_mih_index,
    build_narrow_mih_index_for_protocol,
    build_wide_mih_index,
    build_wide_mih_index_for_protocol,
    verify_candidate_pair_dualscale_v21,
    verify_candidate_pair_temporal,
)
from .media_pdq_fingerprint import (
    ISOLATION_PROTOCOL_V1,
    ISOLATION_PROTOCOL_V2,
    ISOLATION_PROTOCOL_V2_1,
    PDQ_ALGORITHM_VERSION,
    PDQ_MIN_QUALITY,
    compute_frame_hash_for_protocol,
    compute_frame_views_for_protocol,
    compute_pdq256_orig_and_mirror,
    extract_clip_pdq_fingerprint,
    get_algorithm_version_for_protocol,
    get_media_toolchain_versions,
    get_toolchain_digest_for_protocol,
    load_fingerprint_shards,
    pdq_bytes32_to_hex,
    protocol_has_crop90_view,
    validate_isolation_protocol,
)
from .mp_runtime import enforce_single_thread_worker_env

VALIDATION_SEED = 421216
WILSON_Z_95 = 1.959963984540054
ALLOWED_S3A_WORKER_COUNTS: tuple[int, ...] = (1, 2, 4, 8, 16)
S3A_CHECKPOINT_CONTRACT_VERSION = "uarcap_v42_s3a_ckpt_contract_v1"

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

# Worker-local read-only MIH indices initialized once per spawned worker process
_WORKER_WIDE_IDX: Any = None
_WORKER_NARROW_IDX: Any = None
_WORKER_AUX_C90_IDX: Any = None
_WORKER_AUX_FULL_IDX: Any = None


def validate_s3a_workers(workers: int) -> int:
    """Validate S3a worker count is in `{1, 2, 4, 8, 16}`."""
    try:
        w = int(workers)
    except Exception as exc:
        raise ValueError(f"Invalid S3a workers={workers!r}; allowed: {ALLOWED_S3A_WORKER_COUNTS}") from exc
    if w not in ALLOWED_S3A_WORKER_COUNTS:
        raise ValueError(f"Unsupported S3a workers={w}; allowed: {ALLOWED_S3A_WORKER_COUNTS}")
    return w


def _safe_ckpt_stem(key: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(key)).strip("._")[:64]
    h = hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:16]
    return f"{clean}__{h}" if clean else h


def _seal_checkpoint(body: dict[str, Any]) -> dict[str, Any]:
    clean = {k: v for k, v in body.items() if k != "checkpoint_sha256"}
    clean["checkpoint_sha256"] = sha256_json(clean)
    return clean


def _verify_checkpoint_seal(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, "missing"
    try:
        data = read_json(path)
    except Exception as exc:
        return None, f"corrupt_json:{type(exc).__name__}"
    if not isinstance(data, dict):
        return None, "not_dict"
    rec_sha = data.get("checkpoint_sha256")
    if not rec_sha:
        return None, "missing_seal"
    body = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
    if sha256_json(body) != rec_sha:
        return None, "seal_mismatch"
    if data.get("contract_version") != S3A_CHECKPOINT_CONTRACT_VERSION:
        return None, f"contract_mismatch:{data.get('contract_version')}"
    return data, None


def _clip_view_digest(view: Mapping[str, Any]) -> str:
    orig = np.ascontiguousarray(np.asarray(view["orig_hashes"], dtype=np.uint8).reshape(-1, 32))
    mir = np.ascontiguousarray(np.asarray(view["mirror_hashes"], dtype=np.uint8).reshape(-1, 32))
    pts = np.ascontiguousarray(np.asarray(view["pts"], dtype=np.float32).reshape(-1))
    h = hashlib.sha256()
    h.update(str(view.get("clip_id", "")).encode("utf-8"))
    h.update(b"|")
    h.update(str(view.get("fingerprint_status", "")).encode("utf-8"))
    h.update(b"|")
    h.update(str(view.get("file_sha256", "")).encode("utf-8"))
    h.update(b"|")
    h.update(f"{float(view.get('duration_sec', 0.0)):.6f}".encode("utf-8"))
    h.update(orig.tobytes())
    h.update(mir.tobytes())
    h.update(pts.tobytes())
    if view.get("crop90_orig_hashes") is not None and view.get("crop90_mirror_hashes") is not None:
        c_o = np.ascontiguousarray(np.asarray(view["crop90_orig_hashes"], dtype=np.uint8).reshape(-1, 32))
        c_m = np.ascontiguousarray(np.asarray(view["crop90_mirror_hashes"], dtype=np.uint8).reshape(-1, 32))
        h.update(b"|c90|")
        h.update(c_o.tobytes())
        h.update(c_m.tobytes())
    return h.hexdigest()


def _db_arrays_digest(
    db_orig: np.ndarray,
    db_f2c: np.ndarray,
    db_crop90: np.ndarray | None = None,
) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(db_orig, dtype=np.uint8).tobytes())
    h.update(np.ascontiguousarray(db_f2c, dtype=np.int32).tobytes())
    if db_crop90 is not None:
        h.update(b"|c90|")
        h.update(np.ascontiguousarray(db_crop90, dtype=np.uint8).tobytes())
    return h.hexdigest()


def _save_orig_checkpoint(
    ckpt_dir: Path,
    cid: str,
    view: Mapping[str, Any],
    *,
    file_size_bytes: int,
    toolchain_digest: str,
    source_origin: str,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
) -> None:
    proto = validate_isolation_protocol(isolation_protocol)
    has_c90 = protocol_has_crop90_view(proto)
    stem = _safe_ckpt_stem(cid)
    npz_path = ckpt_dir / f"{stem}.npz"
    json_path = ckpt_dir / f"{stem}.json"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    orig = np.ascontiguousarray(np.asarray(view["orig_hashes"], dtype=np.uint8).reshape(-1, 32))
    mir = np.ascontiguousarray(np.asarray(view["mirror_hashes"], dtype=np.uint8).reshape(-1, 32))
    pts = np.ascontiguousarray(np.asarray(view["pts"], dtype=np.float32).reshape(-1))

    tmp_npz = ckpt_dir / f".{stem}.tmp.npz"
    npz_kw: dict[str, np.ndarray] = {"orig_hashes": orig, "mirror_hashes": mir, "pts": pts}
    if has_c90:
        c_o = np.ascontiguousarray(
            np.asarray(view.get("crop90_orig_hashes", np.zeros((0, 32), dtype=np.uint8)), dtype=np.uint8).reshape(-1, 32)
        )
        c_m = np.ascontiguousarray(
            np.asarray(view.get("crop90_mirror_hashes", np.zeros((0, 32), dtype=np.uint8)), dtype=np.uint8).reshape(-1, 32)
        )
        npz_kw["crop90_orig_hashes"] = c_o
        npz_kw["crop90_mirror_hashes"] = c_m
    np.savez(tmp_npz, **npz_kw)
    tmp_npz.replace(npz_path)

    payload = _seal_checkpoint(
        {
            "schema_version": "uarcap_v42_s3a_orig_ckpt_v1",
            "contract_version": S3A_CHECKPOINT_CONTRACT_VERSION,
            "isolation_protocol": proto,
            "has_crop90_view": bool(has_c90),
            "generated_at_utc": utc_now_iso(),
            "clip_id": cid,
            "canonical_source_key": view.get("canonical_source_key"),
            "duration_sec": float(view.get("duration_sec", 0.0)),
            "file_sha256": view.get("file_sha256"),
            "file_size_bytes": int(file_size_bytes),
            "fingerprint_status": str(view.get("fingerprint_status", "UNCHECKED")),
            "n_frames": int(orig.shape[0]),
            "toolchain_digest": toolchain_digest,
            "pdq_algorithm_version": get_algorithm_version_for_protocol(proto),
            "source_origin": source_origin,
            "npz_sha256": sha256_file(npz_path),
            "clip_view_digest": _clip_view_digest(view),
        }
    )
    atomic_write_json(json_path, payload)


def _try_load_orig_checkpoint(
    ckpt_dir: Path,
    rec: Mapping[str, Any],
    *,
    toolchain_digest: str,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
) -> tuple[dict[str, Any] | None, str | None]:
    proto = validate_isolation_protocol(isolation_protocol)
    has_c90 = protocol_has_crop90_view(proto)
    cid = str(rec["clip_id"])
    stem = _safe_ckpt_stem(cid)
    json_path = ckpt_dir / f"{stem}.json"
    npz_path = ckpt_dir / f"{stem}.npz"
    meta, err = _verify_checkpoint_seal(json_path)
    if meta is None:
        return None, err
    if meta.get("clip_id") != cid:
        return None, "clip_id_mismatch"
    if str(meta.get("isolation_protocol", ISOLATION_PROTOCOL_V1)) != proto:
        return None, "isolation_protocol_mismatch"
    if meta.get("toolchain_digest") != toolchain_digest:
        return None, "toolchain_mismatch"
    if meta.get("pdq_algorithm_version") != get_algorithm_version_for_protocol(proto):
        return None, "pdq_version_mismatch"
    src_p = Path(str(rec["file_path"]))
    if not src_p.exists():
        return None, "source_file_missing"
    try:
        cur_size = int(src_p.stat().st_size)
    except OSError:
        return None, "source_stat_error"
    if cur_size != int(meta.get("file_size_bytes", -1)):
        return None, "source_size_changed"
    if meta.get("file_sha256") and sha256_file(src_p) != meta["file_sha256"]:
        return None, "source_sha256_changed"
    if not npz_path.exists():
        return None, "npz_missing"
    if sha256_file(npz_path) != meta.get("npz_sha256"):
        return None, "npz_sha256_mismatch"
    try:
        with np.load(npz_path) as data:
            orig = np.asarray(data["orig_hashes"], dtype=np.uint8).reshape(-1, 32).copy()
            mir = np.asarray(data["mirror_hashes"], dtype=np.uint8).reshape(-1, 32).copy()
            pts = np.asarray(data["pts"], dtype=np.float32).reshape(-1).copy()
            if has_c90:
                if "crop90_orig_hashes" not in data or "crop90_mirror_hashes" not in data:
                    return None, "crop90_missing_in_ckpt"
                c_o = np.asarray(data["crop90_orig_hashes"], dtype=np.uint8).reshape(-1, 32).copy()
                c_m = np.asarray(data["crop90_mirror_hashes"], dtype=np.uint8).reshape(-1, 32).copy()
            else:
                c_o = None
                c_m = None
    except Exception as exc:
        return None, f"npz_load_error:{type(exc).__name__}"
    view: dict[str, Any] = {
        "clip_id": cid,
        "canonical_source_key": rec.get("canonical_source_key") or meta.get("canonical_source_key"),
        "duration_sec": float(meta.get("duration_sec", 0.0)),
        "file_sha256": meta.get("file_sha256"),
        "fingerprint_status": str(meta.get("fingerprint_status", "UNCHECKED")),
        "pts": pts,
        "orig_hashes": orig,
        "mirror_hashes": mir,
    }
    if has_c90:
        view["crop90_orig_hashes"] = c_o
        view["crop90_mirror_hashes"] = c_m
    if _clip_view_digest(view) != meta.get("clip_view_digest"):
        return None, "view_digest_mismatch"
    return view, None


def parse_prior_s3a_wall_seconds(
    *,
    prior_s3a_state_json: str | Path | None = None,
    explicit_inherit_wall_seconds: float = 0.0,
) -> tuple[float, dict[str, Any]]:
    """Auditably extract prior consumed S3a wall seconds without ever resetting budget."""
    exp_val = max(0.0, float(explicit_inherit_wall_seconds or 0.0))
    parsed_val = 0.0
    parsed_method = "none"
    state_path_str: str | None = None
    state_sha: str | None = None

    if prior_s3a_state_json is not None:
        p = Path(prior_s3a_state_json)
        if p.exists() and p.is_file():
            state_path_str = str(p.resolve())
            state_sha = sha256_file(p)
            try:
                raw = read_json(p)
            except Exception:
                raw = {}
            if isinstance(raw, Mapping):
                # Direct numeric fields
                for key in (
                    "s3a_elapsed_seconds",
                    "s3a_elapsed_wall_seconds",
                    "cumulative_wall_seconds",
                    "elapsed_wall_seconds",
                    "elapsed_seconds",
                ):
                    v = raw.get(key)
                    if isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > parsed_val:
                        parsed_val = float(v)
                        parsed_method = f"direct_field:{key}"
                # Nested stages dictionary (e.g. LIVE_EXEC_STATUS.json `stages.S3a` or `active_stage`)
                stages = raw.get("stages")
                if isinstance(stages, Mapping):
                    for sk in ("S3a", "s3a", "validate_fingerprints", "scientific_validation"):
                        st = stages.get(sk)
                        if isinstance(st, Mapping):
                            for key in ("elapsed_seconds", "elapsed_wall_seconds", "wall_seconds"):
                                v = st.get(key)
                                if isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > parsed_val:
                                    parsed_val = float(v)
                                    parsed_method = f"stages.{sk}.{key}"
                            t0_s = st.get("started_at_utc") or st.get("start_utc")
                            t1_s = st.get("stopped_at_utc") or st.get("updated_at_utc") or raw.get("updated_at_utc")
                            if isinstance(t0_s, str) and isinstance(t1_s, str):
                                try:
                                    dt = (
                                        datetime.fromisoformat(t1_s.replace("Z", "+00:00"))
                                        - datetime.fromisoformat(t0_s.replace("Z", "+00:00"))
                                    ).total_seconds()
                                    if dt > parsed_val:
                                        parsed_val = float(dt)
                                        parsed_method = f"stages.{sk}.timestamp_diff"
                                except Exception:
                                    pass
                # Top-level timestamps when stage identifies S3a
                cur_stage = str(raw.get("current_stage") or raw.get("stage") or raw.get("phase") or "").lower()
                if "s3a" in cur_stage or "validate" in cur_stage:
                    t0_s = raw.get("stage_started_at_utc") or raw.get("started_at_utc")
                    t1_s = raw.get("updated_at_utc") or raw.get("stopped_at_utc")
                    if isinstance(t0_s, str) and isinstance(t1_s, str):
                        try:
                            dt = (
                                datetime.fromisoformat(t1_s.replace("Z", "+00:00"))
                                - datetime.fromisoformat(t0_s.replace("Z", "+00:00"))
                            ).total_seconds()
                            if dt > parsed_val:
                                parsed_val = float(dt)
                                parsed_method = "top_level_s3a_timestamp_diff"
                        except Exception:
                            pass

    effective = max(exp_val, parsed_val)
    detail = {
        "explicit_inherit_wall_seconds": round(exp_val, 4),
        "parsed_prior_state_wall_seconds": round(parsed_val, 4),
        "parsed_method": parsed_method,
        "prior_state_json": state_path_str,
        "prior_state_sha256": state_sha,
        "effective_inherited_wall_seconds": round(effective, 4),
    }
    return effective, detail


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

def _val_hash(clip_id: str, seed_prefix: str = "iso42-validation|") -> str:
    return hashlib.sha256(f"{seed_prefix}{clip_id}".encode("utf-8")).hexdigest()


def select_validation_cohorts(
    non_protected_donor_records: Sequence[Mapping[str, Any]],
    *,
    per_quartile: int = 50,
    subclip_count: int = 200,
    min_subclip_duration_sec: float = 10.0,
    cohort_seed_prefix: str = "iso42-validation|",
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
        return {"main_200": [], "subclip_200": [], "quartile_boundaries": [], "cohort_seed_prefix": cohort_seed_prefix}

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
        item["val_hash"] = _val_hash(str(r["clip_id"]), seed_prefix=cohort_seed_prefix)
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
        dict(r, val_hash=_val_hash(str(r["clip_id"]), seed_prefix=cohort_seed_prefix))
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
        "cohort_seed_prefix": cohort_seed_prefix,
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
    timeout_sec: float = 180.0,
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
        cmd = base + [
            "-i", str(src),
            "-vf", "setpts=PTS/0.9",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-an", "-threads", "1",
            str(dst),
        ]
    elif transform_name == "speed_1_1x":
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

    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=max(5.0, float(timeout_sec)))
    return dst


# ---------------------------------------------------------------------------
# 4. Top-Level Picklable Spawn Worker Targets (Single-Threaded Per Worker!)
# ---------------------------------------------------------------------------

def _s3a_generic_worker_init() -> None:
    enforce_single_thread_worker_env()


def _s3a_tf_worker_init(
    db_orig: np.ndarray,
    db_f2c: np.ndarray,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
    db_crop90: np.ndarray | None = None,
) -> None:
    """Initialize read-only Wide, Narrow (and Auxiliary Crop90 for `v2_1_pdqx`) MIH indices once per worker."""
    global _WORKER_WIDE_IDX, _WORKER_NARROW_IDX, _WORKER_AUX_C90_IDX, _WORKER_AUX_FULL_IDX
    enforce_single_thread_worker_env()
    _WORKER_WIDE_IDX = build_wide_mih_index_for_protocol(db_orig, db_f2c, isolation_protocol=isolation_protocol)
    _WORKER_NARROW_IDX = build_narrow_mih_index_for_protocol(db_orig, db_f2c, isolation_protocol=isolation_protocol)
    if protocol_has_crop90_view(isolation_protocol) and db_crop90 is not None:
        _WORKER_AUX_C90_IDX = build_aux_crop90_mih_index_for_protocol(
            db_crop90, db_f2c, isolation_protocol=isolation_protocol
        )
        _WORKER_AUX_FULL_IDX = build_aux_crop90_mih_index_for_protocol(
            db_orig, db_f2c, isolation_protocol=isolation_protocol
        )
    else:
        _WORKER_AUX_C90_IDX = None
        _WORKER_AUX_FULL_IDX = None


def _s3a_orig_worker_task(args: tuple[Any, ...]) -> dict[str, Any]:
    if len(args) == 6:
        cid, file_path, source_key, tc_digest, per_clip_timeout, isolation_protocol = args
    else:
        cid, file_path, source_key, tc_digest, per_clip_timeout = args
        isolation_protocol = ISOLATION_PROTOCOL_V1
    t0 = time.perf_counter()
    c0 = time.process_time()
    fp = extract_clip_pdq_fingerprint(
        clip_id=cid,
        video_path=file_path,
        source_key=source_key,
        isolation_protocol=isolation_protocol,
        per_clip_timeout_sec=per_clip_timeout,
        precomputed_toolchain_digest=tc_digest,
    )
    view = _fp_record_to_clip_view(fp)
    p = Path(file_path)
    fsize = int(p.stat().st_size) if p.exists() else 0
    return {
        "clip_id": cid,
        "view": view,
        "file_size_bytes": fsize,
        "wall_sec": time.perf_counter() - t0,
        "cpu_sec": time.process_time() - c0,
    }


def _execute_single_transform_unit(
    *,
    tf_name: str,
    cid: str,
    src_path: str,
    duration_sec: float | None,
    orig_view: Mapping[str, Any],
    target_idx: int,
    dst_path_str: str,
    keep_temp_videos: bool,
    wide_idx: Any,
    narrow_idx: Any,
    tc_digest: str,
    step_timeout_sec: float,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
    aux_c90_idx: Any = None,
    aux_full_idx: Any = None,
) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    c_total0 = time.process_time()
    dst_path = Path(dst_path_str)

    t_ff0 = time.perf_counter()
    try:
        apply_positive_transform(
            src_path,
            dst_path,
            tf_name,
            duration_sec=duration_sec,
            timeout_sec=min(180.0, max(10.0, float(step_timeout_sec))),
        )
    except Exception as exc:
        if not keep_temp_videos:
            try:
                dst_path.unlink(missing_ok=True)
            except OSError:
                pass
        return {
            "transform_name": tf_name,
            "clip_id": cid,
            "failed_or_unchecked": True,
            "error_stage": f"ffmpeg:{type(exc).__name__}",
            "byte_exact_hit": False,
            "in_wide": False,
            "in_narrow": False,
            "verdict": "NO_MATCH",
            "rule_triggered": None,
            "n_matches": 0,
            "total_hamming": 0,
            "tf_fingerprint_status": "ERROR",
            "timings_sec": {
                "ffmpeg_sec": round(time.perf_counter() - t_ff0, 4),
                "pdq_sec": 0.0,
                "mih_sec": 0.0,
                "temporal_sec": 0.0,
                "total_sec": round(time.perf_counter() - t_total0, 4),
            },
            "worker_cpu_sec": round(time.process_time() - c_total0, 4),
        }
    ffmpeg_sec = time.perf_counter() - t_ff0

    byte_exact_hit = False
    if tf_name == "byte_copy":
        dst_sha = sha256_file(dst_path)
        if orig_view.get("file_sha256") and dst_sha == orig_view["file_sha256"]:
            byte_exact_hit = True

    t_pdq0 = time.perf_counter()
    tf_fp = extract_clip_pdq_fingerprint(
        clip_id=f"{cid}__{tf_name}",
        video_path=dst_path,
        source_key=f"val_ns_{tf_name}_{cid}",
        isolation_protocol=isolation_protocol,
        per_clip_timeout_sec=min(180.0, max(10.0, float(step_timeout_sec))),
        precomputed_toolchain_digest=tc_digest,
    )
    tf_view = _fp_record_to_clip_view(tf_fp)
    pdq_sec = time.perf_counter() - t_pdq0

    if not keep_temp_videos:
        try:
            dst_path.unlink(missing_ok=True)
        except OSError:
            pass

    if orig_view["fingerprint_status"] != "OK" or tf_view["fingerprint_status"] != "OK":
        return {
            "transform_name": tf_name,
            "clip_id": cid,
            "failed_or_unchecked": True,
            "error_stage": f"fp_status:orig={orig_view['fingerprint_status']},tf={tf_view['fingerprint_status']}",
            "byte_exact_hit": bool(byte_exact_hit),
            "in_wide": False,
            "in_narrow": False,
            "verdict": "NO_MATCH",
            "rule_triggered": None,
            "n_matches": 0,
            "total_hamming": 0,
            "tf_fingerprint_status": str(tf_view["fingerprint_status"]),
            "timings_sec": {
                "ffmpeg_sec": round(ffmpeg_sec, 4),
                "pdq_sec": round(pdq_sec, 4),
                "mih_sec": 0.0,
                "temporal_sec": 0.0,
                "total_sec": round(time.perf_counter() - t_total0, 4),
            },
            "worker_cpu_sec": round(time.process_time() - c_total0, 4),
        }

    t_mih0 = time.perf_counter()
    in_w_prim = target_idx in wide_idx.query_clip_candidates(tf_view["orig_hashes"], tf_view["mirror_hashes"])
    in_n_prim = target_idx in narrow_idx.query_clip_candidates(tf_view["orig_hashes"], tf_view["mirror_hashes"])
    in_aux_1 = False
    in_aux_2 = False
    if protocol_has_crop90_view(isolation_protocol) and aux_c90_idx is not None and aux_full_idx is not None:
        in_aux_1 = target_idx in aux_c90_idx.query_clip_candidates(tf_view["orig_hashes"], tf_view["mirror_hashes"])
        if tf_view.get("crop90_orig_hashes") is not None and tf_view.get("crop90_mirror_hashes") is not None:
            in_aux_2 = target_idx in aux_full_idx.query_clip_candidates(
                tf_view["crop90_orig_hashes"], tf_view["crop90_mirror_hashes"]
            )
    in_aux = in_aux_1 or in_aux_2
    in_w = in_w_prim or in_aux
    in_n = in_n_prim or in_aux
    mih_sec = time.perf_counter() - t_mih0

    t_tmp0 = time.perf_counter()
    matched_view: str | None = None
    aux_fallback_triggered = False
    if in_w or in_n:
        if protocol_has_crop90_view(isolation_protocol):
            tv = verify_candidate_pair_dualscale_v21(
                orig_view,
                tf_view,
                try_primary=bool(in_w_prim or in_n_prim),
                try_aux_a_c90_to_b_full=bool(in_aux_1),
                try_aux_a_full_to_b_c90=bool(in_aux_2),
                aux_max_hamming=AUX_CROP90_MAX_HAMMING,
            )
            matched_view = tv.get("matched_view")
            aux_fallback_triggered = bool(tv.get("aux_fallback_triggered", False))
        else:
            tv = verify_candidate_pair_temporal(orig_view, tf_view)
            matched_view = "primary_full" if tv.get("verdict") != "NO_MATCH" else None
        verdict = str(tv["verdict"])
        rule = tv.get("rule_triggered")
        n_matches = int(tv.get("n_matches", 0))
        tot_h = int(tv.get("total_hamming", 0))
    else:
        verdict = "NO_MATCH"
        rule = None
        n_matches = 0
        tot_h = 0
    temporal_sec = time.perf_counter() - t_tmp0

    return {
        "transform_name": tf_name,
        "clip_id": cid,
        "failed_or_unchecked": False,
        "error_stage": None,
        "byte_exact_hit": bool(byte_exact_hit),
        "in_wide": bool(in_w),
        "in_narrow": bool(in_n),
        "in_wide_primary": bool(in_w_prim),
        "in_narrow_primary": bool(in_n_prim),
        "in_aux_crop90": bool(in_aux),
        "matched_view": matched_view,
        "aux_fallback_triggered": bool(aux_fallback_triggered),
        "verdict": verdict,
        "rule_triggered": rule,
        "n_matches": n_matches,
        "total_hamming": tot_h,
        "tf_fingerprint_status": str(tf_view["fingerprint_status"]),
        "timings_sec": {
            "ffmpeg_sec": round(ffmpeg_sec, 4),
            "pdq_sec": round(pdq_sec, 4),
            "mih_sec": round(mih_sec, 4),
            "temporal_sec": round(temporal_sec, 4),
            "total_sec": round(time.perf_counter() - t_total0, 4),
        },
        "worker_cpu_sec": round(time.process_time() - c_total0, 4),
    }


def _s3a_tf_worker_task(payload: tuple[Any, ...]) -> dict[str, Any]:
    if len(payload) == 11:
        (
            tf_name,
            cid,
            src_path,
            duration_sec,
            orig_view,
            target_idx,
            dst_path_str,
            keep_temp_videos,
            tc_digest,
            step_timeout_sec,
            isolation_protocol,
        ) = payload
    else:
        (
            tf_name,
            cid,
            src_path,
            duration_sec,
            orig_view,
            target_idx,
            dst_path_str,
            keep_temp_videos,
            tc_digest,
            step_timeout_sec,
        ) = payload
        isolation_protocol = ISOLATION_PROTOCOL_V1
    return _execute_single_transform_unit(
        tf_name=tf_name,
        cid=cid,
        src_path=src_path,
        duration_sec=duration_sec,
        orig_view=orig_view,
        target_idx=target_idx,
        dst_path_str=dst_path_str,
        keep_temp_videos=keep_temp_videos,
        wide_idx=_WORKER_WIDE_IDX,
        narrow_idx=_WORKER_NARROW_IDX,
        tc_digest=tc_digest,
        step_timeout_sec=step_timeout_sec,
        isolation_protocol=isolation_protocol,
        aux_c90_idx=_WORKER_AUX_C90_IDX,
        aux_full_idx=_WORKER_AUX_FULL_IDX,
    )


def _s3a_proc_seq_worker_task(args: tuple[Any, ...]) -> tuple[int, dict[str, Any]]:
    if len(args) == 4:
        seq_id, seed, n_frames, isolation_protocol = args
    else:
        seq_id, seed, n_frames = args
        isolation_protocol = ISOLATION_PROTOCOL_V1
    return seq_id, generate_procedural_dynamic_clip_fingerprint(
        seq_id, seed=seed, n_frames=n_frames, isolation_protocol=isolation_protocol
    )


def _s3a_temporal_pair_worker_task(args: tuple[Any, ...]) -> tuple[Any, str, float]:
    t0 = time.perf_counter()
    if len(args) == 6:
        key, clip_a, clip_b, try_prim, try_aux_1, try_aux_2 = args
        v = str(
            verify_candidate_pair_dualscale_v21(
                clip_a,
                clip_b,
                try_primary=bool(try_prim),
                try_aux_a_c90_to_b_full=bool(try_aux_1),
                try_aux_a_full_to_b_c90=bool(try_aux_2),
                aux_max_hamming=AUX_CROP90_MAX_HAMMING,
            )["verdict"]
        )
    else:
        key, clip_a, clip_b = args
        v = str(verify_candidate_pair_temporal(clip_a, clip_b)["verdict"])
    return key, v, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# 5. Disjoint Procedural Dynamic Graphic Sequences (True Negatives, seed=421216)
# ---------------------------------------------------------------------------

def generate_procedural_dynamic_clip_fingerprint(
    seq_id: int,
    *,
    seed: int = VALIDATION_SEED,
    n_frames: int = 12,
    duration_sec: float = 6.0,
    width: int = 128,
    height: int = 128,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
) -> dict[str, Any]:
    """Generate a traceable, disjoint dynamic graphic sequence and compute real perceptual fingerprint."""
    proto = validate_isolation_protocol(isolation_protocol)
    digest = hashlib.sha256(f"{seed}|proc_seq|{seq_id}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / float(width)
    yn = yy / float(height)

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
    c90_orig_list: list[np.ndarray] = []
    c90_mir_list: list[np.ndarray] = []
    valid_pts: list[float] = []
    has_c90 = protocol_has_crop90_view(proto)

    for f_i, t in enumerate(pts_arr):
        u1 = xn * math.cos(theta1) + yn * math.sin(theta1)
        u2 = xn * math.cos(theta2) + yn * math.sin(theta2)
        w1 = 0.5 + 0.5 * np.sin(2.0 * math.pi * (freq1 * u1 + vel1 * float(t) / duration_sec) + phase1)
        w2 = 0.5 + 0.5 * np.cos(2.0 * math.pi * (freq2 * u2 + vel2 * float(t) / duration_sec) + phase2)

        img = np.zeros((height, width, 3), dtype=np.float32)
        for ch in range(3):
            img[:, :, ch] = 255.0 * np.clip(0.5 * c_weights[ch, 0] * w1 + 0.5 * c_weights[ch, 1] * w2, 0.0, 1.0)

        frac = float(f_i) / max(1.0, float(n_frames - 1))
        for bx, by, bw, bh, vx, vy, col in box_params:
            x0 = int(((bx + vx * frac) % 0.85) * width)
            y0 = int(((by + vy * frac) % 0.85) * height)
            x1 = min(width, x0 + max(6, int(bw * width)))
            y1 = min(height, y0 + max(6, int(bh * height)))
            img[y0:y1, x0:x1, :] = col

        rgb = np.clip(img, 0, 255).astype(np.uint8)
        h_o, h_m, c_o, c_m, qual = compute_frame_views_for_protocol(rgb, isolation_protocol=proto)
        if qual >= PDQ_MIN_QUALITY:
            orig_list.append(h_o)
            mir_list.append(h_m)
            if has_c90 and c_o is not None and c_m is not None:
                c90_orig_list.append(c_o)
                c90_mir_list.append(c_m)
            valid_pts.append(float(t))

    orig_arr = np.stack(orig_list, axis=0) if orig_list else np.zeros((0, 32), dtype=np.uint8)
    mir_arr = np.stack(mir_list, axis=0) if mir_list else np.zeros((0, 32), dtype=np.uint8)
    distinct = len({pdq_bytes32_to_hex(x) for x in orig_list})
    out_rec: dict[str, Any] = {
        "clip_id": f"proc_neg_{seed}_{seq_id:06d}",
        "duration_sec": float(duration_sec),
        "pts": np.asarray(valid_pts, dtype=np.float32),
        "orig_hashes": orig_arr,
        "mirror_hashes": mir_arr,
        "n_valid_frames": len(valid_pts),
        "n_distinct_orig_hashes": distinct,
        "fingerprint_status": "OK" if (len(valid_pts) >= 6 and distinct >= 3) else "UNCHECKED",
    }
    if has_c90:
        out_rec["crop90_orig_hashes"] = (
            np.stack(c90_orig_list, axis=0) if c90_orig_list else np.zeros((0, 32), dtype=np.uint8)
        )
        out_rec["crop90_mirror_hashes"] = (
            np.stack(c90_mir_list, axis=0) if c90_mir_list else np.zeros((0, 32), dtype=np.uint8)
        )
    return out_rec


def evaluate_procedural_true_negatives(
    n_pairs: int = 10_000,
    *,
    seed: int = VALIDATION_SEED,
    n_frames_per_seq: int = 10,
    workers: int = 1,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
) -> dict[str, Any]:
    """Construct `n_pairs` disjoint procedural dynamic graphic pairs and test BOTH Wide & Narrow paths.

    100% bit-identical across `workers in {1, 2, 4, 8, 16}`.
    """
    proto = validate_isolation_protocol(isolation_protocol)
    n_workers = validate_s3a_workers(workers)
    m = max(2, int(math.ceil((1.0 + math.sqrt(1.0 + 8.0 * float(n_pairs))) / 2.0)))

    if n_workers == 1 or m < 8:
        seqs = [
            generate_procedural_dynamic_clip_fingerprint(
                i, seed=seed, n_frames=n_frames_per_seq, isolation_protocol=proto
            )
            for i in range(m)
        ]
    else:
        ctx = multiprocessing.get_context("spawn")
        seqs_map: dict[int, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_s3a_generic_worker_init) as ex:
            for seq_id, seq_rec in ex.map(
                _s3a_proc_seq_worker_task,
                [(i, seed, n_frames_per_seq, proto) for i in range(m)],
                chunksize=max(1, m // (n_workers * 4)),
            ):
                seqs_map[seq_id] = seq_rec
        seqs = [seqs_map[i] for i in range(m)]

    has_c90 = protocol_has_crop90_view(proto)
    frame_chunks = []
    c90_chunks = []
    f2c_chunks = []
    for idx, s in enumerate(seqs):
        if s["orig_hashes"].shape[0] > 0:
            frame_chunks.append(s["orig_hashes"])
            if has_c90:
                c90_chunks.append(s["crop90_orig_hashes"])
            f2c_chunks.append(np.full(s["orig_hashes"].shape[0], idx, dtype=np.int32))
    all_orig = np.concatenate(frame_chunks, axis=0) if frame_chunks else np.zeros((0, 32), dtype=np.uint8)
    all_f2c = np.concatenate(f2c_chunks, axis=0) if f2c_chunks else np.zeros((0,), dtype=np.int32)
    wide_idx = build_wide_mih_index_for_protocol(all_orig, all_f2c, isolation_protocol=proto)
    narrow_idx = build_narrow_mih_index_for_protocol(all_orig, all_f2c, isolation_protocol=proto)
    aux_c90_idx = (
        build_aux_crop90_mih_index_for_protocol(
            np.concatenate(c90_chunks, axis=0) if c90_chunks else np.zeros((0, 32), dtype=np.uint8),
            all_f2c,
            isolation_protocol=proto,
        )
        if has_c90
        else None
    )
    aux_full_idx = build_aux_crop90_mih_index_for_protocol(all_orig, all_f2c, isolation_protocol=proto) if has_c90 else None

    wide_prim_hit_pairs: set[tuple[int, int]] = set()
    narrow_prim_hit_pairs: set[tuple[int, int]] = set()
    aux_hit_pairs: set[tuple[int, int]] = set()
    for i, s in enumerate(seqs):
        if s["orig_hashes"].shape[0] == 0:
            continue
        for j in wide_idx.query_clip_candidates(s["orig_hashes"], s["mirror_hashes"], exclude_clip_idx=i):
            a, b = (i, j) if i < j else (j, i)
            wide_prim_hit_pairs.add((a, b))
        for j in narrow_idx.query_clip_candidates(s["orig_hashes"], s["mirror_hashes"], exclude_clip_idx=i):
            a, b = (i, j) if i < j else (j, i)
            narrow_prim_hit_pairs.add((a, b))
        if has_c90 and aux_c90_idx is not None and aux_full_idx is not None:
            for j in aux_c90_idx.query_clip_candidates(s["orig_hashes"], s["mirror_hashes"], exclude_clip_idx=i):
                a, b = (i, j) if i < j else (j, i)
                aux_hit_pairs.add((a, b))
            for j in aux_full_idx.query_clip_candidates(
                s["crop90_orig_hashes"], s["crop90_mirror_hashes"], exclude_clip_idx=i
            ):
                a, b = (i, j) if i < j else (j, i)
                aux_hit_pairs.add((a, b))

    wide_hit_pairs = wide_prim_hit_pairs | aux_hit_pairs
    narrow_hit_pairs = narrow_prim_hit_pairs | aux_hit_pairs

    rng = np.random.default_rng(seed)
    all_pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
    perm = rng.permutation(len(all_pairs))[:n_pairs]
    chosen_pairs = [all_pairs[int(k)] for k in perm]

    pairs_to_verify = sorted({(a, b) for (a, b) in chosen_pairs if ((a, b) in wide_hit_pairs or (a, b) in narrow_hit_pairs)})
    verdict_cache: dict[tuple[int, int], str] = {}
    if pairs_to_verify:
        if n_workers == 1 or len(pairs_to_verify) < 4:
            for a, b in pairs_to_verify:
                if has_c90:
                    try_p = ((a, b) in wide_prim_hit_pairs) or ((a, b) in narrow_prim_hit_pairs)
                    try_aux = (a, b) in aux_hit_pairs
                    verdict_cache[(a, b)] = verify_candidate_pair_dualscale_v21(
                        seqs[a], seqs[b], try_primary=try_p, try_aux_a_c90_to_b_full=try_aux, try_aux_a_full_to_b_c90=try_aux
                    )["verdict"]
                else:
                    verdict_cache[(a, b)] = verify_candidate_pair_temporal(seqs[a], seqs[b])["verdict"]
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_s3a_generic_worker_init) as ex:
                tasks = (
                    [
                        (
                            (a, b),
                            seqs[a],
                            seqs[b],
                            ((a, b) in wide_prim_hit_pairs) or ((a, b) in narrow_prim_hit_pairs),
                            (a, b) in aux_hit_pairs,
                            (a, b) in aux_hit_pairs,
                        )
                        for a, b in pairs_to_verify
                    ]
                    if has_c90
                    else [((a, b), seqs[a], seqs[b]) for a, b in pairs_to_verify]
                )
                for pair_key, v, _dt in ex.map(_s3a_temporal_pair_worker_task, tasks):
                    verdict_cache[pair_key] = v

    wide_counts = {"index_hits": 0, "strong": 0, "suspect": 0, "no_match": 0}
    narrow_counts = {"index_hits": 0, "strong": 0, "suspect": 0, "no_match": 0}

    for a, b in chosen_pairs:
        in_w = (a, b) in wide_hit_pairs
        in_n = (a, b) in narrow_hit_pairs
        v = verdict_cache.get((a, b), "NO_MATCH")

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
# 6. Cross-Source Real-Video Alarm Proxy & Shuffled-Frame Order Stress Test
# ---------------------------------------------------------------------------

def evaluate_cross_source_alarm_proxy(
    fingerprinted_clips: Sequence[Mapping[str, Any]],
    *,
    n_pairs: int = 10_000,
    seed: int = VALIDATION_SEED,
    workers: int = 1,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
) -> dict[str, Any]:
    """Measure cross-source real-video alarm rate proxy (explicitly NOT claimed true negative!).

    Precomputes Wide & Narrow MIH candidates ONCE per unique query clip `a` (eliminating ~25x
    redundant MIH queries across 10,000 pairs) with 100% bit-identical semantics.
    """
    proto = validate_isolation_protocol(isolation_protocol)
    n_workers = validate_s3a_workers(workers)
    ok_clips = [c for c in fingerprinted_clips if c.get("fingerprint_status") == "OK" and c.get("canonical_source_key")]
    if len(ok_clips) < 2:
        return {
            "claimed_true_negative": False,
            "note": "Cross-source real-video pairs are an alarm-rate proxy ONLY; real cross-source pairs may contain genuine reposts.",
            "n_pairs_requested": n_pairs,
            "n_pairs_evaluated": 0,
            "wide_strong": 0,
            "wide_suspect": 0,
            "wide_alarm_wilson_95": wilson_ci_95(0, 0),
            "narrow_strong": 0,
            "narrow_suspect": 0,
            "narrow_alarm_wilson_95": wilson_ci_95(0, 0),
        }

    has_c90 = protocol_has_crop90_view(proto)
    frame_chunks = []
    c90_chunks = []
    f2c_chunks = []
    for idx, c in enumerate(ok_clips):
        oh = np.asarray(c["orig_hashes"], dtype=np.uint8).reshape(-1, 32)
        if oh.shape[0] > 0:
            frame_chunks.append(oh)
            if has_c90:
                c90_chunks.append(np.asarray(c["crop90_orig_hashes"], dtype=np.uint8).reshape(-1, 32))
            f2c_chunks.append(np.full(oh.shape[0], idx, dtype=np.int32))
    all_orig = np.concatenate(frame_chunks, axis=0)
    all_f2c = np.concatenate(f2c_chunks, axis=0)
    wide_idx = build_wide_mih_index_for_protocol(all_orig, all_f2c, isolation_protocol=proto)
    narrow_idx = build_narrow_mih_index_for_protocol(all_orig, all_f2c, isolation_protocol=proto)
    aux_c90_idx = (
        build_aux_crop90_mih_index_for_protocol(np.concatenate(c90_chunks, axis=0), all_f2c, isolation_protocol=proto)
        if has_c90
        else None
    )
    aux_full_idx = build_aux_crop90_mih_index_for_protocol(all_orig, all_f2c, isolation_protocol=proto) if has_c90 else None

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

    # Precompute Wide, Narrow (and Auxiliary Crop90 for v2_1_pdqx) candidate sets ONCE per unique left-index `a`
    unique_a = sorted({a for a, _b in chosen})
    wide_prim_hits_by_a: dict[int, set[int]] = {}
    narrow_prim_hits_by_a: dict[int, set[int]] = {}
    aux_1_hits_by_a: dict[int, set[int]] = {}
    aux_2_hits_by_a: dict[int, set[int]] = {}
    for a in unique_a:
        ca = ok_clips[a]
        oa = np.asarray(ca["orig_hashes"], dtype=np.uint8).reshape(-1, 32)
        ma = np.asarray(ca["mirror_hashes"], dtype=np.uint8).reshape(-1, 32)
        wide_prim_hits_by_a[a] = wide_idx.query_clip_candidates(oa, ma, exclude_clip_idx=a)
        narrow_prim_hits_by_a[a] = narrow_idx.query_clip_candidates(oa, ma, exclude_clip_idx=a)
        if has_c90 and aux_c90_idx is not None and aux_full_idx is not None:
            # Direction 1: a_full -> b_c90 (aux_c90_idx holds crop90_orig of DB clips)
            aux_1_hits_by_a[a] = aux_c90_idx.query_clip_candidates(oa, ma, exclude_clip_idx=a)
            # Direction 2: a_c90 -> b_full (aux_full_idx holds full orig of DB clips)
            coa = np.asarray(ca["crop90_orig_hashes"], dtype=np.uint8).reshape(-1, 32)
            cma = np.asarray(ca["crop90_mirror_hashes"], dtype=np.uint8).reshape(-1, 32)
            aux_2_hits_by_a[a] = aux_full_idx.query_clip_candidates(coa, cma, exclude_clip_idx=a)

    pairs_to_verify: list[tuple[int, int, bool, bool, bool]] = []
    pair_flags: list[tuple[int, int, bool, bool]] = []
    for a, b in chosen:
        in_w_p = b in wide_prim_hits_by_a[a]
        in_n_p = b in narrow_prim_hits_by_a[a]
        in_a1 = (b in aux_1_hits_by_a[a]) if has_c90 else False
        in_a2 = (b in aux_2_hits_by_a[a]) if has_c90 else False
        in_aux = in_a1 or in_a2
        in_w = in_w_p or in_aux
        in_n = in_n_p or in_aux
        pair_flags.append((a, b, in_w, in_n))
        if in_w or in_n:
            pairs_to_verify.append((a, b, bool(in_w_p or in_n_p), bool(in_a2), bool(in_a1)))

    verdict_map: dict[tuple[int, int], str] = {}
    if pairs_to_verify:
        if n_workers == 1 or len(pairs_to_verify) < 4:
            for a, b, try_p, try_ac90_bfull, try_afull_bc90 in pairs_to_verify:
                if has_c90:
                    verdict_map[(a, b)] = verify_candidate_pair_dualscale_v21(
                        ok_clips[a],
                        ok_clips[b],
                        try_primary=try_p,
                        try_aux_a_c90_to_b_full=try_ac90_bfull,
                        try_aux_a_full_to_b_c90=try_afull_bc90,
                    )["verdict"]
                else:
                    verdict_map[(a, b)] = verify_candidate_pair_temporal(ok_clips[a], ok_clips[b])["verdict"]
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_s3a_generic_worker_init) as ex:
                tasks = (
                    [
                        ((a, b), dict(ok_clips[a]), dict(ok_clips[b]), try_p, try_ac90_bfull, try_afull_bc90)
                        for a, b, try_p, try_ac90_bfull, try_afull_bc90 in pairs_to_verify
                    ]
                    if has_c90
                    else [((a, b), dict(ok_clips[a]), dict(ok_clips[b])) for a, b, _tp, _a1, _a2 in pairs_to_verify]
                )
                for pair_key, v, _dt in ex.map(_s3a_temporal_pair_worker_task, tasks):
                    verdict_map[pair_key] = v

    w_strong = w_suspect = n_strong = n_suspect = 0
    for a, b, in_w, in_n in pair_flags:
        if in_w or in_n:
            v = verdict_map[(a, b)]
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
    workers: int = 1,
) -> dict[str, Any]:
    """Randomly permute frame order of each clip and verify temporal alignment (reported separately, NOT true negative).

    Coordinator pre-generates all permutations sequentially with `default_rng(seed + 2)` before
    dispatching verification to workers, guaranteeing 100% bit-exact parity across worker counts.
    """
    n_workers = validate_s3a_workers(workers)
    rng = np.random.default_rng(seed + 2)
    jobs: list[tuple[int, dict[str, Any], dict[str, Any]]] = []

    for idx, c in enumerate(fingerprinted_clips):
        if c.get("fingerprint_status") != "OK":
            continue
        oh = np.asarray(c["orig_hashes"], dtype=np.uint8).reshape(-1, 32)
        mh = np.asarray(c["mirror_hashes"], dtype=np.uint8).reshape(-1, 32)
        pts = np.asarray(c["pts"], dtype=np.float32)
        n_f = oh.shape[0]
        if n_f < 6:
            continue
        perm = rng.permutation(n_f)
        if np.array_equal(perm, np.arange(n_f)) or np.array_equal(perm, np.arange(n_f - 1, -1, -1)):
            perm = np.roll(perm, max(1, n_f // 2))
        orig_clean = {
            "clip_id": str(c["clip_id"]),
            "duration_sec": float(c["duration_sec"]),
            "pts": pts,
            "orig_hashes": oh,
            "mirror_hashes": mh,
        }
        shuffled_clip = {
            "clip_id": f"{c['clip_id']}__shuffled",
            "duration_sec": float(c["duration_sec"]),
            "pts": pts,
            "orig_hashes": oh[perm],
            "mirror_hashes": mh[perm],
        }
        jobs.append((idx, orig_clean, shuffled_clip))

    tested = len(jobs)
    strong = 0
    suspect = 0
    no_match = 0

    if jobs:
        if n_workers == 1 or len(jobs) < 4:
            for _idx, orig_c, shuf_c in jobs:
                v = verify_candidate_pair_temporal(orig_c, shuf_c)["verdict"]
                if v == "STRONG":
                    strong += 1
                elif v == "SUSPECT":
                    suspect += 1
                else:
                    no_match += 1
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_s3a_generic_worker_init) as ex:
                for _key, v, _dt in ex.map(_s3a_temporal_pair_worker_task, jobs):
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
# 7. Legacy Artifact Audit & Cryptographically Verified Recovery
# ---------------------------------------------------------------------------

def audit_and_recover_legacy_s3a_artifacts(
    *,
    output_dir: Path,
    unique_orig_records: Sequence[Mapping[str, Any]],
    toolchain_digest: str,
    reuse_shard_dir: Path | None = None,
    keep_temp_videos: bool = False,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Audit existing disk artifacts and recover ONLY cryptographically verified original fingerprints.

    - Reuses sealed `orig` atomic checkpoints matching exact file size, live file SHA256, protocol, and toolchain digest.
    - Reuses verified campaign shards ONLY when shard protocol (`expected_isolation_protocol`), integrity,
      file size, live file SHA256, and toolchain digest match 100%. NEVER mixes v1_pdq256 and v2_pdqx shards!
    - Honestly catalogs any unsealed legacy `.mp4` files under `isolated_validation_namespace/` as
      `UNVERIFIABLE_LEGACY_TEMP_MEDIA_NOT_REUSED` and NEVER forges completion records from them!
    """
    proto = validate_isolation_protocol(isolation_protocol)
    ckpt_orig_dir = output_dir / "checkpoints" / "orig"
    recovered: dict[str, dict[str, Any]] = {}
    reused_from_ckpt: list[str] = []
    rejected_ckpt: list[dict[str, str]] = []
    reused_from_shards: list[str] = []
    rejected_shards: list[dict[str, str]] = []

    rec_by_id = {str(r["clip_id"]): r for r in unique_orig_records}

    # 1. Recover verified sealed orig checkpoints
    for cid, rec in rec_by_id.items():
        view, err = _try_load_orig_checkpoint(
            ckpt_orig_dir, rec, toolchain_digest=toolchain_digest, isolation_protocol=proto
        )
        if view is not None:
            recovered[cid] = view
            reused_from_ckpt.append(cid)
        elif err and err != "missing":
            rejected_ckpt.append({"clip_id": cid, "reason": err})

    # 2. Recover verified overlapping clips from existing benchmark/campaign shards (strict protocol match!)
    shard_dir_checked: str | None = None
    shard_clips_available = 0
    expected_shard_tc_digest = get_toolchain_digest_for_protocol(
        get_media_toolchain_versions(isolation_protocol=proto),
        isolation_protocol=proto,
        backend_mode="numpy_locked",
    )
    if reuse_shard_dir is not None and reuse_shard_dir.exists() and reuse_shard_dir.is_dir():
        shard_dir_checked = str(reuse_shard_dir.resolve())
        try:
            loaded = load_fingerprint_shards(reuse_shard_dir, expected_isolation_protocol=proto)
            shard_clips_available = len(loaded.get("clips", []))
            shard_map: dict[str, tuple[int, dict[str, Any]]] = {
                str(cm["clip_id"]): (idx, cm) for idx, cm in enumerate(loaded.get("clips", []))
            }
            for cid, rec in rec_by_id.items():
                if cid in recovered or cid not in shard_map:
                    continue
                s_idx, cm = shard_map[cid]
                if cm.get("decode_status") != "OK":
                    rejected_shards.append({"clip_id": cid, "reason": f"decode_status={cm.get('decode_status')}"})
                    continue
                if cm.get("toolchain_digest") != expected_shard_tc_digest:
                    rejected_shards.append({"clip_id": cid, "reason": "toolchain_digest_mismatch"})
                    continue
                if cm.get("pdq_backend_mode", "numpy_locked") != "numpy_locked":
                    rejected_shards.append({"clip_id": cid, "reason": f"pdq_backend_mode_mismatch:{cm.get('pdq_backend_mode')}"})
                    continue
                src_p = Path(str(rec["file_path"]))
                if not src_p.exists():
                    rejected_shards.append({"clip_id": cid, "reason": "source_file_missing"})
                    continue
                cur_size = int(src_p.stat().st_size)
                if cur_size != int(cm.get("file_size_bytes", -1)):
                    rejected_shards.append({"clip_id": cid, "reason": "file_size_changed"})
                    continue
                if not cm.get("file_sha256") or sha256_file(src_p) != cm["file_sha256"]:
                    rejected_shards.append({"clip_id": cid, "reason": "file_sha256_mismatch"})
                    continue
                s, e = int(loaded["clip_offsets"][s_idx]), int(loaded["clip_offsets"][s_idx + 1])
                if (e - s) != int(cm.get("n_valid_frames", -1)):
                    rejected_shards.append({"clip_id": cid, "reason": "frame_count_mismatch"})
                    continue
                pts_slice = np.asarray(loaded["pts"][s:e], dtype=np.float32).copy()
                orig_slice = np.asarray(loaded["orig_hashes"][s:e], dtype=np.uint8).reshape(-1, 32).copy()
                mir_slice = np.asarray(loaded["mirror_hashes"][s:e], dtype=np.uint8).reshape(-1, 32).copy()
                view: dict[str, Any] = {
                    "clip_id": cid,
                    "canonical_source_key": rec.get("canonical_source_key") or cm.get("canonical_source_key"),
                    "duration_sec": float(cm.get("duration_sec", rec.get("duration_sec", 0.0))),
                    "file_sha256": str(cm["file_sha256"]),
                    "fingerprint_status": str(cm.get("fingerprint_status", "UNCHECKED")),
                    "pts": pts_slice,
                    "orig_hashes": orig_slice,
                    "mirror_hashes": mir_slice,
                }
                if protocol_has_crop90_view(proto):
                    if loaded.get("crop90_orig_hashes") is None or loaded.get("crop90_mirror_hashes") is None:
                        rejected_shards.append({"clip_id": cid, "reason": "v21_crop90_missing_in_shard"})
                        continue
                    view["crop90_orig_hashes"] = np.asarray(
                        loaded["crop90_orig_hashes"][s:e], dtype=np.uint8
                    ).reshape(-1, 32).copy()
                    view["crop90_mirror_hashes"] = np.asarray(
                        loaded["crop90_mirror_hashes"][s:e], dtype=np.uint8
                    ).reshape(-1, 32).copy()
                recovered[cid] = view
                reused_from_shards.append(cid)
                _save_orig_checkpoint(
                    ckpt_orig_dir,
                    cid,
                    view,
                    file_size_bytes=cur_size,
                    toolchain_digest=toolchain_digest,
                    source_origin="reused_verified_campaign_shard",
                    isolation_protocol=proto,
                )
        except Exception as exc:
            rejected_shards.append({"clip_id": "*", "reason": f"shard_load_failed:{type(exc).__name__}:{exc}"})

    # 3. Inspect legacy unsealed temp media in isolated_validation_namespace (NEVER forge completion!)
    tmp_ns = output_dir / "isolated_validation_namespace"
    unverifiable_temp_files: list[dict[str, Any]] = []
    if tmp_ns.exists():
        for mp4_p in sorted(tmp_ns.rglob("*.mp4")):
            try:
                sz = int(mp4_p.stat().st_size)
            except OSError:
                sz = -1
            unverifiable_temp_files.append(
                {
                    "relative_path": str(mp4_p.relative_to(output_dir)),
                    "size_bytes": sz,
                    "disposition": "UNVERIFIABLE_LEGACY_TEMP_MEDIA_NOT_REUSED",
                }
            )
            if not keep_temp_videos:
                try:
                    mp4_p.unlink(missing_ok=True)
                except OSError:
                    pass

    audit = {
        "schema_version": "uarcap_v42_s3a_legacy_recovery_audit_v1",
        "generated_at_utc": utc_now_iso(),
        "policy": (
            "ONLY cryptographically verified artifacts (exact file_sha256, file_size_bytes, "
            "toolchain_digest, and checkpoint_sha256) are reused. Legacy uncheckpointed RAM state "
            "or unsealed temp .mp4 files are NEVER forged into completion records."
        ),
        "total_unique_orig_clips": len(rec_by_id),
        "reused_from_sealed_orig_checkpoints": len(reused_from_ckpt),
        "rejected_orig_checkpoints": rejected_ckpt,
        "reuse_shard_dir": shard_dir_checked,
        "shard_clips_available": shard_clips_available,
        "reused_from_verified_campaign_shards": len(reused_from_shards),
        "rejected_shard_records": rejected_shards,
        "unverifiable_legacy_temp_media_count": len(unverifiable_temp_files),
        "unverifiable_legacy_temp_media": unverifiable_temp_files[:100],
        "prior_legacy_report_present": (output_dir / "PDQ_VALIDATION_REPORT.json").exists(),
    }
    atomic_write_json(output_dir / "S3A_LEGACY_RECOVERY_AUDIT.json", audit)
    return recovered, audit


# ---------------------------------------------------------------------------
# 8. Live Progress, Latency & Long-Tail Monitor
# ---------------------------------------------------------------------------

def _latency_summary(samples: Sequence[float]) -> dict[str, float | int]:
    if not samples:
        return {"count": 0, "mean_sec": 0.0, "p50_sec": 0.0, "p95_sec": 0.0, "p99_sec": 0.0, "max_sec": 0.0}
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_sec": round(float(np.mean(arr)), 4),
        "p50_sec": round(float(np.percentile(arr, 50)), 4),
        "p95_sec": round(float(np.percentile(arr, 95)), 4),
        "p99_sec": round(float(np.percentile(arr, 99)), 4),
        "max_sec": round(float(np.max(arr)), 4),
    }


def _fp_record_to_clip_view(rec: Mapping[str, Any]) -> dict[str, Any]:
    frames = rec.get("frames", [])
    proto = str(rec.get("isolation_protocol", ISOLATION_PROTOCOL_V1))
    has_c90 = protocol_has_crop90_view(proto) or (bool(frames) and "crop90_orig_bytes" in frames[0])
    if frames:
        orig = np.stack([np.asarray(f["orig_bytes"], dtype=np.uint8).reshape(32) for f in frames], axis=0)
        mir = np.stack([np.asarray(f["mirror_bytes"], dtype=np.uint8).reshape(32) for f in frames], axis=0)
        pts = np.asarray([float(f["pts"]) for f in frames], dtype=np.float32)
        if has_c90:
            c90_orig = np.stack(
                [np.asarray(f["crop90_orig_bytes"], dtype=np.uint8).reshape(32) for f in frames], axis=0
            )
            c90_mir = np.stack(
                [np.asarray(f["crop90_mirror_bytes"], dtype=np.uint8).reshape(32) for f in frames], axis=0
            )
        else:
            c90_orig = None
            c90_mir = None
    else:
        orig = np.zeros((0, 32), dtype=np.uint8)
        mir = np.zeros((0, 32), dtype=np.uint8)
        pts = np.zeros((0,), dtype=np.float32)
        c90_orig = np.zeros((0, 32), dtype=np.uint8) if has_c90 else None
        c90_mir = np.zeros((0, 32), dtype=np.uint8) if has_c90 else None
    out: dict[str, Any] = {
        "clip_id": str(rec["clip_id"]),
        "canonical_source_key": rec.get("canonical_source_key"),
        "duration_sec": float(rec.get("duration_sec", 0.0)),
        "file_sha256": rec.get("file_sha256"),
        "fingerprint_status": rec.get("fingerprint_status", "UNCHECKED"),
        "pts": pts,
        "orig_hashes": orig,
        "mirror_hashes": mir,
    }
    if has_c90:
        out["crop90_orig_hashes"] = c90_orig
        out["crop90_mirror_hashes"] = c90_mir
    return out


# ---------------------------------------------------------------------------
# 9. Full End-to-End Accelerated Resumable Automatic Scientific Validation
# ---------------------------------------------------------------------------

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
    workers: int = 1,
    max_wall_seconds: float | None = None,
    inherited_prior_wall_seconds: float = 0.0,
    prior_s3a_state_json: str | Path | None = None,
    reuse_shard_dir: str | Path | None = None,
    long_tail_warn_sec: float = 30.0,
    per_clip_timeout_sec: float = 180.0,
    progress_flush_interval_sec: float = 0.5,
    isolation_protocol: str = ISOLATION_PROTOCOL_V1,
    cohort_seed_prefix: str | None = None,
) -> dict[str, Any]:
    """Execute complete automatic scientific validation with frozen gates, Wilson 95% CIs,
    `1/2/4/8/16`-worker parallelism, atomic checkpoints, persistent CPU budget inheritance,
    and real-time queue/ETA/long-tail monitoring.

    Halt-on-failure: if ANY frozen gate fails, returns `status = "VALIDATION_FAILED_HOLD"`
    and `all_gates_passed = False`. NEVER auto-tunes thresholds or drops failing clips!
    If `max_wall_seconds` is reached mid-run, saves all completed atomic checkpoints & live
    progress and returns `status = "PAUSED_BUDGET_CAP"` without losing completed work.
    """
    proto = validate_isolation_protocol(isolation_protocol)
    default_seed_prefix = (
        "iso42-validation-v2-1|"
        if proto == ISOLATION_PROTOCOL_V2_1
        else ("iso42-validation-v2|" if proto == ISOLATION_PROTOCOL_V2 else "iso42-validation|")
    )
    eff_seed_prefix = str(cohort_seed_prefix) if cohort_seed_prefix is not None else default_seed_prefix
    n_workers = validate_s3a_workers(workers)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ns = out_dir / "isolated_validation_namespace"
    tmp_ns.mkdir(parents=True, exist_ok=True)
    ckpt_orig_dir = out_dir / "checkpoints" / "orig"
    ckpt_tf_dir = out_dir / "checkpoints" / "transforms"
    ckpt_phase_dir = out_dir / "checkpoints" / "phases"
    for d in (ckpt_orig_dir, ckpt_tf_dir, ckpt_phase_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Persistent S3a CPU budget ledger with audited inheritance of prior wall seconds (NEVER resets!)
    eff_inherited, inherit_audit = parse_prior_s3a_wall_seconds(
        prior_s3a_state_json=prior_s3a_state_json,
        explicit_inherit_wall_seconds=inherited_prior_wall_seconds,
    )
    s3a_budget = PersistentCPUBudget(
        out_dir / "cpu_budget_s3a_ledger.json",
        max_wall_seconds=max_wall_seconds,
        phase="s3a_scientific_validation",
        inherited_wall_seconds=eff_inherited,
        inherited_wall_source=inherit_audit.get("parsed_method") if eff_inherited > 0.0 else None,
    )

    tc = get_media_toolchain_versions(isolation_protocol=proto)
    tc_digest = get_toolchain_digest_for_protocol(tc, isolation_protocol=proto)
    session_t0 = time.perf_counter()

    cohorts = select_validation_cohorts(
        non_protected_donor_records,
        per_quartile=per_quartile,
        subclip_count=subclip_count,
        cohort_seed_prefix=eff_seed_prefix,
    )
    main_cohort = cohorts["main_200"]
    sub_cohort = cohorts["subclip_200"]
    main_ids_digest = sha256_json([c["clip_id"] for c in main_cohort])
    sub_ids_digest = sha256_json([c["clip_id"] for c in sub_cohort])
    cohort_digest = sha256_json(
        {
            "isolation_protocol": proto,
            "cohort_seed_prefix": eff_seed_prefix,
            "main_ids_digest": main_ids_digest,
            "sub_ids_digest": sub_ids_digest,
            "per_quartile": int(per_quartile),
            "subclip_count": int(subclip_count),
        }
    )

    # Deduplicated ordered list of original clips across main + subclip cohorts
    unique_orig_records: list[dict[str, Any]] = []
    seen_orig_cids: set[str] = set()
    for rec in list(main_cohort) + list(sub_cohort):
        cid = str(rec["clip_id"])
        if cid not in seen_orig_cids:
            seen_orig_cids.add(cid)
            unique_orig_records.append(rec)

    # Audit & recover cryptographically verified legacy shards / sealed checkpoints (strict protocol match!)
    shard_dir_path = Path(reuse_shard_dir) if reuse_shard_dir is not None else None
    orig_cache, recovery_audit = audit_and_recover_legacy_s3a_artifacts(
        output_dir=out_dir,
        unique_orig_records=unique_orig_records,
        toolchain_digest=tc_digest,
        reuse_shard_dir=shard_dir_path,
        keep_temp_videos=keep_temp_videos,
        isolation_protocol=proto,
    )

    # Live progress tracking state
    tf_list = list(transforms_to_run)
    tf_totals = {
        tf: len(sub_cohort if tf == POSITIVE_TRANSFORM_SUBCLIP else main_cohort)
        for tf in tf_list
    }
    total_tf_tasks = sum(tf_totals.values())
    tf_progress: dict[str, dict[str, Any]] = {
        tf: {
            "total": tf_totals[tf],
            "completed": 0,
            "reused_from_checkpoints": 0,
            "newly_computed": 0,
            "latencies": [],
        }
        for tf in tf_list
    }
    orig_latencies: list[float] = []
    all_new_tf_latencies: list[float] = []
    slowest_records: list[dict[str, Any]] = []
    long_tail_events: list[dict[str, Any]] = []
    inflight_tasks: dict[str, dict[str, Any]] = {}
    phases_done = {
        "orig": False,
        "transforms": False,
        "synth_true_neg": False,
        "real_alarm_proxy": False,
        "shuffled_order_stress": False,
    }
    orig_reused_total = len(orig_cache)
    orig_newly_computed = 0
    last_progress_flush = 0.0

    def _record_task_timing(
        phase_label: str,
        clip_id: str,
        total_sec: float,
        timings: Mapping[str, float] | None = None,
    ) -> None:
        entry = {
            "phase": phase_label,
            "clip_id": clip_id,
            "total_sec": round(float(total_sec), 4),
            "timings_sec": dict(timings or {}),
        }
        slowest_records.append(entry)
        slowest_records.sort(key=lambda x: -float(x["total_sec"]))
        if len(slowest_records) > 10:
            del slowest_records[10:]
        if float(total_sec) >= float(long_tail_warn_sec):
            long_tail_events.append({**entry, "recorded_at_utc": utc_now_iso()})

    def _flush_live_progress(current_phase: str, status: str = "RUNNING", *, force: bool = False) -> None:
        nonlocal last_progress_flush
        now = time.perf_counter()
        if not force and (now - last_progress_flush) < float(progress_flush_interval_sec):
            return
        last_progress_flush = now
        session_elapsed = max(1e-6, now - session_t0)
        done_tf = sum(v["completed"] for v in tf_progress.values())
        new_tf = sum(v["newly_computed"] for v in tf_progress.values())
        reused_tf = sum(v["reused_from_checkpoints"] for v in tf_progress.values())
        rem_orig = max(0, len(unique_orig_records) - len(orig_cache))
        rem_tf = max(0, total_tf_tasks - done_tf)

        # Realistic throughput & dynamic ETA from newly computed work (excludes instant checkpoint hits!)
        new_units_done = orig_newly_computed + new_tf
        rem_units = rem_orig + rem_tf
        tps = float(new_units_done) / session_elapsed if new_units_done > 0 else 0.0
        eta_sec = round(float(rem_units) / tps, 2) if (tps > 0.0 and rem_units > 0) else (0.0 if rem_units == 0 else None)

        now_mono = time.perf_counter()
        inflight_snap = [
            {
                "task_key": k,
                "phase": v["phase"],
                "clip_id": v["clip_id"],
                "elapsed_sec": round(now_mono - float(v["started_mono"]), 2),
            }
            for k, v in list(inflight_tasks.items())
        ]
        inflight_snap.sort(key=lambda x: -x["elapsed_sec"])

        per_tf_view = {
            tf: {
                "total": v["total"],
                "completed": v["completed"],
                "remaining": max(0, v["total"] - v["completed"]),
                "reused_from_checkpoints": v["reused_from_checkpoints"],
                "newly_computed": v["newly_computed"],
                "latency_sec": _latency_summary(v["latencies"]),
            }
            for tf, v in tf_progress.items()
        }

        prog = {
            "schema_version": "uarcap_v42_s3a_live_progress_v1",
            "isolation_protocol": proto,
            "cohort_seed_prefix": eff_seed_prefix,
            "updated_at_utc": utc_now_iso(),
            "status": status,
            "current_phase": current_phase,
            "workers": n_workers,
            "session_wall_seconds": round(session_elapsed, 3),
            "budget": {
                "authorized_wall_seconds": s3a_budget.authorized_wall_seconds,
                "inherited_prior_wall_seconds": round(eff_inherited, 4),
                "cumulative_wall_seconds": round(s3a_budget.elapsed_wall_seconds(), 4),
                "cumulative_cpu_seconds": round(s3a_budget.elapsed_cpu_seconds(), 4),
                "remaining_wall_seconds": (
                    round(s3a_budget.remaining_wall_seconds(), 4)
                    if s3a_budget.remaining_wall_seconds() is not None
                    else None
                ),
            },
            "orig_clips": {
                "total": len(unique_orig_records),
                "completed": len(orig_cache),
                "remaining": rem_orig,
                "reused_total": orig_reused_total,
                "reused_from_shards": recovery_audit["reused_from_verified_campaign_shards"],
                "reused_from_checkpoints": recovery_audit["reused_from_sealed_orig_checkpoints"],
                "newly_computed": orig_newly_computed,
                "latency_sec": _latency_summary(orig_latencies),
            },
            "transforms": {
                "total_tasks": total_tf_tasks,
                "completed_tasks": done_tf,
                "remaining_tasks": rem_tf,
                "reused_from_checkpoints": reused_tf,
                "newly_computed": new_tf,
                "latency_sec": _latency_summary(all_new_tf_latencies),
                "per_transform": per_tf_view,
            },
            "phases_done": dict(phases_done),
            "throughput_new_tasks_per_sec": round(tps, 4),
            "dynamic_eta_seconds": eta_sec,
            "slowest_top10_tasks": list(slowest_records),
            "long_tail_warn_threshold_sec": float(long_tail_warn_sec),
            "long_tail_event_count": len(long_tail_events),
            "long_tail_events_recent": long_tail_events[-20:],
            "inflight_count": len(inflight_snap),
            "inflight_tasks": inflight_snap[:32],
        }
        atomic_write_json(out_dir / "S3A_LIVE_PROGRESS.json", prog)

    def _make_paused_return(phase: str, reason: str) -> dict[str, Any]:
        s3a_budget.record_pause(reason, cursor={"phase": phase, "phases_done": dict(phases_done)})
        _flush_live_progress(phase, status="PAUSED_BUDGET_CAP", force=True)
        return {
            "schema_version": "uarcap_v42_pdq_scientific_validation_v2",
            "isolation_protocol": proto,
            "cohort_seed_prefix": eff_seed_prefix,
            "generated_at_utc": utc_now_iso(),
            "status": "PAUSED_BUDGET_CAP",
            "all_gates_passed": False,
            "failed_gates": [f"BUDGET_CAP_PAUSED:{phase}"],
            "pause_reason": reason,
            "resumable": True,
            "workers": n_workers,
            "budget_snapshot": s3a_budget.snapshot(),
            "inherit_audit": inherit_audit,
            "legacy_recovery_audit_path": str((out_dir / "S3A_LEGACY_RECOVERY_AUDIT.json").resolve()),
            "live_progress_path": str((out_dir / "S3A_LIVE_PROGRESS.json").resolve()),
        }

    # =========================================================================
    # PHASE A: Original Cohort Clip Fingerprints (400 clips, shard + ckpt reuse)
    # =========================================================================
    _flush_live_progress("orig_fingerprints", status="RUNNING", force=True)
    missing_orig = [r for r in unique_orig_records if str(r["clip_id"]) not in orig_cache]

    try:
        if missing_orig:
            s3a_budget.check_budget(stage="orig_fingerprints_start")
            if n_workers == 1 or len(missing_orig) == 1:
                for rec in missing_orig:
                    s3a_budget.check_budget(stage="orig_fingerprint_clip")
                    cid = str(rec["clip_id"])
                    step_to = s3a_budget.step_timeout_seconds(per_clip_timeout_sec)
                    t_key = f"orig::{cid}"
                    inflight_tasks[t_key] = {"phase": "orig", "clip_id": cid, "started_mono": time.perf_counter()}
                    res = _s3a_orig_worker_task(
                        (
                            cid,
                            str(rec["file_path"]),
                            rec.get("raw_source_key") or rec.get("canonical_source_key"),
                            tc_digest,
                            step_to,
                            proto,
                        )
                    )
                    inflight_tasks.pop(t_key, None)
                    view = res["view"]
                    view["canonical_source_key"] = rec.get("canonical_source_key") or view.get("canonical_source_key")
                    orig_cache[cid] = view
                    orig_newly_computed += 1
                    orig_latencies.append(float(res["wall_sec"]))
                    s3a_budget.add_worker_cpu_seconds(float(res["cpu_sec"]))
                    _record_task_timing("orig", cid, float(res["wall_sec"]))
                    _save_orig_checkpoint(
                        ckpt_orig_dir,
                        cid,
                        view,
                        file_size_bytes=int(res["file_size_bytes"]),
                        toolchain_digest=tc_digest,
                        source_origin="computed_s3a",
                        isolation_protocol=proto,
                    )
                    _flush_live_progress("orig_fingerprints")
            else:
                ctx = multiprocessing.get_context("spawn")
                rec_lookup = {str(r["clip_id"]): r for r in missing_orig}
                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    mp_context=ctx,
                    initializer=_s3a_generic_worker_init,
                ) as ex:
                    pending_iter = iter(missing_orig)
                    futs: dict[Any, str] = {}

                    def _submit_next_orig() -> bool:
                        try:
                            rec = next(pending_iter)
                        except StopIteration:
                            return False
                        step_to = s3a_budget.step_timeout_seconds(per_clip_timeout_sec)
                        cid = str(rec["clip_id"])
                        t_key = f"orig::{cid}"
                        inflight_tasks[t_key] = {"phase": "orig", "clip_id": cid, "started_mono": time.perf_counter()}
                        fut = ex.submit(
                            _s3a_orig_worker_task,
                            (
                                cid,
                                str(rec["file_path"]),
                                rec.get("raw_source_key") or rec.get("canonical_source_key"),
                                tc_digest,
                                step_to,
                                proto,
                            ),
                        )
                        futs[fut] = cid
                        return True

                    for _ in range(min(n_workers * 2, len(missing_orig))):
                        if not _submit_next_orig():
                            break

                    while futs:
                        done_fut = next(as_completed(futs))
                        cid = futs.pop(done_fut)
                        inflight_tasks.pop(f"orig::{cid}", None)
                        res = done_fut.result()
                        rec = rec_lookup[cid]
                        view = res["view"]
                        view["canonical_source_key"] = rec.get("canonical_source_key") or view.get("canonical_source_key")
                        orig_cache[cid] = view
                        orig_newly_computed += 1
                        orig_latencies.append(float(res["wall_sec"]))
                        s3a_budget.add_worker_cpu_seconds(float(res["cpu_sec"]))
                        _record_task_timing("orig", cid, float(res["wall_sec"]))
                        _save_orig_checkpoint(
                            ckpt_orig_dir,
                            cid,
                            view,
                            file_size_bytes=int(res["file_size_bytes"]),
                            toolchain_digest=tc_digest,
                            source_origin="computed_s3a",
                            isolation_protocol=proto,
                        )
                        _flush_live_progress("orig_fingerprints")
                        if s3a_budget.remaining_wall_seconds() is None or s3a_budget.remaining_wall_seconds() > 0.0:
                            _submit_next_orig()
                        else:
                            for f in list(futs.keys()):
                                f.cancel()
                            s3a_budget.check_budget(stage="orig_fingerprints_mp")
    except CPUBudgetExceededError as exc:
        return _make_paused_return("orig_fingerprints", str(exc))

    phases_done["orig"] = True
    s3a_budget.record_stage_event(
        "s3a_orig_fingerprints_done",
        {
            "total": len(unique_orig_records),
            "reused": orig_reused_total,
            "newly_computed": orig_newly_computed,
        },
    )

    # Build Wide, Narrow (and Auxiliary Crop90 for v2_1_pdqx) MIH indices over all valid original clips
    all_orig_views = [orig_cache[str(r["clip_id"])] for r in unique_orig_records]
    cid_to_idx = {c["clip_id"]: idx for idx, c in enumerate(all_orig_views)}
    has_c90 = protocol_has_crop90_view(proto)
    frame_chunks = []
    c90_chunks = []
    f2c_chunks = []
    for idx, c in enumerate(all_orig_views):
        if c["fingerprint_status"] == "OK" and c["orig_hashes"].shape[0] > 0:
            frame_chunks.append(c["orig_hashes"])
            if has_c90:
                c90_chunks.append(c["crop90_orig_hashes"])
            f2c_chunks.append(np.full(c["orig_hashes"].shape[0], idx, dtype=np.int32))
    db_orig = np.concatenate(frame_chunks, axis=0) if frame_chunks else np.zeros((0, 32), dtype=np.uint8)
    db_f2c = np.concatenate(f2c_chunks, axis=0) if f2c_chunks else np.zeros((0,), dtype=np.int32)
    db_crop90 = (
        (np.concatenate(c90_chunks, axis=0) if c90_chunks else np.zeros((0, 32), dtype=np.uint8))
        if has_c90
        else None
    )
    db_index_digest = _db_arrays_digest(db_orig, db_f2c, db_crop90)
    orig_view_digests = {c["clip_id"]: _clip_view_digest(c) for c in all_orig_views}
    all_orig_views_digest = sha256_json([orig_view_digests[c["clip_id"]] for c in all_orig_views])

    # =========================================================================
    # PHASE B: 8 Positive Transforms (Per-(tf, clip) Atomic Checkpoints + MP)
    # =========================================================================
    tf_results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    pending_tf_jobs: list[tuple[str, dict[str, Any]]] = []

    for tf_name in tf_list:
        cohort = sub_cohort if tf_name == POSITIVE_TRANSFORM_SUBCLIP else main_cohort
        tf_dir = ckpt_tf_dir / tf_name
        tf_dir.mkdir(parents=True, exist_ok=True)
        for rec in cohort:
            cid = str(rec["clip_id"])
            ckpt_p = tf_dir / f"{_safe_ckpt_stem(cid)}.json"
            data, err = _verify_checkpoint_seal(ckpt_p)
            if (
                data is not None
                and data.get("transform_name") == tf_name
                and data.get("clip_id") == cid
                and str(data.get("isolation_protocol", ISOLATION_PROTOCOL_V1)) == proto
                and data.get("cohort_digest") == cohort_digest
                and data.get("toolchain_digest") == tc_digest
                and data.get("orig_view_digest") == orig_view_digests[cid]
                and data.get("db_index_digest") == db_index_digest
            ):
                tf_results_by_key[(tf_name, cid)] = data
                tf_progress[tf_name]["completed"] += 1
                tf_progress[tf_name]["reused_from_checkpoints"] += 1
            else:
                pending_tf_jobs.append((tf_name, rec))

    _flush_live_progress("positive_transforms", status="RUNNING", force=True)

    def _seal_and_store_tf_result(tf_name: str, cid: str, res: Mapping[str, Any]) -> None:
        tf_dir = ckpt_tf_dir / tf_name
        tf_dir.mkdir(parents=True, exist_ok=True)
        sealed = _seal_checkpoint(
            {
                "schema_version": "uarcap_v42_s3a_transform_ckpt_v1",
                "contract_version": S3A_CHECKPOINT_CONTRACT_VERSION,
                "isolation_protocol": proto,
                "generated_at_utc": utc_now_iso(),
                "transform_name": tf_name,
                "clip_id": cid,
                "cohort_digest": cohort_digest,
                "toolchain_digest": tc_digest,
                "orig_file_sha256": orig_cache[cid].get("file_sha256"),
                "orig_view_digest": orig_view_digests[cid],
                "db_index_digest": db_index_digest,
                "failed_or_unchecked": bool(res["failed_or_unchecked"]),
                "error_stage": res.get("error_stage"),
                "byte_exact_hit": bool(res["byte_exact_hit"]),
                "in_wide": bool(res["in_wide"]),
                "in_narrow": bool(res["in_narrow"]),
                "in_wide_primary": bool(res.get("in_wide_primary", res["in_wide"])),
                "in_narrow_primary": bool(res.get("in_narrow_primary", res["in_narrow"])),
                "in_aux_crop90": bool(res.get("in_aux_crop90", False)),
                "matched_view": res.get("matched_view"),
                "aux_fallback_triggered": bool(res.get("aux_fallback_triggered", False)),
                "verdict": str(res["verdict"]),
                "rule_triggered": res.get("rule_triggered"),
                "n_matches": int(res.get("n_matches", 0)),
                "total_hamming": int(res.get("total_hamming", 0)),
                "tf_fingerprint_status": str(res.get("tf_fingerprint_status", "UNCHECKED")),
                "timings_sec": dict(res.get("timings_sec", {})),
            }
        )
        atomic_write_json(tf_dir / f"{_safe_ckpt_stem(cid)}.json", sealed)
        tf_results_by_key[(tf_name, cid)] = sealed
        tf_progress[tf_name]["completed"] += 1
        tf_progress[tf_name]["newly_computed"] += 1
        tot_s = float(res.get("timings_sec", {}).get("total_sec", 0.0))
        tf_progress[tf_name]["latencies"].append(tot_s)
        all_new_tf_latencies.append(tot_s)
        s3a_budget.add_worker_cpu_seconds(float(res.get("worker_cpu_sec", 0.0)))
        _record_task_timing(tf_name, cid, tot_s, res.get("timings_sec"))

    try:
        if pending_tf_jobs:
            s3a_budget.check_budget(stage="positive_transforms_start")
            if n_workers == 1 or len(pending_tf_jobs) == 1:
                wide_idx = build_wide_mih_index_for_protocol(db_orig, db_f2c, isolation_protocol=proto)
                narrow_idx = build_narrow_mih_index_for_protocol(db_orig, db_f2c, isolation_protocol=proto)
                aux_c90_idx = (
                    build_aux_crop90_mih_index_for_protocol(db_crop90, db_f2c, isolation_protocol=proto)
                    if (has_c90 and db_crop90 is not None)
                    else None
                )
                aux_full_idx = (
                    build_aux_crop90_mih_index_for_protocol(db_orig, db_f2c, isolation_protocol=proto)
                    if has_c90
                    else None
                )
                for tf_name, rec in pending_tf_jobs:
                    s3a_budget.check_budget(stage=f"transform:{tf_name}")
                    cid = str(rec["clip_id"])
                    step_to = s3a_budget.step_timeout_seconds(per_clip_timeout_sec)
                    t_key = f"{tf_name}::{cid}"
                    inflight_tasks[t_key] = {"phase": tf_name, "clip_id": cid, "started_mono": time.perf_counter()}
                    dst_path = tmp_ns / tf_name / f"{_safe_ckpt_stem(cid)}_{tf_name}.mp4"
                    res = _execute_single_transform_unit(
                        tf_name=tf_name,
                        cid=cid,
                        src_path=str(rec["file_path"]),
                        duration_sec=rec.get("duration_sec"),
                        orig_view=orig_cache[cid],
                        target_idx=cid_to_idx[cid],
                        dst_path_str=str(dst_path),
                        keep_temp_videos=keep_temp_videos,
                        wide_idx=wide_idx,
                        narrow_idx=narrow_idx,
                        tc_digest=tc_digest,
                        step_timeout_sec=step_to,
                        isolation_protocol=proto,
                        aux_c90_idx=aux_c90_idx,
                        aux_full_idx=aux_full_idx,
                    )
                    inflight_tasks.pop(t_key, None)
                    _seal_and_store_tf_result(tf_name, cid, res)
                    _flush_live_progress(f"transform:{tf_name}")
            else:
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    mp_context=ctx,
                    initializer=_s3a_tf_worker_init,
                    initargs=(db_orig, db_f2c, proto, db_crop90),
                ) as ex:
                    pending_iter = iter(pending_tf_jobs)
                    futs_tf: dict[Any, tuple[str, str]] = {}

                    def _submit_next_tf() -> bool:
                        try:
                            tf_name, rec = next(pending_iter)
                        except StopIteration:
                            return False
                        step_to = s3a_budget.step_timeout_seconds(per_clip_timeout_sec)
                        cid = str(rec["clip_id"])
                        t_key = f"{tf_name}::{cid}"
                        inflight_tasks[t_key] = {"phase": tf_name, "clip_id": cid, "started_mono": time.perf_counter()}
                        dst_path = tmp_ns / tf_name / f"{_safe_ckpt_stem(cid)}_{tf_name}.mp4"
                        fut = ex.submit(
                            _s3a_tf_worker_task,
                            (
                                tf_name,
                                cid,
                                str(rec["file_path"]),
                                rec.get("duration_sec"),
                                orig_cache[cid],
                                cid_to_idx[cid],
                                str(dst_path),
                                bool(keep_temp_videos),
                                tc_digest,
                                step_to,
                                proto,
                            ),
                        )
                        futs_tf[fut] = (tf_name, cid)
                        return True

                    # Bounded in-flight queue (2x workers) prevents RAM growth and stops cleanly on budget cap!
                    for _ in range(min(n_workers * 2, len(pending_tf_jobs))):
                        if not _submit_next_tf():
                            break

                    while futs_tf:
                        done_fut = next(as_completed(futs_tf))
                        tf_name, cid = futs_tf.pop(done_fut)
                        inflight_tasks.pop(f"{tf_name}::{cid}", None)
                        res = done_fut.result()
                        _seal_and_store_tf_result(tf_name, cid, res)
                        _flush_live_progress(f"transform:{tf_name}")
                        if s3a_budget.remaining_wall_seconds() is None or s3a_budget.remaining_wall_seconds() > 0.0:
                            _submit_next_tf()
                        else:
                            for f in list(futs_tf.keys()):
                                f.cancel()
                            s3a_budget.check_budget(stage=f"transform_mp:{tf_name}")
    except CPUBudgetExceededError as exc:
        return _make_paused_return("positive_transforms", str(exc))

    phases_done["transforms"] = True

    # Aggregate deterministic transform reports in exact frozen cohort order
    transform_reports: dict[str, Any] = {}
    failed_gates: list[str] = []

    for tf_name in tf_list:
        cohort = sub_cohort if tf_name == POSITIVE_TRANSFORM_SUBCLIP else main_cohort
        denom = len(cohort)
        w_idx_hits = w_strong = w_suspect = w_miss = w_fail = 0
        n_idx_hits = n_strong = n_suspect = n_miss = n_fail = 0
        aux_fallback_count = 0
        aux_rescued_count = 0
        byte_exact_hits = 0

        for rec in cohort:
            cid = str(rec["clip_id"])
            tr = tf_results_by_key[(tf_name, cid)]
            if tf_name == "byte_copy" and bool(tr.get("byte_exact_hit")):
                byte_exact_hits += 1
            if bool(tr.get("failed_or_unchecked")):
                w_fail += 1
                n_fail += 1
                continue
            in_w = bool(tr.get("in_wide"))
            in_n = bool(tr.get("in_narrow"))
            verdict = str(tr.get("verdict", "NO_MATCH"))
            if bool(tr.get("aux_fallback_triggered")):
                aux_fallback_count += 1
                if verdict in {"STRONG", "SUSPECT"}:
                    aux_rescued_count += 1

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
            "aux_crop90_fallback_triggered": aux_fallback_count,
            "aux_crop90_rescued_total": aux_rescued_count,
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

    # =========================================================================
    # PHASE C: Procedural True Negatives (10,000 pairs, Atomic Checkpoint)
    # =========================================================================
    try:
        synth_ckpt_p = ckpt_phase_dir / "synth_true_neg.json"
        synth_ck, _ = _verify_checkpoint_seal(synth_ckpt_p)
        if (
            synth_ck is not None
            and str(synth_ck.get("isolation_protocol", ISOLATION_PROTOCOL_V1)) == proto
            and synth_ck.get("toolchain_digest") == tc_digest
            and int(synth_ck.get("n_pairs", -1)) == int(n_synth_neg_pairs)
            and int(synth_ck.get("seed", -1)) == VALIDATION_SEED
        ):
            synth_neg = dict(synth_ck["result"])
        else:
            s3a_budget.check_budget(stage="synth_true_neg")
            _flush_live_progress("synth_true_neg", status="RUNNING", force=True)
            synth_neg = evaluate_procedural_true_negatives(
                n_pairs=n_synth_neg_pairs,
                seed=VALIDATION_SEED,
                workers=n_workers,
                isolation_protocol=proto,
            )
            atomic_write_json(
                synth_ckpt_p,
                _seal_checkpoint(
                    {
                        "schema_version": "uarcap_v42_s3a_phase_ckpt_v1",
                        "contract_version": S3A_CHECKPOINT_CONTRACT_VERSION,
                        "isolation_protocol": proto,
                        "phase": "synth_true_neg",
                        "toolchain_digest": tc_digest,
                        "n_pairs": int(n_synth_neg_pairs),
                        "seed": VALIDATION_SEED,
                        "result": synth_neg,
                    }
                ),
            )
        phases_done["synth_true_neg"] = True
        if not synth_neg["wide_path"]["gate_pass"]:
            failed_gates.append("synthetic_true_neg_wide")
        if not synth_neg["narrow_path"]["gate_pass"]:
            failed_gates.append("synthetic_true_neg_narrow")

        # =====================================================================
        # PHASE D: Cross-Source Real-Video Alarm Proxy (10,000 pairs, Atomic Ckpt)
        # =====================================================================
        alarm_ckpt_p = ckpt_phase_dir / "real_alarm_proxy.json"
        alarm_ck, _ = _verify_checkpoint_seal(alarm_ckpt_p)
        if (
            alarm_ck is not None
            and str(alarm_ck.get("isolation_protocol", ISOLATION_PROTOCOL_V1)) == proto
            and alarm_ck.get("toolchain_digest") == tc_digest
            and alarm_ck.get("all_orig_views_digest") == all_orig_views_digest
            and int(alarm_ck.get("n_pairs", -1)) == int(n_real_alarm_pairs)
            and int(alarm_ck.get("seed", -1)) == VALIDATION_SEED
        ):
            alarm_proxy = dict(alarm_ck["result"])
        else:
            s3a_budget.check_budget(stage="real_alarm_proxy")
            _flush_live_progress("real_alarm_proxy", status="RUNNING", force=True)
            alarm_proxy = evaluate_cross_source_alarm_proxy(
                all_orig_views,
                n_pairs=n_real_alarm_pairs,
                seed=VALIDATION_SEED,
                workers=n_workers,
                isolation_protocol=proto,
            )
            atomic_write_json(
                alarm_ckpt_p,
                _seal_checkpoint(
                    {
                        "schema_version": "uarcap_v42_s3a_phase_ckpt_v1",
                        "contract_version": S3A_CHECKPOINT_CONTRACT_VERSION,
                        "isolation_protocol": proto,
                        "phase": "real_alarm_proxy",
                        "toolchain_digest": tc_digest,
                        "all_orig_views_digest": all_orig_views_digest,
                        "n_pairs": int(n_real_alarm_pairs),
                        "seed": VALIDATION_SEED,
                        "result": alarm_proxy,
                    }
                ),
            )
        phases_done["real_alarm_proxy"] = True

        # =====================================================================
        # PHASE E: Shuffled-Frame Order Stress Test (Atomic Checkpoint)
        # =====================================================================
        shuf_ckpt_p = ckpt_phase_dir / "shuffled_order_stress.json"
        shuf_ck, _ = _verify_checkpoint_seal(shuf_ckpt_p)
        if (
            shuf_ck is not None
            and str(shuf_ck.get("isolation_protocol", ISOLATION_PROTOCOL_V1)) == proto
            and shuf_ck.get("toolchain_digest") == tc_digest
            and shuf_ck.get("all_orig_views_digest") == all_orig_views_digest
            and int(shuf_ck.get("seed", -1)) == VALIDATION_SEED
        ):
            order_stress = dict(shuf_ck["result"])
        else:
            s3a_budget.check_budget(stage="shuffled_order_stress")
            _flush_live_progress("shuffled_order_stress", status="RUNNING", force=True)
            order_stress = evaluate_shuffled_frame_order_stress_test(
                all_orig_views,
                seed=VALIDATION_SEED,
                workers=n_workers,
            )
            atomic_write_json(
                shuf_ckpt_p,
                _seal_checkpoint(
                    {
                        "schema_version": "uarcap_v42_s3a_phase_ckpt_v1",
                        "contract_version": S3A_CHECKPOINT_CONTRACT_VERSION,
                        "isolation_protocol": proto,
                        "phase": "shuffled_order_stress",
                        "toolchain_digest": tc_digest,
                        "all_orig_views_digest": all_orig_views_digest,
                        "seed": VALIDATION_SEED,
                        "result": order_stress,
                    }
                ),
            )
        phases_done["shuffled_order_stress"] = True
    except CPUBudgetExceededError as exc:
        return _make_paused_return("post_transform_phases", str(exc))

    all_passed = len(failed_gates) == 0
    final_status = "VALIDATION_PASS" if all_passed else "VALIDATION_FAILED_HOLD"
    s3a_budget.record_stage_event("s3a_validation_complete", {"status": final_status, "workers": n_workers, "isolation_protocol": proto})
    _flush_live_progress("complete", status=final_status, force=True)

    report = {
        "schema_version": "uarcap_v42_pdq_scientific_validation_v2",
        "isolation_protocol": proto,
        "cohort_seed_prefix": eff_seed_prefix,
        "generated_at_utc": utc_now_iso(),
        "status": final_status,
        "all_gates_passed": all_passed,
        "failed_gates": failed_gates,
        "threshold_note": "All validation thresholds are pre-specified admission gates from Codex addendum 9d583c91 (unchanged in Protocol Addendum v2), NOT a corpus-wide false-negative guarantee. No threshold auto-tuning or sample filtering is permitted.",
        "toolchain": tc,
        "toolchain_digest": tc_digest,
        "cohorts": {
            "cohort_seed_prefix": eff_seed_prefix,
            "main_count": len(main_cohort),
            "subclip_count": len(sub_cohort),
            "quartile_boundaries": cohorts["quartile_boundaries"],
            "main_clip_ids_digest": main_ids_digest,
            "subclip_clip_ids_digest": sub_ids_digest,
        },
        "positive_transforms": transform_reports,
        "synthetic_true_negatives": synth_neg,
        "real_cross_source_alarm_proxy": alarm_proxy,
        "shuffled_frame_order_stress_test": order_stress,
        "execution_telemetry": {
            "workers": n_workers,
            "per_worker_decode_threads": 1,
            "session_wall_seconds": round(time.perf_counter() - session_t0, 4),
            "budget_snapshot": s3a_budget.snapshot(),
            "inherit_audit": inherit_audit,
            "legacy_recovery_summary": {
                "reused_orig_from_checkpoints": recovery_audit["reused_from_sealed_orig_checkpoints"],
                "reused_orig_from_shards": recovery_audit["reused_from_verified_campaign_shards"],
                "unverifiable_legacy_temp_media_count": recovery_audit["unverifiable_legacy_temp_media_count"],
                "reused_transforms_from_checkpoints": sum(v["reused_from_checkpoints"] for v in tf_progress.values()),
                "newly_computed_transforms": sum(v["newly_computed"] for v in tf_progress.values()),
            },
            "latency_summary_new_transforms_sec": _latency_summary(all_new_tf_latencies),
            "slowest_top10_tasks": list(slowest_records),
            "long_tail_event_count": len(long_tail_events),
        },
    }
    atomic_write_json(out_dir / "PDQ_VALIDATION_REPORT.json", report)
    return report


def verify_validation_report_strict(
    report: Mapping[str, Any],
    *,
    require_full_protocol_scale: bool = True,
    expected_toolchain_digest: str | None = None,
    expected_isolation_protocol: str | None = None,
) -> dict[str, Any]:
    """D04 strict independent re-verification of a PDQ/PDQ-X scientific validation report.

    Re-checks every single Codex gate & denominator (200/200, >=190/200 wide, >=180/200 narrow,
    <=1/10000 strong neg, <=10/10000 isolated neg, 10000 alarm proxy, shuffled stress >0,
    isolation_protocol, toolchain digest). Refuses any shrunk/partial validation when
    `require_full_protocol_scale=True`!
    """
    violations: list[str] = []
    if report.get("status") != "VALIDATION_PASS" or not bool(report.get("all_gates_passed")):
        violations.append(f"REPORT_STATUS_NOT_PASS:{report.get('status')}")
    if report.get("failed_gates"):
        violations.append(f"REPORT_HAS_FAILED_GATES:{report.get('failed_gates')}")

    if expected_isolation_protocol is not None:
        exp_p = validate_isolation_protocol(expected_isolation_protocol)
        rep_p = str(report.get("isolation_protocol", ISOLATION_PROTOCOL_V1))
        if rep_p != exp_p:
            violations.append(f"ISOLATION_PROTOCOL_MISMATCH:{rep_p}!={exp_p}")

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
