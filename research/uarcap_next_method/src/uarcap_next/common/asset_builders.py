"""Real Missing-Asset Builders for Q-Former Per-Frame Cache & Top-20 Retrieval Pools (P1-6).

Prevents overnight runs from crashing or blocking solely because training-split per-frame
EVCap Q-Former caches (`[16, 32, 768]`) or Top-20 training retrieval pools have not yet
been pre-materialized on disk:

1. `ensure_frame_qformer_cache(...)`:
   - Reuses existing verified `.npy` files with exact shape `(16, 32, 768)` (NEVER accepts
     pooled `[N, D]` X-CLIP features as Q-Former temporal features!).
   - Builds missing videos from real 16-frame TSV (Base64 frames) or decoded frames folder
     via frozen `visual_encoder + ln_vision + Qformer.bert` BEFORE `video_frame_position_embedding`.
   - Crash-safe sample-level checkpoint resume (`qformer_build_progress.jsonl`) + budget guard.

2. `ensure_train_retrieval_top20_pools(...)`:
   - Reuses existing Top-20 JSON pools when complete for required query IDs.
   - Builds missing query Top-20 entries from certified normalized video/text embedding
     matrices (dot-product top-K with strict source-cluster exclusion), without expanding
     full-database experiments.
"""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .atomic_io import append_jsonl_fsync, atomic_write_json, load_json, utc_now_iso
from .source_isolation import filter_retrieval_candidates_by_source

EXPECTED_QFORMER_SHAPE = (16, 32, 768)


def validate_qformer_cache_file(path: Path, *, expected_shape: tuple[int, ...] = EXPECTED_QFORMER_SHAPE) -> bool:
    """Verify a cached `.npy` file exists and has exact temporal Q-Former shape (never 1D/2D pooled)."""
    if not path.is_file():
        return False
    try:
        arr = np.load(path, mmap_mode="r")
        if arr.ndim < 3:
            return False  # Explicitly reject [D] or [N, D] global pooled features!
        if expected_shape and tuple(arr.shape) != tuple(expected_shape):
            return False
        return True
    except Exception:
        return False


def decode_16frame_tsv_row_to_tensor(tsv_row: str) -> Any:
    """Decode one 18-column visual TSV row (`vid`, `meta`, 16 Base64 images) -> `[16, 3, 224, 224]`."""
    import torch  # type: ignore
    from PIL import Image  # type: ignore

    parts = tsv_row.rstrip("\r\n").split("\t")
    if len(parts) < 18:
        raise ValueError(f"Short visual TSV row ({len(parts)} cols < 18); refusing silent single-frame fallback (S01).")
    b64_frames = parts[2:18]
    # On-site preprocessing fix: match production EVCap vision_language_tsv.py transform
    # (Resize shortest side 224 with nearest, CenterCrop 224x224, ImageNet mean/std) instead
    # of squashing aspect ratio and applying CLIP mean/std.
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    tensors = []
    for f_idx, b64 in enumerate(b64_frames):
        if not b64 or not b64.strip():
            raise ValueError(f"Empty frame field at frame {f_idx} for {parts[0]}.")
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = img.size
        if min(w, h) != 224:
            if w < h:
                img = img.resize((224, max(224, int(round(h * 224 / w)))), Image.NEAREST)
            else:
                img = img.resize((max(224, int(round(w * 224 / h))), 224), Image.NEAREST)
            w, h = img.size
        x1 = int(round((w - 224) / 2.0))
        y1 = int(round((h - 224) / 2.0))
        img = img.crop((x1, y1, x1 + 224, y1 + 224))
        arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - mean) / std
        tensors.append(arr)
    return torch.from_numpy(np.stack(tensors, axis=0))


def build_tsv_byte_offset_index(tsv_path: Path, target_ids: set[str]) -> dict[str, int]:
    """Single-pass streaming index locating byte offsets of `target_ids` in a large visual TSV."""
    offsets: dict[str, int] = {}
    with tsv_path.open("rb") as fh:
        while True:
            pos = fh.tell()
            line = fh.readline()
            if not line:
                break
            tab = line.find(b"\t")
            if tab > 0:
                vid = line[:tab].decode("utf-8", errors="ignore").strip()
                # On-site format fix: real MSR-VTT TSV rows store full relative paths
                # (datasets/MSRVTT-v2/videos/video0.mp4) while split manifests use bare
                # video ids (video0).  Match either exact id or basename stem.
                stem = Path(vid).name
                if stem.lower().endswith(".mp4"):
                    stem = stem[:-4]
                for key in (vid, stem):
                    if key in target_ids and key not in offsets:
                        offsets[key] = pos
                if len(offsets) == len(target_ids):
                    break
    return offsets


def ensure_frame_qformer_cache(
    video_ids: Sequence[str],
    cache_dir: str | Path,
    *,
    extract_fn: Callable[[str], np.ndarray] | None = None,
    visual_tsv_path: str | Path | None = None,
    bridge: Any = None,
    expected_shape: tuple[int, ...] = EXPECTED_QFORMER_SHAPE,
    budget_guard: Any = None,
    progress_jsonl: str | Path | None = None,
) -> dict[str, Any]:
    """Ensure every video in `video_ids` has a valid temporal Q-Former cache `.npy` on disk.

    - Reuses already-valid cached `.npy` files with zero GPU work.
    - Extracts missing videos using `extract_fn` (for tests or custom frame loader) or
      real `bridge.extract_or_load_frame_qformer_queries` + `visual_tsv_path`.
    - Stops cleanly at `budget_guard` boundary with `budget_exceeded=True` while preserving
      all completed `.npy` caches for instant resume.
    """
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    prog_path = Path(progress_jsonl) if progress_jsonl else (cdir / "qformer_build_progress.jsonl")

    t0 = time.perf_counter()
    reused: list[str] = []
    missing: list[str] = []
    rejected_invalid: list[str] = []

    for vid in video_ids:
        fpath = cdir / f"{vid}.npy"
        if validate_qformer_cache_file(fpath, expected_shape=expected_shape):
            reused.append(vid)
        else:
            if fpath.exists():
                rejected_invalid.append(vid)
            missing.append(vid)

    if not missing:
        return {
            "status": "COMPLETE",
            "n_requested": len(video_ids),
            "n_reused": len(reused),
            "n_built": 0,
            "n_remaining": 0,
            "n_rejected_invalid": len(rejected_invalid),
            "budget_exceeded": False,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }

    # Prepare extractor
    tsv_offsets: dict[str, int] = {}
    tsv_file: Path | None = Path(visual_tsv_path) if visual_tsv_path else None
    if extract_fn is None:
        if bridge is None or tsv_file is None or not tsv_file.is_file():
            return {
                "status": "BLOCKED_BY_ASSET",
                "reason": (
                    f"Missing {len(missing)} Q-Former caches and neither extract_fn nor valid "
                    f"(bridge + visual_tsv_path={tsv_file}) was provided."
                ),
                "n_requested": len(video_ids),
                "n_reused": len(reused),
                "n_built": 0,
                "n_remaining": len(missing),
                "missing_sample": missing[:10],
                "budget_exceeded": False,
                "elapsed_sec": round(time.perf_counter() - t0, 4),
            }
        tsv_offsets = build_tsv_byte_offset_index(tsv_file, set(missing))

    built: list[str] = []
    failed_ids: list[str] = []
    budget_exceeded = False

    fh = tsv_file.open("rb") if (extract_fn is None and tsv_file is not None) else None
    try:
        for vid in missing:
            if budget_guard is not None and budget_guard.is_exceeded():
                budget_exceeded = True
                break

            if extract_fn is not None:
                arr = np.asarray(extract_fn(vid))
            else:
                if vid not in tsv_offsets or fh is None:
                    failed_ids.append(vid)
                    continue
                fh.seek(tsv_offsets[vid])
                row_str = fh.readline().decode("utf-8")
                frames_t = decode_16frame_tsv_row_to_tensor(row_str)
                arr = bridge.extract_or_load_frame_qformer_queries(vid, raw_frames_tensor=frames_t)

            if arr.ndim < 3 or (expected_shape and tuple(arr.shape) != tuple(expected_shape)):
                raise ValueError(
                    f"Refusing to cache invalid temporal feature shape {arr.shape} for {vid}; "
                    f"expected {expected_shape} (pooled X-CLIP features are prohibited)."
                )

            out_path = cdir / f"{vid}.npy"
            tmp_path = cdir / f".{vid}.tmp.npy"
            np.save(tmp_path, arr.astype(np.float16))
            tmp_path.replace(out_path)
            built.append(vid)
            append_jsonl_fsync(prog_path, {"video_id": vid, "shape": list(arr.shape), "ts_utc": utc_now_iso()})
    finally:
        if fh is not None:
            fh.close()

    n_remaining = len(missing) - len(built)
    status = "DEFERRED_BY_BUDGET" if budget_exceeded else ("COMPLETE" if n_remaining == 0 and not failed_ids else "PARTIAL_MISSING")
    return {
        "status": status,
        "n_requested": len(video_ids),
        "n_reused": len(reused),
        "n_built": len(built),
        "n_remaining": n_remaining,
        "n_failed": len(failed_ids),
        "failed_sample": failed_ids[:10],
        "n_rejected_invalid": len(rejected_invalid),
        "budget_exceeded": budget_exceeded,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


def ensure_train_retrieval_top20_pool(
    query_video_ids: Sequence[str],
    pool_json_path: str | Path,
    video_to_cluster: Mapping[str, str],
    *,
    query_embeddings: Mapping[str, np.ndarray] | None = None,
    corpus_embeddings: np.ndarray | None = None,
    corpus_records: Sequence[Mapping[str, Any]] | None = None,
    top_k: int = 20,
    pool_label: str = "in_db",
) -> dict[str, Any]:
    """Reuse or build source-filtered Top-20 retrieval candidate pool for required query IDs."""
    ppath = Path(pool_json_path)
    existing: dict[str, list[dict[str, Any]]] = load_json(ppath) if ppath.is_file() else {}
    missing = [v for v in query_video_ids if v not in existing or not existing[v]]

    if not missing:
        return {
            "status": "COMPLETE",
            "pool_label": pool_label,
            "n_requested": len(query_video_ids),
            "n_reused": len(query_video_ids),
            "n_built": 0,
            "pool_path": str(ppath),
        }

    if query_embeddings is None or corpus_embeddings is None or corpus_records is None:
        return {
            "status": "BLOCKED_BY_ASSET",
            "pool_label": pool_label,
            "reason": f"Missing {len(missing)} {pool_label} retrieval entries and embeddings not provided.",
            "n_requested": len(query_video_ids),
            "n_reused": len(query_video_ids) - len(missing),
            "n_built": 0,
            "missing_sample": missing[:10],
            "pool_path": str(ppath),
        }

    c_mat = np.asarray(corpus_embeddings, dtype=np.float32)
    c_norms = np.linalg.norm(c_mat, axis=-1, keepdims=True) + 1e-8
    c_unit = c_mat / c_norms

    n_built = 0
    overfetch = min(len(corpus_records), max(top_k * 3, top_k + 15))
    for vid in missing:
        if vid not in query_embeddings:
            continue
        q = np.asarray(query_embeddings[vid], dtype=np.float32).reshape(-1)
        q_unit = q / (float(np.linalg.norm(q)) + 1e-8)
        sims = c_unit @ q_unit
        top_idx = np.argsort(-sims)[:overfetch]
        raw_cands = []
        for rank, ci in enumerate(top_idx):
            rec = dict(corpus_records[int(ci)])
            rec["sim"] = round(float(sims[int(ci)]), 6)
            rec["rank"] = rank
            raw_cands.append(rec)
        clean_cands, _ = filter_retrieval_candidates_by_source(vid, raw_cands, video_to_cluster)
        existing[vid] = clean_cands[:top_k]
        n_built += 1

    atomic_write_json(ppath, existing)
    still_missing = [v for v in query_video_ids if v not in existing or not existing[v]]
    return {
        "status": "COMPLETE" if not still_missing else "PARTIAL_MISSING",
        "pool_label": pool_label,
        "n_requested": len(query_video_ids),
        "n_reused": len(query_video_ids) - len(missing),
        "n_built": n_built,
        "n_still_missing": len(still_missing),
        "pool_path": str(ppath),
    }
