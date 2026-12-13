#!/usr/bin/env python3
"""Read-only video input integrity inventory tool for UARCap V3 (S01 audit).

Extends Codex's `frame_inventory.py` with:
- Real YAML dataset parsing (`test_16frames.yaml`, MSVD `test_16frames.yaml` / `val_16frames.yaml`)
- Single pre-extracted TSV, composite TSV (`composite: true` + `caption_linelist`), and online video-path detection
- Video ID, row order, and caption/label TSV alignment checks
- Low-cost layout/ID scan by default + opt-in base64/PIL image decode check (never flags static identical frames as corrupt)
- Optional P9 VidHalluc manifest & X-CLIP ID alignment inspection
- Deployed source & data SHA-256 recording + Scenario A/B/C/D classification

Strictly read-only. Never loads GPU models, never runs inference, never mutates production files, never reads credentials.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore

try:
    from PIL import Image  # type: ignore
except ImportError:  # pragma: no cover
    Image = None  # type: ignore


FROZEN_29EC97D_VISION_TSV_SHA256 = (
    "846d53c08867db4a78a9ce9f1e9264ae599d5ac6d6c7e8db53274417fa19ead4"
)


def sha256_file_stream(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_file_stability(path: Path, wait_seconds: float = 0.0) -> dict[str, Any]:
    """Check whether a file is present and stable (size + mtime unchanged over wait_seconds)."""
    if not path.exists():
        return {"exists": False, "stable": False, "path": str(path)}
    st1 = path.stat()
    if wait_seconds > 0:
        time.sleep(wait_seconds)
        st2 = path.stat()
    else:
        st2 = st1
    stable = (st1.st_size == st2.st_size) and (st1.st_mtime_ns == st2.st_mtime_ns)
    return {
        "exists": True,
        "stable": stable,
        "size_bytes": st2.st_size,
        "mtime_ns": st2.st_mtime_ns,
        "path": str(path),
    }


def parse_simple_yaml(yaml_path: Path) -> dict[str, Any]:
    """Parse dataset YAML using PyYAML if available, else a minimal key: value parser."""
    text = yaml_path.read_text(encoding="utf-8-sig")
    if yaml is not None:
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError(f"YAML root must be mapping: {yaml_path}")
        return data
    out: dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip().strip("'\"")
        if v.lower() == "true":
            out[k] = True
        elif v.lower() == "false":
            out[k] = False
        elif v.lower() in ("null", "none", "~"):
            out[k] = None
        else:
            out[k] = v
    return out


def resolve_yaml_relpath(entry: Any, root: Path) -> Path | None:
    if entry is None:
        return None
    p = Path(str(entry))
    if p.is_absolute():
        return p
    cand = root / p
    return cand


def _load_manifest_ids(manifest: Path | None) -> tuple[list[str] | None, str | None]:
    if manifest is None:
        return None, None
    raw = manifest.read_bytes()
    ids = [line.strip() for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Invalid manifest ID file (empty or duplicate IDs): {manifest}")
    return ids, hashlib.sha256(raw).hexdigest()


def _decode_frame_field(raw_b64: bytes) -> tuple[bool, str | None, tuple[int, int] | None]:
    """Optionally validate base64 + PIL image decoding. Never flags identical valid frames as bad."""
    if not raw_b64:
        return False, "empty_frame_field", None
    try:
        img_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        return False, f"corrupt_base64:{type(exc).__name__}", None
    if Image is None:
        return True, None, None
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            im.load()
            size = im.size
            if size[0] <= 0 or size[1] <= 0:
                return False, "zero_dim_image", None
            return True, None, size
    except Exception as exc:
        return False, f"invalid_image:{type(exc).__name__}", None


def _read_caption_or_label_keys(tsv_path: Path) -> dict[str, Any]:
    """Stream ONLY column 0 (key) and row count of a caption/label TSV, plus SHA-256."""
    keys: list[str] = []
    seen: set[str] = set()
    dup_count = 0
    digest = hashlib.sha256()
    with tsv_path.open("rb") as f:
        for line in f:
            digest.update(line)
            first_tab = line.find(b"\t")
            key_b = line[:first_tab] if first_tab != -1 else line.rstrip(b"\r\n")
            key = key_b.decode("utf-8-sig")
            if key in seen:
                dup_count += 1
            seen.add(key)
            keys.append(key)
    return {
        "path": str(tsv_path),
        "sha256": digest.hexdigest(),
        "n_rows": len(keys),
        "n_unique_keys": len(seen),
        "duplicate_keys": dup_count,
        "keys": keys,
    }


def _classify_row(
    row: list[bytes],
    expected_frames: int,
    decode_mode: str = "none",
    online_root: Path | None = None,
) -> tuple[str, list[str], dict[str, Any]]:
    """Classify one visual TSV row under frozen `VisionLanguageTSVDataset.get_visual_data` routing.

    decode_mode:
      - 'none': low-cost column-width / empty-field / online-path check only
      - 'anomalies': decode images only on rows already flagged as short/empty/suspicious
      - 'all': decode every frame field in every pre-extracted row
    """
    problems: list[str] = []
    meta: dict[str, Any] = {"ncols": len(row), "actual_frames": max(0, len(row) - 2)}
    if len(row) < 2 or not row[0]:
        return "broken_row", ["broken_row"], meta

    if row[0] == row[-1]:
        route = "online_decode_branch"
        meta["actual_frames"] = None
        vpath_str = row[-1].decode("utf-8-sig", errors="replace")
        vpath = Path(vpath_str)
        if not vpath.is_absolute() and online_root is not None:
            vpath = online_root / vpath
        if not vpath.exists():
            problems.append("missing_online_video_file")
        return route, problems, meta

    if len(row) < expected_frames + 2:
        route = "single_image_branch"
        problems.append("single_image_branch")
        # Under frozen code, row[-1] is passed to get_image; check if row[-1] is empty or invalid
        if not row[-1]:
            problems.append("empty_frame_field")
        if decode_mode in ("anomalies", "all"):
            for fi, fb in enumerate(row[2:]):
                ok, err, _ = _decode_frame_field(fb)
                if not ok:
                    problems.append(f"frame_{fi}_{err}")
            if len(row) == 2:
                # 0 frame columns -> frozen code tries get_image(row[1]) on metadata!
                ok, err, _ = _decode_frame_field(row[-1])
                if not ok:
                    problems.append(f"last_col_{err}")
        return route, problems, meta

    # len(row) >= expected_frames + 2 -> frozen video branch
    frame_fields = row[2:]
    empty_indices = [i for i, fb in enumerate(frame_fields) if not fb]
    if empty_indices:
        route = "video_branch_with_empty_frame"
        problems.append("empty_frame_field")
        meta["empty_frame_indices"] = empty_indices
    else:
        route = "video_branch_nonempty"

    if decode_mode == "all" or (decode_mode == "anomalies" and problems):
        bad_decode: list[str] = []
        for fi, fb in enumerate(frame_fields):
            ok, err, _ = _decode_frame_field(fb)
            if not ok:
                bad_decode.append(f"frame_{fi}:{err}")
        if bad_decode:
            problems.append("corrupt_or_invalid_frame")
            meta["decode_errors"] = bad_decode[:10]

    return route, problems, meta


def inspect_single_visual_tsv(
    visual_tsv: Path,
    manifest: Path | None = None,
    expected_frames: int = 16,
    caption_tsv: Path | None = None,
    decode_mode: str = "none",
    online_root: Path | None = None,
    max_flags_recorded: int = 200,
) -> dict[str, Any]:
    """Stream-inspect a single non-composite visual TSV against optional manifest and caption TSV."""
    if expected_frames <= 0:
        raise ValueError("expected_frames must be positive")
    if decode_mode not in ("none", "anomalies", "all"):
        raise ValueError(f"Unsupported decode_mode: {decode_mode}")

    ids, manifest_sha = _load_manifest_ids(manifest)
    lookup = set(ids) if ids is not None else None

    cap_info = _read_caption_or_label_keys(caption_tsv) if caption_tsv is not None else None
    cap_keys = cap_info["keys"] if cap_info is not None else None

    seen: set[str] = set()
    counts: Counter[str] = Counter()
    widths: Counter[int] = Counter()
    routes: Counter[str] = Counter()
    flags: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    n_rows = 0

    with visual_tsv.open("rb") as stream:
        for line_no, raw_line in enumerate(stream, 1):
            n_rows += 1
            digest.update(raw_line)
            row = raw_line.rstrip(b"\r\n").split(b"\t")
            widths[len(row)] += 1
            key = row[0].decode("utf-8-sig") if row else ""
            problems: list[str] = []

            if not key:
                problems.append("empty_key")
            if lookup is not None and key not in lookup:
                problems.append("unknown_id")
            if key in seen:
                problems.append("duplicate_id")
            if ids is not None and (len(ids) < line_no or key != ids[line_no - 1]):
                problems.append("order_differs_from_manifest")
            if cap_keys is not None:
                if line_no > len(cap_keys) or key != cap_keys[line_no - 1]:
                    problems.append("caption_row_id_mismatch")
            seen.add(key)

            route, row_probs, meta = _classify_row(
                row,
                expected_frames=expected_frames,
                decode_mode=decode_mode,
                online_root=online_root or visual_tsv.parent,
            )
            routes[route] += 1
            problems.extend(row_probs)

            if not problems and route == "video_branch_nonempty":
                counts["video_branch_nonempty"] += 1
            counts.update(problems)
            if problems and len(flags) < max_flags_recorded:
                flags.append(
                    {
                        "row": line_no,
                        "video_id": key,
                        "route": route,
                        "ncols": meta["ncols"],
                        "actual_frames": meta["actual_frames"],
                        "issues": problems,
                    }
                )

    if lookup is not None:
        missing = sorted(lookup - seen)
        counts["missing_ids"] = len(missing)
    else:
        missing = []

    if cap_keys is not None and len(cap_keys) != n_rows:
        counts["caption_row_count_mismatch"] = abs(len(cap_keys) - n_rows)

    short_rows = routes.get("single_image_branch", 0)
    review = bool(
        flags
        or counts.get("missing_ids", 0) > 0
        or counts.get("caption_row_count_mismatch", 0) > 0
    )

    scenario = _classify_scenario(
        n_rows=n_rows,
        short_rows=short_rows,
        corrupt_rows=counts.get("corrupt_or_invalid_frame", 0)
        + counts.get("empty_frame_field", 0)
        + counts.get("broken_row", 0),
        is_production_verified=True,
    )

    out: dict[str, Any] = {
        "mode": "single_tsv",
        "visual_tsv": str(visual_tsv),
        "visual_sha256": digest.hexdigest(),
        "expected_frames": expected_frames,
        "decode_mode": decode_mode,
        "n_rows": n_rows,
        "n_unique_ids": len(seen),
        "manifest_path": str(manifest) if manifest else None,
        "manifest_sha256": manifest_sha,
        "manifest_n": len(ids) if ids is not None else None,
        "missing_ids_sample": missing[:20],
        "caption_alignment": (
            {
                "caption_tsv": cap_info["path"],
                "caption_sha256": cap_info["sha256"],
                "caption_n_rows": cap_info["n_rows"],
                "caption_duplicate_keys": cap_info["duplicate_keys"],
                "caption_row_id_mismatches": counts.get("caption_row_id_mismatch", 0),
                "caption_row_count_mismatch": counts.get("caption_row_count_mismatch", 0),
            }
            if cap_info is not None
            else None
        ),
        "widths": {str(k): v for k, v in sorted(widths.items())},
        "routes": dict(routes),
        "counts": dict(counts),
        "flags_truncated": len(flags) >= max_flags_recorded,
        "flags": flags,
        "review": review,
        "impact_scenario": scenario,
        "limits": (
            "Static identical frames are NOT treated as errors. "
            + (
                "Layout/IDs only (no image decode performed)."
                if decode_mode == "none"
                else f"Image decode checked under mode={decode_mode}."
            )
        ),
    }
    return out


def inspect_composite_visual_tsv(
    tsv_list_file: Path,
    linelist_file: Path,
    root: Path,
    manifest: Path | None = None,
    expected_frames: int = 16,
    decode_mode: str = "none",
    max_flags_recorded: int = 200,
) -> dict[str, Any]:
    """Inspect a CompositeTSVFile layout (tsv_list + caption_linelist referencing (file_idx, row_idx, cap_idx))."""
    shard_relpaths = [
        line.strip()
        for line in tsv_list_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    shard_paths = [resolve_yaml_relpath(p, root) for p in shard_relpaths]
    linelist_rows = [
        line.rstrip("\r\n").split("\t")
        for line in linelist_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    ids, manifest_sha = _load_manifest_ids(manifest)
    lookup = set(ids) if ids is not None else None

    # Stream each shard once, indexing only referenced rows to stay memory-light
    referenced_by_shard: dict[int, set[int]] = {}
    for lr in linelist_rows:
        if len(lr) >= 2:
            referenced_by_shard.setdefault(int(lr[0]), set()).add(int(lr[1]))

    shard_summaries: list[dict[str, Any]] = []
    cached_meta: dict[tuple[int, int], tuple[str, str, list[str], dict[str, Any]]] = {}
    widths: Counter[int] = Counter()
    routes: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    flags: list[dict[str, Any]] = []
    seen: set[str] = set()

    for sidx, sp in enumerate(shard_paths):
        assert sp is not None
        if not sp.exists():
            counts["missing_shard_file"] += 1
            shard_summaries.append({"shard_idx": sidx, "path": str(sp), "exists": False})
            continue
        needed = referenced_by_shard.get(sidx, set())
        h = hashlib.sha256()
        s_rows = 0
        with sp.open("rb") as f:
            for ridx, raw_line in enumerate(f):
                h.update(raw_line)
                s_rows += 1
                if needed and ridx not in needed:
                    continue
                row = raw_line.rstrip(b"\r\n").split(b"\t")
                key = row[0].decode("utf-8-sig") if row else ""
                route, rprobs, rmeta = _classify_row(
                    row,
                    expected_frames=expected_frames,
                    decode_mode=decode_mode,
                    online_root=sp.parent,
                )
                cached_meta[(sidx, ridx)] = (key, route, rprobs, rmeta)
        shard_summaries.append(
            {
                "shard_idx": sidx,
                "path": str(sp),
                "exists": True,
                "sha256": h.hexdigest(),
                "n_rows": s_rows,
                "referenced_rows": len(needed),
            }
        )

    for pos, lr in enumerate(linelist_rows, 1):
        if len(lr) < 2:
            counts["broken_linelist_row"] += 1
            if len(flags) < max_flags_recorded:
                flags.append({"row": pos, "issues": ["broken_linelist_row"]})
            continue
        sidx, ridx = int(lr[0]), int(lr[1])
        entry = cached_meta.get((sidx, ridx))
        if entry is None:
            counts["dangling_linelist_ref"] += 1
            if len(flags) < max_flags_recorded:
                flags.append({"row": pos, "shard": sidx, "shard_row": ridx, "issues": ["dangling_linelist_ref"]})
            continue
        key, route, rprobs, rmeta = entry
        widths[rmeta["ncols"]] += 1
        routes[route] += 1
        probs = list(rprobs)
        if lookup is not None and key not in lookup:
            probs.append("unknown_id")
        if key in seen:
            probs.append("duplicate_id")
        if ids is not None and (len(ids) < pos or key != ids[pos - 1]):
            probs.append("order_differs_from_manifest")
        seen.add(key)
        if not probs and route == "video_branch_nonempty":
            counts["video_branch_nonempty"] += 1
        counts.update(probs)
        if probs and len(flags) < max_flags_recorded:
            flags.append(
                {
                    "row": pos,
                    "shard": sidx,
                    "shard_row": ridx,
                    "video_id": key,
                    "route": route,
                    "ncols": rmeta["ncols"],
                    "actual_frames": rmeta["actual_frames"],
                    "issues": probs,
                }
            )

    missing = sorted(lookup - seen) if lookup is not None else []
    if lookup is not None:
        counts["missing_ids"] = len(missing)

    scenario = _classify_scenario(
        n_rows=len(linelist_rows),
        short_rows=routes.get("single_image_branch", 0),
        corrupt_rows=counts.get("corrupt_or_invalid_frame", 0)
        + counts.get("empty_frame_field", 0)
        + counts.get("broken_row", 0)
        + counts.get("dangling_linelist_ref", 0),
        is_production_verified=True,
    )

    return {
        "mode": "composite_tsv",
        "tsv_list_file": str(tsv_list_file),
        "tsv_list_sha256": sha256_file_stream(tsv_list_file),
        "linelist_file": str(linelist_file),
        "linelist_sha256": sha256_file_stream(linelist_file),
        "expected_frames": expected_frames,
        "decode_mode": decode_mode,
        "n_linelist_entries": len(linelist_rows),
        "n_unique_ids": len(seen),
        "manifest_sha256": manifest_sha,
        "missing_ids_sample": missing[:20],
        "shards": shard_summaries,
        "widths": {str(k): v for k, v in sorted(widths.items())},
        "routes": dict(routes),
        "counts": dict(counts),
        "flags": flags,
        "review": bool(flags or missing or counts.get("missing_shard_file", 0)),
        "impact_scenario": scenario,
    }


def _classify_scenario(
    n_rows: int,
    short_rows: int,
    corrupt_rows: int,
    is_production_verified: bool,
) -> dict[str, Any]:
    if not is_production_verified or n_rows == 0:
        return {
            "code": "UNKNOWN",
            "label": "Production trigger rate UNKNOWN (not yet audited on live TSV)",
        }
    if short_rows == 0 and corrupt_rows == 0:
        return {
            "code": "A",
            "label": "All inspected video rows satisfy the formal frame contract (0 short/corrupt rows).",
        }
    frac = short_rows / max(1, n_rows)
    if short_rows > 0 and frac <= 0.02:
        return {
            "code": "C_LIMITED",
            "label": f"Confirmed limited subset ({short_rows}/{n_rows} = {frac:.2%}) triggers single-image fallback.",
        }
    if short_rows > 0:
        return {
            "code": "D_SYSTEMIC",
            "label": f"Confirmed systemic frame-contract violation ({short_rows}/{n_rows} = {frac:.2%}) triggers single-image fallback.",
        }
    return {
        "code": "B_CORRUPT_ONLY",
        "label": f"0 short rows, but {corrupt_rows} corrupt/empty rows detected; inspect flags before inferring impact.",
    }


def inspect_from_yaml(
    yaml_path: Path,
    manifest: Path | None = None,
    expected_frames: int = 16,
    decode_mode: str = "none",
    stability_wait_s: float = 0.0,
) -> dict[str, Any]:
    """Parse a real EVCap/UARCap dataset YAML and audit its visual + caption TSV contract."""
    cfg = parse_simple_yaml(yaml_path)
    root = yaml_path.parent
    is_composite = bool(cfg.get("composite", False))
    visual_path = resolve_yaml_relpath(cfg.get("img"), root)
    cap_path = resolve_yaml_relpath(cfg.get("caption"), root)
    label_path = resolve_yaml_relpath(cfg.get("label"), root)
    linelist_path = resolve_yaml_relpath(cfg.get("caption_linelist"), root)

    result: dict[str, Any] = {
        "yaml_path": str(yaml_path),
        "yaml_sha256": sha256_file_stream(yaml_path),
        "is_composite": is_composite,
        "resolved_paths": {
            "img": str(visual_path) if visual_path else None,
            "caption": str(cap_path) if cap_path else None,
            "label": str(label_path) if label_path else None,
            "caption_linelist": str(linelist_path) if linelist_path else None,
        },
    }

    if visual_path is None or not visual_path.exists():
        result["review"] = True
        result["error"] = f"Visual TSV missing: {visual_path}"
        result["impact_scenario"] = _classify_scenario(0, 0, 0, False)
        return result

    result["visual_stability"] = check_file_stability(visual_path, wait_seconds=stability_wait_s)
    if not result["visual_stability"]["stable"]:
        result["review"] = True
        result["error"] = "Visual TSV size/mtime changed during stability check; aborting read."
        result["impact_scenario"] = _classify_scenario(0, 0, 0, False)
        return result

    if is_composite:
        if linelist_path is None or not linelist_path.exists():
            result["review"] = True
            result["error"] = f"Composite dataset missing caption_linelist: {linelist_path}"
            result["impact_scenario"] = _classify_scenario(0, 0, 0, False)
            return result
        body = inspect_composite_visual_tsv(
            tsv_list_file=visual_path,
            linelist_file=linelist_path,
            root=root,
            manifest=manifest,
            expected_frames=expected_frames,
            decode_mode=decode_mode,
        )
    else:
        body = inspect_single_visual_tsv(
            visual_tsv=visual_path,
            manifest=manifest,
            expected_frames=expected_frames,
            caption_tsv=cap_path if (cap_path and cap_path.exists()) else None,
            decode_mode=decode_mode,
            online_root=root,
        )
    result.update(body)
    return result


def inspect_vidhalluc_alignment(
    manifest_json: Path,
    xclip_ids_txt: Path,
    ach_mcq_json: Path | None = None,
) -> dict[str, Any]:
    """Read-only alignment audit for P9 VidHalluc (independent of vision_language_tsv.py)."""
    out: dict[str, Any] = {
        "mode": "p9_vidhalluc_alignment",
        "manifest_json": str(manifest_json),
        "xclip_ids_txt": str(xclip_ids_txt),
        "ach_mcq_json": str(ach_mcq_json) if ach_mcq_json else None,
    }
    missing_files = [
        str(p)
        for p in [manifest_json, xclip_ids_txt] + ([ach_mcq_json] if ach_mcq_json else [])
        if not p.exists()
    ]
    if missing_files:
        out["review"] = True
        out["missing_files"] = missing_files
        out["status"] = "MISSING_ASSETS"
        return out

    m_data = json.loads(manifest_json.read_text(encoding="utf-8-sig"))
    if isinstance(m_data, dict):
        items = m_data.get("items") or m_data.get("samples") or m_data.get("video_ids") or []
    else:
        items = m_data
    m_ids = [
        str(x.get("video_id") or x.get("id") or x.get("sample_id")) if isinstance(x, dict) else str(x)
        for x in items
    ]
    x_ids = [line.strip() for line in xclip_ids_txt.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    m_set, x_set = set(m_ids), set(x_ids)
    out.update(
        {
            "manifest_sha256": sha256_file_stream(manifest_json),
            "xclip_ids_sha256": sha256_file_stream(xclip_ids_txt),
            "manifest_n": len(m_ids),
            "manifest_unique": len(m_set),
            "xclip_n": len(x_ids),
            "xclip_unique": len(x_set),
            "order_exact_match": m_ids == x_ids,
            "missing_in_xclip": sorted(m_set - x_set)[:20],
            "extra_in_xclip": sorted(x_set - m_set)[:20],
        }
    )
    problems = (
        len(m_ids) != len(m_set)
        or len(x_ids) != len(x_set)
        or m_set != x_set
        or not out["order_exact_match"]
    )
    if ach_mcq_json is not None:
        q_data = json.loads(ach_mcq_json.read_text(encoding="utf-8-sig"))
        q_items = q_data.get("items", q_data) if isinstance(q_data, dict) else q_data
        q_ids = [
            str(x.get("video_id") or x.get("id") or x.get("sample_id")) if isinstance(x, dict) else str(x)
            for x in q_items
        ]
        out["ach_mcq_sha256"] = sha256_file_stream(ach_mcq_json)
        out["ach_mcq_n"] = len(q_ids)
        out["ach_mcq_set_match"] = set(q_ids) == m_set
        problems = problems or (not out["ach_mcq_set_match"])

    out["review"] = bool(problems)
    out["status"] = "REVIEW_REQUIRED" if problems else "OK"
    return out


def inspect_deployed_sources(source_files: Sequence[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in source_files:
        if not p.exists():
            records.append({"path": str(p), "exists": False})
            continue
        raw_sha = sha256_file_stream(p)
        lf_sha = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        records.append(
            {
                "path": str(p),
                "exists": True,
                "sha256_raw": raw_sha,
                "sha256_lf": lf_sha,
                "matches_frozen_29ec97d_vision_tsv": (
                    lf_sha == FROZEN_29EC97D_VISION_TSV_SHA256
                ),
            }
        )
    return records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only video input integrity & S01 frame-routing inventory tool."
    )
    parser.add_argument("--yaml", type=Path, default=None, help="Dataset YAML (e.g. test_16frames.yaml)")
    parser.add_argument("--visual-tsv", type=Path, default=None, help="Direct visual TSV path")
    parser.add_argument("--caption-tsv", type=Path, default=None, help="Optional caption TSV for row alignment")
    parser.add_argument("--manifest", type=Path, default=None, help="Ordered video IDs manifest (.txt)")
    parser.add_argument("--expected-frames", type=int, default=16, help="Expected frame count (default 16)")
    parser.add_argument(
        "--decode-mode",
        choices=("none", "anomalies", "all"),
        default="none",
        help="Low-cost 'none' by default; 'anomalies' or 'all' runs base64+PIL decode check.",
    )
    parser.add_argument("--stability-wait", type=float, default=0.0, help="Seconds to verify file size/mtime stability")
    parser.add_argument("--source-file", type=Path, action="append", default=[], help="Deployed source file to SHA-256")
    parser.add_argument("--vidhalluc-manifest", type=Path, default=None)
    parser.add_argument("--vidhalluc-xclip-ids", type=Path, default=None)
    parser.add_argument("--vidhalluc-ach-mcq", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON report")
    # Positional compatibility with Codex frame_inventory.py: `frame_inventory.py VISUAL_TSV IDS`
    parser.add_argument("positional", nargs="*", help="Optional positional [visual_tsv [ids_manifest]]")
    args = parser.parse_args(argv)

    visual_tsv = args.visual_tsv
    manifest = args.manifest
    if args.positional:
        if visual_tsv is None and len(args.positional) >= 1:
            visual_tsv = Path(args.positional[0])
        if manifest is None and len(args.positional) >= 2:
            manifest = Path(args.positional[1])

    report: dict[str, Any] = {
        "schema": "uarcap_v3.s01_frame_inventory.v1",
        "read_only": True,
        "deployed_sources": inspect_deployed_sources(args.source_file),
    }

    review = False
    if args.yaml is not None:
        yaml_res = inspect_from_yaml(
            args.yaml,
            manifest=manifest,
            expected_frames=args.expected_frames,
            decode_mode=args.decode_mode,
            stability_wait_s=args.stability_wait,
        )
        report["dataset_audit"] = yaml_res
        review = review or bool(yaml_res.get("review"))
    elif visual_tsv is not None:
        tsv_res = inspect_single_visual_tsv(
            visual_tsv=visual_tsv,
            manifest=manifest,
            expected_frames=args.expected_frames,
            caption_tsv=args.caption_tsv,
            decode_mode=args.decode_mode,
        )
        report["dataset_audit"] = tsv_res
        review = review or bool(tsv_res.get("review"))

    if args.vidhalluc_manifest is not None and args.vidhalluc_xclip_ids is not None:
        vh_res = inspect_vidhalluc_alignment(
            args.vidhalluc_manifest,
            args.vidhalluc_xclip_ids,
            args.vidhalluc_ach_mcq,
        )
        report["vidhalluc_audit"] = vh_res
        review = review or bool(vh_res.get("review"))

    report["review"] = review
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")
    return 1 if review else 0


if __name__ == "__main__":
    raise SystemExit(main())
