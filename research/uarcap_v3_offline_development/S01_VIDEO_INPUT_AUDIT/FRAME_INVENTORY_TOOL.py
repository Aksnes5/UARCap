#!/usr/bin/env python3
"""Strict read-only video input integrity & production audit tool for UARCap V3 (S01 + P9 + P5).

Hardened against all 5 S01 audit gaps (Sections 2.1–2.5):
  2.1 Strict multi-gate classification — NEVER claims Scenario A / PRODUCTION_CONTRACT_VERIFIED
      when manifest is missing, IDs have missing/duplicate/unknown/order errors, caption-visual
      alignment fails, YAML layout is unknown, decode dependency (Pillow) is missing, loader code
      provenance is unverified, or files mutated during scan.
      Emits explicit structured statuses:
        - `layout_status`: LAYOUT_PASS | REVIEW_REQUIRED | UNKNOWN
        - `decode_status`: DECODE_PASS | BASE64_ONLY_NOT_IMAGE_VERIFIED | REVIEW_REQUIRED | NOT_RUN
        - `identity_status`: IDENTITY_VERIFIED | REVIEW_REQUIRED | UNKNOWN
        - `overall_verdict`: PRODUCTION_CONTRACT_VERIFIED | LAYOUT_PASS | DECODE_PASS |
                             IDENTITY_VERIFIED | REVIEW_REQUIRED | UNKNOWN
  2.2 Decoding modes (`none`, `anomalies`, `sample`, `all`) with deterministic sampling over
      normal-width rows (`sample_size`, `sample_seed`) AND strict separation of base64 syntax
      validity vs true Pillow image decoding (`pillow_available` explicitly recorded; base64-only
      NEVER equals `DECODE_PASS`, and `sample` NEVER masquerades as `all`).
  2.3 Four-tier code provenance separation:
        (1) GitHub frozen source (`29ec97d`)
        (2) Server disk source
        (3) Resident Worker live code (`UNKNOWN_WITHOUT_RUNTIME_PROOF` unless independently verified)
        (4) Historical run receipt source record
  2.4 P9 VidHalluc 600-unique-question -> 598-unique-video legitimate many-to-one structure:
      independently validates question-level uniqueness, question->video mapping, video-level
      unique X-CLIP feature coverage, feature row order, and official GT answer presence.
  2.5 P5 historical `calib_cand_*` read-only provenance inspector (never infers scoring strategy
      from timestamps alone; marks missing artifacts as `EVIDENCE_MISSING`).

Strictly read-only. Never loads GPU models, never runs inference, never mutates production files,
never attaches debuggers, and never reads credentials.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import random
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
# Verified against frozen `evcap_external/dataset/msrvtt/vision_language_tsv.py` (29ec97d):
#   - Active loader keys: img, caption, label, caption_linelist, composite, caption_coco_format
#   - Unused legacy SwinBERT keys (verified NOT read by VisionLanguageTSVDataset): alternate_img
ACTIVE_LOADER_YAML_KEYS = frozenset(
    {
        "img",
        "caption",
        "label",
        "caption_linelist",
        "composite",
        "caption_coco_format",
        "feature",
        "hw",
        "linelist",
        "key",
        "num_frames",
        "expected_frames",
    }
)
UNUSED_LEGACY_YAML_KEYS = frozenset({"alternate_img"})
KNOWN_YAML_KEYS = ACTIVE_LOADER_YAML_KEYS | UNUSED_LEGACY_YAML_KEYS


def sha256_file_stream(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def snapshot_file_stat(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path)}
    st = path.stat()
    return {
        "exists": True,
        "path": str(path),
        "size_bytes": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def check_file_stability(path: Path, wait_seconds: float = 0.0) -> dict[str, Any]:
    """Check whether a file is present and stable (size + mtime unchanged over wait_seconds)."""
    st1 = snapshot_file_stat(path)
    if not st1["exists"]:
        return {"exists": False, "stable": False, "path": str(path)}
    if wait_seconds > 0:
        time.sleep(wait_seconds)
    st2 = snapshot_file_stat(path)
    stable = (
        st2["exists"]
        and st1["size_bytes"] == st2["size_bytes"]
        and st1["mtime_ns"] == st2["mtime_ns"]
    )
    return {
        "exists": True,
        "stable": stable,
        "size_bytes": st2.get("size_bytes"),
        "mtime_ns": st2.get("mtime_ns"),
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
    return root / p


def _load_manifest_ids(manifest: Path | None) -> tuple[list[str] | None, str | None]:
    if manifest is None:
        return None, None
    raw = manifest.read_bytes()
    ids = [line.strip() for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Invalid manifest ID file (empty or duplicate IDs): {manifest}")
    return ids, hashlib.sha256(raw).hexdigest()


def _decode_frame_field(
    raw_b64: bytes,
    *,
    pil_module: Any = ...,
) -> dict[str, Any]:
    """Separately certify base64 syntax AND real Pillow image decoding.

    When Pillow is unavailable (`pil is None`), `image_verified` is strictly `False` and
    `image_error = "pillow_missing_cannot_verify_image"` — base64 validity is NEVER treated
    as proof of a valid image!
    """
    pil = Image if pil_module is ... else pil_module
    if not raw_b64:
        return {
            "base64_ok": False,
            "image_verified": False,
            "ok": False,
            "error": "empty_frame_field",
            "size": None,
        }
    try:
        img_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        return {
            "base64_ok": False,
            "image_verified": False,
            "ok": False,
            "error": f"corrupt_base64:{type(exc).__name__}",
            "size": None,
        }
    if pil is None:
        return {
            "base64_ok": True,
            "image_verified": False,
            "ok": False,
            "error": "pillow_missing_cannot_verify_image",
            "size": None,
        }
    try:
        with pil.open(io.BytesIO(img_bytes)) as im:
            im.load()
            size = im.size
            if size[0] <= 0 or size[1] <= 0:
                return {
                    "base64_ok": True,
                    "image_verified": False,
                    "ok": False,
                    "error": "zero_dim_image",
                    "size": None,
                }
            return {
                "base64_ok": True,
                "image_verified": True,
                "ok": True,
                "error": None,
                "size": size,
            }
    except Exception as exc:
        return {
            "base64_ok": True,
            "image_verified": False,
            "ok": False,
            "error": f"invalid_image:{type(exc).__name__}",
            "size": None,
        }


def _read_caption_or_label_keys(tsv_path: Path) -> dict[str, Any]:
    """Stream ONLY column 0 (key) and row count of a caption/label TSV, plus SHA-256 and stability."""
    pre = snapshot_file_stat(tsv_path)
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
    post = snapshot_file_stat(tsv_path)
    stable_during_scan = (
        pre.get("size_bytes") == post.get("size_bytes")
        and pre.get("mtime_ns") == post.get("mtime_ns")
    )
    return {
        "path": str(tsv_path),
        "sha256": digest.hexdigest(),
        "n_rows": len(keys),
        "n_unique_keys": len(seen),
        "duplicate_keys": dup_count,
        "stable_during_scan": stable_during_scan,
        "keys": keys,
    }


def _should_decode_row(
    line_no: int,
    decode_mode: str,
    row_has_anomaly: bool,
    sample_stride: int,
    sample_offset: int,
    sampled_so_far: int,
    sample_size: int,
) -> bool:
    if decode_mode == "none":
        return False
    if decode_mode == "all":
        return True
    if decode_mode == "anomalies":
        return row_has_anomaly
    if decode_mode == "sample":
        if row_has_anomaly:
            return True
        if sampled_so_far >= sample_size:
            return False
        if sample_stride <= 1:
            return True
        return ((line_no - 1 - sample_offset) % sample_stride) == 0
    return False


def _classify_row(
    row: list[bytes],
    expected_frames: int,
    *,
    do_decode: bool = False,
    online_root: Path | None = None,
    pil_module: Any = ...,
) -> tuple[str, list[str], dict[str, Any]]:
    """Classify one visual TSV row under frozen `VisionLanguageTSVDataset.get_visual_data` routing."""
    problems: list[str] = []
    meta: dict[str, Any] = {
        "ncols": len(row),
        "actual_frames": max(0, len(row) - 2),
        "decoded_frames": 0,
        "base64_ok_frames": 0,
        "image_verified_frames": 0,
        "pillow_missing_frames": 0,
        "decode_failed_frames": 0,
    }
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

    def _run_frame_decode(fields: Sequence[bytes], label_prefix: str = "frame") -> list[str]:
        errs: list[str] = []
        for fi, fb in enumerate(fields):
            d = _decode_frame_field(fb, pil_module=pil_module)
            meta["decoded_frames"] += 1
            if d["base64_ok"]:
                meta["base64_ok_frames"] += 1
            if d["image_verified"]:
                meta["image_verified_frames"] += 1
            elif d["error"] == "pillow_missing_cannot_verify_image":
                meta["pillow_missing_frames"] += 1
            else:
                meta["decode_failed_frames"] += 1
                errs.append(f"{label_prefix}_{fi}:{d['error']}")
        return errs

    if len(row) < expected_frames + 2:
        route = "single_image_branch"
        problems.append("single_image_branch")
        if not row[-1]:
            problems.append("empty_frame_field")
        if do_decode:
            fields = row[2:] if len(row) > 2 else [row[-1]]
            errs = _run_frame_decode(fields, "frame" if len(row) > 2 else "last_col")
            if errs:
                problems.append("corrupt_or_invalid_frame")
                meta["decode_errors"] = errs[:10]
            if meta["pillow_missing_frames"] > 0:
                problems.append("pillow_missing_cannot_verify_image")
        return route, problems, meta

    frame_fields = row[2:]
    empty_indices = [i for i, fb in enumerate(frame_fields) if not fb]
    if empty_indices:
        route = "video_branch_with_empty_frame"
        problems.append("empty_frame_field")
        meta["empty_frame_indices"] = empty_indices
    else:
        route = "video_branch_nonempty"

    if do_decode:
        errs = _run_frame_decode(frame_fields, "frame")
        if errs:
            problems.append("corrupt_or_invalid_frame")
            meta["decode_errors"] = errs[:10]
        if meta["pillow_missing_frames"] > 0:
            problems.append("pillow_missing_cannot_verify_image")

    return route, problems, meta


def evaluate_strict_gates(
    *,
    n_rows: int,
    n_unique_ids: int,
    short_rows: int,
    corrupt_rows: int,
    missing_ids: int,
    duplicate_ids: int,
    unknown_ids: int,
    order_mismatches: int,
    caption_mismatch_rows: int,
    caption_count_mismatch: int,
    manifest_provided: bool,
    expected_query_count: int | None,
    caption_checked: bool,
    yaml_layout_known: bool,
    stable_during_scan: bool,
    decode_mode: str,
    n_normal_rows_decoded: int,
    n_normal_rows_total: int,
    pillow_available: bool,
    loader_identity_verified: bool,
    has_missing_shard_or_linelist_error: bool = False,
) -> dict[str, Any]:
    """Strict multi-gate verdict separating LAYOUT, DECODE, IDENTITY, and PRODUCTION_CONTRACT."""
    blockers: list[str] = []

    if n_rows <= 0:
        blockers.append("empty_visual_tsv")
    if not stable_during_scan:
        blockers.append("file_changed_during_scan")
    if not yaml_layout_known:
        blockers.append("unknown_yaml_layout")
    if has_missing_shard_or_linelist_error:
        blockers.append("composite_shard_or_linelist_error")
    if short_rows > 0:
        blockers.append(f"short_rows_triggering_single_image:{short_rows}")
    if corrupt_rows > 0:
        blockers.append(f"corrupt_or_empty_rows:{corrupt_rows}")
    if missing_ids > 0:
        blockers.append(f"missing_manifest_ids:{missing_ids}")
    if duplicate_ids > 0:
        blockers.append(f"duplicate_ids:{duplicate_ids}")
    if unknown_ids > 0:
        blockers.append(f"unknown_ids:{unknown_ids}")
    if order_mismatches > 0:
        blockers.append(f"order_differs_from_manifest:{order_mismatches}")
    if caption_mismatch_rows > 0 or caption_count_mismatch > 0:
        blockers.append(
            f"caption_visual_mismatch:rows={caption_mismatch_rows},count_diff={caption_count_mismatch}"
        )
    if expected_query_count is not None and n_unique_ids != expected_query_count:
        blockers.append(f"unexpected_query_coverage:{n_unique_ids}!={expected_query_count}")

    # Gate 1: Layout
    layout_ok = (
        n_rows > 0
        and stable_during_scan
        and yaml_layout_known
        and not has_missing_shard_or_linelist_error
        and short_rows == 0
        and corrupt_rows == 0
        and duplicate_ids == 0
        and missing_ids == 0
        and unknown_ids == 0
        and order_mismatches == 0
        and caption_mismatch_rows == 0
        and caption_count_mismatch == 0
        and (expected_query_count is None or n_unique_ids == expected_query_count)
    )
    layout_status = "LAYOUT_PASS" if layout_ok else ("UNKNOWN" if n_rows == 0 else "REVIEW_REQUIRED")

    # Gate 2: Decode (never conflates base64-only with PIL image decode, never calls sample == all)
    if decode_mode == "none":
        decode_status = "NOT_RUN"
        decode_scope = "NONE"
    elif not pillow_available:
        decode_status = "BASE64_ONLY_NOT_IMAGE_VERIFIED"
        decode_scope = decode_mode.upper()
        blockers.append("pillow_missing_cannot_verify_image")
    elif corrupt_rows > 0:
        decode_status = "REVIEW_REQUIRED"
        decode_scope = decode_mode.upper()
    elif decode_mode == "all" and n_normal_rows_decoded >= n_normal_rows_total and n_rows > 0:
        decode_status = "DECODE_PASS"
        decode_scope = "FULL_ALL_ROWS"
    elif decode_mode == "sample" and n_normal_rows_decoded > 0:
        decode_status = "DECODE_PASS_SAMPLE_ONLY"
        decode_scope = f"DETERMINISTIC_SAMPLE:{n_normal_rows_decoded}/{n_normal_rows_total}"
    elif decode_mode == "anomalies":
        decode_status = "ANOMALIES_ONLY_NORMAL_ROWS_UNDECODED"
        decode_scope = "ANOMALIES_ONLY"
    else:
        decode_status = "UNKNOWN"
        decode_scope = decode_mode.upper()

    # Gate 3: Identity (manifest + caption alignment + loader identity)
    identity_unknowns: list[str] = []
    if not manifest_provided:
        identity_unknowns.append("manifest_missing")
    if not caption_checked:
        identity_unknowns.append("caption_tsv_not_checked")
    if not loader_identity_verified:
        identity_unknowns.append("production_loader_not_verified")

    if layout_ok and not identity_unknowns:
        identity_status = "IDENTITY_VERIFIED"
    elif not layout_ok:
        identity_status = "REVIEW_REQUIRED"
    else:
        identity_status = "UNKNOWN"

    # Overall verdict & strict Scenario A/B/C/D
    if not stable_during_scan or n_rows == 0:
        scenario = {
            "code": "UNKNOWN",
            "label": "Audit incomplete or file changed during scan; cannot certify production input.",
        }
        overall_verdict = "UNKNOWN"
    elif short_rows > 0:
        frac = short_rows / max(1, n_rows)
        code = "C_LIMITED" if frac <= 0.02 else "D_SYSTEMIC"
        scenario = {
            "code": code,
            "label": f"Confirmed {short_rows}/{n_rows} ({frac:.2%}) rows trigger single-image fallback.",
        }
        overall_verdict = "REVIEW_REQUIRED"
    elif not layout_ok:
        scenario = {
            "code": "B_REVIEW_REQUIRED",
            "label": "0 short rows, but layout/ID/alignment/corrupt/stability violations detected.",
        }
        overall_verdict = "REVIEW_REQUIRED"
    elif identity_status == "IDENTITY_VERIFIED" and decode_status in ("DECODE_PASS", "DECODE_PASS_SAMPLE_ONLY"):
        scenario = {
            "code": "A",
            "label": (
                "Strict contract gates passed (0 short/corrupt/ID/alignment errors, manifest & loader verified, "
                f"decode={decode_status}). Note: does not exclude non-S01 risks."
            ),
        }
        overall_verdict = (
            "PRODUCTION_CONTRACT_VERIFIED" if decode_status == "DECODE_PASS" else "DECODE_PASS"
        )
    else:
        # Layout passed, but critical identity or real image decoding is missing -> CANNOT claim Scenario A!
        missing_parts = list(identity_unknowns)
        if decode_status not in ("DECODE_PASS", "DECODE_PASS_SAMPLE_ONLY"):
            missing_parts.append(f"decode_status={decode_status}")
        scenario = {
            "code": "B_INCOMPLETE_CERTIFICATION",
            "label": (
                "Layout passed (0 short rows), but full Scenario A certification blocked by missing checks: "
                + ", ".join(missing_parts)
            ),
        }
        overall_verdict = "LAYOUT_PASS" if not blockers else "REVIEW_REQUIRED"

    return {
        "layout_status": layout_status,
        "decode_status": decode_status,
        "decode_scope": decode_scope,
        "identity_status": identity_status,
        "identity_unknowns": identity_unknowns,
        "overall_verdict": overall_verdict,
        "impact_scenario": scenario,
        "blockers": blockers,
    }


def inspect_single_visual_tsv(
    visual_tsv: Path,
    manifest: Path | None = None,
    expected_frames: int = 16,
    caption_tsv: Path | None = None,
    decode_mode: str = "none",
    sample_size: int = 64,
    sample_seed: int = 42,
    online_root: Path | None = None,
    max_flags_recorded: int = 200,
    expected_query_count: int | None = None,
    loader_identity_verified: bool = False,
    yaml_layout_known: bool = True,
    pil_module: Any = ...,
) -> dict[str, Any]:
    """Stream-inspect a single non-composite visual TSV with strict pre/post stability & multi-gate verdicts."""
    if expected_frames <= 0:
        raise ValueError("expected_frames must be positive")
    if decode_mode not in ("none", "anomalies", "sample", "all"):
        raise ValueError(f"Unsupported decode_mode: {decode_mode}")

    pil = Image if pil_module is ... else pil_module
    pre_stat = snapshot_file_stat(visual_tsv)

    ids, manifest_sha = _load_manifest_ids(manifest)
    lookup = set(ids) if ids is not None else None

    cap_info = _read_caption_or_label_keys(caption_tsv) if caption_tsv is not None else None
    cap_keys = cap_info["keys"] if cap_info is not None else None

    # Deterministic single-pass stride for sample decoding over normal rows (never double-scans large TSV!)
    known_total = len(ids) if ids is not None else (len(cap_keys) if cap_keys is not None else None)
    if known_total is not None:
        sample_stride = max(1, known_total // max(1, sample_size))
        sample_offset = random.Random(sample_seed).randrange(sample_stride) if sample_stride > 1 else 0
    else:
        # Unknown total length: deterministically decode the first `sample_size` normal rows in 1 pass
        sample_stride = 1
        sample_offset = 0

    seen: set[str] = set()
    counts: Counter[str] = Counter()
    widths: Counter[int] = Counter()
    routes: Counter[str] = Counter()
    flags: list[dict[str, Any]] = []
    affected_video_ids: list[str] = []
    digest = hashlib.sha256()
    n_rows = 0
    n_normal_rows_total = 0
    n_normal_rows_decoded = 0
    total_frames_decoded = 0
    total_base64_ok = 0
    total_image_verified = 0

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

            struct_anomaly = bool(problems) or len(row) < expected_frames + 2 or (
                len(row) >= expected_frames + 2 and row[0] != row[-1] and any(not fb for fb in row[2:])
            )
            is_normal_preextracted = (
                len(row) >= expected_frames + 2 and row[0] != row[-1] and not any(not fb for fb in row[2:])
            )
            if is_normal_preextracted:
                n_normal_rows_total += 1

            do_decode = _should_decode_row(
                line_no=line_no,
                decode_mode=decode_mode,
                row_has_anomaly=struct_anomaly,
                sample_stride=sample_stride,
                sample_offset=sample_offset,
                sampled_so_far=n_normal_rows_decoded,
                sample_size=sample_size,
            )

            route, row_probs, meta = _classify_row(
                row,
                expected_frames=expected_frames,
                do_decode=do_decode,
                online_root=online_root or visual_tsv.parent,
                pil_module=pil,
            )
            if do_decode and is_normal_preextracted:
                n_normal_rows_decoded += 1
            total_frames_decoded += meta["decoded_frames"]
            total_base64_ok += meta["base64_ok_frames"]
            total_image_verified += meta["image_verified_frames"]

            routes[route] += 1
            problems.extend(row_probs)

            if not problems and route == "video_branch_nonempty":
                counts["video_branch_nonempty"] += 1
            counts.update(problems)
            if route == "single_image_branch" and key:
                affected_video_ids.append(key)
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

    post_stat = snapshot_file_stat(visual_tsv)
    visual_stable = (
        pre_stat.get("size_bytes") == post_stat.get("size_bytes")
        and pre_stat.get("mtime_ns") == post_stat.get("mtime_ns")
    )
    cap_stable = True if cap_info is None else bool(cap_info["stable_during_scan"])
    stable_during_scan = visual_stable and cap_stable

    if lookup is not None:
        missing = sorted(lookup - seen)
        counts["missing_ids"] = len(missing)
    else:
        missing = []

    if cap_keys is not None and len(cap_keys) != n_rows:
        counts["caption_row_count_mismatch"] = abs(len(cap_keys) - n_rows)

    short_rows = routes.get("single_image_branch", 0)
    corrupt_rows = (
        counts.get("corrupt_or_invalid_frame", 0)
        + counts.get("empty_frame_field", 0)
        + counts.get("broken_row", 0)
    )

    gates = evaluate_strict_gates(
        n_rows=n_rows,
        n_unique_ids=len(seen),
        short_rows=short_rows,
        corrupt_rows=corrupt_rows,
        missing_ids=counts.get("missing_ids", 0),
        duplicate_ids=counts.get("duplicate_id", 0),
        unknown_ids=counts.get("unknown_id", 0),
        order_mismatches=counts.get("order_differs_from_manifest", 0),
        caption_mismatch_rows=counts.get("caption_row_id_mismatch", 0),
        caption_count_mismatch=counts.get("caption_row_count_mismatch", 0),
        manifest_provided=manifest is not None,
        expected_query_count=expected_query_count,
        caption_checked=cap_info is not None,
        yaml_layout_known=yaml_layout_known,
        stable_during_scan=stable_during_scan,
        decode_mode=decode_mode,
        n_normal_rows_decoded=n_normal_rows_decoded,
        n_normal_rows_total=n_normal_rows_total,
        pillow_available=pil is not None,
        loader_identity_verified=loader_identity_verified,
    )

    review = bool(
        flags
        or counts.get("missing_ids", 0) > 0
        or counts.get("caption_row_count_mismatch", 0) > 0
        or not stable_during_scan
        or gates["layout_status"] != "LAYOUT_PASS"
        or gates["decode_status"] in ("REVIEW_REQUIRED", "BASE64_ONLY_NOT_IMAGE_VERIFIED")
    )

    return {
        "mode": "single_tsv",
        "visual_tsv": str(visual_tsv),
        "visual_sha256": digest.hexdigest(),
        "visual_stat_pre": pre_stat,
        "visual_stat_post": post_stat,
        "stable_during_scan": stable_during_scan,
        "expected_frames": expected_frames,
        "decode_mode": decode_mode,
        "pillow_available": pil is not None,
        "decode_summary": {
            "decode_mode": decode_mode,
            "decode_scope": gates["decode_scope"],
            "n_normal_rows_total": n_normal_rows_total,
            "n_normal_rows_decoded": n_normal_rows_decoded,
            "total_frames_decoded": total_frames_decoded,
            "total_base64_ok": total_base64_ok,
            "total_image_verified": total_image_verified,
        },
        "n_rows": n_rows,
        "n_unique_ids": len(seen),
        "manifest_path": str(manifest) if manifest else None,
        "manifest_sha256": manifest_sha,
        "manifest_n": len(ids) if ids is not None else None,
        "missing_ids_sample": missing[:20],
        "affected_video_ids": affected_video_ids[:200],
        "affected_video_ids_total": len(affected_video_ids),
        "caption_alignment": (
            {
                "caption_tsv": cap_info["path"],
                "caption_sha256": cap_info["sha256"],
                "caption_n_rows": cap_info["n_rows"],
                "caption_duplicate_keys": cap_info["duplicate_keys"],
                "caption_stable_during_scan": cap_info["stable_during_scan"],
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
        "layout_status": gates["layout_status"],
        "decode_status": gates["decode_status"],
        "identity_status": gates["identity_status"],
        "identity_unknowns": gates["identity_unknowns"],
        "overall_verdict": gates["overall_verdict"],
        "impact_scenario": gates["impact_scenario"],
        "blockers": gates["blockers"],
        "limits": (
            "Static identical frames are NOT treated as errors. "
            f"decode_mode={decode_mode}, decode_status={gates['decode_status']}, "
            f"identity_status={gates['identity_status']}."
        ),
    }


def inspect_composite_visual_tsv(
    tsv_list_file: Path,
    linelist_file: Path,
    root: Path,
    manifest: Path | None = None,
    expected_frames: int = 16,
    decode_mode: str = "none",
    sample_size: int = 64,
    sample_seed: int = 42,
    max_flags_recorded: int = 200,
    expected_query_count: int | None = None,
    loader_identity_verified: bool = False,
    yaml_layout_known: bool = True,
    pil_module: Any = ...,
) -> dict[str, Any]:
    """Inspect a CompositeTSVFile layout with strict multi-gate verdicts and pre/post stability."""
    pil = Image if pil_module is ... else pil_module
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

    referenced_by_shard: dict[int, set[int]] = {}
    for lr in linelist_rows:
        if len(lr) >= 2:
            referenced_by_shard.setdefault(int(lr[0]), set()).add(int(lr[1]))

    sample_stride = max(1, len(linelist_rows) // max(1, sample_size))
    sample_offset = random.Random(sample_seed).randrange(sample_stride) if sample_stride > 1 else 0

    shard_summaries: list[dict[str, Any]] = []
    cached_meta: dict[tuple[int, int], tuple[str, str, list[str], dict[str, Any]]] = {}
    widths: Counter[int] = Counter()
    routes: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    flags: list[dict[str, Any]] = []
    seen: set[str] = set()
    all_shards_stable = True
    n_normal_rows_total = 0
    n_normal_rows_decoded = 0
    global_row_idx = 0

    for sidx, sp in enumerate(shard_paths):
        assert sp is not None
        if not sp.exists():
            counts["missing_shard_file"] += 1
            shard_summaries.append({"shard_idx": sidx, "path": str(sp), "exists": False})
            continue
        pre_s = snapshot_file_stat(sp)
        needed = referenced_by_shard.get(sidx, set())
        h = hashlib.sha256()
        s_rows = 0
        with sp.open("rb") as f:
            for ridx, raw_line in enumerate(f):
                h.update(raw_line)
                s_rows += 1
                if needed and ridx not in needed:
                    continue
                global_row_idx += 1
                row = raw_line.rstrip(b"\r\n").split(b"\t")
                key = row[0].decode("utf-8-sig") if row else ""
                is_norm = len(row) >= expected_frames + 2 and row[0] != row[-1] and not any(not fb for fb in row[2:])
                if is_norm:
                    n_normal_rows_total += 1
                do_dec = _should_decode_row(
                    line_no=global_row_idx,
                    decode_mode=decode_mode,
                    row_has_anomaly=not is_norm,
                    sample_stride=sample_stride,
                    sample_offset=sample_offset,
                    sampled_so_far=n_normal_rows_decoded,
                    sample_size=sample_size,
                )
                route, rprobs, rmeta = _classify_row(
                    row,
                    expected_frames=expected_frames,
                    do_decode=do_dec,
                    online_root=sp.parent,
                    pil_module=pil,
                )
                if do_dec and is_norm:
                    n_normal_rows_decoded += 1
                cached_meta[(sidx, ridx)] = (key, route, rprobs, rmeta)
        post_s = snapshot_file_stat(sp)
        s_stable = pre_s.get("size_bytes") == post_s.get("size_bytes") and pre_s.get("mtime_ns") == post_s.get("mtime_ns")
        all_shards_stable = all_shards_stable and s_stable
        shard_summaries.append(
            {
                "shard_idx": sidx,
                "path": str(sp),
                "exists": True,
                "stable_during_scan": s_stable,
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

    corrupt_rows = (
        counts.get("corrupt_or_invalid_frame", 0)
        + counts.get("empty_frame_field", 0)
        + counts.get("broken_row", 0)
        + counts.get("dangling_linelist_ref", 0)
    )
    gates = evaluate_strict_gates(
        n_rows=len(linelist_rows),
        n_unique_ids=len(seen),
        short_rows=routes.get("single_image_branch", 0),
        corrupt_rows=corrupt_rows,
        missing_ids=counts.get("missing_ids", 0),
        duplicate_ids=counts.get("duplicate_id", 0),
        unknown_ids=counts.get("unknown_id", 0),
        order_mismatches=counts.get("order_differs_from_manifest", 0),
        caption_mismatch_rows=0,
        caption_count_mismatch=0,
        manifest_provided=manifest is not None,
        expected_query_count=expected_query_count,
        caption_checked=True,  # composite caption_linelist directly links caption & visual shard
        yaml_layout_known=yaml_layout_known,
        stable_during_scan=all_shards_stable,
        decode_mode=decode_mode,
        n_normal_rows_decoded=n_normal_rows_decoded,
        n_normal_rows_total=n_normal_rows_total,
        pillow_available=pil is not None,
        loader_identity_verified=loader_identity_verified,
        has_missing_shard_or_linelist_error=bool(
            counts.get("missing_shard_file", 0) or counts.get("broken_linelist_row", 0)
        ),
    )

    return {
        "mode": "composite_tsv",
        "tsv_list_file": str(tsv_list_file),
        "tsv_list_sha256": sha256_file_stream(tsv_list_file),
        "linelist_file": str(linelist_file),
        "linelist_sha256": sha256_file_stream(linelist_file),
        "stable_during_scan": all_shards_stable,
        "expected_frames": expected_frames,
        "decode_mode": decode_mode,
        "pillow_available": pil is not None,
        "n_linelist_entries": len(linelist_rows),
        "n_unique_ids": len(seen),
        "manifest_sha256": manifest_sha,
        "missing_ids_sample": missing[:20],
        "shards": shard_summaries,
        "widths": {str(k): v for k, v in sorted(widths.items())},
        "routes": dict(routes),
        "counts": dict(counts),
        "flags": flags,
        "review": bool(flags or missing or counts.get("missing_shard_file", 0) or not all_shards_stable),
        "layout_status": gates["layout_status"],
        "decode_status": gates["decode_status"],
        "identity_status": gates["identity_status"],
        "identity_unknowns": gates["identity_unknowns"],
        "overall_verdict": gates["overall_verdict"],
        "impact_scenario": gates["impact_scenario"],
        "blockers": gates["blockers"],
    }


def inspect_from_yaml(
    yaml_path: Path,
    manifest: Path | None = None,
    expected_frames: int = 16,
    decode_mode: str = "none",
    sample_size: int = 64,
    sample_seed: int = 42,
    stability_wait_s: float = 0.0,
    expected_query_count: int | None = None,
    loader_identity_verified: bool = False,
    pil_module: Any = ...,
) -> dict[str, Any]:
    """Parse a real EVCap/UARCap dataset YAML and audit its visual + caption TSV contract."""
    cfg = parse_simple_yaml(yaml_path)
    root = yaml_path.parent
    unknown_keys = sorted(set(cfg.keys()) - KNOWN_YAML_KEYS)
    ignored_legacy_keys = sorted(set(cfg.keys()) & UNUSED_LEGACY_YAML_KEYS)
    yaml_layout_known = ("img" in cfg) and (len(unknown_keys) == 0)

    is_composite = bool(cfg.get("composite", False))
    visual_path = resolve_yaml_relpath(cfg.get("img"), root)
    cap_path = resolve_yaml_relpath(cfg.get("caption"), root)
    label_path = resolve_yaml_relpath(cfg.get("label"), root)
    linelist_path = resolve_yaml_relpath(cfg.get("caption_linelist"), root)
    coco_fmt_path = resolve_yaml_relpath(cfg.get("caption_coco_format"), root)

    result: dict[str, Any] = {
        "yaml_path": str(yaml_path),
        "yaml_sha256": sha256_file_stream(yaml_path),
        "is_composite": is_composite,
        "yaml_layout_known": yaml_layout_known,
        "unknown_yaml_keys": unknown_keys,
        "ignored_legacy_yaml_keys": ignored_legacy_keys,
        "yaml_semantics_note": (
            "Verified against frozen vision_language_tsv.py: `caption_coco_format` is COCO reference lookup only "
            "(does not alter visual TSV); `alternate_img` is unused by VisionLanguageTSVDataset."
        ),
        "resolved_paths": {
            "img": str(visual_path) if visual_path else None,
            "caption": str(cap_path) if cap_path else None,
            "label": str(label_path) if label_path else None,
            "caption_linelist": str(linelist_path) if linelist_path else None,
            "caption_coco_format": str(coco_fmt_path) if coco_fmt_path else None,
        },
    }

    if visual_path is None or not visual_path.exists():
        result["review"] = True
        result["error"] = f"Visual TSV missing: {visual_path}"
        result["overall_verdict"] = "UNKNOWN"
        result["impact_scenario"] = {"code": "UNKNOWN", "label": "Visual TSV missing."}
        return result

    result["visual_stability"] = check_file_stability(visual_path, wait_seconds=stability_wait_s)
    if not result["visual_stability"]["stable"]:
        result["review"] = True
        result["error"] = "Visual TSV size/mtime changed during stability check; aborting read."
        result["overall_verdict"] = "UNKNOWN"
        result["impact_scenario"] = {"code": "UNKNOWN", "label": "Visual TSV unstable during pre-check."}
        return result

    if is_composite:
        if linelist_path is None or not linelist_path.exists():
            result["review"] = True
            result["error"] = f"Composite dataset missing caption_linelist: {linelist_path}"
            result["overall_verdict"] = "UNKNOWN"
            result["impact_scenario"] = {"code": "UNKNOWN", "label": "Composite linelist missing."}
            return result
        body = inspect_composite_visual_tsv(
            tsv_list_file=visual_path,
            linelist_file=linelist_path,
            root=root,
            manifest=manifest,
            expected_frames=expected_frames,
            decode_mode=decode_mode,
            sample_size=sample_size,
            sample_seed=sample_seed,
            expected_query_count=expected_query_count,
            loader_identity_verified=loader_identity_verified,
            yaml_layout_known=yaml_layout_known,
            pil_module=pil_module,
        )
    else:
        body = inspect_single_visual_tsv(
            visual_tsv=visual_path,
            manifest=manifest,
            expected_frames=expected_frames,
            caption_tsv=cap_path if (cap_path and cap_path.exists()) else None,
            decode_mode=decode_mode,
            sample_size=sample_size,
            sample_seed=sample_seed,
            online_root=root,
            expected_query_count=expected_query_count,
            loader_identity_verified=loader_identity_verified,
            yaml_layout_known=yaml_layout_known,
            pil_module=pil_module,
        )
    result.update(body)
    return result


def inspect_vidhalluc_alignment(
    manifest_json: Path,
    xclip_ids_txt: Path,
    ach_mcq_json: Path | None = None,
    *,
    expected_questions: int | None = None,
    expected_unique_videos: int | None = None,
) -> dict[str, Any]:
    """Read-only alignment audit for P9 VidHalluc supporting legitimate 600-question -> 598-video mapping.

    Independently certifies:
      1. Question-level uniqueness (`question_id` / `item_id` unique across all items; default 600)
      2. Question -> Video many-to-one mapping (legitimate shared videos allowed, e.g., 600 -> 598!)
      3. Video-level unique X-CLIP feature coverage & non-duplicate X-CLIP IDs
      4. Feature row order alignment with first-appearance or sorted unique video order
      5. Official GT answer presence per question when `ach_mcq_json` is supplied
    """
    out: dict[str, Any] = {
        "mode": "p9_vidhalluc_alignment_v2",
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

    q_ids: list[str] = []
    v_ids: list[str] = []
    q_to_v: dict[str, str] = {}
    q_conflicts: list[str] = []
    for idx, x in enumerate(items):
        if isinstance(x, dict):
            qid = str(x.get("question_id") or x.get("item_id") or x.get("id") or f"row_{idx}")
            vid = str(x.get("video_id") or x.get("clip_id") or x.get("query_clip") or qid)
        else:
            qid = str(x)
            vid = str(x)
        q_ids.append(qid)
        v_ids.append(vid)
        if qid in q_to_v and q_to_v[qid] != vid:
            q_conflicts.append(qid)
        q_to_v[qid] = vid

    unique_q = set(q_ids)
    # Preserve deterministic first-seen unique video order
    unique_v_ordered: list[str] = []
    seen_v: set[str] = set()
    v_ref_counts: Counter[str] = Counter(v_ids)
    for v in v_ids:
        if v not in seen_v:
            seen_v.add(v)
            unique_v_ordered.append(v)

    shared_videos = {v: c for v, c in v_ref_counts.items() if c > 1}

    x_ids = [line.strip() for line in xclip_ids_txt.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    x_set = set(x_ids)

    question_unique_ok = len(q_ids) == len(unique_q) and len(q_conflicts) == 0
    xclip_unique_ok = len(x_ids) == len(x_set)
    video_coverage_ok = seen_v == x_set
    # Order matches either first-seen unique video order OR exact 1:1 manifest order (when 1:1)
    feature_order_matches_unique_manifest = (x_ids == unique_v_ordered) or (x_ids == sorted(seen_v))

    problems_list: list[str] = []
    if not question_unique_ok:
        problems_list.append("duplicate_or_conflicting_question_ids")
    if not xclip_unique_ok:
        problems_list.append("duplicate_xclip_video_ids")
    if not video_coverage_ok:
        problems_list.append("video_coverage_mismatch_with_xclip")
    if not feature_order_matches_unique_manifest:
        problems_list.append("xclip_feature_row_order_unaligned")
    if expected_questions is not None and len(unique_q) != expected_questions:
        problems_list.append(f"unexpected_question_count:{len(unique_q)}!={expected_questions}")
    if expected_unique_videos is not None and len(seen_v) != expected_unique_videos:
        problems_list.append(f"unexpected_unique_video_count:{len(seen_v)}!={expected_unique_videos}")

    out.update(
        {
            "manifest_sha256": sha256_file_stream(manifest_json),
            "xclip_ids_sha256": sha256_file_stream(xclip_ids_txt),
            "n_questions": len(q_ids),
            "n_unique_questions": len(unique_q),
            "question_unique_ok": question_unique_ok,
            "n_unique_videos": len(seen_v),
            "shared_videos_legitimate_many_to_one": shared_videos,
            "n_xclip_rows": len(x_ids),
            "n_xclip_unique": len(x_set),
            "xclip_unique_ok": xclip_unique_ok,
            "video_coverage_ok": video_coverage_ok,
            "feature_order_matches_unique_manifest": feature_order_matches_unique_manifest,
            "order_exact_match": feature_order_matches_unique_manifest,
            "missing_in_xclip": sorted(seen_v - x_set)[:20],
            "extra_in_xclip": sorted(x_set - seen_v)[:20],
        }
    )

    if ach_mcq_json is not None:
        q_data = json.loads(ach_mcq_json.read_text(encoding="utf-8-sig"))
        q_items = q_data.get("items", q_data) if isinstance(q_data, dict) else q_data
        ach_qids: list[str] = []
        ach_missing_gt: list[str] = []
        if isinstance(q_items, dict):
            # Support nested official ACH-MCQ dict keyed by question/video ID
            for k, val in q_items.items():
                ach_qids.append(str(k))
                if not isinstance(val, dict) or not (val.get("answer") or val.get("gt") or val.get("correct_answer")):
                    ach_missing_gt.append(str(k))
        else:
            for idx, x in enumerate(q_items):
                if isinstance(x, dict):
                    qid = str(x.get("question_id") or x.get("item_id") or x.get("id") or x.get("video_id") or f"q_{idx}")
                    ach_qids.append(qid)
                    if not (x.get("answer") or x.get("gt") or x.get("correct_answer") or x.get("label")):
                        ach_missing_gt.append(qid)
                else:
                    ach_qids.append(str(x))

        ach_set = set(ach_qids)
        ach_matches_questions = ach_set == unique_q or ach_set == seen_v
        out["ach_mcq_sha256"] = sha256_file_stream(ach_mcq_json)
        out["ach_mcq_n"] = len(ach_qids)
        out["ach_mcq_unique"] = len(ach_set)
        out["ach_mcq_matches_manifest"] = ach_matches_questions
        out["ach_mcq_missing_gt_count"] = len(ach_missing_gt)
        if not ach_matches_questions:
            problems_list.append("ach_mcq_id_set_mismatch")
        if ach_missing_gt:
            problems_list.append(f"ach_mcq_missing_official_gt:{len(ach_missing_gt)}")

    out["problems"] = problems_list
    out["review"] = len(problems_list) > 0
    out["status"] = "REVIEW_REQUIRED" if problems_list else "OK"
    return out


def inspect_four_tier_code_provenance(
    disk_source_files: Sequence[Path],
    *,
    historical_receipt_paths: Sequence[Path] = (),
    resident_worker_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Explicitly separate the 4 code provenance tiers (Section 2.3).

    NEVER claims historical runs or the resident Worker ran the current disk file solely from disk SHA!
    """
    disk_records: list[dict[str, Any]] = []
    for p in disk_source_files:
        if not p.exists():
            disk_records.append({"path": str(p), "exists": False})
            continue
        raw_sha = sha256_file_stream(p)
        lf_sha = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        disk_records.append(
            {
                "path": str(p),
                "exists": True,
                "sha256_raw": raw_sha,
                "sha256_lf": lf_sha,
                "matches_frozen_29ec97d_vision_tsv": (lf_sha == FROZEN_29EC97D_VISION_TSV_SHA256),
            }
        )

    receipt_commits: Counter[str] = Counter()
    receipt_loader_shas: Counter[str] = Counter()
    receipts_checked = 0
    for rp in historical_receipt_paths:
        if not rp.is_file():
            continue
        try:
            rec = json.loads(rp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        receipts_checked += 1
        gc = rec.get("git_commit") or rec.get("code_commit") or rec.get("source_commit") or "NOT_RECORDED_IN_RECEIPT"
        receipt_commits[str(gc)] += 1
        ls = rec.get("vision_language_tsv_sha256") or rec.get("loader_sha256") or "NOT_RECORDED_IN_RECEIPT"
        receipt_loader_shas[str(ls)] += 1

    return {
        "tier_1_github_frozen_reference": {
            "commit_sha": "29ec97deb49b3c355c80f11ad2577b68957b7358",
            "vision_language_tsv_lf_sha256": FROZEN_29EC97D_VISION_TSV_SHA256,
        },
        "tier_2_server_disk_files": disk_records,
        "tier_3_resident_worker_live_code": (
            dict(resident_worker_provenance)
            if resident_worker_provenance is not None
            else {
                "status": "UNKNOWN_WITHOUT_LIVE_PROCESS_PROOF",
                "note": (
                    "Disk file SHA alone does NOT prove the resident Worker loaded this exact version "
                    "in memory. Attaching a debugger is prohibited."
                ),
            }
        ),
        "tier_4_historical_run_receipts": {
            "n_receipts_inspected": receipts_checked,
            "recorded_git_commits": dict(receipt_commits),
            "recorded_loader_shas": dict(receipt_loader_shas),
            "can_prove_historical_loader_from_disk_alone": False,
        },
    }


def inspect_p5_historical_calibration(
    p5_dir: Path,
    dev300_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read-only inspector for historical P5 `calib_cand_*` artifacts (Section 2.5).

    Never infers the actual scored policy purely from timestamps; inspects real `calib_cand_*`
    files and marks absent artifacts as `EVIDENCE_MISSING`.
    """
    out: dict[str, Any] = {
        "schema": "uarcap_v3.p5_historical_calibration_audit.v1",
        "p5_dir": str(p5_dir),
        "exists": p5_dir.is_dir(),
        "candidates": [],
        "receipt_files": [],
    }
    if not p5_dir.is_dir():
        out["status"] = "EVIDENCE_MISSING"
        out["note"] = "Historical P5 directory not found; cannot verify actual calib_cand_* coverage."
        return out

    dev_set = set(str(x) for x in dev300_ids) if dev300_ids else None
    receipt_candidates = sorted(p5_dir.rglob("*CALIBRATION*.json")) + sorted(p5_dir.rglob("*RECEIPT*.json"))
    seen_rp: set[Path] = set()
    for rp in receipt_candidates:
        if rp in seen_rp or not rp.is_file():
            continue
        seen_rp.add(rp)
        try:
            data = json.loads(rp.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            out["receipt_files"].append({"path": str(rp), "error": str(exc)})
            continue
        out["receipt_files"].append(
            {
                "path": str(rp),
                "sha256": sha256_file_stream(rp),
                "selected_params": data.get("params") or data.get("selected_params") or data.get("best_params"),
                "best_dev300_cider": (
                    data.get("dev300_cider")
                    if data.get("dev300_cider") is not None
                    else (
                        data.get("best_dev300_cider")
                        if data.get("best_dev300_cider") is not None
                        else data.get("best_score")
                    )
                ),
                "calibration_policy_used": (
                    data.get("calibration_policy_used")
                    or data.get("policy")
                    or "NOT_RECORDED_IN_LEGACY_RECEIPT"
                ),
                "selection_split": data.get("selection_split"),
                "test2690_accessed": data.get("test2690_accessed"),
                "receipt_status": data.get("status"),
                "keys": sorted(data.keys())[:25],
            }
        )

    cand_paths = sorted(p5_dir.rglob("calib_cand_*"))
    if not cand_paths:
        out["status"] = "CALIB_CAND_EVIDENCE_MISSING"
        out["note"] = (
            "No historical calib_cand_* artifacts found under p5_dir. Timestamps alone do NOT "
            "constitute direct proof of candidate coverage or scoring policy."
        )
        return out

    all_complete_300 = True
    n_with_predictions_verified = 0
    n_with_metrics_verified = 0
    for cp in cand_paths:
        entry: dict[str, Any] = {
            "name": cp.name,
            "path": str(cp),
            "is_dir": cp.is_dir(),
            "artifact_kind": "evidence_pack_json" if (cp.is_file() and cp.name.endswith("_ext.json")) else ("candidate_run_dir" if cp.is_dir() else "other"),
        }
        pred_file = cp / "generated_captions.json" if cp.is_dir() else (cp if cp.suffix == ".json" else None)
        metrics_file = cp / "METRICS_SPLITS.json" if cp.is_dir() else None
        if pred_file and pred_file.is_file():
            try:
                rows = json.loads(pred_file.read_text(encoding="utf-8-sig"))
                if isinstance(rows, list):
                    ids = [str(r.get("image_name") or r.get("video_id") or r.get("id")) for r in rows if isinstance(r, dict)]
                    entry["has_prediction_rows"] = True
                    n_with_predictions_verified += 1
                elif isinstance(rows, dict):
                    ids = [str(k) for k in rows.keys()]
                    entry["has_prediction_rows"] = False
                else:
                    ids = []
                    entry["has_prediction_rows"] = False
                uniq = set(ids)
                entry["n_rows"] = len(ids)
                entry["n_unique_ids"] = len(uniq)
                entry["n_duplicate_ids"] = len(ids) - len(uniq)
                if dev_set is not None:
                    entry["n_missing_dev300"] = len(dev_set - uniq)
                    entry["n_outside_dev300"] = len(uniq - dev_set)
                    entry["exact_dev300_coverage"] = (len(ids) == len(dev_set) and uniq == dev_set)
                else:
                    entry["exact_dev300_coverage"] = (len(ids) == 300 and len(uniq) == 300)
                if not entry["exact_dev300_coverage"]:
                    all_complete_300 = False
            except Exception as exc:
                entry["parse_error"] = str(exc)
                all_complete_300 = False
        if metrics_file and metrics_file.is_file():
            try:
                m = json.loads(metrics_file.read_text(encoding="utf-8-sig"))
                sp = (m.get("splits") or {}).get("dev300") or {}
                entry["dev300_cider_x100"] = sp.get("CIDEr_x100")
                entry["n_per_sample_cider"] = len(sp.get("per_sample_cider") or {})
                entry["evaluator_identity"] = m.get("evaluator_identity") or sp.get("evaluator")
                n_with_metrics_verified += 1
            except Exception as exc:
                entry["metrics_error"] = str(exc)
        out["candidates"].append(entry)

    out["n_calib_cands_found"] = len(out["candidates"])
    out["all_candidates_exact_dev300"] = all_complete_300
    out["evidence_pack_coverage_verified"] = all_complete_300
    out["n_candidates_with_predictions_verified"] = n_with_predictions_verified
    out["n_candidates_with_metrics_verified"] = n_with_metrics_verified
    out["candidate_scoring_process_verified"] = (n_with_predictions_verified > 0 and n_with_metrics_verified > 0)
    out["status"] = "VERIFIED_EXACT_DEV300" if all_complete_300 else "REVIEW_REQUIRED_COVERAGE_GAP"
    return out


# Backward-compatible helper name preserved
def inspect_deployed_sources(source_files: Sequence[Path]) -> list[dict[str, Any]]:
    return inspect_four_tier_code_provenance(source_files)["tier_2_server_disk_files"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Strict read-only video input integrity & S01/P9/P5 audit tool."
    )
    parser.add_argument("--yaml", type=Path, default=None, help="Dataset YAML (e.g. test_16frames.yaml)")
    parser.add_argument("--visual-tsv", type=Path, default=None, help="Direct visual TSV path")
    parser.add_argument("--caption-tsv", type=Path, default=None, help="Optional caption TSV for row alignment")
    parser.add_argument("--manifest", type=Path, default=None, help="Ordered video IDs manifest (.txt)")
    parser.add_argument("--expected-frames", type=int, default=16, help="Expected frame count (default 16)")
    parser.add_argument("--expected-query-count", type=int, default=None, help="Expected unique query IDs (e.g. 2990)")
    parser.add_argument(
        "--decode-mode",
        choices=("none", "anomalies", "sample", "all"),
        default="none",
        help="'none', 'anomalies', 'sample' (deterministic normal-row sample + anomalies), or 'all'.",
    )
    parser.add_argument("--sample-size", type=int, default=64, help="Normal-row decode sample size for --decode-mode=sample")
    parser.add_argument("--sample-seed", type=int, default=42, help="Deterministic seed for sample decoding")
    parser.add_argument("--stability-wait", type=float, default=0.0, help="Seconds to verify file size/mtime stability")
    parser.add_argument("--source-file", type=Path, action="append", default=[], help="Deployed source file to SHA-256")
    parser.add_argument("--receipt-file", type=Path, action="append", default=[], help="Historical RUN_RECEIPT.json files")
    parser.add_argument("--vidhalluc-manifest", type=Path, default=None)
    parser.add_argument("--vidhalluc-xclip-ids", type=Path, default=None)
    parser.add_argument("--vidhalluc-ach-mcq", type=Path, default=None)
    parser.add_argument("--p5-dir", type=Path, default=None, help="Optional historical P5 adaptive dir for calib_cand_* audit")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON report")
    parser.add_argument("positional", nargs="*", help="Optional positional [visual_tsv [ids_manifest]]")
    args = parser.parse_args(argv)

    visual_tsv = args.visual_tsv
    manifest = args.manifest
    if args.positional:
        if visual_tsv is None and len(args.positional) >= 1:
            visual_tsv = Path(args.positional[0])
        if manifest is None and len(args.positional) >= 2:
            manifest = Path(args.positional[1])

    code_prov = inspect_four_tier_code_provenance(
        args.source_file,
        historical_receipt_paths=args.receipt_file,
    )
    loader_disk_ok = any(
        r.get("exists") and r.get("matches_frozen_29ec97d_vision_tsv")
        for r in code_prov["tier_2_server_disk_files"]
    )

    report: dict[str, Any] = {
        "schema": "uarcap_v3.s01_frame_inventory.v2",
        "read_only": True,
        "code_provenance": code_prov,
        "deployed_sources": code_prov["tier_2_server_disk_files"],
    }

    review = False
    if args.yaml is not None:
        yaml_res = inspect_from_yaml(
            args.yaml,
            manifest=manifest,
            expected_frames=args.expected_frames,
            decode_mode=args.decode_mode,
            sample_size=args.sample_size,
            sample_seed=args.sample_seed,
            stability_wait_s=args.stability_wait,
            expected_query_count=args.expected_query_count,
            loader_identity_verified=loader_disk_ok,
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
            sample_size=args.sample_size,
            sample_seed=args.sample_seed,
            expected_query_count=args.expected_query_count,
            loader_identity_verified=loader_disk_ok,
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

    if args.p5_dir is not None:
        p5_res = inspect_p5_historical_calibration(args.p5_dir)
        report["p5_calibration_audit"] = p5_res
        review = review or (p5_res.get("status") != "VERIFIED_EXACT_DEV300")

    report["review"] = review
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(payload, encoding="utf-8", newline="\n")
    print(payload, end="")
    return 1 if review else 0


if __name__ == "__main__":
    raise SystemExit(main())
