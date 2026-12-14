#!/usr/bin/env python3
"""Read-Only Server Asset & Temporal-Feature Readiness Probe (Stage 0).

Checks real Ubuntu A6000 production paths without starting GPU computation, modifying V3
state, or downloading models. Classifies every required asset strictly into:
  PASS | FAILED | BLOCKED | UNVERIFIED

Explicitly inspects visual feature tensor shapes to distinguish:
  - video_pooled_only (e.g. [N, D] -> CANNOT support local temporal intervention alone)
  - per_frame_features (e.g. [N, 16, D])
  - temporal_window_features (e.g. [N, W, D])
  - evcap_frame_qformer_cache (e.g. [16, 32, 768])
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from uarcap_next.common.atomic_io import (
    atomic_write_json,
    disk_free_gb,
    load_json,
    sha256_file,
    utc_now_iso,
)
from uarcap_next.common.gpu_lock import check_v3_research_hold_and_lock


def inspect_numpy_or_pt_feature_shape(path: Path) -> dict[str, Any]:
    """Inspect visual feature file without loading multi-GB tensors into GPU."""
    if not path.exists():
        return {"status": "BLOCKED", "feature_kind": "MISSING", "shape": None}
    ext = path.suffix.lower()
    if ext == ".npy":
        try:
            arr = np.load(path, mmap_mode="r")
            shape = list(arr.shape)
            dtype = str(arr.dtype)
            kind = _classify_shape(shape)
            return {"status": "PASS", "feature_kind": kind, "shape": shape, "dtype": dtype}
        except Exception as exc:
            return {"status": "FAILED", "feature_kind": "CORRUPT_NPY", "error": repr(exc)}
    if ext == ".npz":
        try:
            with np.load(path) as data:
                keys = list(data.files)
                first_shape = list(data[keys[0]].shape) if keys else []
            return {
                "status": "PASS",
                "feature_kind": _classify_shape(first_shape),
                "n_keys": len(keys),
                "sample_shape": first_shape,
            }
        except Exception as exc:
            return {"status": "FAILED", "feature_kind": "CORRUPT_NPZ", "error": repr(exc)}
    if ext in {".pt", ".pth"}:
        return {
            "status": "UNVERIFIED",
            "feature_kind": "PYTORCH_ARCHIVE_NEEDS_SERVER_INSPECT",
            "size_bytes": path.stat().st_size,
        }
    return {
        "status": "PASS",
        "feature_kind": "NON_TENSOR_ASSET",
        "size_bytes": path.stat().st_size,
    }


def _classify_shape(shape: list[int]) -> str:
    if len(shape) == 2:
        return "video_pooled_only_no_local_temporal_window"
    if len(shape) == 3 and shape[1] in {8, 12, 16, 32}:
        return "per_frame_or_window_temporal_features"
    if len(shape) == 3 and shape[0] == 16 and shape[1] == 32 and shape[2] == 768:
        return "evcap_frame_qformer_cache_16x32x768"
    if len(shape) == 4 and shape[1] == 16:
        return "batched_evcap_frame_qformer_cache"
    return f"unknown_ndim_{len(shape)}"


def probe_server_assets(
    requirements_path: Path,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    req = load_json(requirements_path)
    results: dict[str, Any] = {}
    counts = {"PASS": 0, "FAILED": 0, "BLOCKED": 0, "UNVERIFIED": 0}

    for item in req.get("assets", []):
        aid = item["asset_id"]
        path_str = item.get("default_server_path", "")
        mandatory = bool(item.get("mandatory_for_primary_b", False))
        p = Path(path_str) if path_str else None

        if dry_run:
            entry = {
                "asset_id": aid,
                "path": path_str,
                "mandatory_for_primary_b": mandatory,
                "status": "UNVERIFIED",
                "reason": "dry_run_mode_local_laptop_not_server",
            }
        elif p is None or not p.exists():
            entry = {
                "asset_id": aid,
                "path": path_str,
                "mandatory_for_primary_b": mandatory,
                "status": "BLOCKED" if mandatory else "UNVERIFIED",
                "reason": "path_not_found_on_current_host",
            }
        else:
            entry = {
                "asset_id": aid,
                "path": str(p),
                "mandatory_for_primary_b": mandatory,
                "is_dir": p.is_dir(),
                "status": "PASS",
            }
            if p.is_file():
                entry["size_bytes"] = p.stat().st_size
                if item.get("compute_sha256", False) and p.stat().st_size <= 500 * 1024 * 1024:
                    entry["sha256"] = sha256_file(p)
                if item.get("inspect_feature_shape", False):
                    entry["feature_inspection"] = inspect_numpy_or_pt_feature_shape(p)
                    if entry["feature_inspection"]["status"] == "FAILED":
                        entry["status"] = "FAILED"

        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        results[aid] = entry

    # Runtime environment & GPU check (read-only)
    env_info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "disk_free_gb_cwd": round(disk_free_gb(Path.cwd()), 2),
        "torch_available": False,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gib": None,
    }
    try:
        import torch  # type: ignore

        env_info["torch_available"] = True
        env_info["torch_version"] = str(torch.__version__)
        env_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env_info["gpu_name"] = props.name
            env_info["gpu_vram_gib"] = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass

    v3_hold_path = req.get("v3_coordination", {}).get("v3_research_hold_path")
    v3_lock_path = req.get("v3_coordination", {}).get("v3_worker_lock_path")
    gpu_lock_path = req.get("v3_coordination", {}).get("shared_gpu_lock_path", "/home/bn/videoufo_research/gpu.lock")

    v3_coord = (
        {"status": "UNVERIFIED", "reason": "dry_run_mode"}
        if dry_run
        else check_v3_research_hold_and_lock(
            v3_hold_path=v3_hold_path,
            v3_worker_lock_path=v3_lock_path,
            shared_gpu_lock_path=gpu_lock_path,
        )
    )

    if dry_run:
        overall = "UNVERIFIED"
    elif counts["FAILED"] > 0:
        overall = "FAILED"
    elif counts["BLOCKED"] > 0:
        overall = "BLOCKED"
    elif counts["UNVERIFIED"] > 0:
        overall = "PASS_WITH_UNVERIFIED_OPTIONAL"
    else:
        overall = "PASS"

    return {
        "schema_version": "uarcap_next_server_asset_probe_v1",
        "probed_at_utc": utc_now_iso(),
        "dry_run": dry_run,
        "overall_status": overall,
        "status_counts": counts,
        "environment": env_info,
        "v3_coordination": v3_coord,
        "assets": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only server asset probe for UARCap next-method.")
    default_req = Path(__file__).resolve().parents[1] / "SERVER_ASSET_REQUIREMENTS.json"
    parser.add_argument("--asset-requirements", type=Path, default=default_req)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Report UNVERIFIED without touching server paths.")
    args = parser.parse_args(argv)

    report = probe_server_assets(args.asset_requirements, dry_run=args.dry_run)
    if args.output is not None:
        atomic_write_json(args.output, report)
    print(f"[SERVER_ASSET_PROBE] overall_status={report['overall_status']} counts={report['status_counts']}")
    return 0 if report["overall_status"] in {"PASS", "PASS_WITH_UNVERIFIED_OPTIONAL", "UNVERIFIED"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
