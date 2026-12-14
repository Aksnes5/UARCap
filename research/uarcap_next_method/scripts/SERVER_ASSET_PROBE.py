#!/usr/bin/env python3
"""Read-Only Server Asset & Temporal-Feature Readiness Probe (Stage 0, P1-7 fixed).

Checks real Ubuntu A6000 production paths without starting GPU computation, modifying V3
state, or downloading models. Classifies every required asset strictly into:
  PASS | FAILED | BLOCKED | UNVERIFIED

Fixes P1-7:
- Supports `--runtime-config SERVER_RUNTIME_CONFIG.json` so certified bound paths ALWAYS
  take precedence over `default_server_path` (stale defaults never block valid bindings).
- Probes `/home/bn/uarcap_v3_runtime` first (with configurable override).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PKG_ROOT / "src"
for _p in (str(_PKG_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.atomic_io import (
    atomic_write_json,
    disk_free_gb,
    load_json,
    sha256_file,
    utc_now_iso,
)
from uarcap_next.common.gpu_lock import check_v3_research_hold_and_lock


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


def inspect_numpy_or_pt_feature_shape(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"status": "BLOCKED", "feature_kind": "MISSING", "shape": None}
    ext = path.suffix.lower()
    if ext == ".npy":
        try:
            arr = np.load(path, mmap_mode="r")
            shape = list(arr.shape)
            return {"status": "PASS", "feature_kind": _classify_shape(shape), "shape": shape, "dtype": str(arr.dtype)}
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
        return {"status": "UNVERIFIED", "feature_kind": "PYTORCH_ARCHIVE_NEEDS_SERVER_INSPECT", "size_bytes": path.stat().st_size}
    return {"status": "PASS", "feature_kind": "NON_TENSOR_ASSET", "size_bytes": path.stat().st_size}


def resolve_v3_coordination_paths(
    req: Mapping[str, Any],
    runtime_cfg: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Resolve real V3 runtime paths preferring runtime_cfg -> existing candidate root -> default."""
    cfg = runtime_cfg or {}
    v3_req = req.get("v3_coordination", {})
    gpu_lock = str(cfg.get("shared_gpu_lock_path") or v3_req.get("shared_gpu_lock_path") or "/home/bn/videoufo_research/gpu.lock")

    # Determine V3 runtime root
    v3_root_override = cfg.get("v3_runtime_root")
    chosen_root = None
    if v3_root_override:
        chosen_root = str(v3_root_override)
    else:
        for cand in v3_req.get("v3_runtime_root_candidates", ["/home/bn/uarcap_v3_runtime"]):
            if Path(cand).exists():
                chosen_root = str(cand)
                break
        if chosen_root is None:
            chosen_root = "/home/bn/uarcap_v3_runtime"

    hold_path = str(cfg.get("v3_research_hold_path") or (Path(chosen_root) / "RESEARCH_HOLD.json"))
    lock_path = str(cfg.get("v3_worker_lock_path") or (Path(chosen_root) / "v3_worker_singleton.lock"))
    replay_path = str(cfg.get("v3_30video_replay_receipt") or (Path(chosen_root) / "replay_30video" / "REPLAY_RECEIPT.json"))
    return {
        "v3_runtime_root": chosen_root,
        "v3_research_hold_path": hold_path,
        "v3_worker_lock_path": lock_path,
        "v3_30video_replay_receipt": replay_path,
        "shared_gpu_lock_path": gpu_lock,
    }


def probe_server_assets(
    requirements_path: Path,
    *,
    runtime_config: Mapping[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    req = load_json(requirements_path)
    rcfg = dict(runtime_config or {})
    results: dict[str, Any] = {}
    counts = {"PASS": 0, "FAILED": 0, "BLOCKED": 0, "UNVERIFIED": 0}

    for item in req.get("assets", []):
        aid = item["asset_id"]
        rcfg_key = item.get("runtime_cfg_key")
        bound_val = rcfg.get(rcfg_key) if rcfg_key else None
        path_str = str(bound_val) if bound_val else str(item.get("default_server_path", ""))
        path_source = "runtime_config_bound" if bound_val else "default_server_path"
        mandatory = bool(item.get("mandatory_for_primary_b", False))
        p = Path(path_str) if path_str else None

        if dry_run:
            entry = {
                "asset_id": aid,
                "path": path_str,
                "path_source": path_source,
                "mandatory_for_primary_b": mandatory,
                "auto_buildable_in_stage0b": bool(item.get("auto_buildable_in_stage0b", False)),
                "status": "UNVERIFIED",
                "reason": "dry_run_mode_local_laptop_not_server",
            }
        elif p is None or not p.exists():
            entry = {
                "asset_id": aid,
                "path": path_str,
                "path_source": path_source,
                "mandatory_for_primary_b": mandatory,
                "auto_buildable_in_stage0b": bool(item.get("auto_buildable_in_stage0b", False)),
                "status": "BLOCKED" if mandatory else "UNVERIFIED",
                "reason": "path_not_found_on_current_host",
            }
        else:
            entry = {
                "asset_id": aid,
                "path": str(p),
                "path_source": path_source,
                "mandatory_for_primary_b": mandatory,
                "auto_buildable_in_stage0b": bool(item.get("auto_buildable_in_stage0b", False)),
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

    v3_paths = resolve_v3_coordination_paths(req, rcfg)
    v3_coord = (
        {"status": "UNVERIFIED", "resolved_paths": v3_paths, "reason": "dry_run_mode"}
        if dry_run
        else {
            **check_v3_research_hold_and_lock(
                v3_hold_path=v3_paths["v3_research_hold_path"],
                v3_worker_lock_path=v3_paths["v3_worker_lock_path"],
                shared_gpu_lock_path=v3_paths["shared_gpu_lock_path"],
            ),
            "resolved_paths": v3_paths,
        }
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
        "schema_version": "uarcap_next_server_asset_probe_v2",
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
    default_req = _PKG_ROOT / "SERVER_ASSET_REQUIREMENTS.json"
    parser.add_argument("--asset-requirements", type=Path, default=default_req)
    parser.add_argument("--runtime-config", type=Path, default=None, help="Optional SERVER_RUNTIME_CONFIG.json overriding defaults.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Report UNVERIFIED without touching server paths.")
    args = parser.parse_args(argv)

    rcfg = load_json(args.runtime_config) if (args.runtime_config and args.runtime_config.is_file()) else None
    report = probe_server_assets(args.asset_requirements, runtime_config=rcfg, dry_run=args.dry_run)
    if args.output is not None:
        atomic_write_json(args.output, report)
    print(f"[SERVER_ASSET_PROBE] overall_status={report['overall_status']} counts={report['status_counts']}")
    return 0 if report["overall_status"] in {"PASS", "PASS_WITH_UNVERIFIED_OPTIONAL", "UNVERIFIED"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
