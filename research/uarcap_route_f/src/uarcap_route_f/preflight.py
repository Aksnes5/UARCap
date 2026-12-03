"""BN Server preflight integrity checker for UARCap Route F.

Never assumes server assets exist from Windows development hosts; verifies every required
model weight, cache directory, official dataset file, video clip, GPU state, and disk budget
at runtime on the target machine and emits `PREFLIGHT_RECEIPT.json`.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
import subprocess
from typing import Any

from .config import RouteFConfig
from .io_utils import (
    atomic_write_json,
    query_nvidia_smi_compute_pids,
    read_jsonl,
    resolve_git_sha,
    sha256_file,
    sha256_file_stream,
    utcnow,
)


def _check_python_imports(modules: tuple[str, ...] = ("torch", "transformers", "cv2", "PIL", "einops", "numpy", "scipy")) -> dict[str, bool]:
    return {m: importlib.util.find_spec(m) is not None for m in modules}


def _query_gpu_summary(gpu_uuid: str | None = None) -> dict[str, Any]:
    cmd = ["nvidia-smi"]
    if gpu_uuid:
        cmd.extend(["-i", gpu_uuid])
    cmd.extend(["--query-gpu=uuid,name,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader"])
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=10).strip()
        return {"available": True, "raw": out, "error": None}
    except Exception as exc:
        return {"available": False, "raw": "", "error": str(exc)}


def run_preflight(
    cfg: RouteFConfig,
    pilot_manifest_path: Path,
    formal_manifest_path: Path,
    out_receipt_path: Path,
    *,
    path_overrides: dict[str, str] | None = None,
    verify_checkpoint_sha: bool = True,
    require_gpu: bool = True,
    source_git_sha: str | None = None,
) -> dict[str, Any]:
    """Verify all BN server assets, SHA-256 digests, videos, GPU, and disk headroom."""
    sp = cfg.platform_paths("server")
    if path_overrides:
        sp.update({k: v for k, v in path_overrides.items() if v is not None})

    checks: dict[str, Any] = {}
    blocking_reasons: list[str] = []

    def _req_path(label: str, path_str: str, is_dir: bool = False) -> Path:
        p = Path(path_str)
        exists = p.is_dir() if is_dir else p.is_file()
        checks[label] = {"path": str(p), "exists": exists, "type": "dir" if is_dir else "file"}
        if not exists:
            blocking_reasons.append(f"MISSING_ASSET:{label}:{p}")
        return p

    ckpt_p = _req_path("checkpoint_path", sp["checkpoint_path"], is_dir=False)
    _req_path("vicuna_dir", sp["vicuna_dir"], is_dir=True)
    _req_path("evcap_work_dir", sp["evcap_work_dir"], is_dir=True)
    _req_path("torch_home", sp["torch_home"], is_dir=True)
    _req_path("hf_cache", sp["hf_cache"], is_dir=True)
    _req_path("video_feature_dir", sp["video_feature_dir"], is_dir=True)
    vdir_p = _req_path("vidhalluc_video_dir", sp["vidhalluc_video_dir"], is_dir=True)
    _req_path("vidhalluc_ach_mcq_json", sp["vidhalluc_ach_mcq_json"], is_dir=False)
    src_m_p = _req_path("source_clean_manifest", sp["source_clean_manifest"], is_dir=False)

    # Checkpoint SHA-256 verification
    expected_ckpt_sha = str(cfg.model["checkpoint_sha256"])
    ckpt_sha_ok = False
    actual_ckpt_sha = None
    if ckpt_p.is_file():
        if verify_checkpoint_sha:
            actual_ckpt_sha = sha256_file_stream(ckpt_p)
            ckpt_sha_ok = actual_ckpt_sha == expected_ckpt_sha
            if not ckpt_sha_ok:
                blocking_reasons.append(f"CHECKPOINT_SHA_MISMATCH:expected={expected_ckpt_sha}:actual={actual_ckpt_sha}")
        else:
            ckpt_sha_ok = True
    checks["checkpoint_sha256"] = {
        "expected": expected_ckpt_sha,
        "actual": actual_ckpt_sha,
        "verified": verify_checkpoint_sha,
        "ok": ckpt_sha_ok,
    }

    # Source clean manifest LF SHA-256 verification
    expected_src_sha = str(cfg.sample_plan["source_manifest_expected_lf_sha256"])
    src_sha_ok = False
    actual_src_sha = None
    if src_m_p.is_file():
        actual_src_sha = sha256_file(src_m_p, normalize_crlf=True)
        src_sha_ok = actual_src_sha == expected_src_sha
        if not src_sha_ok:
            blocking_reasons.append(f"SOURCE_MANIFEST_SHA_MISMATCH:expected={expected_src_sha}:actual={actual_src_sha}")
    checks["source_clean_manifest_sha256"] = {
        "expected": expected_src_sha,
        "actual": actual_src_sha,
        "ok": src_sha_ok,
    }

    # Route F frozen manifests + video clip existence audit
    video_audit: dict[str, Any] = {}
    for split_label, mpath in (("pilot", Path(pilot_manifest_path)), ("formal", Path(formal_manifest_path))):
        if not mpath.is_file():
            blocking_reasons.append(f"MISSING_ROUTE_F_MANIFEST:{split_label}:{mpath}")
            video_audit[split_label] = {"manifest_exists": False}
            continue
        rows = read_jsonl(mpath)
        clips = sorted({str(r["query_clip"]) for r in rows})
        missing_clips = [c for c in clips if not (vdir_p / f"{c}.mp4").is_file()]
        video_audit[split_label] = {
            "manifest_exists": True,
            "manifest_sha256": sha256_file(mpath),
            "n_items": len(rows),
            "n_unique_clips": len(clips),
            "missing_clips_count": len(missing_clips),
            "missing_clips_sample": missing_clips[:10],
        }
        if missing_clips:
            blocking_reasons.append(f"MISSING_VIDEOS:{split_label}:{len(missing_clips)}_of_{len(clips)}")
    checks["video_clip_audit"] = video_audit

    # Python dependencies check
    py_mods = _check_python_imports()
    checks["python_imports"] = py_mods
    if require_gpu:
        missing_mods = [m for m, ok in py_mods.items() if not ok]
        if missing_mods:
            blocking_reasons.append(f"MISSING_PYTHON_PACKAGES:{','.join(missing_mods)}")

    # GPU check (non-destructive)
    gpu_info = _query_gpu_summary(sp.get("gpu_uuid"))
    apps_ok, active_apps, apps_msg = query_nvidia_smi_compute_pids(sp.get("gpu_uuid"))
    checks["gpu"] = {
        "summary": gpu_info,
        "active_compute_apps_ok": apps_ok,
        "active_compute_apps": active_apps,
        "active_compute_apps_msg": apps_msg,
    }
    if require_gpu and not gpu_info["available"]:
        blocking_reasons.append(f"GPU_UNAVAILABLE:{gpu_info['error']}")

    # Disk space check
    rt_root = Path(sp["runtime_root"])
    disk_probe = rt_root if rt_root.exists() else Path(out_receipt_path).resolve().parent
    disk_probe.mkdir(parents=True, exist_ok=True)
    du = shutil.disk_usage(disk_probe)
    free_gb = du.free / (1024.0**3)
    min_gb = float(cfg.runtime_limits["min_free_disk_gb"])
    checks["disk"] = {
        "probe_path": str(disk_probe),
        "free_gb": round(free_gb, 2),
        "min_required_gb": min_gb,
        "ok": free_gb >= min_gb,
    }
    if free_gb < min_gb:
        blocking_reasons.append(f"LOW_DISK_SPACE:{free_gb:.2f}GB<{min_gb:.2f}GB")

    status = "PASS" if not blocking_reasons else "BLOCKED_EXTERNAL"
    receipt = {
        "schema": "uarcap_route_f.preflight_receipt.v1",
        "generated_utc": utcnow(),
        "status": status,
        "source_git_sha": resolve_git_sha(explicit_sha=source_git_sha),
        "blocking_reasons": blocking_reasons,
        "checks": checks,
    }
    atomic_write_json(out_receipt_path, receipt)
    return receipt
