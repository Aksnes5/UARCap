"""BN server read-only preflight verification for UARCap Package 2 (G1-2x2 + E-Real)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from .io_utils import (
    atomic_write_json,
    query_nvidia_smi_summary,
    read_json,
    resolve_git_sha,
    sha256_file,
    utcnow,
    verify_sha256sums_file,
)


def _check_path(path_str: str, expect_dir: bool = False) -> dict[str, Any]:
    p = Path(path_str)
    exists = p.is_dir() if expect_dir else p.is_file()
    return {"path": path_str, "expect_dir": expect_dir, "exists": exists}


def run_preflight(
    *,
    config_path: Path,
    package_root: Path,
    out_receipt_path: Path,
    verify_heavy_sha: bool = True,
    expected_git_sha: str | None = None,
) -> dict[str, Any]:
    cfg = read_json(config_path)
    bn = cfg["bn_paths"]
    shas = cfg["expected_sha256"]
    blocking: list[str] = []
    checks: dict[str, Any] = {}

    git_sha = resolve_git_sha(package_root)
    checks["git_commit_sha"] = {
        "actual": git_sha,
        "expected": expected_git_sha,
        "ok": (git_sha != "UNAVAILABLE_OUTSIDE_GIT") and (expected_git_sha is None or git_sha == expected_git_sha.lower()),
    }
    if not checks["git_commit_sha"]["ok"]:
        blocking.append(f"GIT_SHA_MISMATCH_OR_UNAVAILABLE: actual={git_sha}, expected={expected_git_sha}")

    pkg_sha_check = verify_sha256sums_file(package_root)
    checks["package_sha256sums"] = pkg_sha_check
    if not pkg_sha_check["ok"]:
        blocking.append(
            f"PACKAGE_SHA256SUMS_FAILED: missing={pkg_sha_check['missing']}, mismatched={len(pkg_sha_check['mismatched'])}"
        )

    file_specs = [
        ("evcap_eval_script", bn["evcap_eval_script"], False),
        ("evcap_checkpoint", bn["evcap_checkpoint"], False),
        ("msrvtt_test_yaml", bn["msrvtt_test_yaml"], False),
        ("msrvtt_frame_tsv", bn["msrvtt_frame_tsv"], False),
        ("msrvtt_videodatainfo", bn["msrvtt_videodatainfo"], False),
        ("external_test_d7_cap", bn["external_test_d7_cap"], False),
        ("external_test_d7_sims", bn["external_test_d7_sims"], False),
        ("frozen_A1_pred_or_zip", bn["frozen_A1_pred_or_zip"], False),
        ("frozen_A7_pred_or_zip", bn["frozen_A7_pred_or_zip"], False),
        ("vidhalluc_ach_mcq_json", bn["vidhalluc_ach_mcq_json"], False),
        ("v3_qwen_script", bn["v3_qwen_script"], False),
        ("v3_mistral_script", bn["v3_mistral_script"], False),
        ("v3_videollama_script", bn["v3_videollama_script"], False),
        ("python_modern", bn["python_modern"], False),
        ("python_videollama", bn["python_videollama"], False),
    ]
    dir_specs = [
        ("vicuna_dir", bn["vicuna_dir"], True),
        ("torch_home", bn["torch_home"], True),
        ("hf_cache", bn["hf_cache"], True),
        ("evcap_work_dir", bn["evcap_work_dir"], True),
        ("video_feature_dir", bn["video_feature_dir"], True),
        ("vidhalluc_video_dir", bn["vidhalluc_video_dir"], True),
        ("model_qwen38_27b", bn["model_paths"]["qwen38"], True),
        ("model_qwen35_27b", bn["model_paths"]["qwen35_27b"], True),
        ("model_qwen35_9b", bn["model_paths"]["qwen35_9b"], True),
        ("model_mistral_24b", bn["model_paths"]["mistral"], True),
    ]
    file_specs.append(("evcap_prompt_path", str(Path(bn["evcap_work_dir"]) / bn["evcap_prompt_path"]), False))

    for key, pstr, is_dir in file_specs + dir_specs:
        c = _check_path(pstr, expect_dir=is_dir)
        checks[key] = c
        if not c["exists"]:
            blocking.append(f"MISSING_PATH: {key} ({pstr})")

    man_meta = read_json(package_root / "manifests" / "EREAL_MANIFEST_META.json")
    for mkey, fname, exp_sha in [
        ("ereal_formal_manifest", "EREAL_600_MANIFEST.jsonl", man_meta["formal_manifest_sha256"]),
        ("ereal_smoke_manifest", "EREAL_SMOKE30_MANIFEST.jsonl", man_meta["smoke_manifest_sha256"]),
    ]:
        mp = package_root / "manifests" / fname
        if not mp.exists():
            checks[mkey] = {"exists": False, "ok": False}
            blocking.append(f"MISSING_MANIFEST: {mp}")
        else:
            actual = sha256_file(mp, normalize_lf=True)
            ok = actual == exp_sha
            checks[mkey] = {"exists": True, "expected": exp_sha, "actual": actual, "ok": ok}
            if not ok:
                blocking.append(f"MANIFEST_SHA_MISMATCH: {fname}")

    sha_checks = [
        ("evcap_eval_script_sha256", bn["evcap_eval_script"], shas["evcap_eval_script"]),
        ("msrvtt_test_yaml_sha256", bn["msrvtt_test_yaml"], shas["msrvtt_test_yaml"]),
        ("frozen_A1_predictions_sha256", bn["frozen_A1_pred_or_zip"], shas["frozen_A1_predictions"]),
        ("frozen_A7_predictions_sha256", bn["frozen_A7_pred_or_zip"], shas["frozen_A7_predictions"]),
    ]
    if verify_heavy_sha:
        sha_checks.append(("evcap_checkpoint_sha256", bn["evcap_checkpoint"], shas["evcap_checkpoint"]))
        sha_checks.append(("msrvtt_frame_tsv_sha256", bn["msrvtt_frame_tsv"], shas["msrvtt_frame_tsv"]))
    for key, pstr, exp in sha_checks:
        p = Path(pstr)
        if not p.is_file():
            checks[key] = {"expected": exp, "actual": None, "ok": False}
            blocking.append(f"SHA_TARGET_MISSING: {key} ({pstr})")
        else:
            actual = sha256_file(p)
            ok = actual == exp
            checks[key] = {"expected": exp, "actual": actual, "ok": ok}
            if not ok:
                blocking.append(f"SHA_MISMATCH: {key}")

    for env_key, py_path, mods in [
        ("env_modern_imports", bn["python_modern"], "import torch, transformers, vllm, cv2, numpy, scipy"),
        ("env_videollama_imports", bn["python_videollama"], "import torch, transformers, cv2, einops, numpy, scipy"),
    ]:
        if Path(py_path).is_file():
            proc = subprocess.run([py_path, "-c", mods], capture_output=True, text=True, timeout=30)
            ok = proc.returncode == 0
            checks[env_key] = {"ok": ok, "stderr": proc.stderr.strip()[:300]}
            if not ok:
                blocking.append(f"ENV_IMPORT_FAILED: {env_key}")

    # Technical gate: Java + Stanford PTBTokenizer + pycocoevalcap Cider (required for official G1 evaluation)
    java_bin = shutil.which("java")
    if not java_bin:
        checks["java_runtime"] = {"ok": False, "path": None, "error": "java not found in PATH"}
        blocking.append("JAVA_UNAVAILABLE_FOR_PTB_TOKENIZER")
    else:
        try:
            jproc = subprocess.run([java_bin, "-version"], capture_output=True, text=True, timeout=15)
            j_ok = jproc.returncode == 0
            checks["java_runtime"] = {
                "ok": j_ok,
                "path": java_bin,
                "version_line": (jproc.stderr or jproc.stdout).strip().splitlines()[0][:200] if (jproc.stderr or jproc.stdout).strip() else "",
            }
            if not j_ok:
                blocking.append("JAVA_VERSION_CHECK_FAILED")
        except Exception as exc:
            checks["java_runtime"] = {"ok": False, "path": java_bin, "error": str(exc)}
            blocking.append(f"JAVA_CHECK_ERROR: {exc}")

    ptb_probe_code = (
        "from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer; "
        "from pycocoevalcap.cider.cider import Cider; "
        "tok = PTBTokenizer(); "
        "gts = tok.tokenize({'v1': [{'caption': 'a person is riding a bike'}]}); "
        "res = tok.tokenize({'v1': [{'caption': 'a person is riding a bike'}]}); "
        "s, _ = Cider().compute_score(gts, res); "
        "assert s is not None and float(s) >= 0.0, f'bad cider {s}'; "
        "print(f'PTB_CIDER_OK:{float(s):.4f}')"
    )
    py_vl = Path(bn["python_videollama"])
    if py_vl.is_file():
        try:
            pproc = subprocess.run([str(py_vl), "-c", ptb_probe_code], capture_output=True, text=True, timeout=45)
            p_ok = pproc.returncode == 0 and "PTB_CIDER_OK:" in pproc.stdout
            checks["ptb_cider_gate"] = {
                "ok": p_ok,
                "python": str(py_vl),
                "stdout": pproc.stdout.strip()[:200],
                "stderr": pproc.stderr.strip()[:300],
            }
            if not p_ok:
                blocking.append("PTB_CIDER_JAVA_GATE_FAILED")
        except Exception as exc:
            checks["ptb_cider_gate"] = {"ok": False, "python": str(py_vl), "error": str(exc)}
            blocking.append(f"PTB_CIDER_JAVA_GATE_ERROR: {exc}")
    else:
        checks["ptb_cider_gate"] = {"ok": False, "python": str(py_vl), "error": "python_videollama missing"}
        blocking.append("PTB_CIDER_PYTHON_MISSING")

    rt_root = Path(bn["runtime_root"])
    probe_dir = rt_root if rt_root.exists() else rt_root.parent
    if probe_dir.exists():
        free_gb = round(shutil.disk_usage(probe_dir).free / (1024.0 ** 3), 2)
        min_gb = float(cfg["guards"]["min_free_disk_gb"])
        disk_ok = free_gb >= min_gb
        checks["disk"] = {"probe_path": str(probe_dir), "free_gb": free_gb, "min_required_gb": min_gb, "ok": disk_ok}
        if not disk_ok:
            blocking.append(f"LOW_DISK: {free_gb} GB < {min_gb} GB")
    else:
        checks["disk"] = {"probe_path": str(probe_dir), "ok": False}
        blocking.append(f"DISK_PROBE_DIR_MISSING: {probe_dir}")

    gpu_info = query_nvidia_smi_summary()
    checks["gpu"] = gpu_info
    if not gpu_info["available"]:
        blocking.append("GPU_UNAVAILABLE")
    elif gpu_info["active_compute_apps"]:
        blocking.append(f"GPU_BUSY_FOREIGN_APPS: {gpu_info['active_compute_apps']}")

    status = "PASS" if not blocking else "FAIL"
    receipt = {
        "schema": "uarcap_pkg2.preflight_receipt.v1",
        "generated_utc": utcnow(),
        "git_commit_sha": git_sha,
        "status": status,
        "blocking_reasons": blocking,
        "checks": checks,
    }
    atomic_write_json(out_receipt_path, receipt)
    return receipt
