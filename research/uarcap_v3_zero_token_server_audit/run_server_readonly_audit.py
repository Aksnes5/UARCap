#!/usr/bin/env python3
"""Zero-Token Deterministic Read-Only Production Server Audit Runner for UARCap V3.

Runs 7 strictly read-only, zero-GPU, zero-LLM-token diagnostic modules (A–G) on an Ubuntu A6000
production host without perturbing the live GPU Worker:
  A: S01 Real Production Video Input & 4-Tier Loader Identity
  B: P5 Historical dev300 Calibration (`calib_cand_*`) Audit
  C: F4/F5 Real Input Evidence & Token Budget Audit (CPU tokenizer only if local)
  D: Runtime Identity, Model Load Audit Logs, GPU Lock & Service Audit (no debugger, no environ)
  E: Cross-Split 4-Pair High-Overlap Media Metadata & X-CLIP Cosine Audit (CPU only)
  F: P7 MSVD & P9 VidHalluc (600-question -> 598-video) Real Asset Inventory
  G: M4/M5 Zero-GPU Recovery Readiness Audit (no DAG mutation)

Produces a sanitized, SHA-256-verified archive ready for return to the local laptop.
"""

from __future__ import annotations

import os

# Hard resource/offline guards BEFORE importing numpy/transformers/PIL
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import concurrent.futures
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import resource  # Linux/POSIX only
except ImportError:  # pragma: no cover (Windows)
    resource = None  # type: ignore

SCRIPT_DIR = Path(__file__).resolve().parent
S01_DIR = SCRIPT_DIR.parent / "uarcap_v3_offline_development" / "S01_VIDEO_INPUT_AUDIT"
if S01_DIR.is_dir() and str(S01_DIR) not in sys.path:
    sys.path.insert(0, str(S01_DIR))

from FRAME_INVENTORY_TOOL import (  # type: ignore
    FROZEN_29EC97D_VISION_TSV_SHA256,
    inspect_four_tier_code_provenance,
    inspect_from_yaml,
    inspect_p5_historical_calibration,
    inspect_single_visual_tsv,
    inspect_vidhalluc_alignment,
    sha256_file_stream,
)

SECRET_CONTENT_REGEXES = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
)
PROHIBITED_OUT_GLOBS = (
    "*.pt",
    "*.pth",
    "*.bin",
    "*.safetensors",
    "*.mp4",
    "*.avi",
    "*.mkv",
    "*.npy",
    "*.npz",
    "*secret*",
    "*credential*",
    "*id_rsa*",
    "*.pem",
    "*.key",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json_safe(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def run_cmd_readonly(cmd: Sequence[str], timeout: float = 10.0) -> dict[str, Any]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return {"returncode": p.returncode, "stdout": p.stdout.strip()[:4000], "stderr": p.stderr.strip()[:1000]}
    except Exception as exc:
        return {"returncode": -1, "error": f"{type(exc).__name__}:{exc}"}


def _flatten_server_paths(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested `server_paths.json` (`original_assets` + top-level keys) cleanly (Section 5.7)."""
    flat: dict[str, Any] = {}
    orig_assets = raw.get("original_assets")
    if isinstance(orig_assets, Mapping):
        for k, v in orig_assets.items():
            flat.setdefault(k, v)
    for k, v in raw.items():
        if k != "original_assets":
            flat.setdefault(k, v)
    # Harmonize known production key aliases with audit lookup keys
    aliases = {
        "msrvtt_test_yaml": ("test_yaml_16frames",),
        "vicuna_dir": ("vicuna_tokenizer_dir",),
        "prompt_path": ("prompt_original",),
        "msrvtt_test_video_xclip_npy": ("msrvtt_query_video_emb_fp16",),
        "msrvtt_test_video_xclip_ids": ("msrvtt_query_ids_txt",),
        "msvd_indomain_pool": ("msvd_indomain_rerank",),
        "msvd_videoufo_pool": ("msvd_external_top20",),
        "vidhalluc_manifest": ("vidhalluc_base_manifest",),
        "vidhalluc_ach_mcq": ("vidhalluc_ach_mcq_json",),
        "vidhalluc_xclip_ids": ("vidhalluc_query_ids_txt",),
        "vidhalluc_xclip_video_npy": ("vidhalluc_query_video_emb_fp16",),
        "vidhalluc_xclip_imgfeat_npy": ("vidhalluc_query_imgfeat_fp16",),
    }
    for target_k, src_keys in aliases.items():
        if target_k not in flat:
            for sk in src_keys:
                if sk in flat:
                    flat[target_k] = flat[sk]
                    break
    return flat


def _classify_dag_task_query_dataset(task: Mapping[str, Any]) -> str:
    """Distinguish query-video dataset from retrieval database (Section 5.2)."""
    ttype = str(task.get("task_type") or "")
    phase = str(task.get("phase") or "")
    tid = str(task.get("task_id") or "")
    if ttype in ("prep", "prep_retrieval", "prep_rerank", "prep_p2_assets", "prep_nested_chain", "prep_p8a", "prep_p8b", "milestone_delivery", "preflight", "analysis", "final_report") or phase in ("DELIVERY", "FINAL", "PREFLIGHT"):
        return "NON_EVAL"
    if phase == "P7" or ttype == "eval_msvd_670" or "msvd" in tid.lower():
        return "MSVD_670"
    if phase == "P9" or ttype == "eval_vidhalluc" or "vidhalluc" in tid.lower():
        return "VIDHALLUC_600"
    if phase in ("P0", "P1", "P2", "P3", "P4A", "P4B", "P5", "P6", "P8A", "P8B", "P10") or ttype in ("eval_2990", "eval_fusion_2990", "dev300_qfes_gate", "fusion_gate"):
        return "MSRVTT_2990"
    return "UNKNOWN"


def _extract_dag_tasks(dag_data: Any) -> list[dict[str, Any]]:
    """Support both TASK_STATUS_FULL.json (list of tasks) and DAG_STATE.json (dict of task_id -> task)."""
    if not isinstance(dag_data, dict):
        return []
    tasks_raw = dag_data.get("tasks")
    if isinstance(tasks_raw, list):
        return [t for t in tasks_raw if isinstance(t, dict)]
    if isinstance(tasks_raw, dict):
        out = []
        for k, v in tasks_raw.items():
            if isinstance(v, dict):
                row = dict(v)
                row.setdefault("task_id", str(k))
                out.append(row)
        return out
    return []


def auto_discover_paths(
    cfg: Mapping[str, Any],
    runtime_root_arg: Path | None,
    repo_root_arg: Path | None,
    production_runtime_root_arg: Path | None = None,
) -> dict[str, Any]:
    """Auto-discover production runtime root, evidence copy root, repo root, and nested server_paths.json."""
    prod_rt = production_runtime_root_arg
    if prod_rt is None:
        for cand in cfg.get("default_runtime_roots", []):
            if Path(cand).is_dir():
                prod_rt = Path(cand)
                break
    evidence_rt = runtime_root_arg or prod_rt
    if prod_rt is None:
        prod_rt = evidence_rt

    repo_root = repo_root_arg
    if repo_root is None:
        for cand in cfg.get("default_repo_roots", []):
            if Path(cand).is_dir():
                repo_root = Path(cand)
                break

    # Load server_paths.json / p9_candidate.json with native nested `original_assets` flattening (5.7)
    server_paths: dict[str, Any] = {}
    server_paths_sources: list[str] = []
    if repo_root is not None:
        for rel in cfg.get("server_paths_config_candidates", []):
            p = repo_root / rel
            if p.is_file():
                d = read_json_safe(p)
                if isinstance(d, dict):
                    for k, v in _flatten_server_paths(d).items():
                        server_paths.setdefault(k, v)
                    server_paths_sources.append(str(p))

    # Check recent RUN_RECEIPT.json files across evidence_rt (or prod_rt)
    receipt_paths: list[Path] = []
    discovered_from_receipts: dict[str, str] = {}
    for base_rt in (evidence_rt, prod_rt):
        if base_rt is not None and (base_rt / "runs").is_dir():
            receipt_paths = sorted((base_rt / "runs").glob("*/RUN_RECEIPT.json"))
            if receipt_paths:
                break
    for rp in receipt_paths[-20:]:
        rec = read_json_safe(rp)
        if not isinstance(rec, dict):
            continue
        for key in (
            "dataset_yaml",
            "val_yaml",
            "visual_tsv",
            "caption_tsv",
            "evcap_root",
            "evcap_code_dir",
            "vicuna_dir",
            "tokenizer_dir",
            "prompt_path",
            "checkpoint_path",
            "ordered_ids_path",
            "msrvtt_ids_path",
        ):
            if rec.get(key) and key not in discovered_from_receipts:
                discovered_from_receipts[key] = str(rec[key])

    return {
        "runtime_root": str(evidence_rt) if evidence_rt else None,
        "production_runtime_root": str(prod_rt) if prod_rt else None,
        "repo_root": str(repo_root) if repo_root else None,
        "server_paths_sources": server_paths_sources,
        "server_paths": server_paths,
        "n_run_receipts_found": len(receipt_paths),
        "receipt_paths": [str(p) for p in receipt_paths],
        "discovered_from_receipts": discovered_from_receipts,
    }


def _find_first_existing(candidates: Sequence[Any]) -> Path | None:
    for c in candidates:
        if not c:
            continue
        p = Path(str(c))
        if p.exists():
            return p
    return None


def module_a_s01_video_audit(
    disc: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    decode_mode: str,
    sample_size: int,
    sample_seed: int,
    stability_wait: float,
    msrvtt_yaml_override: Path | None = None,
    manifest_override: Path | None = None,
) -> dict[str, Any]:
    """Module A: S01 Real Production Video Input, 4-Tier Loader Provenance & Task Impact."""
    sp = disc.get("server_paths", {}) or {}
    rec_d = disc.get("discovered_from_receipts", {}) or {}
    repo_root = Path(disc["repo_root"]) if disc.get("repo_root") else None
    rt_root = Path(disc["runtime_root"]) if disc.get("runtime_root") else None

    yaml_path = msrvtt_yaml_override or _find_first_existing(
        [
            rec_d.get("dataset_yaml"),
            rec_d.get("val_yaml"),
            sp.get("msrvtt_test_yaml"),
            sp.get("msrvtt_yaml"),
            sp.get("val_yaml"),
            (Path(sp["evcap_data_root"]) / "MSRVTT-v2" / "test_16frames.yaml") if sp.get("evcap_data_root") else None,
            (repo_root / "datasets" / "MSRVTT-v2" / "test_16frames.yaml") if repo_root else None,
        ]
    )
    manifest_path = manifest_override or _find_first_existing(
        [
            rec_d.get("ordered_ids_path"),
            rec_d.get("msrvtt_ids_path"),
            sp.get("msrvtt_test_ids"),
            sp.get("msrvtt_ordered_ids"),
            (rt_root / "assets" / "manifests" / "test2990_ids.txt") if rt_root else None,
            (rt_root / "manifests" / "test2990_ids.txt") if rt_root else None,
        ]
    )

    # Locate deployed vision_language_tsv.py & vl_dataloader.py
    evcap_roots = [
        rec_d.get("evcap_root"),
        rec_d.get("evcap_code_dir"),
        sp.get("evcap_root"),
        sp.get("evcap_external_dir"),
        (repo_root / "evcap_external") if repo_root else None,
    ]
    source_files: list[Path] = []
    for er in evcap_roots:
        if not er:
            continue
        base = Path(str(er))
        for rel in (
            "dataset/msrvtt/vision_language_tsv.py",
            "dataset/msrvtt/vl_dataloader.py",
            "evcap_external/dataset/msrvtt/vision_language_tsv.py",
            "evcap_external/dataset/msrvtt/vl_dataloader.py",
        ):
            cand = base / rel
            if cand.is_file() and cand not in source_files:
                source_files.append(cand)

    receipt_paths = [Path(p) for p in disc.get("receipt_paths", [])]
    code_prov = inspect_four_tier_code_provenance(
        source_files,
        historical_receipt_paths=receipt_paths,
    )
    loader_disk_ok = any(
        r.get("exists") and r.get("matches_frozen_29ec97d_vision_tsv")
        for r in code_prov["tier_2_server_disk_files"]
    )

    s01_cfg = cfg.get("s01_defaults", {})
    exp_frames = int(s01_cfg.get("expected_frames", 16))
    exp_q = int(s01_cfg.get("expected_msrvtt_query_count", 2990))

    if yaml_path is not None and yaml_path.is_file():
        inv = inspect_from_yaml(
            yaml_path,
            manifest=manifest_path,
            expected_frames=exp_frames,
            decode_mode=decode_mode,
            sample_size=sample_size,
            sample_seed=sample_seed,
            stability_wait_s=stability_wait,
            expected_query_count=exp_q if manifest_path is not None else None,
            loader_identity_verified=loader_disk_ok,
        )
    else:
        vis_direct = _find_first_existing([rec_d.get("visual_tsv"), sp.get("msrvtt_visual_tsv")])
        cap_direct = _find_first_existing([rec_d.get("caption_tsv"), sp.get("msrvtt_caption_tsv")])
        if vis_direct is not None and vis_direct.is_file():
            inv = inspect_single_visual_tsv(
                visual_tsv=vis_direct,
                manifest=manifest_path,
                expected_frames=exp_frames,
                caption_tsv=cap_direct,
                decode_mode=decode_mode,
                sample_size=sample_size,
                sample_seed=sample_seed,
                expected_query_count=exp_q if manifest_path is not None else None,
                loader_identity_verified=loader_disk_ok,
            )
        else:
            inv = {
                "status": "EVIDENCE_MISSING",
                "error": "Could not auto-discover MSR-VTT dataset YAML or visual TSV on host.",
                "overall_verdict": "UNKNOWN",
                "impact_scenario": {"code": "UNKNOWN", "label": "Dataset YAML and visual TSV not found."},
                "affected_video_ids": [],
                "affected_video_ids_total": 0,
            }

    affected_ids = list(inv.get("affected_video_ids", []))
    affected_total = int(inv.get("affected_video_ids_total", len(affected_ids)))

    # Map completed DAG tasks by QUERY VIDEO DATASET (Section 5.2: VideoUFO retrieval tasks still query MSR-VTT!)
    dag_tasks_affected: list[dict[str, Any]] = []
    completed_gpu_h = 0.0
    by_query_dataset: Counter[str] = Counter()
    prod_rt = Path(disc["production_runtime_root"]) if disc.get("production_runtime_root") else rt_root
    dag_source_path = None
    for cand_rt in (prod_rt, rt_root):
        if cand_rt is None:
            continue
        for fn in ("DAG_STATE.json", "TASK_STATUS_FULL.json"):
            if (cand_rt / fn).is_file():
                dag_source_path = cand_rt / fn
                break
        if dag_source_path is not None:
            break
    if dag_source_path is not None:
        dag_data = read_json_safe(dag_source_path)
        for t in _extract_dag_tasks(dag_data):
            if t.get("state") != "COMPLETE_VERIFIED":
                continue
            qds = _classify_dag_task_query_dataset(t)
            by_query_dataset[qds] += 1
            if qds == "MSRVTT_2990":
                gpu_h = float(t.get("actual_gpu_hours") or 0.0)
                completed_gpu_h += gpu_h
                dag_tasks_affected.append(
                    {
                        "task_id": t.get("task_id"),
                        "phase": t.get("phase"),
                        "retrieval_database": t.get("database") or (t.get("config") or {}).get("database"),
                        "query_video_dataset": qds,
                        "actual_gpu_hours": round(gpu_h, 4),
                    }
                )

    scenario_code = (inv.get("impact_scenario") or {}).get("code", "UNKNOWN")
    rerun_recommendation = (
        "NO_RERUN_EVIDENCE_CLEAN_S01"
        if scenario_code == "A"
        else (
            "HOLD_DO_NOT_RERUN_COMPLETE_MISSING_VERIFICATION_FIRST"
            if scenario_code in ("UNKNOWN", "B_INCOMPLETE_CERTIFICATION", "B_REVIEW_REQUIRED")
            else "REVIEW_FOR_SCOPED_RERUN_CONFIRMED_S01_TRIGGER"
        )
    )

    return {
        "frame_inventory": inv,
        "loader_identity": {
            "schema": "uarcap_v3.s01_actual_loader_identity.v1",
            "generated_utc": utc_now(),
            "resolved_yaml": str(yaml_path) if yaml_path else None,
            "resolved_manifest": str(manifest_path) if manifest_path else None,
            "code_provenance_4tier": code_prov,
        },
        "affected_videos": {
            "schema": "uarcap_v3.s01_affected_video_ids.v1",
            "generated_utc": utc_now(),
            "affected_video_ids_total": affected_total,
            "affected_video_ids_sample": affected_ids[:200],
            "scenario": inv.get("impact_scenario"),
            "overall_verdict": inv.get("overall_verdict", "UNKNOWN"),
        },
        "prior_results_impact": {
            "schema": "uarcap_v3.s01_prior_results_impact.v2",
            "generated_utc": utc_now(),
            "dag_source_path": str(dag_source_path) if dag_source_path else None,
            "scenario_code": scenario_code,
            "overall_verdict": inv.get("overall_verdict", "UNKNOWN"),
            "affected_video_ids_total": affected_total,
            "completed_tasks_by_query_dataset": dict(by_query_dataset),
            "n_completed_msrvtt_eval_tasks_in_dag": len(dag_tasks_affected),
            "completed_msrvtt_gpu_hours": round(completed_gpu_h, 4),
            "rerun_recommendation": rerun_recommendation,
            "completed_tasks_sample": dag_tasks_affected[:30],
        },
        "module_status": (
            "OK"
            if inv.get("overall_verdict") in ("PRODUCTION_CONTRACT_VERIFIED", "DECODE_PASS")
            else ("EVIDENCE_MISSING" if inv.get("status") == "EVIDENCE_MISSING" else "REVIEW_REQUIRED")
        ),
    }


def module_b_p5_calibration(disc: Mapping[str, Any]) -> dict[str, Any]:
    """Module B: P5 Historical dev300 Calibration (`calib_cand_*`) Audit."""
    rt_root = Path(disc["runtime_root"]) if disc.get("runtime_root") else None
    if rt_root is None:
        return {"status": "EVIDENCE_MISSING", "error": "runtime_root not found"}
    p5_dir = _find_first_existing(
        [
            rt_root / "p5_adaptive",
            rt_root / "assets" / "p5_adaptive",
            rt_root / "runs" / "p5__dev300_adaptive_calibrate_and_prep",
        ]
    )
    dev_ids_path = _find_first_existing(
        [
            rt_root / "assets" / "manifests" / "dev300_ids.txt",
            rt_root / "manifests" / "dev300_ids.txt",
        ]
    )
    dev_ids = (
        [ln.strip() for ln in dev_ids_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        if dev_ids_path and dev_ids_path.is_file()
        else None
    )
    if p5_dir is None:
        return {
            "schema": "uarcap_v3.p5_historical_calibration_audit.v1",
            "generated_utc": utc_now(),
            "status": "EVIDENCE_MISSING",
            "note": "No historical p5_adaptive directory found under runtime_root.",
        }
    res = inspect_p5_historical_calibration(p5_dir, dev300_ids=dev_ids)
    res["generated_utc"] = utc_now()
    return res


def module_c_f4_f5_input_evidence(disc: Mapping[str, Any]) -> dict[str, Any]:
    """Module C: F4/F5 Real Input Evidence & Token Budget Audit (CPU tokenizer only, zero fabrication)."""
    rt_root = Path(disc["runtime_root"]) if disc.get("runtime_root") else None
    sp = disc.get("server_paths", {}) or {}
    rec_d = disc.get("discovered_from_receipts", {}) or {}
    out: dict[str, Any] = {
        "schema": "uarcap_v3.f4_f5_real_input_evidence.v1",
        "generated_utc": utc_now(),
        "span_trace_status": "UNKNOWN_NOT_LOGGED_UNLESS_FOUND",
        "tokenizer_mode": "UNKNOWN",
        "by_k": {},
        "dev300_gate_vs_formal": {},
    }
    if rt_root is None:
        out["status"] = "EVIDENCE_MISSING"
        return out

    orig_path = rt_root / "assets" / "reranked" / "chain_a_full_original.json"
    orig = read_json_safe(orig_path)
    if not isinstance(orig, dict):
        out["status"] = "EVIDENCE_MISSING"
        out["missing_file"] = str(orig_path)
        return out

    # Optional local CPU-only Vicuna tokenizer
    tok_dir = _find_first_existing([rec_d.get("tokenizer_dir"), rec_d.get("vicuna_dir"), sp.get("vicuna_dir")])
    prompt_file = _find_first_existing([rec_d.get("prompt_path"), sp.get("prompt_path")])
    token_fn = None
    if tok_dir is not None and prompt_file is not None and prompt_file.is_file():
        try:
            from transformers import LlamaTokenizer  # type: ignore

            tok = LlamaTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
            tpl = prompt_file.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
            out["tokenizer_mode"] = "LOCAL_CPU_VICUNA_TOKENIZER"
            out["tokenizer_dir"] = str(tok_dir)
            out["prompt_sha256"] = hashlib.sha256(tpl.encode("utf-8")).hexdigest()

            def _tok_count(caps: Sequence[str]) -> int:
                blk = "\n" + "\n".join(s.strip() for s in caps) if caps else ""
                return len(tok.encode(tpl.format(blk), add_special_tokens=False))

            token_fn = _tok_count
        except Exception as exc:
            out["tokenizer_mode"] = f"UNAVAILABLE:{type(exc).__name__}"

    word_re = re.compile(r"[a-z0-9']+")

    def _wcount(caps: Sequence[str]) -> int:
        return sum(len(word_re.findall(str(s).lower())) for s in caps)

    def _caps(row: Any, k: int) -> list[str]:
        if isinstance(row, list) and row and isinstance(row[0], list):
            return [str(x) for x in row[0][:k]]
        if isinstance(row, dict) and "captions" in row:
            return [str(x) for x in row["captions"][:k]]
        return []

    any_found = False
    for k in (5, 7):
        f4_p = rt_root / "assets" / "qfes" / f"videoufo_full__f4_visual_only__k{k}.json"
        f5_p = rt_root / "assets" / "qfes" / f"videoufo_full__f5_qfes_joint__k{k}.json"
        f4 = read_json_safe(f4_p)
        f5 = read_json_safe(f5_p)
        if not isinstance(f4, dict) or not isinstance(f5, dict):
            out["by_k"][str(k)] = {"status": "EVIDENCE_MISSING", "f4_exists": f4_p.is_file(), "f5_exists": f5_p.is_file()}
            continue
        any_found = True
        f4_ids, f5_ids, orig_ids = set(f4.keys()), set(f5.keys()), set(orig.keys())
        exact_full_set_match = (f4_ids == f5_ids) and (f4_ids <= orig_ids) and (len(f4_ids) == len(orig_ids))
        shared_ids = sorted(f4_ids & f5_ids & orig_ids)
        f4_sha = sha256_file_stream(f4_p)
        f5_sha = sha256_file_stream(f5_p)

        # Strict receipt ext_sha256 binding check (Section 5.6)
        f4_rec = read_json_safe(rt_root / "runs" / f"p2__videoufo_full__f4_visual_only__k{k}" / "RUN_RECEIPT.json")
        f5_rec = read_json_safe(rt_root / "runs" / f"p2__videoufo_full__f5_qfes_joint__k{k}" / "RUN_RECEIPT.json")
        f4_receipt_sha_match = (isinstance(f4_rec, dict) and f4_rec.get("ext_sha256") == f4_sha) if isinstance(f4_rec, dict) else None
        f5_receipt_sha_match = (isinstance(f5_rec, dict) and f5_rec.get("ext_sha256") == f5_sha) if isinstance(f5_rec, dict) else None

        same_ev = 0
        diff_ev = 0
        malformed_rows = 0
        orig_w_tot = f4_w_tot = f5_w_tot = 0
        orig_t_tot = f4_t_tot = f5_t_tot = 0
        per_video_token_abs_diffs: list[int] = []
        for qid in shared_ids:
            u = _caps(f4[qid], k)
            v = _caps(f5[qid], k)
            r = _caps(orig[qid], k)
            if len(u) != k or len(v) != k or len(r) != k:
                malformed_rows += 1
            if u == v:
                same_ev += 1
            else:
                diff_ev += 1
            orig_w_tot += _wcount(r)
            f4_w_tot += _wcount(u)
            f5_w_tot += _wcount(v)
            if token_fn is not None:
                to_i, tf4_i, tf5_i = token_fn(r), token_fn(u), token_fn(v)
                orig_t_tot += to_i
                f4_t_tot += tf4_i
                f5_t_tot += tf5_i
                per_video_token_abs_diffs.append(abs(tf5_i - tf4_i))

        n = max(1, len(shared_ids))
        k_entry: dict[str, Any] = {
            "status": "OK" if (exact_full_set_match and malformed_rows == 0) else "REVIEW_REQUIRED",
            "n_shared_queries": len(shared_ids),
            "n_f4_queries": len(f4_ids),
            "n_f5_queries": len(f5_ids),
            "n_orig_queries": len(orig_ids),
            "exact_full_set_match": exact_full_set_match,
            "malformed_k_rows": malformed_rows,
            "f4_file_sha256": f4_sha,
            "f5_file_sha256": f5_sha,
            "f4_receipt_ext_sha256_match": f4_receipt_sha_match,
            "f5_receipt_ext_sha256_match": f5_receipt_sha_match,
            "n_identical_input_evidence": same_ev,
            "n_different_input_evidence": diff_ev,
            "identical_input_rate": round(same_ev / n, 5),
            "mean_words_original": round(orig_w_tot / n, 4),
            "mean_words_f4": round(f4_w_tot / n, 4),
            "mean_words_f5": round(f5_w_tot / n, 4),
            "mean_word_reduction_f4_pct": round(100.0 * (1.0 - f4_w_tot / max(1, orig_w_tot)), 3),
            "mean_word_reduction_f5_pct": round(100.0 * (1.0 - f5_w_tot / max(1, orig_w_tot)), 3),
        }
        if token_fn is not None:
            sorted_abs = sorted(per_video_token_abs_diffs)
            p95_abs = sorted_abs[int(0.95 * (len(sorted_abs) - 1))] if sorted_abs else 0
            k_entry.update(
                {
                    "mean_prompt_tokens_original": round(orig_t_tot / n, 4),
                    "mean_prompt_tokens_f4": round(f4_t_tot / n, 4),
                    "mean_prompt_tokens_f5": round(f5_t_tot / n, 4),
                    "mean_token_delta_f5_minus_f4": round((f5_t_tot - f4_t_tot) / n, 4),
                    "mean_abs_per_video_token_gap_f5_vs_f4": round(sum(per_video_token_abs_diffs) / n, 4),
                    "p95_abs_per_video_token_gap_f5_vs_f4": p95_abs,
                    "n_videos_token_gap_gt3": sum(1 for d in per_video_token_abs_diffs if d > 3),
                }
            )
        out["by_k"][str(k)] = k_entry

    # Compare dev300 gate vs formal F5 k=7 if both exist
    gate_ext_p = rt_root / "runs" / "dev300_qfes_grid" / "f5_dr20_a65_ext.json"
    formal_f5_p = rt_root / "assets" / "qfes" / "videoufo_full__f5_qfes_joint__k7.json"
    gate_ext = read_json_safe(gate_ext_p)
    formal_f5 = read_json_safe(formal_f5_p)
    if isinstance(gate_ext, dict) and isinstance(formal_f5, dict):
        dev_ids = sorted(set(gate_ext.keys()) & set(formal_f5.keys()))
        same_gate_ev = sum(_caps(gate_ext[i], 7) == _caps(formal_f5[i], 7) for i in dev_ids)
        out["dev300_gate_vs_formal"] = {
            "status": "OK",
            "n_dev_compared": len(dev_ids),
            "n_identical_input_evidence": same_gate_ev,
            "gate_ext_sha256": sha256_file_stream(gate_ext_p),
        }
    else:
        out["dev300_gate_vs_formal"] = {"status": "EVIDENCE_MISSING"}

    # Check if raw span deletion traces exist
    span_traces = list((rt_root / "assets" / "qfes").glob("*span*trace*")) if (rt_root / "assets" / "qfes").is_dir() else []
    out["span_trace_files_found"] = [str(p) for p in span_traces]
    out["span_trace_status"] = "FOUND" if span_traces else "UNKNOWN_NOT_SAVED"
    out["status"] = "OK" if any_found else "EVIDENCE_MISSING"
    return out


def module_d_runtime_identity(disc: Mapping[str, Any]) -> dict[str, Any]:
    """Module D: Strictly Read-Only Runtime Identity, Worker, GPU Lock, Load Audit & Git Commit.

    NEVER attaches debuggers, NEVER reads `/proc/<pid>/environ`, NEVER modifies `gpu.lock`.
    """
    rt_root = Path(disc["runtime_root"]) if disc.get("runtime_root") else None
    repo_root = Path(disc["repo_root"]) if disc.get("repo_root") else None
    out: dict[str, Any] = {
        "schema": "uarcap_v3.runtime_identity_audit.v1",
        "generated_utc": utc_now(),
        "debugger_attached": False,
        "proc_environ_read": False,
    }
    # Section 5.3: Use production_runtime_root for live Worker/Heartbeat/Watchdog and server_paths["gpu_lock_file"] for gpu.lock!
    prod_rt = Path(disc["production_runtime_root"]) if disc.get("production_runtime_root") else rt_root
    sp = disc.get("server_paths", {}) or {}
    if prod_rt is not None:
        wp = prod_rt / "worker.pid"
        pid = None
        alive = False
        cmdline = None
        if wp.is_file():
            try:
                pid = int(wp.read_text(encoding="utf-8").strip())
                proc_dir = Path(f"/proc/{pid}")
                alive = proc_dir.exists()
                if alive and (proc_dir / "cmdline").is_file():
                    raw_cmd = (proc_dir / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
                    cmdline = re.sub(r"(--?\w*(token|key|secret|pass)\w*[=\s]+)\S+", r"\1[REDACTED]", raw_cmd, flags=re.I)
            except Exception as exc:
                cmdline = f"ERR:{exc}"
        out["worker"] = {"pid": pid, "alive": alive, "cmdline_sanitized": cmdline, "pid_source_root": str(prod_rt)}
        out["heartbeat"] = read_json_safe(prod_rt / "HEARTBEAT.json")
        out["watchdog_latest"] = read_json_safe(prod_rt / "WATCHDOG_LATEST.json")

        gl_cand = sp.get("gpu_lock_file") or str(prod_rt / "gpu.lock")
        gl = Path(str(gl_cand))
        out["gpu_lock"] = {
            "path": str(gl),
            "source": "server_paths.gpu_lock_file" if sp.get("gpu_lock_file") else "production_runtime_root/gpu.lock",
            "exists": gl.exists(),
            "size_bytes": gl.stat().st_size if gl.exists() else None,
        }

        # Aggregate model load_audit missing_keys / unexpected_keys / checkpoint_sha256 from receipts
        load_summary: dict[str, Counter[str]] = {
            "checkpoint_sha256": Counter(),
            "prompt_sha256": Counter(),
            "n_missing_keys": Counter(),
            "n_unexpected_keys": Counter(),
            "model_eval_called": Counter(),
        }
        sample_missing_keys: list[str] = []
        for rp_str in disc.get("receipt_paths", []):
            rec = read_json_safe(Path(rp_str))
            if not isinstance(rec, dict):
                continue
            la = rec.get("load_audit") or {}
            load_summary["checkpoint_sha256"][str(rec.get("checkpoint_sha256") or la.get("checkpoint_sha256") or "UNKNOWN")] += 1
            load_summary["prompt_sha256"][str(rec.get("prompt_sha256") or la.get("prompt_sha256") or "UNKNOWN")] += 1
            load_summary["n_missing_keys"][str(la.get("n_missing_keys", "UNKNOWN"))] += 1
            load_summary["n_unexpected_keys"][str(la.get("n_unexpected_keys", "UNKNOWN"))] += 1
            load_summary["model_eval_called"][str(la.get("model_eval_called", "UNKNOWN"))] += 1
            if not sample_missing_keys and isinstance(la.get("missing_keys_sample"), list):
                sample_missing_keys = [str(x) for x in la["missing_keys_sample"][:20]]

        out["model_load_audit_from_receipts"] = {
            "n_receipts": len(disc.get("receipt_paths", [])),
            **{k: dict(v) for k, v in load_summary.items()},
            "missing_keys_sample": sample_missing_keys,
        }

    if repo_root is not None:
        out["git_repo"] = {
            "repo_root": str(repo_root),
            "head_sha": run_cmd_readonly(["git", "-C", str(repo_root), "rev-parse", "HEAD"]),
            "branch": run_cmd_readonly(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"]),
            "status_short": run_cmd_readonly(["git", "-C", str(repo_root), "status", "--short"]),
        }

    # Section 5.5: Check BOTH system-level and user-level (`--user`) systemd timers!
    if sys.platform.startswith("linux"):
        sys_res = {}
        for unit in ("uarcap-v3-watchdog.timer", "uarcap-v3-stage-deliver.timer"):
            sys_chk = run_cmd_readonly(["systemctl", "is-active", unit])
            usr_chk = run_cmd_readonly(["systemctl", "--user", "is-active", unit])
            sys_res[unit] = {
                "system_scope": sys_chk,
                "user_scope": usr_chk,
                "active_in_either_scope": (sys_chk.get("stdout") == "active") or (usr_chk.get("stdout") == "active"),
            }
        out["systemd_readonly"] = sys_res
    else:
        out["systemd_readonly"] = {"status": "NON_LINUX_HOST"}

    out["status"] = "OK"
    return out


def module_e_cross_split_media(disc: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Module E: Cross-Split 4-Pair Official URL / Time-Range / Content-Hash / X-CLIP Cosine Audit."""
    sp = disc.get("server_paths", {}) or {}
    rt_root = Path(disc["runtime_root"]) if disc.get("runtime_root") else None
    repo_root = Path(disc["repo_root"]) if disc.get("repo_root") else None
    pairs = list(cfg.get("cross_split_high_overlap_pairs", []))

    info_path = _find_first_existing(
        [
            sp.get("msrvtt_test_videodatainfo"),
            (Path(sp["evcap_data_root"]) / "MSRVTT-v2" / "test_videodatainfo.json") if sp.get("evcap_data_root") else None,
            (repo_root / "datasets" / "MSRVTT-v2" / "test_videodatainfo.json") if repo_root else None,
        ]
    )
    meta_by_vid: dict[str, dict[str, Any]] = {}
    if info_path is not None and info_path.is_file():
        raw = read_json_safe(info_path)
        if isinstance(raw, dict):
            for v in raw.get("videos", []):
                if isinstance(v, dict) and v.get("video_id"):
                    meta_by_vid[str(v["video_id"])] = v

    # Optional CPU-only X-CLIP embedding cosine check
    xclip_npy = _find_first_existing(
        [
            sp.get("msrvtt_test_video_xclip_npy"),
            (rt_root / "assets" / "features" / "msrvtt_test_video_xclip_faithful_v2_video_fp16.npy") if rt_root else None,
        ]
    )
    xclip_ids_p = _find_first_existing(
        [
            sp.get("msrvtt_test_video_xclip_ids"),
            (rt_root / "assets" / "manifests" / "test2990_ids.txt") if rt_root else None,
        ]
    )
    emb_map: dict[str, Any] = {}
    if xclip_npy is not None and xclip_ids_p is not None:
        try:
            import numpy as np  # type: ignore

            arr = np.load(xclip_npy, mmap_mode="r")
            ids = [Path(ln.strip()).stem for ln in xclip_ids_p.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
            if len(ids) == len(arr):
                for idx, vid in enumerate(ids):
                    if any(vid in (p["test_video"], p["dev_video"]) for p in pairs):
                        emb_map[vid] = np.asarray(arr[idx], dtype=np.float32)
        except Exception:
            emb_map = {}

    pair_results: list[dict[str, Any]] = []
    for p in pairs:
        tv, dv = p["test_video"], p["dev_video"]
        tm = meta_by_vid.get(tv)
        dm = meta_by_vid.get(dv)
        same_url = bool(tm and dm and tm.get("url") and tm.get("url") == dm.get("url"))
        cos_sim = None
        if tv in emb_map and dv in emb_map:
            import numpy as np  # type: ignore

            a, b = emb_map[tv], emb_map[dv]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            cos_sim = round(float(np.dot(a, b) / denom), 6) if denom > 0 else None
        pair_results.append(
            {
                "test_video": tv,
                "dev_video": dv,
                "shared_distinct_ptb_refs": p["shared_distinct_ptb_refs"],
                "test_meta": {k: tm.get(k) for k in ("url", "start time", "end time", "category")} if tm else None,
                "dev_meta": {k: dm.get(k) for k in ("url", "start time", "end time", "category")} if dm else None,
                "same_official_url": same_url if (tm and dm) else None,
                "xclip_cosine_similarity": cos_sim,
            }
        )

    return {
        "schema": "uarcap_v3.cross_split_media_audit.v1",
        "generated_utc": utc_now(),
        "videodatainfo_path": str(info_path) if info_path else None,
        "videodatainfo_found": info_path is not None,
        "xclip_features_found": bool(emb_map),
        "pairs": pair_results,
        "status": "OK" if (info_path is not None or emb_map) else "EVIDENCE_MISSING",
    }


def module_f_p7_p9_assets(disc: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Module F: P7 MSVD & P9 VidHalluc (600-question -> 598-video) Real Asset Status."""
    sp = disc.get("server_paths", {}) or {}
    p9_cfg = cfg.get("p9_expected_structure", {})

    # P7 MSVD asset presence
    p7_checks = {
        "msvd_test_yaml": sp.get("msvd_test_yaml"),
        "msvd_checkpoint": sp.get("msvd_checkpoint") or sp.get("msvd_evcap_checkpoint"),
        "msvd_indomain_pool": sp.get("msvd_indomain_pool"),
        "msvd_videoufo_pool": sp.get("msvd_videoufo_pool"),
    }
    p7_status = {}
    for k, v in p7_checks.items():
        p = Path(str(v)) if v else None
        p7_status[k] = {"path": str(p) if p else None, "exists": bool(p and p.exists())}

    # P9 VidHalluc asset presence + strict 600-question -> 598-video alignment check
    p9_man = _find_first_existing(
        [
            sp.get("vidhalluc_manifest"),
            "/home/bn/uarcap_direction_d_runtime/manifests/track_b_shared600_manifest.json",
        ]
    )
    p9_mcq = _find_first_existing(
        [
            sp.get("vidhalluc_ach_mcq"),
            "/home/bn/uarcap_q2_runtime/vidhalluc/ach_mcq_shared600.json",
        ]
    )
    p9_ids = _find_first_existing(
        [
            sp.get("vidhalluc_xclip_ids"),
            "/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_ids.txt",
        ]
    )
    p9_vid_npy = _find_first_existing(
        [
            sp.get("vidhalluc_xclip_video_npy"),
            "/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_video_fp16.npy",
        ]
    )
    p9_img_npy = _find_first_existing(
        [
            sp.get("vidhalluc_xclip_imgfeat_npy"),
            "/home/bn/uarcap_q2_runtime/vidhalluc/vidhalluc_shared600_xclip_imgfeat_fp16.npy",
        ]
    )

    p9_alignment = None
    if p9_man is not None and p9_ids is not None:
        p9_alignment = inspect_vidhalluc_alignment(
            p9_man,
            p9_ids,
            p9_mcq,
            expected_questions=int(p9_cfg.get("expected_questions", 600)),
            expected_unique_videos=int(p9_cfg.get("expected_unique_videos", 598)),
        )

    p9_files = {
        "track_b_shared600_manifest.json": {"path": str(p9_man) if p9_man else None, "exists": p9_man is not None},
        "ach_mcq_shared600.json": {"path": str(p9_mcq) if p9_mcq else None, "exists": p9_mcq is not None},
        "vidhalluc_shared600_xclip_ids.txt": {"path": str(p9_ids) if p9_ids else None, "exists": p9_ids is not None},
        "vidhalluc_shared600_xclip_video_fp16.npy": {"path": str(p9_vid_npy) if p9_vid_npy else None, "exists": p9_vid_npy is not None},
        "vidhalluc_shared600_xclip_imgfeat_fp16.npy": {"path": str(p9_img_npy) if p9_img_npy else None, "exists": p9_img_npy is not None},
    }
    p9_missing = [k for k, v in p9_files.items() if not v["exists"]]

    return {
        "schema": "uarcap_v3.p7_p9_real_asset_status.v1",
        "generated_utc": utc_now(),
        "p7_msvd": p7_status,
        "p9_vidhalluc": {
            "files": p9_files,
            "missing_files": p9_missing,
            "alignment_audit_600q_598v": p9_alignment,
        },
        "status": "OK" if (not p9_missing and (p9_alignment is None or not p9_alignment.get("review"))) else "REVIEW_REQUIRED",
    }


def module_g_m4_m5_readiness(disc: Mapping[str, Any]) -> dict[str, Any]:
    """Module G: M4/M5 Zero-GPU Recovery Readiness (strictly read-only, never mutates DAG)."""
    rt_root = Path(disc["runtime_root"]) if disc.get("runtime_root") else None
    repo_root = Path(disc["repo_root"]) if disc.get("repo_root") else None

    out: dict[str, Any] = {
        "schema": "uarcap_v3.m4_m5_recovery_readiness.v1",
        "generated_utc": utc_now(),
        "dag_modified": False,
        "gpu_rerun_required": False,
    }
    if rt_root is not None:
        prod_rt = Path(disc["production_runtime_root"]) if disc.get("production_runtime_root") else rt_root
        dag = (
            read_json_safe(prod_rt / "DAG_STATE.json")
            or read_json_safe(prod_rt / "TASK_STATUS_FULL.json")
            or read_json_safe(rt_root / "DAG_STATE.json")
            or read_json_safe(rt_root / "TASK_STATUS_FULL.json")
        )
        if isinstance(dag, dict):
            tasks = _extract_dag_tasks(dag)
            by_id = {str(t.get("task_id")): t for t in tasks if isinstance(t, dict)}
            for mt in ("milestone__M4_P2_QFES_FREEZE", "milestone__M5_P2_QFES_CORE_24", "milestone__M6_P3_QFES_SCALES"):
                t = by_id.get(mt)
                deps = [x.strip() for x in str((t or {}).get("depends_on") or "").split(";") if x.strip()]
                if isinstance((t or {}).get("depends_on"), list):
                    deps = [str(x) for x in t["depends_on"]]
                deps_ok = all((by_id.get(d) or {}).get("state") == "COMPLETE_VERIFIED" for d in deps) if deps else False
                out[mt] = {
                    "state": (t or {}).get("state", "MISSING"),
                    "n_deps": len(deps),
                    "all_upstream_complete_verified": deps_ok,
                    "failure_reason": str((t or {}).get("failure_reason") or "")[:400],
                }

    md_path = (
        repo_root / "research" / "uarcap_query_guided_selection" / "src" / "uarcap_qfes" / "milestone_delivery.py"
        if repo_root is not None
        else None
    )
    if md_path is not None and md_path.is_file():
        txt = md_path.read_text(encoding="utf-8", errors="replace")
        out["disk_milestone_delivery"] = {
            "path": str(md_path),
            "sha256": sha256_file_stream(md_path),
            "has_exact_6path_allowlist": "_PATH_TOKEN_ALLOWLIST" in txt,
        }
    else:
        out["disk_milestone_delivery"] = {"exists": False}

    out["status"] = "OK"
    return out


def sanitize_and_seal_bundle(out_dir: Path) -> dict[str, Any]:
    """Scan output directory for prohibited patterns/secrets, write SHA256SUMS.txt, and pack tar.gz."""
    violations: list[dict[str, str]] = []
    files: list[Path] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name in ("SHA256SUMS.txt",):
            continue
        rel = p.relative_to(out_dir).as_posix()
        for pat in PROHIBITED_OUT_GLOBS:
            if fnmatch.fnmatch(p.name.lower(), pat.lower()) or fnmatch.fnmatch(rel.lower(), pat.lower()):
                violations.append({"path": rel, "reason": f"PROHIBITED_PATTERN:{pat}"})
        if p.stat().st_size > 10 * 1024 * 1024:
            violations.append({"path": rel, "reason": "EXCEEDS_10MB_LIMIT"})
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for rx in SECRET_CONTENT_REGEXES:
                if rx.search(txt):
                    violations.append({"path": rel, "reason": f"SECRET_CONTENT_MATCH:{rx.pattern}"})
        except Exception:
            pass
        files.append(p)

    if violations:
        raise RuntimeError(f"Output sanitization FAILED — refusing to seal archive: {violations}")

    sha_lines = [f"{sha256_file_stream(p)}  {p.relative_to(out_dir).as_posix()}" for p in files]
    sha_file = out_dir / "SHA256SUMS.txt"
    sha_file.write_text("\n".join(sha_lines) + "\n", encoding="utf-8", newline="\n")

    archive_path = out_dir.parent / f"{out_dir.name}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        for p in files + [sha_file]:
            tf.add(p, arcname=f"{out_dir.name}/{p.relative_to(out_dir).as_posix()}")
    archive_sha = sha256_file_stream(archive_path)
    (out_dir.parent / f"{out_dir.name}.tar.gz.sha256").write_text(
        f"{archive_sha}  {archive_path.name}\n", encoding="utf-8", newline="\n"
    )
    return {
        "safe": True,
        "n_files": len(files) + 1,
        "archive_path": str(archive_path),
        "archive_sha256": archive_sha,
        "archive_bytes": archive_path.stat().st_size,
    }


def run_all_modules(
    *,
    out_dir: Path,
    runtime_root: Path | None = None,
    production_runtime_root: Path | None = None,
    repo_root: Path | None = None,
    config_path: Path | None = None,
    decode_mode: str = "sample",
    sample_size: int = 64,
    sample_seed: int = 42,
    stability_wait: float = 0.0,
    msrvtt_yaml_override: Path | None = None,
    manifest_override: Path | None = None,
    module_timeout_seconds: float = 900.0,
) -> dict[str, Any]:
    t0 = time.monotonic()
    cfg = read_json_safe(config_path or (SCRIPT_DIR / "SERVER_AUDIT_CONFIG.json"))
    if not isinstance(cfg, dict):
        cfg = {}

    out_dir.mkdir(parents=True, exist_ok=True)
    disc = auto_discover_paths(cfg, runtime_root, repo_root, production_runtime_root_arg=production_runtime_root)
    mod_usage: dict[str, dict[str, Any]] = {}
    mod_status: dict[str, str] = {}

    def _run_mod(name: str, fn: Any) -> Any:
        """Execute a module with real wall-clock timeout enforcement while preserving completed modules (Section 5.7)."""
        mt0 = time.monotonic()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(fn)
        try:
            res = fut.result(timeout=module_timeout_seconds)
            st = res.get("module_status") or res.get("status") or "OK"
            mod_status[name] = str(st)
            mod_usage[name] = {
                "wall_seconds": round(time.monotonic() - mt0, 4),
                "timeout_seconds": module_timeout_seconds,
                "status": str(st),
            }
            return res
        except concurrent.futures.TimeoutError:
            fut.cancel()
            mod_status[name] = "TIMEOUT"
            mod_usage[name] = {
                "wall_seconds": round(time.monotonic() - mt0, 4),
                "timeout_seconds": module_timeout_seconds,
                "status": "TIMEOUT",
                "error": f"Module exceeded {module_timeout_seconds}s timeout; preserved all other completed modules.",
            }
            return {"status": "TIMEOUT", "timeout_seconds": module_timeout_seconds}
        except Exception as exc:
            mod_status[name] = "ERROR"
            mod_usage[name] = {
                "wall_seconds": round(time.monotonic() - mt0, 4),
                "timeout_seconds": module_timeout_seconds,
                "status": "ERROR",
                "error": f"{type(exc).__name__}:{exc}",
            }
            return {"status": "ERROR", "error": f"{type(exc).__name__}:{exc}"}
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    res_a = _run_mod(
        "A_S01_VIDEO",
        lambda: module_a_s01_video_audit(
            disc,
            cfg,
            decode_mode=decode_mode,
            sample_size=sample_size,
            sample_seed=sample_seed,
            stability_wait=stability_wait,
            msrvtt_yaml_override=msrvtt_yaml_override,
            manifest_override=manifest_override,
        ),
    )
    write_json(out_dir / "S01_PRODUCTION_FRAME_INVENTORY.json", res_a.get("frame_inventory", res_a))
    write_json(out_dir / "S01_ACTUAL_LOADER_IDENTITY.json", res_a.get("loader_identity", res_a))
    write_json(out_dir / "S01_AFFECTED_VIDEO_IDS.json", res_a.get("affected_videos", res_a))
    write_json(out_dir / "S01_PRIOR_RESULTS_IMPACT.json", res_a.get("prior_results_impact", res_a))

    res_b = _run_mod("B_P5_CALIBRATION", lambda: module_b_p5_calibration(disc))
    write_json(out_dir / "P5_HISTORICAL_CALIBRATION_AUDIT.json", res_b)

    res_c = _run_mod("C_F4_F5_INPUT", lambda: module_c_f4_f5_input_evidence(disc))
    write_json(out_dir / "F4_F5_REAL_INPUT_EVIDENCE.json", res_c)

    res_d = _run_mod("D_RUNTIME_IDENTITY", lambda: module_d_runtime_identity(disc))
    write_json(out_dir / "RUNTIME_IDENTITY_AUDIT.json", res_d)

    res_e = _run_mod("E_CROSS_SPLIT_MEDIA", lambda: module_e_cross_split_media(disc, cfg))
    write_json(out_dir / "CROSS_SPLIT_MEDIA_AUDIT.json", res_e)

    res_f = _run_mod("F_P7_P9_ASSETS", lambda: module_f_p7_p9_assets(disc, cfg))
    write_json(out_dir / "P7_P9_REAL_ASSET_STATUS.json", res_f)

    res_g = _run_mod("G_M4_M5_READINESS", lambda: module_g_m4_m5_readiness(disc))
    write_json(out_dir / "M4_M5_RECOVERY_READINESS.json", res_g)

    max_rss_mb = None
    if resource is not None:
        try:
            max_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
        except Exception:
            max_rss_mb = None

    usage = {
        "schema": "uarcap_v3.audit_resource_usage.v1",
        "generated_utc": utc_now(),
        "total_wall_seconds": round(time.monotonic() - t0, 4),
        "max_rss_mb": max_rss_mb,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "modules": mod_usage,
    }
    write_json(out_dir / "AUDIT_RESOURCE_USAGE.json", usage)

    s01_imp = res_a.get("prior_results_impact", {}) if isinstance(res_a, dict) else {}
    summary_lines = [
        "# UARCap V3 生产服务器零 Token 只读核验摘要",
        "",
        f"- **生成时间（UTC）**：`{usage['generated_utc']}`",
        f"- **总耗时**：`{usage['total_wall_seconds']} s`（GPU 设备：`{usage['cuda_visible_devices'] or 'DISABLED'}`）",
        f"- **S01 判定结论**：`{s01_imp.get('overall_verdict', 'UNKNOWN')}` / 场景 `{s01_imp.get('scenario_code', 'UNKNOWN')}` / 受影响视频数 `{s01_imp.get('affected_video_ids_total', 'UNKNOWN')}` / 重跑建议 `{s01_imp.get('rerun_recommendation', 'UNKNOWN')}`",
        f"- **P5 历史校准状态**：`{res_b.get('status', 'UNKNOWN')}`",
        f"- **F4/F5 实际输入核查状态**：`{res_c.get('status', 'UNKNOWN')}`（tokenizer=`{res_c.get('tokenizer_mode', 'UNKNOWN')}`，span_trace=`{res_c.get('span_trace_status', 'UNKNOWN')}`）",
        f"- **跨划分 4 对媒体核查状态**：`{res_e.get('status', 'UNKNOWN')}`",
        f"- **P7/P9 资产核查状态**：`{res_f.get('status', 'UNKNOWN')}`（P9 缺失文件数=`{len((res_f.get('p9_vidhalluc') or {}).get('missing_files', []))}`）",
        f"- **M4/M5 恢复就绪核查状态**：`{res_g.get('status', 'UNKNOWN')}`",
        f"- **当前 Worker 运行状态**：`pid={(res_d.get('worker') or {}).get('pid')}`, `alive={(res_d.get('worker') or {}).get('alive')}`",
        "",
        "## 各模块状态",
        "",
        "| 模块 | 状态 | 耗时 (s) |",
        "|---|---|---:|",
    ]
    for m, st in mod_status.items():
        summary_lines.append(f"| `{m}` | `{st}` | `{mod_usage[m]['wall_seconds']}` |")
    (out_dir / "PRODUCTION_READONLY_AUDIT_SUMMARY_ZH.md").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8", newline="\n"
    )

    manifest = {
        "schema": "uarcap_v3.server_audit_manifest.v1",
        "generated_utc": usage["generated_utc"],
        "strictly_readonly": True,
        "discovery": {k: v for k, v in disc.items() if k not in ("receipt_paths", "server_paths")},
        "module_statuses": mod_status,
        "s01_headline": {
            "overall_verdict": s01_imp.get("overall_verdict", "UNKNOWN"),
            "scenario_code": s01_imp.get("scenario_code", "UNKNOWN"),
            "affected_video_ids_total": s01_imp.get("affected_video_ids_total", 0),
            "rerun_recommendation": s01_imp.get("rerun_recommendation", "UNKNOWN"),
        },
    }
    write_json(out_dir / "AUDIT_MANIFEST.json", manifest)

    seal = sanitize_and_seal_bundle(out_dir)
    return {"manifest": manifest, "seal": seal, "out_dir": str(out_dir)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="UARCap V3 Zero-Token Read-Only Production Server Audit")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--runtime-root", type=Path, default=None, help="Evidence copy or runtime root")
    ap.add_argument("--production-runtime-root", type=Path, default=None, help="Separate live production runtime root for PID/DAG/lock")
    ap.add_argument("--repo-root", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--decode-mode", choices=("none", "anomalies", "sample", "all"), default="sample")
    ap.add_argument("--sample-size", type=int, default=64)
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument("--stability-wait", type=float, default=0.0)
    ap.add_argument("--module-timeout", type=float, default=900.0)
    ap.add_argument("--msrvtt-yaml", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args(argv)

    res = run_all_modules(
        out_dir=args.out_dir,
        runtime_root=args.runtime_root,
        production_runtime_root=args.production_runtime_root,
        repo_root=args.repo_root,
        config_path=args.config,
        decode_mode=args.decode_mode,
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
        stability_wait=args.stability_wait,
        msrvtt_yaml_override=args.msrvtt_yaml,
        manifest_override=args.manifest,
        module_timeout_seconds=args.module_timeout,
    )
    print(json.dumps(res["seal"], ensure_ascii=False, indent=2))
    print("\n" + (Path(res["out_dir"]) / "PRODUCTION_READONLY_AUDIT_SUMMARY_ZH.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
