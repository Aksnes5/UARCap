"""Single Source of Truth protocol loader, sealed-test guards, and zero-GPU server asset auditor."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PACKAGE_ROOT / "configs"
PROTOCOL_LOCK_PATH = CONFIGS_DIR / "PROTOCOL_LOCK_GATES.json"
SERVER_ASSET_AUDIT_PATH = CONFIGS_DIR / "SERVER_ASSET_AUDIT.json"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj: Any) -> str:
    canon = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canon)


def sha256_file(path: str | Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            blk = f.read(chunk_bytes)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def atomic_write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


V5_VALIDITY_REVISION = "v5_validity_fixed_v2_20261218"
V5_PROTOCOL_LOCK_SCHEMA = "uarcap_next_gen_protocol_lock_v2_validity_fixed"
V5_CACHE_COMPAT_SALT = "v5_validity_fixed_v2_single_p_after_word_chain_eos_ret_end"


def load_protocol_lock(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else PROTOCOL_LOCK_PATH
    data = read_json(p)
    if data.get("schema_version") != V5_PROTOCOL_LOCK_SCHEMA:
        raise ValueError(
            f"Unexpected protocol lock schema_version: {data.get('schema_version')!r} "
            f"(expected {V5_PROTOCOL_LOCK_SCHEMA!r}; pre-fix v1 protocols/caches are strictly incompatible)."
        )
    return data


def load_server_asset_audit(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else SERVER_ASSET_AUDIT_PATH
    return read_json(p)


_VID_NUM_RE = re.compile(r"^video(\d+)$")


def parse_msrvtt_video_num(video_id: str) -> int | None:
    m = _VID_NUM_RE.match(str(video_id).strip())
    return int(m.group(1)) if m else None


def assert_not_sealed_video_ids(
    video_ids: Sequence[str],
    *,
    forbidden_min_video_num: int = 7010,
    context: str = "gate_execution",
) -> None:
    """Hard compliance guard: forbid any MSR-VTT test2990/test2690 video (`video7010..video9999`)."""
    bad: list[str] = []
    for vid in video_ids:
        v_str = str(vid).strip()
        num = parse_msrvtt_video_num(v_str)
        if num is not None and num >= int(forbidden_min_video_num):
            bad.append(v_str)
        elif "test2690" in v_str.lower() or "test2990" in v_str.lower():
            bad.append(v_str)
    if bad:
        raise RuntimeError(
            f"SEALED_TEST_VIOLATION in {context}: detected {len(bad)} forbidden evaluation IDs "
            f"(first 5: {bad[:5]}). Training, IDF computation, and Gate 0-3 decisions MUST NEVER touch test splits."
        )


def check_npy_memmap_health(
    path: str | Path,
    *,
    expected_shape: Sequence[int] | None = None,
    sample_rows: int = 256,
    full_scan_chunk: int | None = None,
) -> dict[str, Any]:
    """Safely inspect a `.npy` feature matrix via mmap without loading giant arrays into RAM."""
    p = Path(path)
    if not p.exists():
        return {"exists": False, "path": str(p), "status": "MISSING"}
    arr = np.load(p, mmap_mode="r")
    shape = [int(x) for x in arr.shape]
    shape_ok = expected_shape is None or list(expected_shape) == shape
    n = shape[0] if shape else 0

    n_nonfinite = 0
    n_zero_rows = 0
    rows_checked = 0
    if full_scan_chunk is not None and n > 0:
        for st in range(0, n, int(full_scan_chunk)):
            ed = min(n, st + int(full_scan_chunk))
            blk = np.asarray(arr[st:ed], dtype=np.float32)
            flat = blk.reshape(ed - st, -1)
            n_nonfinite += int(np.sum(~np.all(np.isfinite(flat), axis=1)))
            n_zero_rows += int(np.sum(np.linalg.norm(flat, axis=1) <= 0.0))
            rows_checked += ed - st
    elif n > 0:
        idx = np.linspace(0, n - 1, num=min(sample_rows, n), dtype=np.int64)
        blk = np.asarray(arr[idx], dtype=np.float32)
        flat = blk.reshape(len(idx), -1)
        n_nonfinite = int(np.sum(~np.all(np.isfinite(flat), axis=1)))
        n_zero_rows = int(np.sum(np.linalg.norm(flat, axis=1) <= 0.0))
        rows_checked = int(len(idx))

    ok = bool(shape_ok and n_nonfinite == 0 and n_zero_rows == 0)
    return {
        "exists": True,
        "path": str(p),
        "shape": shape,
        "dtype": str(arr.dtype),
        "shape_ok": shape_ok,
        "rows_checked": rows_checked,
        "full_scan": full_scan_chunk is not None,
        "n_nonfinite_rows": n_nonfinite,
        "n_zero_rows": n_zero_rows,
        "status": "VERIFIED_RUNTIME" if ok else "CORRUPT_OR_MISMATCH",
    }


def audit_server_assets(
    asset_audit_spec: Mapping[str, Any] | None = None,
    *,
    verify_small_sha256: bool = True,
    full_scan_E: bool = False,
    check_qformer_vids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Zero-GPU runtime preflight auditing all required server assets without assuming presence."""
    spec = dict(asset_audit_spec) if asset_audit_spec is not None else load_server_asset_audit()
    results: list[dict[str, Any]] = []
    blockers_gate0: list[str] = []
    blockers_gate1: list[str] = []
    blockers_gate2_3: list[str] = []

    for entry in spec.get("assets", []):
        aid = str(entry["id"])
        rec: dict[str, Any] = {
            "id": aid,
            "registry_status": entry.get("status"),
            "runtime_status": "UNCHECKED",
            "details": {},
        }

        if aid == "xclip_checkpoint_and_code":
            p = Path(entry["path"])
            exists = p.exists()
            rec["runtime_status"] = "VERIFIED_RUNTIME" if exists else "MISSING_RUNTIME"
            rec["details"] = {"path": str(p), "exists": exists, "repo_exists": Path(entry["repo_dir"]).exists()}
            if not exists:
                blockers_gate1.append(aid)

        elif aid == "evcap_checkpoint_and_vicuna":
            ckpt_p = Path(entry["evcap_ckpt"])
            vic_p = Path(entry["vicuna_dir"])
            prompt_p = Path(entry["prompt_file"])
            ok = ckpt_p.exists() and vic_p.exists() and prompt_p.exists()
            sha_ok = True
            if verify_small_sha256 and prompt_p.exists():
                sha_ok = sha256_file(prompt_p) == entry["prompt_file_sha256"]
            rec["runtime_status"] = "VERIFIED_RUNTIME" if (ok and sha_ok) else "MISSING_OR_SHA_MISMATCH"
            rec["details"] = {
                "evcap_ckpt_exists": ckpt_p.exists(),
                "vicuna_dir_exists": vic_p.exists(),
                "prompt_file_exists": prompt_p.exists(),
                "prompt_sha_ok": sha_ok,
            }
            if not (ok and sha_ok):
                blockers_gate0.append(aid)

        elif aid == "E_videoufo_static_text_fp16":
            chk = check_npy_memmap_health(
                entry["path"],
                expected_shape=entry["shape"],
                sample_rows=512,
                full_scan_chunk=32768 if full_scan_E else None,
            )
            ids_ok = Path(entry["ids_path"]).exists()
            csv_ok = Path(entry["csv_path"]).exists()
            rec["runtime_status"] = (
                chk["status"] if (ids_ok and csv_ok) else "MISSING_IDS_OR_CSV"
            )
            rec["details"] = {**chk, "ids_exists": ids_ok, "csv_exists": csv_ok}
            if rec["runtime_status"] != "VERIFIED_RUNTIME":
                blockers_gate1.append(aid)

        elif aid == "q_I_train_split1683_faithful_v2":
            q_chk = check_npy_memmap_health(entry["q_path"], expected_shape=entry["q_shape"], full_scan_chunk=512)
            i_chk = check_npy_memmap_health(entry["I_path"], expected_shape=entry["I_shape"], full_scan_chunk=256)
            ids_ok = Path(entry["ids_path"]).exists()
            ok = q_chk["status"] == "VERIFIED_RUNTIME" and i_chk["status"] == "VERIFIED_RUNTIME" and ids_ok
            rec["runtime_status"] = "VERIFIED_RUNTIME" if ok else "MISSING_OR_CORRUPT"
            rec["details"] = {"q": q_chk, "I": i_chk, "ids_exists": ids_ok}
            if not ok:
                blockers_gate0.append(aid)
                blockers_gate1.append(aid)

        elif aid in ("training_references_json", "source_split_manifest"):
            p = Path(entry["path"])
            exists = p.exists()
            sha_ok = (sha256_file(p) == entry["sha256"]) if (exists and verify_small_sha256) else exists
            rec["runtime_status"] = "VERIFIED_RUNTIME" if (exists and sha_ok) else "MISSING_OR_SHA_MISMATCH"
            rec["details"] = {"path": str(p), "exists": exists, "sha_ok": sha_ok}
            if not (exists and sha_ok):
                blockers_gate0.append(aid)
                blockers_gate1.append(aid)

        elif aid == "qformer_caches_train_split1683":
            d1 = Path(entry["primary_ckpt_dir"])
            d2 = Path(entry["fallback_16x32x768_dir"])
            exists = d1.exists() or d2.exists()
            checked_vids = 0
            found_vids = 0
            if check_qformer_vids and exists:
                for vid in check_qformer_vids:
                    checked_vids += 1
                    p2 = d2 / f"{vid}.npy"
                    matches = list(d1.glob(f"{vid}_*.npy")) if d1.exists() else []
                    if matches or p2.exists():
                        found_vids += 1
            rec["runtime_status"] = "VERIFIED_RUNTIME" if (exists and found_vids == checked_vids) else "MISSING_OR_PARTIAL"
            rec["details"] = {
                "primary_dir_exists": d1.exists(),
                "fallback_dir_exists": d2.exists(),
                "checked_vids": checked_vids,
                "found_vids": found_vids,
            }
            if not exists or (checked_vids > 0 and found_vids < checked_vids):
                blockers_gate0.append(aid)

        elif aid in ("E_msrvtt_10k_static_text_fp16", "q_I_reserve_4830_msrvtt_train", "media_near_dup_graph_and_compliant_donor_chain"):
            rec["runtime_status"] = str(entry["status"])
            rec["details"] = {"notes": entry.get("notes")}
            if aid in ("E_msrvtt_10k_static_text_fp16", "media_near_dup_graph_and_compliant_donor_chain"):
                blockers_gate2_3.append(aid)

        else:
            p_raw = entry.get("path") or entry.get("dir") or entry.get("q_path")
            exists = bool(p_raw and Path(p_raw).exists())
            rec["runtime_status"] = "VERIFIED_RUNTIME" if exists else str(entry.get("status", "MISSING_RUNTIME"))
            rec["details"] = {"path": p_raw, "exists": exists}

        results.append(rec)

    return {
        "schema_version": "uarcap_next_gen_runtime_asset_audit_v1",
        "audited_utc": utc_now_iso(),
        "gate0_ready": len(blockers_gate0) == 0,
        "gate1_ready": len(blockers_gate1) == 0,
        "gate2_3_paper_lock_ready": len(blockers_gate0) == 0 and len(blockers_gate1) == 0 and len(blockers_gate2_3) == 0,
        "blockers_gate0": blockers_gate0,
        "blockers_gate1": blockers_gate1,
        "blockers_gate2_3": blockers_gate2_3,
        "assets": results,
    }
