"""Atomic I/O, cryptographic SHA-256 hashing, input-text fingerprinting, and disk guard utilities."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(chunk_size)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def sha256_file_lf(path: str | Path) -> str:
    """Line-ending normalized LF SHA-256 (for cross-platform Windows/Ubuntu manifest consistency)."""
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return sha256_bytes(raw)


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(raw)


def canonical_model_text_input_fingerprint(
    ext_payload: Mapping[str, Sequence[Any]],
    k: int,
    prompt_sha256: str,
    model_config_id: str,
    checkpoint_sha256: str,
    sample_ids: Sequence[str] | None = None,
    model_config_details: Mapping[str, Any] | None = None,
    code_version: str = "3.0.0-frozen-20261206",
) -> str:
    """Hash the complete model+checkpoint+decoding+prompt+sample-set+caption payload delivered to generation.

    Used for safe cross-config prediction deduplication (P0-6): never relies solely on checkpoint
    filename; requires cryptographic checkpoint SHA-256, complete model/decoding config, exact sample
    ID ordering, prompt LF-SHA256, code version, and byte-identical per-query rendered caption lists.
    """
    if not checkpoint_sha256 or len(str(checkpoint_sha256)) < 16:
        raise ValueError("checkpoint_sha256 must be a valid cryptographic digest, not a filename")
    ordered_keys = list(sample_ids) if sample_ids is not None else sorted(ext_payload.keys())
    canonical_rows = {
        qkey: [str(c) for c in ext_payload[qkey][0][:k]] if qkey in ext_payload else []
        for qkey in ordered_keys
    }
    return sha256_json(
        {
            "code_version": code_version,
            "model_config_id": model_config_id,
            "model_config_details": dict(model_config_details) if model_config_details else {},
            "checkpoint_sha256": checkpoint_sha256,
            "prompt_sha256": prompt_sha256,
            "sample_ids_sha256": sha256_json(ordered_keys),
            "n_samples": len(ordered_keys),
            "k": k,
            "captions": canonical_rows,
        }
    )


def atomic_write_text(path: str | Path, content: str, encoding: str = "utf-8") -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def atomic_write_json(path: str | Path, obj: Any, indent: int = 2, sort_keys: bool = True) -> Path:
    text = json.dumps(obj, indent=indent, sort_keys=sort_keys, ensure_ascii=False) + "\n"
    return atomic_write_text(path, text)


def append_jsonl_fsync(path: str | Path, record: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with open(target, "a", encoding="utf-8", newline="\n") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    return target


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def disk_free_gb(path: str | Path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    usage = shutil.disk_usage(p)
    return usage.free / (1024.0 ** 3)
