"""Atomic I/O, deterministic SHA256 hashing, and frozen PCG64 substream RNG.

Implements the exact RNG derivation specified in `FROZEN_PILOT_DECISION.json`:
`shared.identity`:
  - Break score ties by ascending UTF-8 SHA256 of deduplicated caption text.
  - Use NumPy PCG64 with substream seeds derived as the big-endian integer of the
    first 16 bytes of `SHA256(f"{root_seed}|{canonical_source_key}|{role}|{seq}")`.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def derive_pcg64_seed(
    root_seed: int | str,
    canonical_source_key: str,
    role: str,
    seq: int | str = 0,
) -> int:
    """Exact PCG64 128-bit integer seed per FROZEN_PILOT_DECISION.json shared.identity."""
    payload = f"{root_seed}|{canonical_source_key}|{role}|{seq}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:16], byteorder="big", signed=False)


def make_pcg64_rng(
    root_seed: int | str,
    canonical_source_key: str,
    role: str,
    seq: int | str = 0,
) -> tuple[np.random.Generator, int]:
    """Return `(np.random.Generator(PCG64(seed)), seed_int)` with exact frozen provenance."""
    seed_int = derive_pcg64_seed(root_seed, canonical_source_key, role, seq)
    return np.random.Generator(np.random.PCG64(seed_int)), seed_int


def tie_break_key(text: str) -> str:
    """UTF-8 SHA256 hex digest for ascending tie-breaking per FROZEN_PILOT_DECISION.json."""
    return sha256_text(text)


def atomic_write_bytes(path: str | Path, payload: bytes) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise
    return target


def atomic_write_json(path: str | Path, obj: Any, *, indent: int = 2) -> Path:
    text = json.dumps(obj, indent=indent, ensure_ascii=False, sort_keys=False) + "\n"
    return atomic_write_bytes(path, text.encode("utf-8"))


def append_jsonl(path: str | Path, record: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n").encode("utf-8")
    with open(target, "ab") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    return target


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
