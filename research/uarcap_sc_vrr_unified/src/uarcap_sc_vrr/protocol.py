"""Unified protocol loader and path wiring to validity-fixed V5 & V4.2 shared primitives."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_ROOT = Path(__file__).resolve().parents[3]
UNIFIED_PROTOCOL_PATH = PACKAGE_ROOT / "configs" / "UNIFIED_PROTOCOL_LOCK.json"

SC_VRR_PROTOCOL_REVISION = "sc_vrr_unified_v1_20261218"
SC_VRR_U_SMI_CACHE_SALT = "sc_vrr_u_smi_v1_word_chain_eos_hrisk_20261218"


def ensure_v5_validity_src_on_path() -> Path:
    """Expose validity-fixed `uarcap_next_gen` (`118c483f`) without duplicating code."""
    v5_src = RESEARCH_ROOT / "uarcap_next_gen_pytorch" / "src"
    if not v5_src.exists():
        raise FileNotFoundError(f"Cannot locate validity-fixed V5 source directory at {v5_src}")
    v5_str = str(v5_src)
    if v5_str not in sys.path:
        sys.path.insert(0, v5_str)
    return v5_src


ensure_v5_validity_src_on_path()

from uarcap_next_gen.protocol_lock import (  # noqa: E402
    V5_CACHE_COMPAT_SALT,
    V5_VALIDITY_REVISION,
    assert_not_sealed_video_ids,
    atomic_write_json,
    read_json,
    sha256_file,
    sha256_json,
    utc_now_iso,
)


def load_unified_protocol_lock(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else UNIFIED_PROTOCOL_PATH
    data = read_json(p)
    if data.get("schema_version") != "uarcap_sc_vrr_unified_protocol_lock_v1":
        raise ValueError(f"Unexpected unified protocol lock schema: {data.get('schema_version')!r}")
    return data


__all__ = [
    "PACKAGE_ROOT",
    "RESEARCH_ROOT",
    "UNIFIED_PROTOCOL_PATH",
    "SC_VRR_PROTOCOL_REVISION",
    "SC_VRR_U_SMI_CACHE_SALT",
    "V5_VALIDITY_REVISION",
    "V5_CACHE_COMPAT_SALT",
    "ensure_v5_validity_src_on_path",
    "load_unified_protocol_lock",
    "assert_not_sealed_video_ids",
    "atomic_write_json",
    "read_json",
    "sha256_file",
    "sha256_json",
    "utc_now_iso",
]
