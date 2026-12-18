"""D01 Release Contract Tests: Raw-Byte Protocol Verification, Fixture/Production Isolation & Auth Gates."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.protocol import (
    FROZEN_DECISION_SHA256,
    ISOLATION_ADDENDUM_SHA256,
    verify_frozen_protocols_raw_bytes,
    verify_release_manifest,
)
from uarcap_v42_pilot.server_ops import GateBlockedError, op_extract_fingerprints, op_gpu_acceptance, op_run_frozen_pilot

CLI_SCRIPT = _ROOT / "scripts" / "uarcap_v42_pilot_cli.py"


def test_raw_byte_tamper_rejected_on_both_frozen_protocols(tmp_path: Path) -> None:
    ok = verify_frozen_protocols_raw_bytes()
    assert ok["verified"] is True
    assert ok["decision_sha256"] == FROZEN_DECISION_SHA256
    assert ok["addendum_sha256"] == ISOLATION_ADDENDUM_SHA256
    assert ok["cpu_campaign_authorized"] is False
    assert ok["execution_authorized"] is False

    # 1-byte tamper of FROZEN_PILOT_DECISION copy -> MUST raise INTEGRITY_HOLD
    d_copy = tmp_path / "decision_tampered.json"
    d_bytes = (_ROOT / "configs" / "frozen_pilot_decision_copy_readonly.json").read_bytes()
    d_copy.write_bytes(d_bytes + b" ")
    with pytest.raises(RuntimeError, match="INTEGRITY_HOLD"):
        verify_frozen_protocols_raw_bytes(decision_path=d_copy)

    # 1-byte tamper of SOURCE_ISOLATION_PROTOCOL_ADDENDUM copy -> MUST raise INTEGRITY_HOLD
    a_copy = tmp_path / "addendum_tampered.json"
    a_bytes = (_ROOT / "configs" / "source_isolation_protocol_addendum_readonly.json").read_bytes()
    a_copy.write_bytes(a_bytes + b"\n")
    with pytest.raises(RuntimeError, match="INTEGRITY_HOLD"):
        verify_frozen_protocols_raw_bytes(addendum_path=a_copy)


def test_release_manifest_detects_single_byte_tamper(tmp_path: Path) -> None:
    # Build minimal cloned package dir with valid frozen configs + SHA256SUMS.txt
    pkg = tmp_path / "pkg"
    (pkg / "configs").mkdir(parents=True)
    for name in ("frozen_pilot_decision_copy_readonly.json", "source_isolation_protocol_addendum_readonly.json"):
        shutil.copy2(_ROOT / "configs" / name, pkg / "configs" / name)
    sample_f = pkg / "sample.txt"
    sample_f.write_bytes(b"hello_v42\n")

    from uarcap_v42_pilot.atomic_io import sha256_file

    lines = [
        f"{sha256_file(pkg / 'configs' / 'frozen_pilot_decision_copy_readonly.json')}  configs/frozen_pilot_decision_copy_readonly.json",
        f"{sha256_file(pkg / 'configs' / 'source_isolation_protocol_addendum_readonly.json')}  configs/source_isolation_protocol_addendum_readonly.json",
        f"{sha256_file(sample_f)}  sample.txt",
    ]
    (pkg / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    res = verify_release_manifest(pkg)
    assert res["release_verified"] is True and res["files_verified"] == 3

    # Tamper 1 byte in sample.txt -> MUST fail closed!
    sample_f.write_bytes(b"hello_v43\n")
    with pytest.raises(RuntimeError, match="RELEASE_MANIFEST_MISMATCH"):
        verify_release_manifest(pkg)


def test_unauthorized_production_entries_fail_closed(tmp_path: Path) -> None:
    dummy_manifest = tmp_path / "m.json"
    dummy_manifest.write_text(json.dumps({"clips": []}), encoding="utf-8")

    with pytest.raises(GateBlockedError, match="CPU_CAMPAIGN_NOT_AUTHORIZED"):
        op_extract_fingerprints(work_dir=tmp_path / "w1", media_manifest_json=dummy_manifest, authorized=False)

    with pytest.raises(GateBlockedError):
        op_gpu_acceptance(work_dir=tmp_path / "w2", authorized=False)

    with pytest.raises(GateBlockedError):
        op_run_frozen_pilot(work_dir=tmp_path / "w3", authorized=False)

    # Also test CLI verify-release fails closed if missing SHA256SUMS in empty pkg dir
    p = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), "verify-release", "--package-root", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert p.returncode != 0
