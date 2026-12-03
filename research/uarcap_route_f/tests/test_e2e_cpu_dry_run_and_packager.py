"""End-to-end CPU mock CLI pipeline, formal gate enforcement, and leak-free packager tests."""
from __future__ import annotations

from pathlib import Path
import tarfile
import pytest

from uarcap_route_f.cli import main as cli_main
from uarcap_route_f.config import DEFAULT_CONFIG_PATH, MODULE_ROOT, load_config
from uarcap_route_f.dual_protocol_runner import _verify_formal_gates
from uarcap_route_f.io_utils import atomic_write_json, read_json, sha256_file
from uarcap_route_f.packager import package_route_f_results


def test_formal_gate_blocks_without_preflight_pilot_and_author_approval(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    rt = tmp_path / "rt"
    formal_m = MODULE_ROOT / "manifests" / "ROUTE_F_FORMAL_MANIFEST.jsonl"

    # Missing all three -> must raise RuntimeError
    with pytest.raises(RuntimeError, match="FORMAL_GATE_BLOCKED"):
        _verify_formal_gates(cfg, rt, formal_m, None, allow_mock_bypass=False)

    # Provide preflight + pilot PASS, still missing author approval -> must still block!
    atomic_write_json(rt / "gates" / "PREFLIGHT_RECEIPT.json", {"status": "PASS"})
    atomic_write_json(rt / "pilot" / "PILOT_GATE_RECEIPT.json", {"gate_status": "PASS"})
    with pytest.raises(RuntimeError, match="AUTHOR_FORMAL_APPROVAL"):
        _verify_formal_gates(cfg, rt, formal_m, None, allow_mock_bypass=False)

    # Provide author approval with exact manifest SHA -> PASS!
    atomic_write_json(
        rt / "gates" / "AUTHOR_FORMAL_APPROVAL.json",
        {"approved": True, "formal_manifest_sha256": sha256_file(formal_m)},
    )
    res = _verify_formal_gates(cfg, rt, formal_m, None, allow_mock_bypass=False)
    assert res["approved"] is True


def test_cli_e2e_cpu_mock_pipeline_and_packager_guards(tmp_path: Path) -> None:
    pilot_m = MODULE_ROOT / "manifests" / "ROUTE_F_PILOT_MANIFEST.jsonl"
    pilot_dir = tmp_path / "pilot_out"
    stats_out = tmp_path / "analysis" / "pilot_stats.json"
    wd_dir = tmp_path / "watchdog"
    tar_out = tmp_path / "delivery" / "route_f_mock.tar.gz"

    rc1 = cli_main([
        "--config", str(DEFAULT_CONFIG_PATH),
        "run-pilot",
        "--manifest", str(pilot_m),
        "--out-dir", str(pilot_dir),
        "--mock-backend",
    ])
    assert rc1 == 0
    pg = read_json(pilot_dir / "PILOT_GATE_RECEIPT.json")
    assert pg["gate_status"] == "PASS"
    assert pg["is_synthetic_mock"] is True
    assert pg["checks"]["shared_prefix_tensor_identity"] is True
    assert pg["checks"]["zero_bare_space_token_29871_and_finite_mcq"] is True

    rc2 = cli_main([
        "--config", str(DEFAULT_CONFIG_PATH),
        "analyze",
        "--manifest", str(pilot_m),
        "--run-dir", str(pilot_dir),
        "--out-json", str(stats_out),
        "--n-boot", "300",
    ])
    assert rc2 == 0
    st = read_json(stats_out)
    assert st["is_synthetic_mock"] is True
    assert st["n_items_denominator"] == 40

    rc3 = cli_main([
        "--config", str(DEFAULT_CONFIG_PATH),
        "watchdog",
        "--run-dir", str(pilot_dir),
        "--watchdog-dir", str(wd_dir),
        "--dry-run-no-spawn",
    ])
    assert rc3 == 0
    assert read_json(wd_dir / "WATCHDOG_LAST_PATROL.json")["action"] == "NOOP_COMPLETED"

    # Drop forbidden files into source_dir to verify packager security & no-weights guards!
    (pilot_dir / "fake_model.pt").write_bytes(b"weights")
    (pilot_dir / "clip.mp4").write_bytes(b"video")
    (pilot_dir / "my_secret_token.txt").write_text("do-not-upload", encoding="utf-8")

    man = package_route_f_results(tmp_path, tar_out)
    assert man["n_files_skipped_by_guard"] == 3
    with tarfile.open(tar_out, "r:gz") as tf:
        names = tf.getnames()
    assert "PACKAGE_SHA256SUMS.txt" in names
    assert not any(n.endswith(".pt") or n.endswith(".mp4") or "secret" in n for n in names)
