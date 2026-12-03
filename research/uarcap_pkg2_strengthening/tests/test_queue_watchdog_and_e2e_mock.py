"""End-to-end CPU mock pipeline, Windows GPU hard-block, watchdog, and packager tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_pkg2.io_utils import read_json
from uarcap_pkg2.packager import package_pkg2_results
from uarcap_pkg2.queue_runner import ALL_TASK_IDS, run_package2_queue
from uarcap_pkg2.stats_ereal import analyze_ereal_suite
from uarcap_pkg2.stats_g1 import analyze_g1_2x2
from uarcap_pkg2.watchdog import run_watchdog_patrol


def test_windows_formal_gpu_hard_blocked(tmp_path: Path) -> None:
    if os.name != "nt":
        pytest.skip("Windows-specific hard-block test")
    with pytest.raises(RuntimeError, match="WINDOWS_GPU_BLOCKED"):
        run_package2_queue(
            config_path=PKG_ROOT / "configs" / "pkg2_config.json",
            package_root=PKG_ROOT,
            runtime_root=tmp_path / "rt",
            run_mode="formal",
            mock_backend=False,
        )


def test_full_cpu_mock_e2e_queue_analysis_watchdog_and_packager(tmp_path: Path) -> None:
    rt = tmp_path / "rt_mock"
    cfg = PKG_ROOT / "configs" / "pkg2_config.json"

    # 1. Smoke run + technical smoke gate PASS
    st_smoke = run_package2_queue(
        config_path=cfg,
        package_root=PKG_ROOT,
        runtime_root=rt,
        run_mode="smoke",
        task_ids=list(ALL_TASK_IDS),
        mock_backend=True,
    )
    assert st_smoke["status"] == "COMPLETED"
    gate = read_json(rt / "gates" / "SMOKE_GATE_RECEIPT.json")
    assert gate["gate_status"] == "PASS"

    # 2. Formal mock run (all 7 tasks: 2 G1 + 5 E-Real models)
    st_formal = run_package2_queue(
        config_path=cfg,
        package_root=PKG_ROOT,
        runtime_root=rt,
        run_mode="formal",
        task_ids=list(ALL_TASK_IDS),
        mock_backend=True,
    )
    assert st_formal["status"] == "COMPLETED"
    assert all(st_formal["tasks"][t]["status"] == "COMPLETED" for t in ALL_TASK_IDS)

    # 3. Formal mock G1 & E-Real statistical analyses
    # Use mock T7V1/T1V7 + mock T1V1/T7V7 copies for G1 E2E
    g1_rep = analyze_g1_2x2(
        arm_paths={
            "T1V1": rt / "formal" / "g1_T1V7" / "generated_captions.json",
            "T7V1": rt / "formal" / "g1_T7V1" / "generated_captions.json",
            "T1V7": rt / "formal" / "g1_T1V7" / "generated_captions.json",
            "T7V7": rt / "formal" / "g1_T7V1" / "generated_captions.json",
        },
        excluded_dev_ids=set(),
        source_cluster_map={},
        out_json_path=rt / "analysis" / "G1_2X2_MOCK_ANALYSIS.json",
        n_boot=20,
        is_synthetic_mock=True,
    )
    assert g1_rep["is_synthetic_mock"] is True

    er_rep = analyze_ereal_suite(
        manifest_path=PKG_ROOT / "manifests" / "EREAL_600_MANIFEST.jsonl",
        model_pred_paths={
            m: rt / "formal" / f"ereal_{m}" / "predictions.jsonl"
            for m in ("videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38")
        },
        out_json_path=rt / "analysis" / "EREAL_MOCK_ANALYSIS.json",
        n_boot=20,
    )
    assert er_rep["is_synthetic_mock"] is True
    assert len(er_rep["models_evaluated"]) == 5
    assert er_rep["H4_qwen35_27b_minus_9b_pack_split"] is not None

    # 4. Watchdog patrol detects COMPLETED cleanly (and verifies low-disk BLOCKED_EXTERNAL guard)
    pat = run_watchdog_patrol(
        config_path=cfg,
        package_root=PKG_ROOT,
        runtime_root=rt,
        run_mode="formal",
        dry_run=True,
        min_free_disk_gb_override=0.01,
    )
    assert pat["status"] == "COMPLETED"
    pat_low = run_watchdog_patrol(
        config_path=cfg,
        package_root=PKG_ROOT,
        runtime_root=rt,
        run_mode="formal",
        dry_run=True,
        min_free_disk_gb_override=999999.0,
    )
    assert pat_low["status"] == "BLOCKED_EXTERNAL"
    assert pat_low["action"] == "HALT_LOW_DISK"

    # 5. Leak-free packager writes SHA256SUMS + delivery manifest
    deliv = package_pkg2_results(runtime_root=rt, out_dir=rt / "delivery", include_tarball=True, compresslevel=1)
    assert deliv["n_files_packaged"] > 10
    assert deliv["n_files_skipped_by_guard"] == 0
    assert (rt / "delivery" / deliv["tarball_file"]).exists()


def test_shell_scripts_use_lf_and_strict_mode() -> None:
    scripts = sorted((PKG_ROOT / "scripts").glob("*.sh"))
    assert len(scripts) == 5
    for sc in scripts:
        raw = sc.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {sc.name}"
        txt = raw.decode("utf-8")
        assert txt.startswith("#!/usr/bin/env bash")
        assert "set -euo pipefail" in txt
