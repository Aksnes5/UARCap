"""D04 Automatic Scientific Validation Gate & Production Anti-Bypass Tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.media_validation_suite import ALL_POSITIVE_TRANSFORMS, verify_validation_report_strict
from uarcap_v42_pilot.server_ops import GateBlockedError, op_run_pdq_isolation


def _make_full_scale_validation_report(
    *,
    wide_hits: int = 190,
    narrow_hits: int = 180,
    byte_hits: int = 200,
    denom: int = 200,
    synth_strong: int = 1,
    synth_iso: int = 10,
    real_alarm_pairs: int = 10_000,
    shuffled_tested: int = 200,
    tc_digest: str = "tc_ok",
) -> dict:
    tfs = {}
    for tf in ALL_POSITIVE_TRANSFORMS:
        tfs[tf] = {
            "denominator": denom,
            "byte_exact_hits": byte_hits if tf == "byte_copy" else None,
            "wide_path": {"isolated_total": wide_hits},
            "narrow_path": {"isolated_total": narrow_hits},
        }
    return {
        "status": "VALIDATION_PASS",
        "all_gates_passed": True,
        "failed_gates": [],
        "toolchain_digest": tc_digest,
        "cohorts": {"main_count": denom, "subclip_count": denom},
        "positive_transforms": tfs,
        "synthetic_true_negatives": {
            "n_pairs": 10_000,
            "wide_path": {"strong": synth_strong, "isolated_total": synth_iso},
            "narrow_path": {"strong": synth_strong, "isolated_total": synth_iso},
        },
        "real_cross_source_alarm_proxy": {"n_pairs_evaluated": real_alarm_pairs},
        "shuffled_frame_order_stress_test": {"n_clips_tested": shuffled_tested},
    }


def test_validation_exact_189_190_and_179_180_and_neg_boundaries() -> None:
    # Exact boundary pass: 190/200 wide, 180/200 narrow, 1/10000 strong neg, 10/10000 isolated neg
    ok = verify_validation_report_strict(_make_full_scale_validation_report(), require_full_protocol_scale=True, expected_toolchain_digest="tc_ok")
    assert ok["verified"] is True, ok["violations"]

    # 189/200 wide -> FAIL
    f_w = verify_validation_report_strict(_make_full_scale_validation_report(wide_hits=189), require_full_protocol_scale=True)
    assert f_w["verified"] is False and any("WIDE_GATE_FAILED" in v for v in f_w["violations"])

    # 179/200 narrow -> FAIL
    f_n = verify_validation_report_strict(_make_full_scale_validation_report(narrow_hits=179), require_full_protocol_scale=True)
    assert f_n["verified"] is False and any("NARROW_GATE_FAILED" in v for v in f_n["violations"])

    # 199/200 byte copy -> FAIL
    f_b = verify_validation_report_strict(_make_full_scale_validation_report(byte_hits=199), require_full_protocol_scale=True)
    assert f_b["verified"] is False and any("BYTE_COPY_NOT_100PCT" in v for v in f_b["violations"])

    # Missing 1 clip in denominator (199 != 200) -> FAIL
    f_d = verify_validation_report_strict(_make_full_scale_validation_report(denom=199, byte_hits=199), require_full_protocol_scale=True)
    assert f_d["verified"] is False and any("MAIN_COHORT_DENOM_MISMATCH" in v for v in f_d["violations"])

    # Synthetic negative 2/10000 strong or 11/10000 isolated -> FAIL
    f_sn1 = verify_validation_report_strict(_make_full_scale_validation_report(synth_strong=2), require_full_protocol_scale=True)
    assert f_sn1["verified"] is False and any("SYNTH_NEG_STRONG_EXCEEDED" in v for v in f_sn1["violations"])
    f_sn2 = verify_validation_report_strict(_make_full_scale_validation_report(synth_iso=11), require_full_protocol_scale=True)
    assert f_sn2["verified"] is False and any("SYNTH_NEG_ISOLATED_EXCEEDED" in v for v in f_sn2["violations"])

    # Wrong toolchain digest -> FAIL
    f_tc = verify_validation_report_strict(_make_full_scale_validation_report(tc_digest="wrong"), require_full_protocol_scale=True, expected_toolchain_digest="tc_ok")
    assert f_tc["verified"] is False and any("TOOLCHAIN_DIGEST_MISMATCH" in v for v in f_tc["violations"])


def test_production_pdq_isolation_rejects_skip_shrunk_targets_and_empty_brute_force(tmp_path: Path) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"clips": []}), encoding="utf-8")
    (tmp_path / "wd" / "pdq_campaign" / "shards").mkdir(parents=True)

    # 1. Production mode rejects skip-validation
    with pytest.raises(GateBlockedError, match="PRODUCTION_GATE_VIOLATION"):
        op_run_pdq_isolation(
            work_dir=tmp_path / "wd",
            media_manifest_json=manifest,
            require_validation_pass=False,
            allow_unit_test_scale=False,
        )

    # 2. Production mode rejects shrunk targets (1000, 5000 instead of 100K, 500K)
    with pytest.raises(GateBlockedError, match="shrunk chain targets"):
        op_run_pdq_isolation(
            work_dir=tmp_path / "wd",
            media_manifest_json=manifest,
            target_small=1000,
            target_large=5000,
            allow_unit_test_scale=False,
        )

    # 3. Empty shards -> empty brute-force recall MUST BLOCK (never report True!)
    res = op_run_pdq_isolation(
        work_dir=tmp_path / "wd",
        media_manifest_json=manifest,
        target_small=1,
        target_large=2,
        require_validation_pass=False,
        allow_unit_test_scale=True,
    )
    assert res["status"] == "DATA_ISOLATION_BLOCKED"
    assert res["mih_100pct_recall_verified"] is False
    assert any("EMPTY_BRUTE_FORCE_RECALL_AUDIT" in b for b in res["blockers"])
