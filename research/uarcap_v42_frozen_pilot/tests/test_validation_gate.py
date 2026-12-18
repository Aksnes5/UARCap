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

from uarcap_v42_pilot.atomic_io import atomic_write_json, sha256_file, sha256_json, utc_now_iso
from uarcap_v42_pilot.media_pdq_fingerprint import get_media_toolchain_versions
from uarcap_v42_pilot.media_validation_suite import ALL_POSITIVE_TRANSFORMS, verify_validation_report_strict
from uarcap_v42_pilot.protocol import FROZEN_DECISION_SHA256
from uarcap_v42_pilot.server_backends import CODE_VERSION_TAG
from uarcap_v42_pilot.server_ops import GateBlockedError, _seal_receipt, op_extract_fingerprints, op_run_pdq_isolation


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


def test_extract_fingerprints_enforces_validation_receipt_and_approved_budget_cap(tmp_path: Path) -> None:
    """Verify `op_extract_fingerprints` fail-closes in production mode without explicit positive
    `--max-wall-seconds` AND a cryptographically sealed, manifest-bound, full-protocol-scale
    `receipt_validate_fingerprints.json` + `PDQ_VALIDATION_REPORT.json`.
    """
    wd = tmp_path / "wd"
    wd.mkdir(parents=True)
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"clips": []}), encoding="utf-8")
    manifest_sha = sha256_file(manifest)

    # Terminal-sealed V3 fixture (so S0 guard passes once validation & budget gates pass)
    wl_p = tmp_path / "wl.json"
    st_p = tmp_path / "st.json"
    tr_p = tmp_path / "tr.json"
    wl_p.write_text(json.dumps({"authorized_task_ids": ["t1"]}), encoding="utf-8")
    st_p.write_text(
        json.dumps({"authorized_tasks": [{"task_id": "t1", "state": "COMPLETE_VERIFIED"}], "worker_alive": False}),
        encoding="utf-8",
    )
    tr_p.write_text(
        json.dumps({"dag_verdict": "AUTHORIZED_WORK_COMPLETE", "hold_file_present": True, "worker_alive": False}),
        encoding="utf-8",
    )
    common_v3 = dict(
        v3_whitelist_path=wl_p,
        v3_status_path=st_p,
        v3_terminal_receipt_path=tr_p,
        min_free_disk_gib=0.01,
    )

    # 1. Missing --max-wall-seconds in production mode -> FAIL CLOSED
    with pytest.raises(GateBlockedError, match="CPU_CAMPAIGN_CAP_REQUIRED"):
        op_extract_fingerprints(work_dir=wd, media_manifest_json=manifest, authorized=True, max_wall_seconds=None, **common_v3)

    # 2. Zero / negative --max-wall-seconds -> FAIL CLOSED
    for bad_cap in (0.0, -5.0):
        with pytest.raises(GateBlockedError, match="CPU_CAMPAIGN_CAP_INVALID"):
            op_extract_fingerprints(work_dir=wd, media_manifest_json=manifest, authorized=True, max_wall_seconds=bad_cap, **common_v3)

    # 3. Attempting to skip validation gate in production mode -> FAIL CLOSED
    with pytest.raises(GateBlockedError, match="PRODUCTION_GATE_VIOLATION"):
        op_extract_fingerprints(
            work_dir=wd,
            media_manifest_json=manifest,
            authorized=True,
            max_wall_seconds=3600.0,
            require_validation_pass=False,
            **common_v3,
        )

    # 4. Missing validation receipt -> FAIL CLOSED
    with pytest.raises(GateBlockedError, match="VALIDATION_RECEIPT_MISSING"):
        op_extract_fingerprints(work_dir=wd, media_manifest_json=manifest, authorized=True, max_wall_seconds=3600.0, **common_v3)

    tc_digest = sha256_json(get_media_toolchain_versions())
    rep_path = wd / "pdq_validation" / "PDQ_VALIDATION_REPORT.json"
    rec_path = wd / "receipts" / "receipt_validate_fingerprints.json"

    def _write_validation_artifacts(*, report_obj: dict, full_scale: bool = True, prod_elig: bool = True, m_sha: str = manifest_sha, tamper_receipt: bool = False) -> None:
        atomic_write_json(rep_path, report_obj)
        rec = _seal_receipt(
            {
                "schema_version": "uarcap_v42_validate_fingerprints_receipt_v2",
                "generated_at_utc": utc_now_iso(),
                "status": report_obj["status"],
                "execution_scope": "production" if full_scale else "fixture_test_only",
                "production_eligible": prod_elig,
                "all_gates_passed": bool(report_obj["all_gates_passed"]),
                "full_protocol_scale": full_scale,
                "failed_gates": list(report_obj.get("failed_gates", [])),
                "code_version": CODE_VERSION_TAG,
                "work_dir": str(wd.resolve()),
                "frozen_protocol_sha256": FROZEN_DECISION_SHA256,
                "toolchain_digest": report_obj.get("toolchain_digest"),
                "media_manifest_sha256": m_sha,
                "report_path": str(rep_path.resolve()),
                "report_sha256": sha256_file(rep_path),
            }
        )
        if tamper_receipt:
            rec["full_protocol_scale"] = not rec["full_protocol_scale"]
        atomic_write_json(rec_path, rec)

    # 5. Failed validation receipt -> FAIL CLOSED
    bad_rep = _make_full_scale_validation_report(wide_hits=180, tc_digest=tc_digest)
    bad_rep["status"] = "VALIDATION_FAILED_HOLD"
    bad_rep["all_gates_passed"] = False
    bad_rep["failed_gates"] = ["wide_below_95pct"]
    _write_validation_artifacts(report_obj=bad_rep, full_scale=True, prod_elig=False)
    with pytest.raises(GateBlockedError, match="CPU_CAMPAIGN_VALIDATION_GATE_BLOCKED"):
        op_extract_fingerprints(work_dir=wd, media_manifest_json=manifest, authorized=True, max_wall_seconds=3600.0, **common_v3)

    # 6. Shrunk / non-production validation receipt in production mode -> FAIL CLOSED
    good_rep = _make_full_scale_validation_report(tc_digest=tc_digest)
    _write_validation_artifacts(report_obj=good_rep, full_scale=False, prod_elig=False)
    with pytest.raises(GateBlockedError, match="VALIDATION_RECEIPT_NOT_FULL_PROTOCOL_SCALE"):
        op_extract_fingerprints(work_dir=wd, media_manifest_json=manifest, authorized=True, max_wall_seconds=3600.0, **common_v3)

    # 7. Tampered validation receipt seal -> FAIL CLOSED
    _write_validation_artifacts(report_obj=good_rep, full_scale=True, prod_elig=True, tamper_receipt=True)
    with pytest.raises(GateBlockedError, match="VALIDATION_RECEIPT_SEAL_INVALID"):
        op_extract_fingerprints(work_dir=wd, media_manifest_json=manifest, authorized=True, max_wall_seconds=3600.0, **common_v3)

    # 8. Manifest SHA mismatch -> FAIL CLOSED
    _write_validation_artifacts(report_obj=good_rep, full_scale=True, prod_elig=True, m_sha="0" * 64)
    with pytest.raises(GateBlockedError, match="VALIDATION_RECEIPT_MANIFEST_SHA_MISMATCH"):
        op_extract_fingerprints(work_dir=wd, media_manifest_json=manifest, authorized=True, max_wall_seconds=3600.0, **common_v3)

    # 9. Valid sealed full-scale validation receipt + tampered underlying report -> FAIL CLOSED
    _write_validation_artifacts(report_obj=good_rep, full_scale=True, prod_elig=True)
    rep_path.write_text(rep_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(GateBlockedError, match="VALIDATION_REPORT_MISSING_OR_SHA_MISMATCH"):
        op_extract_fingerprints(work_dir=wd, media_manifest_json=manifest, authorized=True, max_wall_seconds=3600.0, **common_v3)

    # 10. Valid sealed full-scale validation receipt + explicit approved budget cap -> PASSES!
    _write_validation_artifacts(report_obj=good_rep, full_scale=True, prod_elig=True)
    ext_rec = op_extract_fingerprints(work_dir=wd, media_manifest_json=manifest, authorized=True, max_wall_seconds=3600.0, **common_v3)
    assert ext_rec["status"] == "COMPLETE"
    assert ext_rec["execution_scope"] == "production"
    assert ext_rec["production_eligible"] is True
    assert ext_rec["authorized_wall_seconds"] == 3600.0
    assert ext_rec["validation_gate_verified"] is True
    assert ext_rec["validation_full_protocol_scale"] is True
    assert ext_rec["validation_receipt_sha256"] is not None
    assert ext_rec["validation_report_sha256"] == sha256_file(rep_path)
