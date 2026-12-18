"""D06 Single Authoritative Path from Sealed PDQ Closure -> Formal Cohort & 42-A Nested Chain Tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.atomic_io import atomic_write_json, sha256_file
from uarcap_v42_pilot.closure_store import run_sharded_streaming_pdq_isolation
from uarcap_v42_pilot.cohort_chain import build_formal_cohort_and_chain_from_pdq_closure
from uarcap_v42_pilot.media_validation_suite import generate_procedural_dynamic_clip_fingerprint
from uarcap_v42_pilot.server_ops import GateBlockedError, _seal_receipt, op_build_formal_from_pdq_closure


def _build_mini_pdq_world(tmp_path: Path) -> tuple[dict, list[dict], list[str], np.ndarray]:
    # 20 distinct procedural sequences:
    # 0: eval (msrvtt_test)
    # 1: train_leaked (same hashes as eval -> MUST be excluded!)
    # 2..9: 8 clean train_512 sources (4 pilot + 2 calib + 2 remaining)
    # 10..17: 8 clean donor clips (10 & 11 share identical file_sha256 -> dedup to smaller clip_id;
    #         12 & 13 share identical caption text -> multi-source text dedup preserving both sources!)
    seqs = [generate_procedural_dynamic_clip_fingerprint(i, seed=31415, n_frames=8, duration_sec=4.0) for i in range(18)]

    clip_defs = [
        ("eval_test_0", ["msrvtt_test"], "YT::EvalTest000", "sha_ev0", seqs[0]),
        ("train_leaked_1", ["msrvtt_train", "internal_train512"], "YT::TrainLk0001", "sha_tl1", seqs[0]),
    ]
    for i in range(2, 10):
        clip_defs.append((f"train_{i:02d}", ["msrvtt_train", "internal_train512"], f"YT::TrainSrc{i:03d}", f"sha_tr_{i}", seqs[i]))
    # Donors 10 & 11: exact byte-identical SHA256!
    clip_defs.append(("donor_10_a", ["donor"], "YT::DonorSrc010", "sha_byte_dup_1011", seqs[10]))
    clip_defs.append(("donor_11_b", ["donor"], "YT::DonorSrc011", "sha_byte_dup_1011", seqs[10]))
    for i in range(12, 18):
        clip_defs.append((f"donor_{i:02d}", ["donor"], f"YT::DonorSrc{i:03d}", f"sha_dn_{i}", seqs[i]))

    clips_meta, op, mp, pp = [], [], [], []
    offs = [0]
    for cid, roles, sk, fsha, sd in clip_defs:
        clips_meta.append(
            {
                "clip_id": cid,
                "roles": roles,
                "canonical_source_key": sk,
                "file_sha256": fsha,
                "file_valid": True,
                "fingerprint_status": "OK",
                "duration_sec": sd["duration_sec"],
            }
        )
        op.append(sd["orig_hashes"])
        mp.append(sd["mirror_hashes"])
        pp.append(sd["pts"])
        offs.append(offs[-1] + sd["orig_hashes"].shape[0])

    closure = run_sharded_streaming_pdq_isolation(
        clips_meta,
        orig_hashes=np.concatenate(op, axis=0),
        mirror_hashes=np.concatenate(mp, axis=0),
        pts=np.concatenate(pp, axis=0),
        clip_offsets=np.asarray(offs, dtype=np.int64),
        store_db_path=tmp_path / "d06.sqlite",
    )

    # Donor CSV & aligned E rows
    donor_cids = ["donor_10_a", "donor_11_b", "donor_12", "donor_13", "donor_14", "donor_15", "donor_16", "donor_17"]
    donor_rows = []
    e_ids = []
    rng = np.random.default_rng(7)
    e_mat = np.zeros((len(donor_cids), 16), dtype=np.float32)
    shared_vec = rng.normal(size=16).astype(np.float32)
    for idx, cid in enumerate(donor_cids):
        # donor_12 & donor_13 share identical caption AND identical E vector!
        cap = "a dog jumps over a fence" if cid in {"donor_12", "donor_13"} else f"unique caption for {cid}"
        e_mat[idx] = shared_vec if cid in {"donor_12", "donor_13"} else rng.normal(size=16).astype(np.float32)
        donor_rows.append({"clip_id": cid, "brief_caption": cap, "row_idx": idx})
        e_ids.append(cid)

    return closure, donor_rows, e_ids, e_mat


def test_formal_cohort_chain_from_pdq_closure_and_error_guards(tmp_path: Path) -> None:
    closure, donor_rows, e_ids, e_mat = _build_mini_pdq_world(tmp_path)
    wd = tmp_path / "wd"
    (wd / "artifacts").mkdir(parents=True)
    (wd / "receipts").mkdir(parents=True)

    full_path = wd / "artifacts" / "pdq_isolation_closure_full.json"
    atomic_write_json(full_path, {"closure": closure})
    from uarcap_v42_pilot.protocol import FROZEN_DECISION_SHA256
    from uarcap_v42_pilot.server_ops import CODE_VERSION_TAG

    pdq_receipt = _seal_receipt(
        {
            "schema_version": "uarcap_v42_pdq_isolation_receipt_v2",
            "status": "ISOLATION_VERIFIED",
            "execution_scope": "production",
            "production_eligible": True,
            "code_version": CODE_VERSION_TAG,
            "work_dir": str(wd.resolve()),
            "frozen_protocol_sha256": FROZEN_DECISION_SHA256,
            "mih_100pct_recall_verified": True,
            "full_closure_path": str(full_path),
            "full_closure_sha256": sha256_file(full_path),
        }
    )
    atomic_write_json(wd / "receipts" / "receipt_pdq_isolation.json", pdq_receipt)

    # 1. Valid build starts 4h continuous clock and builds mutually exclusive pilot/calib + strict nested chain
    r_cc = op_build_formal_from_pdq_closure(
        work_dir=wd,
        donor_rows=donor_rows,
        e_ids=e_ids,
        e_matrix=e_mat,
        n_pilot_sources=4,
        n_calibration_sources=2,
        target_small=3,
        target_large=7,
        require_production_receipt=True,
    )
    assert r_cc["status"] == "BUILT_VERIFIED"
    assert r_cc["inside_4h_continuous_clock"] is True
    assert (wd / "receipts" / "pilot_budget_ledger.json").exists()
    assert r_cc["parent_pdq_receipt_sha256"] == pdq_receipt["receipt_sha256"]

    # Check leaked train source was excluded, byte-dup deduped to donor_10_a, and multi-source text preserved both sources!
    from uarcap_v42_pilot.atomic_io import read_json

    cohort = read_json(wd / "artifacts" / "frozen_cohort_128_plus_8.json")
    chain = read_json(wd / "artifacts" / "nested_chain_full.json")
    all_selected_vids = {x["representative_video_id"] for x in cohort["pilot_sources"] + cohort["calibration_sources"]}
    assert "train_leaked_1" not in all_selected_vids
    assert "donor_10_a" in chain["large_clip_ids"]
    assert "donor_11_b" not in chain["large_clip_ids"]
    shared_u = [u for u in chain["large_unique_texts"] if u["text"] == "a dog jumps over a fence"]
    assert len(shared_u) == 1 and len(shared_u[0]["member_sources"]) == 2

    # 2. Misaligned E row -> MUST raise ENGINEERING_STOP!
    bad_e_ids = list(e_ids)
    bad_e_ids[0], bad_e_ids[1] = bad_e_ids[1], bad_e_ids[0]
    with pytest.raises(RuntimeError, match="CSV_E_ROW_MISALIGNMENT"):
        build_formal_cohort_and_chain_from_pdq_closure(
            pdq_receipt=pdq_receipt,
            pdq_closure=closure,
            donor_rows=donor_rows,
            e_ids=bad_e_ids,
            n_pilot_sources=4,
            n_calibration_sources=2,
            target_small=3,
            target_large=7,
            require_production_receipt=True,
        )

    # 3. Fixture-only PDQ receipt rejected in production mode!
    fixture_receipt = dict(pdq_receipt, execution_scope="fixture_test_only", production_eligible=False)
    with pytest.raises(RuntimeError, match="refusing fixture_test_only"):
        build_formal_cohort_and_chain_from_pdq_closure(
            pdq_receipt=fixture_receipt,
            pdq_closure=closure,
            donor_rows=donor_rows,
            e_ids=e_ids,
            n_pilot_sources=4,
            n_calibration_sources=2,
            target_small=3,
            target_large=7,
            require_production_receipt=True,
        )

    # 4. Missing receipt -> GateBlockedError!
    with pytest.raises(GateBlockedError):
        op_build_formal_from_pdq_closure(work_dir=tmp_path / "empty_wd", donor_rows=donor_rows, e_ids=e_ids)
