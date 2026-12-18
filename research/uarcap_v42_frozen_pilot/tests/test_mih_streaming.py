"""D05 Sharded/Disk-Externalized Exact MIH & Streaming Closure Tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.closure_store import run_sharded_streaming_pdq_isolation
from uarcap_v42_pilot.media_near_dup_index import (
    build_42a_closure_chain,
    build_narrow_mih_index,
    build_wide_mih_index,
    run_pdq_isolation_closure,
    verify_mih_recall_against_brute_force,
)
from uarcap_v42_pilot.media_validation_suite import generate_procedural_dynamic_clip_fingerprint


def _flip_n_bits(h: np.ndarray, n_flips: int) -> np.ndarray:
    out = h.copy()
    if n_flips <= 0:
        return out
    positions = np.linspace(0, 255, n_flips, endpoint=False, dtype=int)
    for bp in positions:
        out[bp // 8] ^= np.uint8(1 << (7 - (bp % 8)))
    return out


def test_ultra_hot_bucket_and_exact_15_16_29_30_boundaries() -> None:
    rng = np.random.default_rng(20261218)
    base = rng.integers(0, 256, size=(32,), dtype=np.uint8)
    # 120 identical frames in ONE ultra-hot bucket + boundary hashes at exact Hamming 15, 16, 29, 30
    hot = np.repeat(base[None, :], 120, axis=0)
    b15 = _flip_n_bits(base, 15)[None, :]
    b16 = _flip_n_bits(base, 16)[None, :]
    b29 = _flip_n_bits(base, 29)[None, :]
    b30 = _flip_n_bits(base, 30)[None, :]
    db = np.concatenate([hot, b15, b16, b29, b30], axis=0)
    f2c = np.arange(db.shape[0], dtype=np.int32)

    wide = build_wide_mih_index(db, f2c)
    narrow = build_narrow_mih_index(db, f2c)

    # Zero truncation: ALL 120 hot frames + exact boundary hits MUST be returned!
    wf, _ = wide.query_frame_matches(base)
    nf, _ = narrow.query_frame_matches(base)
    assert len(wf) == 123  # 120 hot + b15 + b16 + b29 (excludes b30)
    assert 123 not in set(wf.tolist())
    assert len(nf) == 121  # 120 hot + b15 (excludes b16, b29, b30)
    assert 121 not in set(nf.tolist())

    assert verify_mih_recall_against_brute_force(wide, base[None, :])["passed_100pct_recall"] is True
    assert verify_mih_recall_against_brute_force(narrow, base[None, :])["passed_100pct_recall"] is True


def test_streaming_closure_exact_equivalence_cross_shard_bridge_and_crash_resume(tmp_path: Path) -> None:
    seqs = [generate_procedural_dynamic_clip_fingerprint(i, seed=2026, n_frames=10, duration_sec=5.0) for i in range(10)]

    # Cross-shard multi-hop bridge + time reversal + post-merge suspect expansion:
    # Shard 0: anchor eval (0)
    # Shard 1: donor_a (1) = time-reversed copy of anchor eval -> STRONG merge!
    # Shard 2: donor_b (2) = 4-frame overlap with donor_a -> SUSPECT propagated from merged donor_a!
    # Shard 3: donor_c (3) = same canonical source as donor_b -> quarantined via component!
    # Shard 4+: clean donors (4..9)
    rev_0 = {
        **seqs[0],
        "orig_hashes": seqs[0]["orig_hashes"][::-1].copy(),
        "mirror_hashes": seqs[0]["mirror_hashes"][::-1].copy(),
    }
    susp_2 = {**seqs[2], "orig_hashes": seqs[2]["orig_hashes"].copy(), "mirror_hashes": seqs[2]["mirror_hashes"].copy()}
    susp_2["orig_hashes"][1:5] = rev_0["orig_hashes"][1:5]
    susp_2["mirror_hashes"][1:5] = rev_0["mirror_hashes"][1:5]

    clip_defs = [
        ("eval_0", ["msrvtt_test"], "YT::Eval0000000", "sha0", seqs[0]),
        ("donor_a_rev", ["donor"], "YT::DonorA00001", "sha1", rev_0),
        ("donor_b_susp", ["donor"], "YT::DonorB00002", "sha2", susp_2),
        ("donor_c_same_b", ["donor"], "YT::DonorB00002", "sha3", seqs[3]),
        ("donor_4", ["donor"], "YT::Clean000004", "sha4", seqs[4]),
        ("donor_5", ["donor"], "YT::Clean000005", "sha5", seqs[5]),
        ("donor_6", ["donor"], "YT::Clean000006", "sha6", seqs[6]),
        ("donor_7", ["donor"], "YT::Clean000007", "sha7", seqs[7]),
    ]

    clips_meta = []
    op, mp, pp = [], [], []
    offs = [0]
    for cid, roles, src_k, fsha, sd in clip_defs:
        clips_meta.append(
            {
                "clip_id": cid,
                "roles": roles,
                "canonical_source_key": src_k,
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

    all_o = np.concatenate(op, axis=0)
    all_m = np.concatenate(mp, axis=0)
    all_p = np.concatenate(pp, axis=0)
    c_off = np.asarray(offs, dtype=np.int64)

    # 1. Reference in-memory closure
    ref = run_pdq_isolation_closure(clips_meta, orig_hashes=all_o, mirror_hashes=all_m, pts=all_p, clip_offsets=c_off)

    # 2. Streaming chunked closure with TINY db_chunk_frames=15 (forces 5+ DB chunks across bridge!)
    stream_single = run_sharded_streaming_pdq_isolation(
        clips_meta,
        orig_hashes=all_o,
        mirror_hashes=all_m,
        pts=all_p,
        clip_offsets=c_off,
        store_db_path=tmp_path / "single.sqlite",
        db_chunk_frames=15,
    )
    assert stream_single["closure_exhausted"] is True
    assert stream_single["capacity_model"]["raw_frame_array_bytes_73_per_frame"] == int(all_o.shape[0] * 73)

    # 3. Crash after 1 closure round & resume from same SQLite store -> MUST match reference bit-for-bit!
    crash_db = tmp_path / "crash_resume.sqlite"
    partial = run_sharded_streaming_pdq_isolation(
        clips_meta,
        orig_hashes=all_o,
        mirror_hashes=all_m,
        pts=all_p,
        clip_offsets=c_off,
        store_db_path=crash_db,
        db_chunk_frames=15,
        max_closure_rounds_for_interrupt_test=1,
    )
    assert partial["closure_exhausted"] is False
    resumed = run_sharded_streaming_pdq_isolation(
        clips_meta,
        orig_hashes=all_o,
        mirror_hashes=all_m,
        pts=all_p,
        clip_offsets=c_off,
        store_db_path=crash_db,
        db_chunk_frames=15,
    )
    assert resumed["closure_exhausted"] is True

    # Exact bit-for-bit equivalence of clip states, eligibility, components, and 42-A prefixes!
    assert ref["clips"] == stream_single["clips"] == resumed["clips"]
    assert ref["components"] == stream_single["components"] == resumed["components"]
    c_ref = build_42a_closure_chain(ref, target_small=2, target_large=4)
    c_res = build_42a_closure_chain(resumed, target_small=2, target_large=4)
    assert c_ref["small"]["clip_ids"] == c_res["small"]["clip_ids"]
    assert c_ref["large"]["clip_ids"] == c_res["large"]["clip_ids"]
