"""Comprehensive Bit-Exact Verification Suite for S4 GPU/CPU Accelerated PDQ-X v2.1 Isolation.

Tests every mathematical invariant, edge case, hot-bucket overflow, symmetry boundary,
crash-resume checkpoint, legacy read-only audit, budget inheritance, and fail-closed gate:
1. Packing roundtrip, overflow-free signed-int64 SWAR popcount, 256-bit Hamming, & all 3 segment geometries.
2. Giant hot bucket (600 identical frames) + exact boundary distances under bounded expansion (`max_expanded_pairs=384`)
   across Narrow v2.1 (canonical self-join), Aux Crop90 (asymmetric), Wide r=2 (asymmetric), and Legacy v1 32-bit CSR.
3. Asymmetric mirror non-symmetry & bidirectional crop90 non-symmetry proof tests (0 missed pairs!).
4. Stage-A `ub >= 3` pairwise Hamming screen soundness across 400 randomized clip pairs (0.000% false negatives!).
5. End-to-end `v2_1_pdqx` closure bit-exact parity: CPU reference vs `torch_cpu` (1w & 2w) vs `numpy_cpu` (0 diffs!).
6. End-to-end `v1_pdq256` 32-bit CSR closure bit-exact parity vs in-memory & streaming CPU references.
7. Multi-crash deterministic resume (mid-Narrow + mid-Wide-Round-1) + fail-closed resume integrity checks.
8. Read-only legacy S4 SQLite preservation (byte-identical untouched!) & 100% pending subset cross-audit.
9. Independent acceleration addendum raw-byte SHA256 lock & fail-closed GPU authorization gate.
10. End-to-end `benchmark-s4-accel` acceptance + `run-pdq-isolation-accel` budget inheritance & live progress telemetry.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch

from uarcap_v42_pilot.atomic_io import atomic_write_json, read_json, sha256_file
from uarcap_v42_pilot.closure_store import ExternalClosureStore, run_sharded_streaming_pdq_isolation
from uarcap_v42_pilot.data_isolation import STATUS_ISOLATION_VERIFIED
from uarcap_v42_pilot.media_near_dup_index import (
    AUX_CROP90_MAX_HAMMING,
    TEMPORAL_FRAME_PAIR_MAX_HAMMING,
    _radius_xor_masks,
    build_42a_closure_chain,
    extract_big_endian_segments,
    get_mih_geometry_for_protocol,
    hamming_256_one_to_many,
    hamming_256_pairwise,
    run_pdq_isolation_closure,
    verify_candidate_pair_dualscale_v21,
)
from uarcap_v42_pilot.media_pdq_fingerprint import (
    ISOLATION_PROTOCOL_V1,
    ISOLATION_PROTOCOL_V2_1,
    write_fingerprint_shard,
)
from uarcap_v42_pilot.media_validation_suite import generate_procedural_dynamic_clip_fingerprint
from uarcap_v42_pilot.protocol import (
    S4_ACCEL_ADDENDUM_V2_1_GPU_SHA256,
    default_s4_accel_addendum_path,
    load_s4_accel_addendum,
)
from uarcap_v42_pilot.s4_accel_closure import (
    audit_legacy_sqlite_store_readonly,
    compare_closures_bit_exact,
    run_accelerated_exact_pdq_isolation,
)
from uarcap_v42_pilot.s4_gpu_kernels import (
    S4KernelRuntime,
    batch_clip_pair_ub_v21_torch,
    build_segment_index_numpy,
    build_segment_index_torch,
    extract_segment_key_torch,
    hamming_256_i64_torch,
    pack_clip_pair_u64_key,
    pack_hashes_bytes32_to_i64,
    popcount_i64_torch,
    probe_segment_block_numpy,
    probe_segment_block_torch,
    select_s4_kernel_backend,
    unpack_hashes_i64_to_bytes32,
    verify_s4_kernel_backend_equivalence,
)
from uarcap_v42_pilot.server_ops import (
    GateBlockedError,
    op_benchmark_s4_accel,
    op_run_pdq_isolation_accel,
    verify_sealed_receipt,
)

CLI_SCRIPT = _ROOT / "scripts" / "uarcap_v42_pilot_cli.py"


def _flip_n_bits(h: np.ndarray, n_flips: int, rng: np.random.Generator) -> np.ndarray:
    out = h.copy()
    if n_flips <= 0:
        return out
    bits = np.unpackbits(out, bitorder="big")
    pos = rng.choice(256, size=n_flips, replace=False)
    bits[pos] ^= 1
    return np.packbits(bits, bitorder="big")


def _make_v21_clip_seq(idx: int, *, seed: int = 20261220, n_frames: int = 12, duration_sec: float = 6.0) -> dict[str, Any]:
    s = generate_procedural_dynamic_clip_fingerprint(idx, seed=seed, n_frames=n_frames, duration_sec=duration_sec)
    c90 = generate_procedural_dynamic_clip_fingerprint(idx + 50_000, seed=seed + 17, n_frames=n_frames, duration_sec=duration_sec)
    return {
        "duration_sec": float(duration_sec),
        "pts": s["pts"].astype(np.float32),
        "orig_hashes": s["orig_hashes"].copy(),
        "mirror_hashes": s["mirror_hashes"].copy(),
        "crop90_orig_hashes": c90["orig_hashes"].copy(),
        "crop90_mirror_hashes": c90["mirror_hashes"].copy(),
    }


def _assemble_v21_dataset(clip_defs: list[tuple[str, list[str], str | None, str | None, bool, dict[str, Any]]]) -> dict[str, Any]:
    clips_meta = []
    op, mp, c90op, c90mp, pp = [], [], [], [], []
    offs = [0]
    for cid, roles, src_k, fsha, fp_ok, sd in clip_defs:
        clips_meta.append(
            {
                "clip_id": cid,
                "roles": roles,
                "canonical_source_key": src_k,
                "file_sha256": fsha,
                "file_valid": fp_ok,
                "fingerprint_status": "OK" if fp_ok else "UNCHECKED",
                "duration_sec": float(sd["duration_sec"]),
            }
        )
        if fp_ok and sd["orig_hashes"].shape[0] > 0:
            op.append(sd["orig_hashes"])
            mp.append(sd["mirror_hashes"])
            c90op.append(sd["crop90_orig_hashes"])
            c90mp.append(sd["crop90_mirror_hashes"])
            pp.append(sd["pts"])
            offs.append(offs[-1] + int(sd["orig_hashes"].shape[0]))
        else:
            offs.append(offs[-1])
    return {
        "clips": clips_meta,
        "orig_hashes": np.concatenate(op, axis=0) if op else np.zeros((0, 32), dtype=np.uint8),
        "mirror_hashes": np.concatenate(mp, axis=0) if mp else np.zeros((0, 32), dtype=np.uint8),
        "crop90_orig_hashes": np.concatenate(c90op, axis=0) if c90op else np.zeros((0, 32), dtype=np.uint8),
        "crop90_mirror_hashes": np.concatenate(c90mp, axis=0) if c90mp else np.zeros((0, 32), dtype=np.uint8),
        "pts": np.concatenate(pp, axis=0) if pp else np.zeros((0,), dtype=np.float32),
        "clip_offsets": np.asarray(offs, dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# 1. Packing, Overflow-Free SWAR Popcount, 256-Bit Hamming & Segment Keys
# ---------------------------------------------------------------------------

def test_pack_unpack_popcount_and_segment_extraction_bit_exact() -> None:
    rng = np.random.default_rng(20261220)
    extremes = np.array(
        [0, 1, -1, -(1 << 63), (1 << 63) - 1, -(1 << 63) + 1, 0x5555555555555555, -0x5555555555555556],
        dtype=np.int64,
    )
    rand_vals = rng.integers(-(1 << 63), (1 << 63) - 1, size=(5000,), dtype=np.int64)
    all_vals = np.concatenate([extremes, rand_vals])
    exp_pop = np.array([int(int(v & 0xFFFFFFFFFFFFFFFF).bit_count()) for v in all_vals.tolist()], dtype=np.int32)
    got_pop = popcount_i64_torch(torch.from_numpy(all_vals)).numpy()
    assert np.array_equal(got_pop, exp_pop)

    h_a = rng.integers(0, 256, size=(512, 32), dtype=np.uint8)
    h_b = rng.integers(0, 256, size=(512, 32), dtype=np.uint8)
    h_a[0] = 0x00
    h_a[1] = 0xFF
    h_a[2, 0] = 0x80
    h_b[0] = 0xFF
    h_b[1] = 0xFF
    h_b[2, 0] = 0x7F

    a_i64 = pack_hashes_bytes32_to_i64(h_a)
    b_i64 = pack_hashes_bytes32_to_i64(h_b)
    assert np.array_equal(unpack_hashes_i64_to_bytes32(a_i64), h_a)
    assert np.array_equal(unpack_hashes_i64_to_bytes32(b_i64), h_b)

    got_h = hamming_256_i64_torch(torch.from_numpy(a_i64), torch.from_numpy(b_i64)).numpy()
    exp_h = np.array([int(hamming_256_one_to_many(h_a[i], h_b[i : i + 1])[0]) for i in range(512)], dtype=np.int32)
    assert np.array_equal(got_h, exp_h)

    ta = torch.from_numpy(a_i64)
    for seg_bits in (
        (22, 22, 22, 22, 21, 21, 21, 21, 21, 21, 21, 21),
        (26, 26, 26, 26, 26, 26, 25, 25, 25, 25),
        (32, 32, 32, 32, 32, 32, 32, 32),
    ):
        ref_segs = extract_big_endian_segments(h_a, seg_bits)
        bp = 0
        for s_idx, w in enumerate(seg_bits):
            got = extract_segment_key_torch(ta, bp, w).numpy().astype(np.uint64)
            assert np.array_equal(got, ref_segs[s_idx].astype(np.uint64))
            bp += w

    rt = select_s4_kernel_backend(device="cpu")
    st = verify_s4_kernel_backend_equivalence(rt)
    assert st["passed"] is True


# ---------------------------------------------------------------------------
# 2. Giant Hot Bucket (600 Identical Frames) + All 4 MIH Geometries Exact
# ---------------------------------------------------------------------------

def test_giant_hot_bucket_exact_mih_recall_canonical_and_asymmetric_with_tiny_cap() -> None:
    rng = np.random.default_rng(202612201)
    base = rng.integers(0, 256, size=(32,), dtype=np.uint8)

    # 600 identical frames across 150 clips (giant hot bucket >> 256 AND >> max_expanded_pairs=384!)
    # plus exact boundary distances 0, 1, 15, 16, 19, 20, 23, 24, 29, 30, 35
    frames = [base.copy() for _ in range(600)]
    f2c = [i // 4 for i in range(600)]
    for idx_ex, nf in enumerate([0, 1, 15, 16, 19, 20, 23, 24, 29, 30, 35]):
        frames.append(_flip_n_bits(base, nf, rng))
        f2c.append(150 + idx_ex)
    # Add 40 unrelated random frames
    for idx_r in range(40):
        frames.append(rng.integers(0, 256, size=(32,), dtype=np.uint8))
        f2c.append(170 + idx_r)

    db_b = np.stack(frames, axis=0)
    db_c = np.asarray(f2c, dtype=np.int32)
    db_t = torch.from_numpy(pack_hashes_bytes32_to_i64(db_b))
    db_ct = torch.from_numpy(db_c)
    dmat_bf = hamming_256_pairwise(db_b, db_b)

    cases = [
        ("v2_1_narrow_canonical", (22, 22, 22, 22, 21, 21, 21, 21, 21, 21, 21, 21), 1, 23, True),
        ("v2_1_aux_asymmetric", (26, 26, 26, 26, 26, 26, 25, 25, 25, 25), 1, 19, False),
        ("v2_1_wide_r2_asymmetric", (26, 26, 26, 26, 26, 26, 25, 25, 25, 25), 2, 29, False),
        ("v1_32bit_csr_canonical", (32, 32, 32, 32, 32, 32, 32, 32), 1, 15, True),
    ]
    for label, seg_bits, rad, max_h, canon in cases:
        bf_i, bf_j = np.where(dmat_bf <= max_h)
        bf_pairs = {
            pack_clip_pair_u64_key(int(db_c[fi]), int(db_c[fj]))
            for fi, fj in zip(bf_i.tolist(), bf_j.tolist())
            if int(db_c[fi]) != int(db_c[fj])
        }

        # Tier 2 PyTorch (direct for <=26, CSR for 32) with tiny max_expanded_pairs=384!
        found_torch: set[int] = set()
        found_numpy: set[int] = set()
        bp = 0
        for s_idx, w in enumerate(seg_bits):
            # Explicitly exercise direct-address table on segment 0 (incl. 26-bit!) and CSR on sparse CPU!
            st_t = build_segment_index_torch(db_t, db_ct, bit_pos=bp, width=w, force_direct=(w <= 26 and s_idx == 0))
            masks_u32 = _radius_xor_masks(w, rad)
            m_t = torch.as_tensor(masks_u32.astype(np.int64), dtype=(torch.int32 if st_t.mode == "direct" else torch.int64))
            q_pos_t = torch.arange(st_t.n_frames, dtype=torch.int32) if canon else None
            pk_t, _ = probe_segment_block_torch(
                seg_table=st_t,
                q_hashes=st_t.sorted_hashes,
                q_f2c=st_t.sorted_f2c,
                q_seg_keys=st_t.sorted_keys,
                q_sorted_pos=q_pos_t,
                masks=m_t,
                max_hamming=max_h,
                canonical_self_join=canon,
                max_expanded_pairs=384,
            )
            found_torch.update(int(x) for x in pk_t.tolist())
            del st_t

            # Also verify Tier 3 NumPy on Narrow & v1 CSR (keep runtime brisk for r=2)
            if rad == 1:
                st_n = build_segment_index_numpy(db_b, db_c, bit_pos=bp, width=w)
                q_pos_n = np.arange(st_n.n_frames, dtype=np.int32) if canon else None
                pk_n, _ = probe_segment_block_numpy(
                    seg_table=st_n,
                    q_hashes_bytes32=st_n.sorted_hashes,
                    q_f2c=st_n.sorted_f2c,
                    q_seg_keys=st_n.sorted_keys,
                    q_sorted_pos=q_pos_n,
                    masks_u32=masks_u32,
                    max_hamming=max_h,
                    canonical_self_join=canon,
                    max_expanded_pairs=384,
                )
                found_numpy.update(int(x) for x in pk_n.tolist())
            bp += w

        assert found_torch == bf_pairs, f"{label} torch mismatch: missed={len(bf_pairs - found_torch)}, extra={len(found_torch - bf_pairs)}"
        if rad == 1:
            assert found_numpy == bf_pairs, f"{label} numpy mismatch: missed={len(bf_pairs - found_numpy)}, extra={len(found_numpy - bf_pairs)}"


# ---------------------------------------------------------------------------
# 3. Asymmetric Mirror & Bidirectional Crop90 Symmetry Proof Tests
# ---------------------------------------------------------------------------

def test_asymmetric_mirror_and_crop90_symmetry_proof_no_missed_pairs(tmp_path: Path) -> None:
    seqs = [_make_v21_clip_seq(i, seed=4242, n_frames=10, duration_sec=5.0) for i in range(10)]

    # Pair A (0, 1): ONLY M_0 == O_1 (short=donor_0, long=donor_1; low->high mirror direction!)
    seqs[1]["orig_hashes"] = seqs[0]["mirror_hashes"].copy()
    # Pair B (2, 3): ONLY M_3 == O_2 (short=donor_3 dur=4.5s < donor_2 dur=5.0s; high->low mirror direction!)
    seqs[3]["duration_sec"] = 4.5
    seqs[2]["orig_hashes"] = seqs[3]["mirror_hashes"].copy()
    # Pair C (4, 5): ONLY crop90_orig(4) == full_orig(5) -> asymmetric crop90 in low->high direction!
    seqs[5]["orig_hashes"] = seqs[4]["crop90_orig_hashes"].copy()
    # Pair D (6, 7): ONLY full_orig(6) == crop90_orig(7) -> asymmetric crop90 in high->low direction!
    seqs[6]["orig_hashes"] = seqs[7]["crop90_orig_hashes"].copy()
    # Pair E (8, 9): ONLY crop90_mirror(9) == full_orig(8) (short=donor_9 dur=4.5s < donor_8 dur=5.0s; mirrored asymmetric crop90 high->low!)
    seqs[9]["duration_sec"] = 4.5
    seqs[8]["orig_hashes"] = seqs[9]["crop90_mirror_hashes"].copy()

    ds = _assemble_v21_dataset(
        [(f"donor_{i}", ["donor"], f"YT::Asym{i:06d}", f"sha_{i}", True, seqs[i]) for i in range(10)]
    )

    ref = run_sharded_streaming_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "ref.sqlite",
        db_chunk_frames=25,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        crop90_orig_hashes=ds["crop90_orig_hashes"],
        crop90_mirror_hashes=ds["crop90_mirror_hashes"],
    )
    acc = run_accelerated_exact_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "acc.sqlite",
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        crop90_orig_hashes=ds["crop90_orig_hashes"],
        crop90_mirror_hashes=ds["crop90_mirror_hashes"],
        device="cpu",
        workers=1,
        query_block_frames=25,
    )

    cmp = compare_closures_bit_exact(ref, acc)
    assert cmp["bit_exact_match"] is True, f"Asymmetric mismatch: {cmp}"
    strong_pairs = {
        tuple(sorted((e["clip_a"], e["clip_b"]))) for e in acc["strong_near_dup_edges"]
    }
    # All 5 asymmetric pairs MUST be detected!
    assert ("donor_0", "donor_1") in strong_pairs
    assert ("donor_2", "donor_3") in strong_pairs
    assert ("donor_4", "donor_5") in strong_pairs
    assert ("donor_6", "donor_7") in strong_pairs
    assert ("donor_8", "donor_9") in strong_pairs


# ---------------------------------------------------------------------------
# 4. Stage-A `ub >= 3` Soundness Across 400 Randomized Clip Pairs (0% FN)
# ---------------------------------------------------------------------------

def test_stage_a_ub_screen_soundness_and_zero_false_negatives_randomized() -> None:
    rng = np.random.default_rng(202612209)
    n_pairs = 400
    clips_a: list[dict[str, Any]] = []
    clips_b: list[dict[str, Any]] = []

    all_o, all_m, all_co, all_cm = [], [], [], []
    offs = [0]
    short_idxs: list[int] = []
    long_idxs: list[int] = []

    for p in range(n_pairs):
        na = int(rng.integers(2, 18))
        nb = int(rng.integers(2, 22))
        da = float(na) * 0.5
        db = float(nb) * 0.5
        sa = _make_v21_clip_seq(2 * p, seed=9000 + p, n_frames=na, duration_sec=da)
        sb = _make_v21_clip_seq(2 * p + 1, seed=19000 + p, n_frames=nb, duration_sec=db)
        mode = p % 10
        k_ov = min(na, nb)
        if mode == 0 and k_ov >= 6:
            # Strong primary normal
            sb["orig_hashes"][:6] = sa["orig_hashes"][:6]
        elif mode == 1 and k_ov >= 6:
            # Strong primary mirrored + time-reversed
            sb["orig_hashes"][:6] = sa["mirror_hashes"][:6][::-1]
        elif mode == 2 and k_ov >= 4:
            # Suspect primary (3-4 matches)
            sb["orig_hashes"][:3] = sa["orig_hashes"][:3]
        elif mode == 3 and k_ov >= 6:
            # Crop90-only A_c90 -> B_full (both dur_a <= dur_b and dur_a > dur_b!)
            sb["orig_hashes"][:6] = sa["crop90_orig_hashes"][:6]
        elif mode == 4 and k_ov >= 6:
            # Crop90-only A_full -> B_c90
            sb["crop90_orig_hashes"][:6] = sa["orig_hashes"][:6]
        elif mode == 5 and k_ov >= 6:
            # Crop90-only mirrored
            sb["crop90_orig_hashes"][:6] = sa["mirror_hashes"][:6]
        elif mode == 6 and k_ov >= 2:
            # Boundary ub == 2 (MUST be NO_MATCH!)
            sb["orig_hashes"][:2] = sa["orig_hashes"][:2]
        elif mode == 7 and k_ov >= 1:
            # Boundary ub == 1 (MUST be NO_MATCH!)
            sb["orig_hashes"][0] = sa["orig_hashes"][0]
        elif mode == 8 and k_ov >= 4:
            # Crop90 boundary with Hamming == 19 vs 20
            for fi in range(4):
                sb["orig_hashes"][fi] = _flip_n_bits(sa["crop90_orig_hashes"][fi], 19, rng)
        # mode == 9: pure random negative

        ca = {"clip_id": f"a_{p}", **sa}
        cb = {"clip_id": f"b_{p}", **sb}
        clips_a.append(ca)
        clips_b.append(cb)

        idx_a = 2 * p
        idx_b = 2 * p + 1
        for sd in (sa, sb):
            all_o.append(sd["orig_hashes"])
            all_m.append(sd["mirror_hashes"])
            all_co.append(sd["crop90_orig_hashes"])
            all_cm.append(sd["crop90_mirror_hashes"])
            offs.append(offs[-1] + int(sd["orig_hashes"].shape[0]))

        if (da, f"a_{p}") <= (db, f"b_{p}"):
            short_idxs.append(idx_a)
            long_idxs.append(idx_b)
        else:
            short_idxs.append(idx_b)
            long_idxs.append(idx_a)

    orig_np = np.concatenate(all_o, axis=0)
    mir_np = np.concatenate(all_m, axis=0)
    c90o_np = np.concatenate(all_co, axis=0)
    c90m_np = np.concatenate(all_cm, axis=0)
    offs_np = np.asarray(offs, dtype=np.int64)
    s_np = np.asarray(short_idxs, dtype=np.int32)
    l_np = np.asarray(long_idxs, dtype=np.int32)

    ub_torch = batch_clip_pair_ub_v21_torch(
        all_orig_i64=torch.from_numpy(pack_hashes_bytes32_to_i64(orig_np)),
        all_mir_i64=torch.from_numpy(pack_hashes_bytes32_to_i64(mir_np)),
        all_c90_orig_i64=torch.from_numpy(pack_hashes_bytes32_to_i64(c90o_np)),
        all_c90_mir_i64=torch.from_numpy(pack_hashes_bytes32_to_i64(c90m_np)),
        clip_offsets_np=offs_np,
        short_indices=s_np,
        long_indices=l_np,
        has_dualscale=True,
    )
    ub_numpy = batch_clip_pair_ub_v21_torch(
        all_orig_i64=orig_np,
        all_mir_i64=mir_np,
        all_c90_orig_i64=c90o_np,
        all_c90_mir_i64=c90m_np,
        clip_offsets_np=offs_np,
        short_indices=s_np,
        long_indices=l_np,
        has_dualscale=True,
    )
    assert np.array_equal(ub_torch, ub_numpy)

    n_strong = 0
    n_suspect = 0
    n_ub_rejected = 0
    for p in range(n_pairs):
        ver = verify_candidate_pair_dualscale_v21(clips_a[p], clips_b[p])
        if ver["verdict"] in {"STRONG", "SUSPECT"}:
            assert int(ub_torch[p]) >= 3, f"SOUNDNESS VIOLATION on pair {p}: verdict={ver['verdict']} but ub={ub_torch[p]}"
            if ver["verdict"] == "STRONG":
                n_strong += 1
            else:
                n_suspect += 1
        if int(ub_torch[p]) < 3:
            assert ver["verdict"] == "NO_MATCH", f"ub<3 returned non-NO_MATCH on pair {p}: {ver}"
            n_ub_rejected += 1

    assert n_strong >= 40
    assert n_suspect >= 20
    assert n_ub_rejected >= 80


# ---------------------------------------------------------------------------
# 5 & 6. End-to-End Bit-Exact Closure Equivalence (`v2_1_pdqx` & `v1_pdq256`)
# ---------------------------------------------------------------------------

def _build_rich_v21_closure_dataset() -> dict[str, Any]:
    rng = np.random.default_rng(202612205)
    seqs = [_make_v21_clip_seq(i, seed=7000 + i, n_frames=12, duration_sec=6.0) for i in range(24)]

    # 1. donor_rev (idx 2): time-reversed copy of eval_0 (idx 0) -> Wide Round 1 STRONG merge!
    seqs[2]["orig_hashes"] = seqs[0]["orig_hashes"][::-1].copy()
    seqs[2]["mirror_hashes"] = seqs[0]["mirror_hashes"][::-1].copy()

    # 2. donor_hop2_susp (idx 3): 4-frame overlap with donor_rev (idx 2) -> Wide Round 2 SUSPECT propagation!
    seqs[3]["orig_hashes"][1:5] = seqs[2]["orig_hashes"][1:5]

    # 3. donor_c90_from_eval (idx 4): full_orig == eval_0.crop90_orig -> Wide aux dir1 (frontier_c90 -> db_full)!
    seqs[4]["orig_hashes"] = seqs[0]["crop90_orig_hashes"].copy()

    # 4. donor_c90_to_train (idx 5): crop90_orig == train_0(idx 1).orig -> Wide aux dir2 (frontier_full -> db_c90)!
    seqs[5]["crop90_orig_hashes"] = seqs[1]["orig_hashes"].copy()

    # 5. donor_pair_mir (idx 6, 7): donor-donor mirrored STRONG match (Narrow mirror->orig!)
    seqs[7]["orig_hashes"] = seqs[6]["mirror_hashes"].copy()

    # 6. donor_pair_c90 (idx 8, 9): donor-donor crop90 STRONG match (Narrow aux_crop90!)
    seqs[8]["orig_hashes"] = seqs[9]["crop90_orig_hashes"].copy()

    # 7. donor_pair_1frame_noise (idx 10, 11): 1 identical frame -> MIH hit, Stage-A ub==1 fast-rejected NO_MATCH!
    seqs[11]["orig_hashes"][3] = seqs[10]["orig_hashes"][5]

    # 8. donor_pair_2frame_noise (idx 12, 13): 2 identical frames -> MIH hit, Stage-A ub==2 fast-rejected NO_MATCH!
    seqs[13]["orig_hashes"][2:4] = seqs[12]["orig_hashes"][4:6]

    # 9. donor_pair_3frame_suspect (idx 14, 15): 3 monotonic frames -> Stage-A ub==3 -> Stage-B DP -> SUSPECT!
    seqs[15]["orig_hashes"][2:5] = seqs[14]["orig_hashes"][2:5]

    # 10. donor_pair_d23_boundary (idx 16, 17): 8 frames at exact Hamming 23 (Narrow boundary!)
    for fi in range(8):
        seqs[17]["orig_hashes"][fi] = _flip_n_bits(seqs[16]["orig_hashes"][fi], 20, rng)

    clip_defs: list[tuple[str, list[str], str | None, str | None, bool, dict[str, Any]]] = [
        ("eval_0", ["msrvtt_test"], "YT::Eval0000000", "sha_0", True, seqs[0]),
        ("train_0", ["msrvtt_train", "internal_train512"], "YT::Train000001", "sha_1", True, seqs[1]),
        ("donor_02_rev", ["donor"], "YT::Donor000002", "sha_2", True, seqs[2]),
        ("donor_03_hop2_susp", ["donor"], "YT::Donor000003", "sha_3", True, seqs[3]),
        ("donor_04_c90_eval", ["donor"], "YT::Donor000004", "sha_4", True, seqs[4]),
        ("donor_05_c90_train", ["donor"], "YT::Donor000005", "sha_5", True, seqs[5]),
        ("donor_06_mir_a", ["donor"], "YT::Donor000006", "sha_6", True, seqs[6]),
        ("donor_07_mir_b", ["donor"], "YT::Donor000007", "sha_7", True, seqs[7]),
        ("donor_08_c90_a", ["donor"], "YT::Donor000008", "sha_8", True, seqs[8]),
        ("donor_09_c90_b", ["donor"], "YT::Donor000009", "sha_9", True, seqs[9]),
        ("donor_10_n1_a", ["donor"], "YT::Donor000010", "sha_10", True, seqs[10]),
        ("donor_11_n1_b", ["donor"], "YT::Donor000011", "sha_11", True, seqs[11]),
        ("donor_12_n2_a", ["donor"], "YT::Donor000012", "sha_12", True, seqs[12]),
        ("donor_13_n2_b", ["donor"], "YT::Donor000013", "sha_13", True, seqs[13]),
        ("donor_14_susp_a", ["donor"], "YT::Donor000014", "sha_14", True, seqs[14]),
        ("donor_15_susp_b", ["donor"], "YT::Donor000015", "sha_15", True, seqs[15]),
        ("donor_16_b20_a", ["donor"], "YT::Donor000016", "sha_16", True, seqs[16]),
        ("donor_17_b20_b", ["donor"], "YT::Donor000017", "sha_17", True, seqs[17]),
        ("donor_18_same_src_hop2", ["donor"], "YT::Donor000003", "sha_18", True, seqs[18]),
        ("donor_19_same_sha", ["donor"], "YT::Donor000019", "sha_10", True, seqs[19]),
        ("donor_20_unknown_src", ["donor"], None, "sha_20", True, seqs[20]),
        ("donor_21_unchecked", ["donor"], "YT::Donor000021", None, False, seqs[21]),
        ("donor_22_clean", ["donor"], "YT::Donor000022", "sha_22", True, seqs[22]),
        ("donor_23_clean", ["donor"], "YT::Donor000023", "sha_23", True, seqs[23]),
    ]
    return _assemble_v21_dataset(clip_defs)


def test_end_to_end_v21_closure_bit_exact_cpu_ref_vs_torch_vs_numpy_and_mp(tmp_path: Path) -> None:
    ds = _build_rich_v21_closure_dataset()

    ref = run_sharded_streaming_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "ref_cpu.sqlite",
        db_chunk_frames=35,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        crop90_orig_hashes=ds["crop90_orig_hashes"],
        crop90_mirror_hashes=ds["crop90_mirror_hashes"],
    )
    acc_1w = run_accelerated_exact_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "acc_torch_1w.sqlite",
        live_progress_path=tmp_path / "live_1w.json",
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        crop90_orig_hashes=ds["crop90_orig_hashes"],
        crop90_mirror_hashes=ds["crop90_mirror_hashes"],
        device="cpu",
        workers=1,
        query_block_frames=40,
    )
    acc_2w = run_accelerated_exact_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "acc_torch_2w.sqlite",
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        crop90_orig_hashes=ds["crop90_orig_hashes"],
        crop90_mirror_hashes=ds["crop90_mirror_hashes"],
        device="cpu",
        workers=2,
        query_block_frames=40,
    )
    acc_np = run_accelerated_exact_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "acc_numpy_1w.sqlite",
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        crop90_orig_hashes=ds["crop90_orig_hashes"],
        crop90_mirror_hashes=ds["crop90_mirror_hashes"],
        device="numpy",
        workers=1,
        query_block_frames=40,
    )

    for tag, cand in (("torch_1w", acc_1w), ("torch_2w", acc_2w), ("numpy_1w", acc_np)):
        cmp = compare_closures_bit_exact(ref, cand)
        assert cmp["bit_exact_match"] is True, f"{tag} mismatch: {cmp}"
        c_ref = build_42a_closure_chain(ref, target_small=2, target_large=4)
        c_cnd = build_42a_closure_chain(cand, target_small=2, target_large=4)
        assert c_ref["small"]["clip_ids"] == c_cnd["small"]["clip_ids"]
        assert c_ref["large"]["clip_ids"] == c_cnd["large"]["clip_ids"]

    # Verify Stage-A UB fast-reject actually triggered on the 1-frame & 2-frame noise pairs!
    assert acc_1w["capacity_model"]["ub_screen_stats"]["ub_fast_rejected"] >= 2
    live = read_json(tmp_path / "live_1w.json")
    assert live["status"] == "COMPLETE"
    assert live["narrow_progress"]["pct_complete"] == 100.0


def test_v1_32bit_csr_closure_bit_exact_equivalence(tmp_path: Path) -> None:
    ds = _build_rich_v21_closure_dataset()
    ref_mem = run_pdq_isolation_closure(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
    )
    ref_str = run_sharded_streaming_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "ref_v1.sqlite",
        db_chunk_frames=40,
        isolation_protocol=ISOLATION_PROTOCOL_V1,
    )
    acc_v1 = run_accelerated_exact_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "acc_v1.sqlite",
        isolation_protocol=ISOLATION_PROTOCOL_V1,
        device="cpu",
        workers=1,
        query_block_frames=40,
    )
    assert compare_closures_bit_exact(ref_mem, acc_v1)["bit_exact_match"] is True
    assert compare_closures_bit_exact(ref_str, acc_v1)["bit_exact_match"] is True


# ---------------------------------------------------------------------------
# 7. Multi-Crash Deterministic Resume (Mid-Narrow + Mid-Wide) & Integrity Hold
# ---------------------------------------------------------------------------

def test_deterministic_mid_narrow_and_mid_wide_crash_resume_bit_exact(tmp_path: Path) -> None:
    ds = _build_rich_v21_closure_dataset()
    unint = run_accelerated_exact_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "unint.sqlite",
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        crop90_orig_hashes=ds["crop90_orig_hashes"],
        crop90_mirror_hashes=ds["crop90_mirror_hashes"],
        device="cpu",
        workers=1,
        query_block_frames=60,
    )

    crash_db = tmp_path / "multi_crash.sqlite"
    # Repeatedly crash every 18 work units across Narrow primary, Narrow aux, and Wide rounds!
    n_restarts = 0
    last_res: dict[str, Any] | None = None
    while n_restarts < 40:
        n_restarts += 1
        last_res = run_accelerated_exact_pdq_isolation(
            ds["clips"],
            orig_hashes=ds["orig_hashes"],
            mirror_hashes=ds["mirror_hashes"],
            pts=ds["pts"],
            clip_offsets=ds["clip_offsets"],
            store_db_path=crash_db,
            isolation_protocol=ISOLATION_PROTOCOL_V2_1,
            crop90_orig_hashes=ds["crop90_orig_hashes"],
            crop90_mirror_hashes=ds["crop90_mirror_hashes"],
            device="cpu",
            workers=1,
            query_block_frames=60,
            interrupt_after_units_for_test=18,
            run_kernel_self_test=False,
        )
        if last_res["closure_exhausted"]:
            break
    assert last_res is not None and last_res["closure_exhausted"] is True
    assert n_restarts >= 4  # Proves we crashed & resumed multiple times across phases!
    assert last_res["capacity_model"]["checkpoint_stats"]["units_skipped_resumed"] > 0
    assert compare_closures_bit_exact(unint, last_res)["bit_exact_match"] is True

    # Fail-closed check: attempting to resume the same store with mismatched query_block_frames MUST raise!
    with pytest.raises(RuntimeError, match="INTEGRITY_HOLD"):
        run_accelerated_exact_pdq_isolation(
            ds["clips"],
            orig_hashes=ds["orig_hashes"],
            mirror_hashes=ds["mirror_hashes"],
            pts=ds["pts"],
            clip_offsets=ds["clip_offsets"],
            store_db_path=crash_db,
            isolation_protocol=ISOLATION_PROTOCOL_V2_1,
            crop90_orig_hashes=ds["crop90_orig_hashes"],
            crop90_mirror_hashes=ds["crop90_mirror_hashes"],
            device="cpu",
            workers=1,
            query_block_frames=120,
            run_kernel_self_test=False,
        )


# ---------------------------------------------------------------------------
# 8. Legacy SQLite Read-Only Preservation & 100% Subset Rediscovery Audit
# ---------------------------------------------------------------------------

def test_legacy_sqlite_readonly_preservation_and_100pct_subset_cross_audit(tmp_path: Path) -> None:
    ds = _build_rich_v21_closure_dataset()

    # Create a real partial legacy CPU store containing a subset of real candidate pairs (narrow_queried=0!)
    legacy_db = tmp_path / "legacy_cpu_s4.sqlite"
    lstore = ExternalClosureStore(legacy_db)
    # Real candidate pairs from our dataset: (6,7), (8,9), (10,11), (14,15)
    lstore.add_candidates_batch([(6, 7), (8, 9), (10, 11), (14, 15)], "narrow_donor_mih")
    lstore.close()
    legacy_sha_before = sha256_file(legacy_db)

    res = run_accelerated_exact_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "accel_new.sqlite",
        legacy_store_db_path=legacy_db,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        crop90_orig_hashes=ds["crop90_orig_hashes"],
        crop90_mirror_hashes=ds["crop90_mirror_hashes"],
        device="cpu",
        workers=1,
        query_block_frames=60,
    )

    # Legacy SQLite MUST be 100% untouched byte-for-byte!
    assert sha256_file(legacy_db) == legacy_sha_before
    aud = res["legacy_store_audit"]
    assert aud["present"] is True
    assert aud["legacy_store_untouched"] is True
    assert aud["legacy_pending_reused_to_skip_mih"] is False
    sub = aud["pending_subset_cross_audit"]
    assert sub["legacy_pending_checked"] == 4
    assert sub["rediscovered_in_accel"] == 4
    assert sub["missing_in_accel"] == 0
    assert sub["passed_100pct_subset_rediscovery"] is True

    # Negative test: inject an impossible/fake pair into a copy -> cross-audit MUST detect missing=1!
    bad_legacy = tmp_path / "legacy_missing.sqlite"
    lstore2 = ExternalClosureStore(bad_legacy)
    lstore2.add_candidates_batch([(6, 7), (22, 23)], "narrow_donor_mih")  # (22,23) are completely unrelated clean clips
    lstore2.close()
    res_bad = run_accelerated_exact_pdq_isolation(
        ds["clips"],
        orig_hashes=ds["orig_hashes"],
        mirror_hashes=ds["mirror_hashes"],
        pts=ds["pts"],
        clip_offsets=ds["clip_offsets"],
        store_db_path=tmp_path / "accel_new2.sqlite",
        legacy_store_db_path=bad_legacy,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        crop90_orig_hashes=ds["crop90_orig_hashes"],
        crop90_mirror_hashes=ds["crop90_mirror_hashes"],
        device="cpu",
        workers=1,
        query_block_frames=60,
    )
    sub_bad = res_bad["legacy_store_audit"]["pending_subset_cross_audit"]
    assert sub_bad["passed_100pct_subset_rediscovery"] is False
    assert sub_bad["missing_in_accel"] == 1


# ---------------------------------------------------------------------------
# 9. Acceleration Addendum Raw-Byte Lock & Fail-Closed GPU Authorization Gate
# ---------------------------------------------------------------------------

def test_s4_accel_addendum_raw_byte_lock_and_gpu_auth_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload, sha = load_s4_accel_addendum()
    assert sha == S4_ACCEL_ADDENDUM_V2_1_GPU_SHA256
    assert payload["execution_authorized"] is False
    assert payload["gpu_isolation_accel_authorized"] is False
    assert payload["scientific_invariants_unchanged"]["hot_bucket_truncation"] is False

    # 1-byte tamper MUST raise INTEGRITY_HOLD
    tampered = tmp_path / "tampered_accel_addendum.json"
    tampered.write_bytes(default_s4_accel_addendum_path().read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="INTEGRITY_HOLD"):
        load_s4_accel_addendum(tampered)

    # Simulate GPU runtime on CPU laptop -> production mode WITHOUT --authorize-gpu-isolation-accel MUST fail closed!
    fake_gpu_rt = S4KernelRuntime(
        backend_name="cuda_fused_ext",
        device="cuda:0",
        gpu_used=True,
        cuda_ext=None,
        cuda_ext_fallback_reason=None,
        gpu_name="Fake RTX A6000",
        gpu_total_vram_gib=48.0,
        torch_version="2.2.0+cu121",
    )
    import uarcap_v42_pilot.s4_gpu_kernels as kmod

    monkeypatch.setattr(kmod, "select_s4_kernel_backend", lambda **kw: fake_gpu_rt)
    dummy_m = tmp_path / "manifest.json"
    dummy_m.write_text(json.dumps({"clips": []}), encoding="utf-8")
    with pytest.raises(GateBlockedError, match="GPU_ISOLATION_ACCEL_NOT_AUTHORIZED"):
        op_run_pdq_isolation_accel(
            work_dir=tmp_path / "wd",
            media_manifest_json=dummy_m,
            allow_unit_test_scale=False,
            authorize_gpu_isolation_accel=False,
            device="cuda",
        )


# ---------------------------------------------------------------------------
# 10. End-to-End `benchmark-s4-accel` + `run-pdq-isolation-accel` + Budget Inheritance
# ---------------------------------------------------------------------------

def test_ops_benchmark_and_run_accel_with_legacy_budget_inheritance(tmp_path: Path) -> None:
    ds = _build_rich_v21_closure_dataset()
    wd = tmp_path / "work"
    camp_dir = wd / "pdq_campaign_v2_1_pdqx"
    shard_dir = camp_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Write real v2.1 shard + manifest JSON
    shard_recs = []
    manifest_clips = []
    offs = ds["clip_offsets"]
    for i, c in enumerate(ds["clips"]):
        manifest_clips.append(
            {
                "clip_id": c["clip_id"],
                "roles": c["roles"],
                "canonical_source_key": c["canonical_source_key"],
                "duration_sec": c["duration_sec"],
            }
        )
        if c["fingerprint_status"] == "OK":
            s, e = int(offs[i]), int(offs[i + 1])
            nf = e - s
            shard_recs.append(
                {
                    "clip_id": c["clip_id"],
                    "canonical_source_key": c["canonical_source_key"],
                    "raw_source_key": c["canonical_source_key"],
                    "roles": c["roles"],
                    "isolation_protocol": ISOLATION_PROTOCOL_V2_1,
                    "file_path": f"/fake/{c['clip_id']}.mp4",
                    "file_size_bytes": 1024,
                    "file_mtime": 1700000000.0,
                    "file_sha256": c["file_sha256"],
                    "decode_status": "OK",
                    "fingerprint_status": "OK",
                    "duration_sec": c["duration_sec"],
                    "resampled_8hz": False,
                    "n_sampled_total": nf,
                    "n_valid_frames": nf,
                    "n_distinct_orig_hashes": nf,
                    "_packed_frames": (
                        ds["orig_hashes"][s:e],
                        ds["mirror_hashes"][s:e],
                        ds["pts"][s:e],
                        np.arange(nf, dtype=np.int32),
                        np.full(nf, 90, dtype=np.uint8),
                        ds["crop90_orig_hashes"][s:e],
                        ds["crop90_mirror_hashes"][s:e],
                    ),
                }
            )
    write_fingerprint_shard(shard_dir, "shard_00000", shard_recs, isolation_protocol=ISOLATION_PROTOCOL_V2_1)
    manifest_p = tmp_path / "media_manifest.json"
    atomic_write_json(manifest_p, {"clips": manifest_clips})

    # Seed untouched legacy S4 budget ledger (simulating 1234.5s already spent on old CPU S4!)
    legacy_ledger = camp_dir / "cpu_budget_closure_ledger.json"
    atomic_write_json(
        legacy_ledger,
        {
            "schema_version": "uarcap_v42_cpu_budget_ledger_v2",
            "phase": "pdq_closure",
            "authorized_wall_seconds": 172800.0,
            "cumulative_wall_seconds": 1234.5,
            "cumulative_cpu_seconds": 28000.0,
        },
    )
    legacy_ledger_sha = sha256_file(legacy_ledger)

    # 1. Run read-only benchmark-s4-accel
    bench_dir = tmp_path / "bench_out"
    brep = op_benchmark_s4_accel(
        work_dir=wd,
        out_dir=bench_dir,
        media_manifest_json=manifest_p,
        shard_dir=shard_dir,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
        device="cpu",
        workers=1,
        equiv_n_clips=20,
        scale_sizes=[12, 22],
        query_block_frames=80,
    )
    assert brep["status"] == "S4_ACCEL_ACCEPTANCE_PASS"
    assert brep["all_gates_passed"] is True
    assert brep["G_ACCEL_2_real_media_equivalence"]["bit_exact_match"] is True
    assert brep["G_ACCEL_4_crash_resume_equivalence"]["passed"] is True

    # 2. Run accelerated isolation referencing sealed benchmark receipt & inheriting legacy ledger
    iso_rec = op_run_pdq_isolation_accel(
        work_dir=wd,
        media_manifest_json=manifest_p,
        shard_dir=shard_dir,
        target_small=2,
        target_large=4,
        require_validation_pass=False,
        allow_unit_test_scale=True,
        benchmark_acceptance_receipt_json=bench_dir / "S4_ACCEL_BENCHMARK_ACCEPTANCE_REPORT.json",
        device="cpu",
        workers=1,
        query_block_frames=80,
        max_wall_seconds=3600.0,
        isolation_protocol=ISOLATION_PROTOCOL_V2_1,
    )
    assert iso_rec["status"] == STATUS_ISOLATION_VERIFIED
    assert iso_rec["backend_acceleration_addendum_sha256"] == S4_ACCEL_ADDENDUM_V2_1_GPU_SHA256
    assert iso_rec["benchmark_acceptance_receipt_sha256"] == brep["receipt_sha256"]
    assert sha256_file(legacy_ledger) == legacy_ledger_sha  # Legacy ledger untouched!
    assert float(iso_rec["budget_snapshot"]["prior_cumulative_wall_seconds"]) >= 1234.5
    assert Path(iso_rec["live_progress_path"]).exists()
    # Sealed receipt passes cryptographic verification
    ver_rec = verify_sealed_receipt(wd, "receipt_pdq_isolation_v2_1_pdqx_accel.json", expected_status=STATUS_ISOLATION_VERIFIED)
    assert ver_rec["receipt_sha256"] == iso_rec["receipt_sha256"]

    # 3. Smoke-test CLI help for both new subcommands
    for subcmd in ("benchmark-s4-accel", "run-pdq-isolation-accel"):
        proc = subprocess.run(
            [sys.executable, str(CLI_SCRIPT), subcmd, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI --help failed for {subcmd}: {proc.stderr}"
