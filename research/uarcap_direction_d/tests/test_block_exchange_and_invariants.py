"""Tests for block-stratified exchange mapping, 2-cycle, 6-slot marginals, source isolation, and reproducibility."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_direction_d.block_exchange_builder import (
    build_track_b_direction_d_manifest,
    pairwise_jaccard_coherence,
)
from uarcap_direction_d.io_utils import read_json, read_jsonl
from uarcap_direction_d.protocol import TRACK_B_ALL_CONDITIONS, TRACK_B_NEW_CONDITIONS


def test_track_b_frozen_manifest_invariants() -> None:
    man_path = PKG_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl"
    items = read_jsonl(man_path)
    assert len(items) == 600
    by_id = {it["item_id"]: it for it in items}
    assert len(by_id) == 600

    # 1. Exact 14 conditions present; identical 6-caption background across NEU/NEG & TOP1/TOP7
    for it in items:
        conds = it["conditions"]
        for c in TRACK_B_ALL_CONDITIONS:
            assert c in conds
        for reg in ("SWAP_COH", "SWAP_DISP"):
            shas = {conds[f"{reg}_{pol}_{slot}"]["bg_captions_sha256"] for pol in ("NEU", "NEG") for slot in ("TOP1", "TOP7")}
            assert len(shas) == 1, f"Background mismatch across slots/polarities for {it['item_id']} {reg}"
            # Verify cue insertion slot matches slot 1 vs slot 7
            for pol in ("NEU", "NEG"):
                cue_action = it["ereal_meta"]["neu_action"] if pol == "NEU" else it["ereal_meta"]["neg_action"]
                lines_t1 = conds[f"{reg}_{pol}_TOP1"]["evidence"].splitlines()
                lines_t7 = conds[f"{reg}_{pol}_TOP7"]["evidence"].splitlines()
                assert lines_t1[1].startswith("[1] ") and cue_action.lower() in lines_t1[1].lower()
                assert lines_t7[7].startswith("[7] ") and cue_action.lower() in lines_t7[7].lower()

    # 2. Strict 2-cycle involution, block locality, zero self-swap, zero core source collision
    real_packets = []
    coh_packets = []
    real_slots = [[] for _ in range(6)]
    disp_slots = [[] for _ in range(6)]

    for it in items:
        iid = it["item_id"]
        dm = it["direction_d_meta"]
        did = dm["swap_coh_donor_item_id"]
        assert did != iid
        don = by_id[did]
        assert don["direction_d_meta"]["swap_coh_donor_item_id"] == iid
        assert don["direction_d_meta"]["exchange_block_id"] == dm["exchange_block_id"]

        # Core source isolation
        my_core = {it["source_id"], it["negative_source_id"], it["conditions"]["S1_NEU"].get("evidence_source")} - {None}
        don_core = {don["source_id"], don["negative_source_id"], don["conditions"]["S1_NEU"].get("evidence_source")} - {None}
        assert not (my_core & don_core)

        # 6-slot dispersed donor diversity, block locality, zero duplicate captions
        disp_dids = dm["swap_disp_donor_item_ids"]
        assert len(disp_dids) == 6 and len(set(disp_dids)) == 6 and iid not in disp_dids
        for d in disp_dids:
            assert by_id[d]["direction_d_meta"]["exchange_block_id"] == dm["exchange_block_id"]
            d_core = {by_id[d]["source_id"], by_id[d]["negative_source_id"]}
            assert not (my_core & d_core)
        disp_caps = dm["swap_disp_captions"]
        assert len({c.strip().lower() for c in disp_caps}) == 6

        real_packets.append(tuple(it["ereal_meta"]["r6_real_captions"]))
        coh_packets.append(tuple(dm["swap_coh_captions"]))
        for s in range(6):
            real_slots[s].append(it["ereal_meta"]["r6_real_captions"][s])
            disp_slots[s].append(disp_caps[s])

    # 3. Exact marginal distribution preservation
    assert Counter(real_packets) == Counter(coh_packets)
    for s in range(6):
        assert Counter(real_slots[s]) == Counter(disp_slots[s])

    # 4. Coherence separation: REAL == COH >> DISP
    real_c = sum(it["direction_d_meta"]["coherence_real"] for it in items) / len(items)
    coh_c = sum(it["direction_d_meta"]["coherence_coh"] for it in items) / len(items)
    disp_c = sum(it["direction_d_meta"]["coherence_disp"] for it in items) / len(items)
    assert abs(real_c - coh_c) < 1e-6
    assert disp_c < real_c * 0.2


def test_track_a_frozen_manifest_invariants() -> None:
    man = PKG_ROOT / "manifests"
    cap_coh = read_json(man / "TRACK_A_SWAP_COH_2990_CAP.json")
    cap_disp = read_json(man / "TRACK_A_SWAP_DISP_2990_CAP.json")
    sims_coh = read_json(man / "TRACK_A_SWAP_COH_2990_SIMS.json")
    sims_disp = read_json(man / "TRACK_A_SWAP_DISP_2990_SIMS.json")
    meta = read_json(man / "TRACK_A_EXCHANGE_META_2990.json")
    dev300 = {x.strip() for x in (man / "dev300_queries.txt").read_text(encoding="utf-8").splitlines() if x.strip()}

    assert len(cap_coh) == 2990 and len(cap_disp) == 2990
    heldout = [k for k in cap_coh if Path(k).stem not in dev300]
    dev = [k for k in cap_coh if Path(k).stem in dev300]
    assert len(heldout) == 2690 and len(dev) == 300

    # Zero dev300 -> test2690 leakage; slot 1 identical; visual clips[1:7] empty
    for k in heldout:
        assert meta[k]["pool"] == "TEST2690"
        assert meta[k]["swap_coh_donor_video_id"] not in dev300
        for d in meta[k]["swap_disp_donor_video_ids"]:
            assert d not in dev300
        assert cap_coh[k][0][0] == cap_disp[k][0][0]
        assert cap_coh[k][2][0] == cap_disp[k][2][0]
        assert cap_coh[k][2][1:7] == [[] for _ in range(6)]
        assert cap_disp[k][2][1:7] == [[] for _ in range(6)]
        assert sims_coh[k][1][1:7] == [0.0] * 6
        assert sims_disp[k][1][1:7] == [0.0] * 6


def test_reproducibility_deterministic_seed() -> None:
    items = read_jsonl(PKG_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")[:60]
    out1, _ = build_track_b_direction_d_manifest(items, block_size=20, seed=20261204)
    out2, _ = build_track_b_direction_d_manifest(items, block_size=20, seed=20261204)
    for a, b in zip(out1, out2):
        assert a["direction_d_meta"]["swap_coh_donor_item_id"] == b["direction_d_meta"]["swap_coh_donor_item_id"]
        assert a["direction_d_meta"]["swap_disp_donor_item_ids"] == b["direction_d_meta"]["swap_disp_donor_item_ids"]
