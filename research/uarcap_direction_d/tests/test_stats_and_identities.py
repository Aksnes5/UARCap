"""Tests for C1+C2+C3 == A7-A1, J1+J2+J3 == H2, 4-stratum identity, contrast signs, and lexical chance baseline."""
from __future__ import annotations

from pathlib import Path
import sys

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_direction_d.io_utils import read_json, read_jsonl
from uarcap_direction_d.lexical_adoption_diag import compute_track_a_lexical_adoption
from uarcap_direction_d.protocol import TRACK_B_ALL_CONDITIONS, TRACK_B_MODELS
from uarcap_direction_d.stats_track_a import analyze_track_a
from uarcap_direction_d.stats_track_b import analyze_track_b


def test_track_a_identities_and_signs() -> None:
    # Construct 40 synthetic videos across 4 exchange blocks with known directional ordering:
    # A1 > A7_REAL > A7_SWAP_DISP > A7_SWAP_COH  =>  C1 > 0, C2 < 0, C3 < 0, C1+C2+C3 == A7_REAL - A1
    keys = [f"video{i:04d}.mp4" for i in range(40)]
    meta = {
        k: {
            "video_id": Path(k).stem,
            "pool": "TEST2690",
            "exchange_block_id": f"B{i // 10:02d}",
            "local_proxy_coh_abs_delta_toks": 1,
            "local_proxy_disp_abs_delta_toks": 2,
        }
        for i, k in enumerate(keys)
    }
    gt = "a man playing guitar on stage"
    arm_records = {
        "A1": [{"image_name": k, "captions": [gt], "prediction": "a man playing guitar on stage"} for k in keys],
        "A7_REAL": [{"image_name": k, "captions": [gt], "prediction": "a man playing guitar"} for k in keys],
        "A7_SWAP_DISP": [{"image_name": k, "captions": [gt], "prediction": "a man playing"} for k in keys],
        "A7_SWAP_COH": [{"image_name": k, "captions": [gt], "prediction": "a dog running fast"} for k in keys],
    }
    shown_caps = {
        "A7_REAL": {k: [gt] + ["man playing guitar"] * 6 for k in keys},
        "A7_SWAP_COH": {k: [gt] + ["dog running fast outdoors"] * 6 for k in keys},
        "A7_SWAP_DISP": {k: [gt] + [f"unrelated caption topic{j}" for j in range(6)] for k in keys},
    }
    res = analyze_track_a(
        arm_records=arm_records,
        dev300_ids=set(),
        track_a_meta=meta,
        shown_caps_by_arm=shown_caps,
        allow_mock_fallback=True,
        n_boot=100,
    )
    assert res["additive_identity_check"]["verified"] is True
    assert res["additive_identity_check"]["max_per_video_abs_residual"] < 1e-9
    c1 = res["primary_contrasts_holm3"]["C1_A7_REAL_minus_A7_SWAP_COH"]["estimate"]
    c2 = res["primary_contrasts_holm3"]["C2_A7_SWAP_COH_minus_A7_SWAP_DISP"]["estimate"]
    c3 = res["primary_contrasts_holm3"]["C3_A7_SWAP_DISP_minus_A1"]["estimate"]
    tot = res["auxiliary_contrasts"]["total_A7_REAL_minus_A1"]["estimate"]
    assert c1 > 0 and c2 < 0 and c3 < 0
    assert abs((c1 + c2 + c3) - tot) < 1e-2

    # Lexical adoption diagnostic must detect strong excess adoption of "dog/running/fast" in SWAP_COH over chance!
    lex_coh = res["lexical_adoption_auxiliary_diagnostic"]["per_arm"]["A7_SWAP_COH"]
    assert lex_coh["excess_novel_word_adoption_over_null_pp"] > 30.0


def test_track_b_identities_and_four_strata_sum() -> None:
    items = read_jsonl(PKG_ROOT / "manifests" / "EREAL_DIRECTION_D_600_MANIFEST.jsonl")[:60]
    preds = {}
    for m in TRACK_B_MODELS:
        pm = {}
        for idx, it in enumerate(items):
            iid = it["item_id"]
            corr = it["correct_presented_letter"]
            dist = it["ereal_meta"].get("distractor_presented_letter") or ("A" if corr != "A" else "B")
            for c in TRACK_B_ALL_CONDITIONS:
                # Engineer clean known pattern: S1_NEG fails on 30% of items, DISP rescues 10%, COH rescues 15%, REAL rescues 25%
                is_ok = True
                if c == "S1_NEG" and idx % 10 < 3:
                    is_ok = False
                elif c.startswith("SWAP_DISP_NEG") and idx % 10 < 2:
                    is_ok = False
                elif c.startswith("SWAP_COH_NEG") and idx % 10 < 1:
                    is_ok = False
                elif c.startswith("R6_NEG") and idx % 20 == 0:
                    is_ok = False
                pm[(iid, c)] = {
                    "item_id": iid,
                    "condition": c,
                    "correct_presented_letter": corr,
                    "parsed_letter": corr if is_ok else dist,
                    "is_correct": is_ok,
                    "ok": True,
                }
        preds[m] = pm

    res = analyze_track_b(manifest_items=items, predictions_by_model=preds, is_mock=True, n_boot=100)
    for m in TRACK_B_MODELS:
        pm = res["per_model"][m]
        assert pm["additive_identity_check"]["verified"] is True
        assert pm["additive_identity_check"]["max_per_item_abs_residual"] < 1e-12
        j1 = pm["J1_REAL_minus_COH"]["net_buffering_diff"]["estimate"]
        j2 = pm["J2_COH_minus_DISP"]["net_buffering_diff"]["estimate"]
        j3 = pm["J3_DISP_minus_SINGLE"]["net_buffering_diff"]["estimate"]
        h2 = pm["H2_EREAL_reference"]["net_buffering_diff"]["estimate"]
        assert j1 > 0 and j2 > 0 and j3 > 0
        assert abs((j1 + j2 + j3) - h2) < 1e-2
        for k in ("J1_REAL_minus_COH", "J2_COH_minus_DISP", "J3_DISP_minus_SINGLE"):
            assert pm[k]["four_stratum_baseline_decomposition"]["abs_residual_pp"] < 1e-9
