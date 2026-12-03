"""Unit tests for G1-2x2 and E-Real pre-registered statistical analyzers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_pkg2.ereal_manifest_builder import EREAL_CONDITIONS
from uarcap_pkg2.io_utils import atomic_write_json, read_jsonl
from uarcap_pkg2.stats_common import holm_adjust, multiway_cgm_paired_inference
from uarcap_pkg2.stats_ereal import analyze_ereal_suite
from uarcap_pkg2.stats_g1 import analyze_g1_2x2


def test_holm_and_multiway_cgm_distinct_partitions() -> None:
    adj = holm_adjust([0.001, 0.04, 0.02, 0.5])
    assert adj[0] == 0.004
    assert adj[2] == 0.06
    assert adj[1] == 0.08
    assert adj[3] == 0.5

    # Identical partitions under two different label sets should report actual_distinct_partitions == 1
    diffs = [0.1, -0.2, 0.3, 0.0, 0.2, -0.1] * 10
    c1 = [f"q{i}" for i in range(60)]
    c2 = [f"neg_{i}" for i in range(60)]
    res = multiway_cgm_paired_inference(diffs, {"q": c1, "neg": c2}, n_boot=200, seed=123)
    assert res["actual_distinct_partitions"] == 1
    assert res["per_dim_n_clusters"] == {"q": 60, "neg": 60}
    assert res["se_cgm"] > 0


def test_g1_2x2_exact_factorial_algebra_and_string_tracking(tmp_path: Path) -> None:
    # Construct 20 synthetic videos where text 1->7 drops score, visual 1->7 leaves caption identical
    def _write_arm(name: str, text_bad: bool) -> Path:
        recs = []
        for i in range(20):
            ref = f"a person cooks meal {i}"
            pred = f"completely unrelated scene {i}" if (text_bad and i < 10) else ref
            recs.append(
                {
                    "split": "valid",
                    "image_name": f"datasets/MSRVTT-v2/videos/video{8000+i}.mp4",
                    "captions": [ref],
                    "prediction": pred,
                }
            )
        p = tmp_path / f"{name}.json"
        atomic_write_json(p, recs)
        return p

    arm_paths = {
        "T1V1": _write_arm("T1V1", False),
        "T7V1": _write_arm("T7V1", True),
        "T1V7": _write_arm("T1V7", False),
        "T7V7": _write_arm("T7V7", True),
    }
    rep = analyze_g1_2x2(
        arm_paths=arm_paths,
        excluded_dev_ids=set(),
        source_cluster_map={f"video{8000+i}": f"yt{i}" for i in range(20)},
        out_json_path=tmp_path / "g1_out.json",
        n_boot=200,
        is_synthetic_mock=True,
    )
    assert rep["is_synthetic_mock"] is True
    assert rep["data_authenticity_banner"] == "CPU_MOCK_SYNTHETIC_NOT_FORMAL"
    assert rep["n_videos"] == 20
    assert rep["contrasts"]["visual_main_effect"]["estimate"] == 0.0
    assert rep["contrasts"]["interaction_text_x_visual"]["estimate"] == 0.0
    assert rep["contrasts"]["text_main_effect"]["estimate"] < -30.0
    assert rep["paired_string_vs_cider_breakdowns"]["T1V7_vs_T1V1"]["caption_str_changed_n"] == 0
    assert rep["paired_string_vs_cider_breakdowns"]["T7V1_vs_T1V1"]["caption_str_changed_n"] == 10


def test_ereal_4way_exact_identity_and_dilution_classification(tmp_path: Path) -> None:
    smoke_p = PKG_ROOT / "manifests" / "EREAL_SMOKE30_MANIFEST.jsonl"
    items = read_jsonl(smoke_p)

    # Build synthetic predictions where S1_NEG drops heavily (-40 pp), R6_NEG dilutes to -10 pp
    pred_p = tmp_path / "ereal_m1.jsonl"
    with pred_p.open("w", encoding="utf-8") as f:
        for idx, it in enumerate(items):
            gold = it["correct_presented_letter"]
            dist = it["ereal_meta"]["distractor_presented_letter"] or "A"
            for cond in EREAL_CONDITIONS:
                if cond == "S1_NEG" and idx < 12:
                    chosen = dist
                elif cond in ("R6_NEG_TOP1", "R6_NEG_TOP7") and idx < 3:
                    chosen = dist
                else:
                    chosen = gold
                f.write(
                    json.dumps(
                        {
                            "item_id": it["item_id"],
                            "condition": cond,
                            "backend_mode": "CPU_MOCK_SYNTHETIC_NOT_FORMAL",
                            "is_synthetic_mock": True,
                            "ok": True,
                            "parsed_letter": chosen,
                            "tie_detected": False,
                            "is_correct": chosen == gold,
                        }
                    )
                    + "\n"
                )

    rep = analyze_ereal_suite(
        manifest_path=smoke_p,
        model_pred_paths={"m1": pred_p},
        out_json_path=tmp_path / "ereal_out.json",
        n_boot=200,
    )
    assert rep["is_synthetic_mock"] is True
    m1 = rep["per_model"]["m1"]
    for cond in EREAL_CONDITIONS:
        assert m1["cell_counts"][cond]["additive_residual"] == 0.0
    assert m1["accuracy_contrasts"]["S1_NEG_minus_S1_NEU"]["estimate"] == -40.0
    assert m1["accuracy_contrasts"]["H1_Delta_pack"]["estimate"] == -10.0
    assert m1["accuracy_contrasts"]["H2_Delta_dilute_matched"]["estimate"] == 30.0
    assert m1["outcome_interpretation"]["classification"] == "REAL_CONTEXT_DILUTES_CONFLICT"
