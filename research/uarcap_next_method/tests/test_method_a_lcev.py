"""Method A (LCEV) Unit Tests: Multi-Word Disputes, Ceiling Gate, Antisymmetry & 9 Arms."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from uarcap_next.method_a_lcev.dispute_extractor import evaluate_dispute_coverage_gate, extract_event_dispute
from uarcap_next.method_a_lcev.runner import ALL_METHOD_A_ARMS, run_method_a_selector
from uarcap_next.method_a_lcev.verifier_model import (
    build_lcev_verifier,
    encode_text_hash_embedding,
    localize_dispute_window,
)
from uarcap_next.method_b_edes.event_window import build_window_intervention


def test_multi_word_dispute_extraction_and_ceiling_gate() -> None:
    d_ident = extract_event_dispute("v0", "a man walks on the road", "a man walks on the road")
    assert d_ident.eligible is False and d_ident.dispute_type == "identical"

    d_multi = extract_event_dispute("v1", "a small robot climbs a wall", "a robotic arm moves inside a lab")
    assert d_multi.eligible is True
    assert d_multi.dispute_type in {"multi_word_span", "multi_argument_role", "full_event_clause"}
    assert d_multi.dispute_span_len >= 3

    # Gate passes when ceiling >= 1.0 CIDEr x100, fails scientifically when ceiling < 1.0
    vids = ["v0", "v1", "v2"]
    caps_a = {"v0": "a man walks", "v1": "a robot climbs a wall", "v2": "a woman cooks dinner"}
    caps_b = {"v0": "a man walks", "v1": "a robotic arm in a lab", "v2": "a man plays guitar"}
    gate_pass = evaluate_dispute_coverage_gate(
        vids, caps_a, caps_b, {"v0": 50.0, "v1": 40.0, "v2": 50.0}, {"v0": 50.0, "v1": 55.0, "v2": 50.0}
    )
    assert gate_pass["gate_passed"] is True
    assert gate_pass["eligible_oracle_ceiling_gain_cider_x100"] >= 1.0

    gate_fail = evaluate_dispute_coverage_gate(
        vids, caps_a, caps_b, {"v0": 50.0, "v1": 50.0, "v2": 50.0}, {"v0": 50.0, "v1": 50.2, "v2": 50.0}
    )
    assert gate_fail["gate_passed"] is False
    assert gate_fail["status"] == "FAILED_SCIENTIFIC"


def test_lcev_verifier_training_antisymmetry_and_all_arms(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    vids = [f"v{i}" for i in range(10)]
    frames_map = {v: rng.normal(0.0, 0.5, size=(16, 24)).astype(np.float32) for v in vids}
    caps_a = {v: "a man is cooking pasta in kitchen" for v in vids}
    caps_b = {v: ("a woman is playing guitar on stage" if i % 2 == 0 else caps_a[v]) for i, v in enumerate(vids)}

    samples = []
    for i, v in enumerate(vids):
        ea = encode_text_hash_embedding(caps_a[v], dim=24)
        eb = encode_text_hash_embedding(caps_b[v], dim=24)
        # Inject strong signal for even videos in frames 0..4
        if i % 2 == 0:
            frames_map[v][:4] += eb
        else:
            frames_map[v][:4] += ea
        dw, bw = localize_dispute_window(frames_map[v], ea, eb, window_len=4)
        donor = frames_map[vids[(i + 1) % len(vids)]]
        f_int, _ = build_window_intervention(frames_map[v], dw, donor_frame_features=donor)
        f_bg, _ = build_window_intervention(frames_map[v], bw, donor_frame_features=donor)
        samples.append(
            {
                "frames": frames_map[v],
                "frames_int": f_int,
                "frames_bg": f_bg,
                "emb_a": ea,
                "emb_b": eb,
                "label_prefer_b": 1 if i % 2 == 0 else 0,
            }
        )

    ver_no = build_lcev_verifier(24, 24, hidden_dim=16, seed=42, prefer_torch=False)
    ver_cf = build_lcev_verifier(24, 24, hidden_dim=16, seed=42, prefer_torch=False)
    sum_no = ver_no.fit(samples, epochs=15, use_local_intervention=False)
    sum_cf = ver_cf.fit(samples, epochs=15, use_local_intervention=True, checkpoint_path=tmp_path / "lcev.npz")

    assert sum_cf.weight_l2_change > 0.0
    assert sum_cf.final_loss < sum_cf.initial_loss
    assert sum_cf.antisymmetry_max_err < 1e-12
    assert sum_no.n_trainable_params == sum_cf.n_trainable_params > 0

    donor_map = {v: [frames_map[vids[(i + 1) % len(vids)]]] for i, v in enumerate(vids)}
    for arm in ALL_METHOD_A_ARMS:
        out = run_method_a_selector(
            arm,
            vids,
            caps_a,
            caps_b,
            frames_map,
            captions_indb_alt=caps_b,
            verifier_no_int=ver_no,
            verifier_lcev=ver_cf,
            donor_map=donor_map,
        )
        assert out["n_videos_full_denominator"] == len(vids)
        assert set(out["predictions"].keys()) == set(vids)
