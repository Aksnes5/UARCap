"""Method C (MRRB) Unit Tests: Positive-Support Role Pairs, >=256 Gate & Frozen-Backbone Trainer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from uarcap_next.method_c_mrrb.role_pairs import build_role_binding_pairs
from uarcap_next.method_c_mrrb.trainer import (
    NumpyMRRBProjectionTrainer,
    compute_mrrb_scalar_loss_components,
)


def test_role_pair_builder_excludes_equivalences_cooccurrence_and_enforces_gate() -> None:
    refs = {
        "v_dog_chases_cat": ["a dog chasing a cat in yard", "the dog is chasing a cat"],
        "v_cat_chases_dog": ["a cat chasing a dog outside", "the cat is chasing a dog"],
        # Semantic equivalence to v_dog_chases_cat (puppy == dog, kitten == cat) -> MUST NOT pair
        "v_puppy_chases_kitten": ["a puppy chasing a kitten", "puppy chasing kitten"],
        # Co-occurring relation (mentions both roles in references) -> MUST NOT pair
        "v_ambig": ["a dog chasing a cat", "a cat chasing a dog"],
        # Same-source as v_dog_chases_cat -> MUST NOT pair
        "v_same_src": ["a cat chasing a dog on grass", "cat chasing dog"],
    }
    v2c = {
        "v_dog_chases_cat": "C1",
        "v_cat_chases_dog": "C2",
        "v_puppy_chases_kitten": "C3",
        "v_ambig": "C4",
        "v_same_src": "C1",
    }

    res_low = build_role_binding_pairs(list(refs.keys()), refs, v2c, min_clean_sources_gate=256)
    assert res_low["gate_passed"] is False
    assert res_low["status"] == "FAILED_SCIENTIFIC"

    res_ok = build_role_binding_pairs(list(refs.keys()), refs, v2c, min_clean_sources_gate=2)
    assert res_ok["gate_passed"] is True
    for p in res_ok["pairs"]:
        assert p.source_cluster_v != p.source_cluster_u
        assert "v_ambig" not in {p.video_v, p.video_u}
        assert not (
            {p.video_v, p.video_u} == {"v_dog_chases_cat", "v_puppy_chases_kitten"}
        )


def test_mrrb_trainer_vs_plain_finetune_control(tmp_path: Path) -> None:
    comp = compute_mrrb_scalar_loss_components(-0.5, -0.4, -1.2, -1.1, 0.05)
    assert abs(comp["delta"] - ((-0.5 - 0.4) - (-1.2 - 1.1))) < 1e-9

    rng = np.random.default_rng(42)
    pairs = []
    for _ in range(16):
        v = rng.normal(0, 1, size=16)
        u = -v + rng.normal(0, 0.1, size=16)
        a = rng.normal(0, 1, size=16)
        b = -a + rng.normal(0, 0.1, size=16)
        pairs.append(
            {
                "v": v / np.linalg.norm(v),
                "u": u / np.linalg.norm(u),
                "a": a / np.linalg.norm(a),
                "b": b / np.linalg.norm(b),
            }
        )

    mrrb = NumpyMRRBProjectionTrainer(vis_dim=16, txt_dim=16, seed=42)
    plain = NumpyMRRBProjectionTrainer(vis_dim=16, txt_dim=16, seed=42)
    sum_mrrb = mrrb.fit_pairs(pairs, steps=20, mode="mrrb_role_binding", checkpoint_path=tmp_path / "mrrb.npz")
    sum_plain = plain.fit_pairs(pairs, steps=20, mode="plain_finetune_control")

    assert sum_mrrb.n_trainable_params == sum_plain.n_trainable_params > 0
    assert sum_mrrb.weight_l2_change > 0.0
    assert sum_mrrb.final_total_loss < sum_mrrb.initial_total_loss
    assert sum_mrrb.final_mean_delta > sum_mrrb.initial_mean_delta
    assert sum_mrrb.probe_passed is True
