"""Tests for P6 DecoupledFusionAdapter (proving zero-visual bug fixed), P7 MSVD gate, P9 manifest, dedup registry, & shards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from uarcap_qfes.asset_reuse import IdenticalInputPredictionRegistry
from uarcap_qfes.atomic_io import append_jsonl_fsync, atomic_write_json, canonical_model_text_input_fingerprint, sha256_file
from uarcap_qfes.eval_adapter import merge_and_verify_shards, run_shard_invariance_check
from uarcap_qfes.fusion_and_cross_dataset import (
    DecoupledFusionAdapter,
    build_p9_vidhalluc_qfes_manifest,
    validate_msvd_authentic_config,
    verify_decoupled_visual_invariance_cpu,
)


class _MockEVCapFusionModel:
    """Faithfully mirrors EVCap.fusion_train's string-lookup behavior in prompt5 fusion model."""

    def __init__(self, cap: dict[str, Any], sims_scores: dict[str, Any]) -> None:
        self.cap = cap
        self.sims_scores = sims_scores

    def fusion_train(self, video_hidden: Any, video_hidden_atts: Any, image_id: str, train_dataset: Any) -> np.ndarray:
        caps = self.cap[image_id][0]
        sim_caps = self.sims_scores[image_id][0]
        sim_vals = self.sims_scores[image_id][1]
        acc = np.zeros((32, 768), dtype=np.float32)
        for c in caps:
            if c in sim_caps:
                idx = sim_caps.index(c)
                acc += float(sim_vals[idx])
        return acc

    def prompt_wrap(self, img_embeds: Any, atts_img: Any, prompt_list: Any, image_id: str, video_proj: Any) -> list[str]:
        return list(self.cap[image_id][0])


def test_p6_decoupled_fusion_adapter_prevents_silent_zero_visual_collapse() -> None:
    vis_ext = {"vid0": [["a man plays guitar on a wooden stage", "a musician sings in a hall"], [0.8, 0.7], [["c1"], ["c2"]]]}
    vis_sims = {"vid0": [["a man plays guitar on a wooden stage", "a musician sings in a hall"], [0.42, 0.38]]}
    qfes_ext = {"vid0": [["a man plays guitar", "a musician sings"], [0.8, 0.7], [["c1"], ["c2"]]]}

    # Unfixed legacy model collapses visual fusion tensor to ALL ZEROS when QFES text is passed!
    naive_orig = _MockEVCapFusionModel(vis_ext, vis_sims).fusion_train(None, None, "vid0", None)
    naive_qfes = _MockEVCapFusionModel(qfes_ext, vis_sims).fusion_train(None, None, "vid0", None)
    assert float(np.sum(np.abs(naive_orig))) > 0.0
    assert float(np.sum(np.abs(naive_qfes))) == 0.0  # Reproduces the exact silent bug!

    # Fixed DecoupledFusionAdapter keeps visual tensor BIT-EXACT while serving QFES text to prompt_wrap!
    model = _MockEVCapFusionModel(vis_ext, vis_sims)
    DecoupledFusionAdapter(model, visual_ext_map=vis_ext, visual_sims_map=vis_sims, text_ext_map=qfes_ext).install()
    fixed_vis = model.fusion_train(None, None, "vid0", None)
    fixed_txt = model.prompt_wrap(None, None, None, "vid0", None)
    assert float(np.max(np.abs(fixed_vis - naive_orig))) == 0.0
    assert fixed_txt == ["a man plays guitar", "a musician sings"]

    cpu_inv = verify_decoupled_visual_invariance_cpu(vis_ext, vis_sims, vis_ext, qfes_ext, visual_topn=2)
    assert cpu_inv["passed"] is True and cpu_inv["n_text_actually_filtered"] == 1


def test_p7_msvd_authentic_gate_and_p9_vidhalluc_manifest(tmp_path: Path) -> None:
    ok = validate_msvd_authentic_config(
        "train_evcap_top3_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_msvd.pt",
        trained_budget_k=3,
        eval_budgets=(1, 3, 5),
    )
    assert ok["valid"] is True

    # Strictly forbid MSR-VTT checkpoint substitution!
    bad = validate_msvd_authentic_config("train_evcap_top7_bs1_prompt.pt", trained_budget_k=3, eval_budgets=(1, 3, 5))
    assert bad["valid"] is False
    assert "FORBIDDEN_CHECKPOINT_SUBSTITUTION" in bad["reason"]

    base_man = {
        "items": [
            {"question_id": "vh_001", "ground_truth": "A", "real_bg6": [f"man walking near tree {i}" for i in range(6)]},
            {"question_id": "vh_002", "ground_truth": "B", "real_bg6": [f"dog barking on sofa {i}" for i in range(6)]},
        ]
    }
    p9 = build_p9_vidhalluc_qfes_manifest(
        base_man,
        qfes_filter_fn=lambda qid, caps, arm: [f"{c} [{arm}]" for c in caps[:4]],
        out_path=tmp_path / "p9_man.json",
    )
    assert p9["n_items"] == 2
    assert p9["items"][0]["ground_truth"] == "A"
    assert "cross-task generalization" in p9["cross_task_disclaimer"]


def test_identical_input_registry_and_shard_verification(tmp_path: Path) -> None:
    ext_a = {"v1": [["a man plays guitar"], [0.5], [["c1"]]], "v2": [["a dog runs"], [0.4], [["c2"]]]}
    fake_sha = "a" * 64
    fp_a = canonical_model_text_input_fingerprint(ext_a, k=1, prompt_sha256="p_sha", model_config_id="faithful", checkpoint_sha256=fake_sha, sample_ids=["v1", "v2"])
    fp_b = canonical_model_text_input_fingerprint(ext_a, k=1, prompt_sha256="p_sha", model_config_id="faithful", checkpoint_sha256=fake_sha, sample_ids=["v1", "v2"])
    assert fp_a == fp_b

    pred_src = tmp_path / "src_pred.json"
    atomic_write_json(pred_src, [{"image_name": "v1", "prediction": "a man plays guitar"}, {"image_name": "v2", "prediction": "a dog runs"}])
    reg = IdenticalInputPredictionRegistry(tmp_path / "registry.json")
    reg.register(fp_a, "task_src", pred_src, sha256_file(pred_src))

    hit = reg.try_reuse(fp_b, tmp_path / "reused_pred.json", expected_ids={"v1", "v2"})
    assert hit is not None and hit["reused_via_identical_input_fingerprint"] is True
    assert (tmp_path / "reused_pred.json").exists()

    # Shard invariance 30/30 check
    rows_u = [{"image_name": f"v{i}", "prediction": f"caption {i}"} for i in range(30)]
    rows_r = list(rows_u)
    assert run_shard_invariance_check(rows_u, rows_r)["passed"] is True
    rows_bad = list(rows_u)
    rows_bad[17] = {"image_name": "v17", "prediction": "drifted caption"}
    inv_bad = run_shard_invariance_check(rows_u, rows_bad)
    assert inv_bad["passed"] is False and inv_bad["recommended_recovery_mode"] == "TASK_LEVEL_ATOMIC_ONLY"

    # Corrupt/incomplete shard must NEVER promote
    sdir = tmp_path / "shards"
    append_jsonl_fsync(sdir / "s0.jsonl", {"image_name": "v1", "prediction": "ok"})
    (sdir / "s1.jsonl").write_text("{corrupt_json_line\n", encoding="utf-8")
    out_p = tmp_path / "merged.json"
    bad_merge = merge_and_verify_shards(sdir, expected_ids={"v1", "v2"}, out_pred_path=out_p)
    assert bad_merge["promoted"] is False and not out_p.exists()

    # Clean complete shards promote atomically
    (sdir / "s1.jsonl").unlink()
    append_jsonl_fsync(sdir / "s1.jsonl", {"image_name": "v2", "prediction": "ok 2"})
    good_merge = merge_and_verify_shards(sdir, expected_ids={"v1", "v2"}, out_pred_path=out_p, ordered_ids=["v1", "v2"])
    assert good_merge["promoted"] is True and out_p.exists()
