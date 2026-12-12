"""Work Package A regression tests covering confirmed engineering defects (Bugs A-01..A-07)."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from uarcap_qfes.analysis_pipeline import collect_and_analyze_v3_results
from uarcap_qfes.atomic_io import atomic_write_json
from uarcap_qfes.eval_adapter import (
    build_query_key_index,
    build_vidhalluc_runner_command,
    detect_vidhalluc_runner_cli,
    make_clip_tokenize_compat,
    resolve_query_key_index,
    score_vidhalluc_predictions,
)
from uarcap_qfes.milestone_delivery import package_milestone_delivery
from uarcap_qfes.qfes_filter import PromptTokenBudgetCounter
from uarcap_qfes.server_runner import V3TaskDispatcher, _load_msvd_gt_refs
from uarcap_qfes.sp02_shard_determinism import (
    SHARD_RESUME_AUTHORIZED_BY_OFFLINE_TEST,
    simulate_dropout_shard_invariance_cpu,
)


def test_bug_a01_p5_a3_lazy_materialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BUG A-01: P5-A3 asset materializes lazily once QFES utility JSON exists, never fabricating when absent."""
    rt = tmp_path / "runtime"
    (rt / "assets" / "adaptive").mkdir(parents=True)
    (rt / "assets" / "qfes").mkdir(parents=True)
    (rt / "assets" / "retrieval").mkdir(parents=True)
    (rt / "assets" / "reranked").mkdir(parents=True)

    disp = V3TaskDispatcher(runtime_root=rt, mode="mock_dry_run")
    # Limit test split to 3 queries for fast CPU check
    qids = disp.splits["test2990"][:3]
    disp.splits["test2990"] = qids

    # Without utility JSON -> MUST return None (never fabricate A3!)
    atomic_write_json(
        rt / "assets" / "adaptive" / "P5_DEV300_CALIBRATION_RECEIPT.json",
        {"params": {"a1_abstain_sim": 0.20, "a3_joint_stop": 0.25}},
    )
    assert disp._materialize_p5_a3_asset_if_ready("videoufo_full") is None

    # Create genuine retrieval + reranked + QFES utility JSON
    top20 = {
        q: [{"caption": f"a person cooks meal {i}", "score": 0.30 - 0.01 * i, "clip_ids": [f"c{i}"]} for i in range(7)]
        for q in qids
    }
    orig_r = {
        q: [
            [f"a person cooks meal {i}" for i in range(7)],
            [0.30 - 0.01 * i for i in range(7)],
            [[f"c{i}"] for i in range(7)],
        ]
        for q in qids
    }
    util = {q: [0.50, 0.45, 0.40, 0.10, 0.05, 0.01, -0.05] for q in qids}
    atomic_write_json(rt / "assets" / "retrieval" / "chain_a_full_top20.json", top20)
    atomic_write_json(rt / "assets" / "reranked" / "chain_a_full_original.json", orig_r)
    atomic_write_json(rt / "assets" / "qfes" / "videoufo_full__f5_cap_utility__k7.json", util)

    monkeypatch.setattr(disp, "_get_prompt_counter", lambda: PromptTokenBudgetCounter(encode_len_fn=lambda s: len(s.split())))
    out_p = disp._materialize_p5_a3_asset_if_ready("videoufo_full")
    assert out_p is not None and out_p.exists()
    diag_p = rt / "assets" / "adaptive" / "videoufo_full__a3_joint_qfes_adaptive__diag.json"
    assert diag_p.exists()
    payload = json.loads(out_p.read_text(encoding="utf-8"))
    assert set(payload.keys()) == set(qids)
    for q in qids:
        assert len(payload[q][0]) >= 1


def test_bug_a02_cuda_prep_tasks_require_gpu_lock() -> None:
    """BUG A-02: CUDA-invoking prep/gate tasks must be listed in CUDA_PREP_TASK_TYPES."""
    for required in ("prep_p2_assets", "prep_p8a", "msvd_gate", "vidhalluc_gate"):
        assert required in V3TaskDispatcher.CUDA_PREP_TASK_TYPES


def test_bug_a03_msvd_stem_normalization_and_collision_safety(tmp_path: Path) -> None:
    """BUG A-03: MSVD path-vs-stem lookup resolves cleanly and rejects ambiguous stem collisions."""
    qids = ["eyhzdC936uk_15_27", "abc123_0_5", "dup_stem.mp4", "dir2/dup_stem.avi"]
    key_to_idx, stem_to_idx = build_query_key_index(qids, key_prefix="", key_suffix="")

    assert resolve_query_key_index("datasets/MSVD/videos/eyhzdC936uk_15_27.avi", key_to_idx, stem_to_idx) == 0
    assert resolve_query_key_index("eyhzdC936uk_15_27", key_to_idx, stem_to_idx) == 0
    assert resolve_query_key_index("datasets/MSVD/videos/abc123_0_5.avi", key_to_idx, stem_to_idx) == 1
    # Colliding stem MUST NOT be silently aliased
    assert "dup_stem" not in stem_to_idx
    assert resolve_query_key_index("other/dup_stem.mkv", key_to_idx, stem_to_idx) is None

    # _load_msvd_gt_refs exposes both bare stem and canonical datasets/MSVD/videos/{stem}.avi
    gt_p = tmp_path / "msvd_gt.json"
    atomic_write_json(
        gt_p,
        {"annotations": [{"image_id": "eyhzdC936uk_15_27", "caption": "a man plays with a dog"}]},
    )
    refs = _load_msvd_gt_refs(gt_p)
    assert "eyhzdC936uk_15_27" in refs
    assert "datasets/MSVD/videos/eyhzdC936uk_15_27.avi" in refs
    assert refs["datasets/MSVD/videos/eyhzdC936uk_15_27.avi"] == ["a man plays with a dog"]


def test_bug_a05a_milestone_delivery_includes_vidhalluc_metrics(tmp_path: Path) -> None:
    """BUG A-05a: Milestone delivery packager must include METRICS_VIDHALLUC.json for P9."""
    rt = tmp_path / "runtime"
    run_dir = rt / "runs" / "p9__vidhalluc__mistral__f5_qfes_span"
    run_dir.mkdir(parents=True)
    atomic_write_json(run_dir / "RUN_RECEIPT.json", {"task_id": "p9__vidhalluc__mistral__f5_qfes_span"})
    atomic_write_json(run_dir / "METRICS_VIDHALLUC.json", {"overall_accuracy": 0.72, "n_scored": 600})
    dag_p = rt / "TASK_DAG_LIVE.json"
    atomic_write_json(dag_p, {"tasks": []})

    res = package_milestone_delivery(
        stage_name="M11_P9_VIDHALLUC_6",
        runtime_root=rt,
        delivery_root=tmp_path / "deliveries",
        dag_state_path=dag_p,
        push_to_git=False,
    )
    assert "run_summaries/p9__vidhalluc__mistral__f5_qfes_span/METRICS_VIDHALLUC.json" in res["manifest"]["files"]
    assert res["safety_audit"]["safe"] is True


def test_bug_a05b_conf8_selects_best_fixed_on_dev300_not_test2990(tmp_path: Path) -> None:
    """BUG A-05b: CONF_8 must select best fixed budget k on dev300 per FROZEN_STATISTICAL_PROTOCOL.json."""
    rt = tmp_path / "runtime"
    runs = rt / "runs"
    qids = [f"datasets/MSRVTT-v2/videos/video{i}.mp4" for i in range(20)]

    def _write_run(tid: str, dev_score: float, test_score: float) -> None:
        d = runs / tid
        d.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            d / "METRICS_SPLITS.json",
            {
                "splits": {
                    "dev300": {
                        "CIDEr_x100": dev_score,
                        "per_sample_cider": {q: dev_score / 100.0 for q in qids[:5]},
                    },
                    "test2990": {
                        "CIDEr_x100": test_score,
                        "per_sample_cider": {q: test_score / 100.0 for q in qids},
                    },
                }
            },
        )

    # Make k=3 win on dev300 (70.0) while k=5 wins on test2990 (75.0)
    _write_run("p0__videoufo_full__original__k1", 60.0, 62.0)
    _write_run("p0__videoufo_full__original__k3", 70.0, 68.0)
    _write_run("p0__videoufo_full__original__k5", 66.0, 75.0)
    _write_run("p0__videoufo_full__original__k7", 65.0, 67.0)
    _write_run("p5__videoufo_full__a3_joint_qfes_adaptive", 69.0, 72.0)

    out = collect_and_analyze_v3_results(rt, {"tasks": []}, repo_root=tmp_path, split_name="test2990", n_boot=50)
    conf8 = out["stats_report"]["confirmatory_results"]["CONF_8_ADAPTIVE_A3_VS_BEST_FIXED_FULL"]
    assert conf8["selected_best_fixed_task_id"] == "p0__videoufo_full__original__k3"
    assert conf8["selection_split_used"] == "dev300"


def test_bug_a06_sp02_rng_checkpoint_restores_exact_dropout_stream(tmp_path: Path) -> None:
    """BUG A-06: RNG checkpoint restores exact stochastic inference stream while keeping shard resume unauthorized."""
    assert SHARD_RESUME_AUTHORIZED_BY_OFFLINE_TEST is False
    sids = [f"video{i}" for i in range(30)]

    def _mock_dropout_infer(sid: str) -> str:
        # Simulates active dropout consuming Python + NumPy RNG every sample
        v1 = random.randint(0, 10**6)
        v2 = int(np.random.randint(0, 10**6))
        return f"{sid}:{v1}:{v2}"

    res = simulate_dropout_shard_invariance_cpu(sids, _mock_dropout_infer, interrupt_after=15, seed=42, tmp_dir=tmp_path)
    assert res["naive_resume_exact_matches"] == 15  # Samples 15..29 diverge under naive resume!
    assert res["checkpointed_resume_exact_matches"] == 30
    assert res["cpu_simulation_invariance_achieved"] is True
    assert res["shard_resume_authorized"] is False
    assert res["gpu_reverification_required"] is True


def test_bug_a07_vidhalluc_v3_clean_cli_and_shuffled_scoring(tmp_path: Path) -> None:
    """BUG A-07: P9 adapter supports production v3_clean CLI and scores shuffled presented letters + bias stats."""
    # 1. Production v3_clean CLI detection & command generation
    v3_qwen = tmp_path / "run_vidhalluc_mcq_qwen_clean.py"
    v3_qwen.write_text('ap.add_argument("--out-dir")\nap.add_argument("--conditions")\n', encoding="utf-8")
    assert detect_vidhalluc_runner_cli(v3_qwen) == "v3_clean_out_dir_conditions"

    cmd, pred_path = build_vidhalluc_runner_command(
        py_vlm=sys.executable,
        script=v3_qwen,
        model_key="qwen35_9b",
        model_path=tmp_path / "Qwen3.5-9B",
        manifest_path=tmp_path / "manifest.jsonl",
        evidence_arm="f5_qfes_span",
        out_dir=tmp_path / "out",
        pred_out=tmp_path / "out" / "qwen35_9b_f5_qfes_span_predictions.jsonl",
    )
    assert "--out-dir" in cmd
    assert "--conditions" in cmd
    assert "f5_qfes_span_NEU,f5_qfes_span_NEG" in cmd
    assert "--model-id" in cmd and "Qwen/Qwen3.5-9B" in cmd
    assert "--quantization" in cmd and "" in cmd
    assert pred_path.name == "predictions.jsonl"

    # 2. Scoring v3_clean predictions with per-item shuffled correct_presented_letter + parse_fail check
    gt_p = tmp_path / "ach_mcq.json"
    atomic_write_json(
        gt_p,
        {
            "items": [
                {"item_id": "vh1", "correct_presented_letter": "B"},
                {"item_id": "vh2", "correct_presented_letter": "C"},
                {"item_id": "vh3", "correct_presented_letter": "D"},
            ]
        },
    )
    preds_p = tmp_path / "predictions.jsonl"
    rows = [
        {"item_id": "vh1", "condition": "f5_qfes_span_NEU", "parsed_letter": "B", "correct_presented_letter": "B"},
        {"item_id": "vh2", "condition": "f5_qfes_span_NEG", "parsed_letter": "A", "correct_presented_letter": "C"},
        {"item_id": "vh3", "condition": "f5_qfes_span_NEG", "parsed_letter": None, "correct_presented_letter": "D"},
    ]
    preds_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    metrics = score_vidhalluc_predictions(preds_p, gt_p)
    assert metrics["n_scored"] == 3
    assert metrics["n_parse_fail"] == 1
    assert metrics["overall_accuracy"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert metrics["option_pred_distribution"]["INVALID"] == 1
    assert metrics["by_condition"]["f5_qfes_span_NEU"]["accuracy"] == 1.0
    assert metrics["by_condition"]["f5_qfes_span_NEG"]["accuracy"] == 0.0


def test_clip_tokenize_compat_cpu_no_torch() -> None:
    """Verify server fix ac3bd528 `make_clip_tokenize_compat` semantics using pure numpy without torch."""
    sot, eot = 49406, 49407

    def fake_xclip_tokenize(texts: Any, context_length: int = 77, cut: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        out = np.zeros((len(texts), context_length), dtype=np.int64)
        for i, t in enumerate(texts):
            toks = [sot] + [100 + j for j, _ in enumerate(t.split())] + [eot]
            if len(toks) > context_length:
                if not cut:
                    raise RuntimeError("Input too long")
                toks = toks[:context_length]  # Note: native X-CLIP cut=True drops EOT!
            out[i, : len(toks)] = toks
        return out

    compat = make_clip_tokenize_compat(fake_xclip_tokenize)
    short_arr = compat(["hello world"], context_length=8, truncate=True)
    assert int(short_arr[0, 0]) == sot and int(short_arr[0, 3]) == eot

    long_text = " ".join(f"w{i}" for i in range(12))
    trunc_arr = compat([long_text], context_length=8, truncate=True)
    # Forces EOT at final slot so XCLIP argmax pooling lands on EOT!
    assert int(trunc_arr[0, 0]) == sot
    assert int(trunc_arr[0, -1]) == eot

    with pytest.raises(RuntimeError):
        compat([long_text], context_length=8, truncate=False)

