"""Real call-chain regression tests for P6 Vicuna Tokenizer Blocker (Section 2) & P5 A3 Asset Recovery (Section 3)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from uarcap_qfes.eval_adapter import (
    load_fusion_or_msvd_evcap_faithful,
    resolve_local_vicuna_model_dir,
    run_p6_fusion_invariance_probe_server,
)
from uarcap_qfes.qfes_filter import PromptTokenBudgetCounter
from uarcap_v3_offline_tools.deploy_ops.build_p5_a3_assets import build_p5_a3_assets


def test_p6_resolve_local_vicuna_rejects_missing_dir_and_prefers_certified_server_path(tmp_path: Path):
    deploy_no_vicuna = tmp_path / "fusion_deploy_dir"
    deploy_no_vicuna.mkdir()

    # 1. Without vicuna_tokenizer_dir and without ./vicuna-7b-v1.3 -> MUST fail offline (never download!)
    with pytest.raises(FileNotFoundError, match="online download forbidden"):
        resolve_local_vicuna_model_dir({"original_assets": {}}, deploy_dir=deploy_no_vicuna, require_exists=True)

    # 2. With certified local vicuna_tokenizer_dir -> resolves absolute path containing '7b' and hashes tokenizer.model
    vicuna_dir = tmp_path / "models" / "vicuna-7b-v1.3"
    vicuna_dir.mkdir(parents=True)
    (vicuna_dir / "tokenizer.model").write_bytes(b"fake-sentencepiece-model-bytes")
    (vicuna_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")

    resolved, prov = resolve_local_vicuna_model_dir(
        {"original_assets": {"vicuna_tokenizer_dir": str(vicuna_dir)}},
        deploy_dir=deploy_no_vicuna,
        require_exists=True,
    )
    assert Path(resolved) == vicuna_dir.resolve()
    assert prov["resolution_source"] == "server_paths.original_assets.vicuna_tokenizer_dir"
    assert prov["contains_7b_substring"] is True
    assert prov["has_tokenizer_model"] is True
    assert prov["tokenizer_model_sha256"] is not None
    assert prov["offline_local_only"] is True


def test_p6_real_call_chain_run_p6_fusion_invariance_probe_passes_local_vicuna_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Tests the ACTUAL call chain `run_p6_fusion_invariance_probe_server` -> `load_fusion_or_msvd_evcap_faithful`
    under a `fusion_deploy_dir` that has NO `./vicuna-7b-v1.3` subdirectory (exact production failure scenario).
    Runs unconditionally on CPU even when PyTorch is absent by supplying a minimal tensor shim.
    """
    import contextlib
    import numpy as np

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._a = np.asarray(arr, dtype=np.float32)

        def detach(self):
            return self

        def cpu(self):
            return self

        def float(self):
            return self

        def numpy(self):
            return self._a

        def __sub__(self, other):
            return _FakeTensor(self._a - (other._a if isinstance(other, _FakeTensor) else other))

        def abs(self):
            return _FakeTensor(np.abs(self._a))

        def max(self):
            return _FakeTensor(np.max(self._a))

        def item(self):
            return float(self._a.reshape(-1)[0])

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32
    fake_torch.long = np.int64
    fake_torch.zeros = lambda shape, device=None, dtype=None: _FakeTensor(np.zeros(shape, dtype=np.float32))
    fake_torch.ones = lambda shape, device=None, dtype=None: _FakeTensor(np.ones(shape, dtype=np.float32))
    fake_torch.full = lambda shape, val, dtype=None: _FakeTensor(np.full(shape, val, dtype=np.float32))
    fake_torch.load = lambda path, map_location=None: {"model": {}}
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fusion_deploy = tmp_path / "evcap_external"
    (fusion_deploy / "models").mkdir(parents=True)
    vicuna_dir = tmp_path / "certified_models" / "vicuna-7b-v1.3"
    vicuna_dir.mkdir(parents=True)
    (vicuna_dir / "tokenizer.model").write_bytes(b"tok-bytes")

    ckpt = tmp_path / "fusion.pt"
    ckpt.write_bytes(b"fake-ckpt-bytes")
    prompt = tmp_path / "fusion_prompt.txt"
    prompt.write_text("Describe video.\n{}\n", encoding="utf-8")
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()

    vis_ext = tmp_path / "vis_ext.json"
    vis_sims = tmp_path / "vis_sims.json"
    qfes_ext = tmp_path / "qfes_ext.json"
    vis_ext.write_text(json.dumps({"v1": [["a robot climbs a wall in a lab"] * 7, [0.5] * 7, [["c1"]] * 7]}), encoding="utf-8")
    vis_sims.write_text(json.dumps({"v1": [["a robot climbs a wall in a lab"] * 7, [0.5] * 7, [["c1"]] * 7]}), encoding="utf-8")
    qfes_ext.write_text(json.dumps({"v1": [["a robot climbs a wall"] * 7, [0.5] * 7, [["c1"]] * 7]}), encoding="utf-8")

    captured_llama_args: list[str] = []

    class _FakeFusionEVCap:
        def __init__(self, **kwargs):
            lm = kwargs["llama_model"]
            captured_llama_args.append(lm)
            # Simulate HuggingFace offline LlamaTokenizer.from_pretrained: MUST be an existing local dir!
            if not Path(lm).is_dir():
                raise OSError(f"Can't load tokenizer for '{lm}'.")
            if "7b" not in lm.lower():
                raise AssertionError("EVCap requires '7b' in llama_model to load baseline_2_7B_Pretrained.pth")
            self.cap = json.loads(Path(kwargs["ext_path"]).read_text(encoding="utf-8"))
            self.sims_scores = json.loads(Path(kwargs["sim_scores_path"]).read_text(encoding="utf-8"))
            self.visual_topn = kwargs["visual_topn"]
            self.text_topn = kwargs["text_topn"]
            self.topn = kwargs["topn"]

        def load_state_dict(self, sd, strict=False):
            return types.SimpleNamespace(missing_keys=["visual_encoder.cls_token"], unexpected_keys=[])

        def to(self, dev):
            return self

        def fusion_train(self, vh, vha, image_id, td):
            # Depends ONLY on self.cap (visual branch) -> DecoupledFusionAdapter must keep it identical
            qid = image_id[0] if isinstance(image_id, list) else image_id
            caps = self.cap[qid][0][: self.visual_topn]
            val = float(sum(len(c) for c in caps)) / 100.0
            return fake_torch.full((1, 32, 768), val, dtype=fake_torch.float32)

        def prompt_wrap(self, img_embeds, atts_img, prompt, image_id=None, *args, **kwargs):
            return img_embeds, atts_img

    fake_pkg = types.ModuleType("models")
    fake_mod = types.ModuleType("models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5")
    fake_mod.EVCap = _FakeFusionEVCap
    fake_pkg.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5 = fake_mod
    monkeypatch.setitem(sys.modules, "models", fake_pkg)
    monkeypatch.setitem(sys.modules, "models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5", fake_mod)

    server_paths = {
        "original_assets": {
            "fusion_deploy_dir": str(fusion_deploy),
            "fusion_checkpoint": str(ckpt),
            "fusion_prompt": str(prompt),
            "vicuna_tokenizer_dir": str(vicuna_dir),
        }
    }

    res = run_p6_fusion_invariance_probe_server(
        visual_ext_path=vis_ext,
        visual_sims_path=vis_sims,
        qfes_text_ext_path=qfes_ext,
        video_feature_dir=feat_dir,
        server_paths=server_paths,
        k=7,
        n_probe_videos=1,
        device="cpu",
    )
    assert res["passed"] is True
    assert len(captured_llama_args) == 1
    assert Path(captured_llama_args[0]) == vicuna_dir.resolve()
    assert res["llama_model_provenance"]["contains_7b_substring"] is True


def test_p5_a3_standalone_builder_refuses_missing_utility_and_builds_all_3_dbs_with_zero_gpu(tmp_path: Path):
    rt = tmp_path / "runtime"
    (rt / "assets" / "adaptive").mkdir(parents=True)
    (rt / "assets" / "qfes").mkdir(parents=True)
    (rt / "assets" / "retrieval").mkdir(parents=True)
    (rt / "assets" / "reranked").mkdir(parents=True)

    # Historical frozen calibration receipt (matches real server keys: `params`, `dev300_cider`)
    (rt / "assets" / "adaptive" / "P5_DEV300_CALIBRATION_RECEIPT.json").write_text(
        json.dumps(
            {
                "status": "FROZEN_ON_DEV300",
                "dev300_cider": 64.4657,
                "params": {
                    "a1_abstain_sim": 0.22,
                    "a1_rel_drop_ratio": 0.90,
                    "a2_novel_gain_min": 0.45,
                    "a3_joint_stop": 0.30,
                },
            }
        ),
        encoding="utf-8",
    )

    ids = [f"video{i}" for i in range(10)]
    msrvtt_raw = tmp_path / "msrvtt_raw.json"
    msrvtt_rerank = tmp_path / "msrvtt_rerank.json"
    raw20_obj = {vid: [[f"cap {j} for {vid}" for j in range(20)], [0.35 - 0.01 * j for j in range(20)], [[f"c{j}"] for j in range(20)]] for vid in ids}
    raw_obj = {vid: [[f"cap {j} for {vid}" for j in range(7)], [0.30 - 0.01 * j for j in range(7)], [[f"c{j}"] for j in range(7)]] for vid in ids}
    msrvtt_raw.write_text(json.dumps(raw20_obj), encoding="utf-8")
    msrvtt_rerank.write_text(json.dumps(raw_obj), encoding="utf-8")

    for sc in ("100k", "full"):
        top20 = {vid: [{"caption": f"cap {j} for {vid}", "sim": 0.30 - 0.01 * j, "clip_ids": [f"c{j}"]} for j in range(7)] for vid in ids}
        (rt / "assets" / "retrieval" / f"chain_a_{sc}_top20.json").write_text(json.dumps(top20), encoding="utf-8")
        (rt / "assets" / "reranked" / f"chain_a_{sc}_original.json").write_text(json.dumps(raw_obj), encoding="utf-8")

    sp = {
        "original_assets": {
            "msrvtt_raw_top20_sim": str(msrvtt_raw),
            "msrvtt_reranked_rouge": str(msrvtt_rerank),
        }
    }
    pc = PromptTokenBudgetCounter(
        encode_len_fn=lambda s: len(s.split()),
        prompt_template="Describe.\n{}\n",
        tokenizer_provenance="unit_test_whitespace",
    )

    # 1. Missing QFES utility files -> dry-run reports BLOCKED (NEVER falls back to A1!)
    dry_miss = build_p5_a3_assets(runtime_root=rt, server_paths=sp, ordered_test2990_ids=ids, prompt_counter=pc, dry_run=True)
    assert dry_miss["all_databases_ready"] is False
    for db in ("msrvtt_orig", "videoufo_100k", "videoufo_full"):
        assert dry_miss["databases"][db]["status"] == "BLOCKED_MISSING_UPSTREAM_ASSET"
        assert dry_miss["databases"][db]["fallback_to_a1_forbidden"] is True

    # 2. Supply real QFES utility files -> builds all 3 A3 packs with exact provenance and 0 GPU!
    util_obj = {vid: [0.45, 0.40, 0.35, 0.25, 0.20, 0.10, 0.05] for vid in ids}
    for db in ("msrvtt_orig", "videoufo_100k", "videoufo_full"):
        (rt / "assets" / "qfes" / f"{db}__f5_cap_utility__k7.json").write_text(json.dumps(util_obj), encoding="utf-8")

    built = build_p5_a3_assets(runtime_root=rt, server_paths=sp, ordered_test2990_ids=ids, prompt_counter=pc, dry_run=False)
    assert built["all_databases_ready"] is True
    for db in ("msrvtt_orig", "videoufo_100k", "videoufo_full"):
        assert built["databases"][db]["status"] == "BUILT_AND_VERIFIED"
        assert built["databases"][db]["n_queries"] == 10
        assert (rt / "assets" / "adaptive" / f"{db}__a3_joint_qfes_adaptive.json").is_file()
