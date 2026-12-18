"""Comprehensive Mathematical, PyTorch, Real-Llama & CLI Tests for Unified `SC-VRR + EC-MULD` (P1 + P2)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaForCausalLM

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PKG_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from uarcap_sc_vrr.expansion_pool import (
    ExpansionCompetitionPoolBuilder,
    build_nested_compliant_scale_rows,
)
from uarcap_sc_vrr.optional_extensions import (
    IntrinsicAttentionVisualGateTorch,
    RLOOLiteCalibrator,
    UniformRetBiasControlTorch,
)
from uarcap_sc_vrr.protocol import (
    SC_VRR_PROTOCOL_REVISION,
    SC_VRR_U_SMI_CACHE_SALT,
    ensure_v5_validity_src_on_path,
    load_unified_protocol_lock,
)
from uarcap_sc_vrr.sc_vrr_model import (
    SC_VRR_ARM_SPECS,
    SCVRRRetrieverTorch,
    SamePoolBaselineSuite,
)
from uarcap_sc_vrr.usmi_distill import (
    USMIGenerationUtilityScorer,
    run_gate0r_proxy_discrimination,
    run_gate1b_patch_residual_probe,
    run_unified_sc_vrr_train_and_eval,
)
from uarcap_sc_vrr.xclip_features import (
    ChunkedHubnessCalibrator,
    CorpusHubnessStats,
    XCLIPMultiAspectFeatureStore,
)

ensure_v5_validity_src_on_path()
from uarcap_next_gen.u_idf_scorer import EVCapPromptBuilder, TrainingCorpusIDF  # noqa: E402


class _TinySPTokenizer:
    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self._tok2id = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "\n": 13}
        self._id2tok = {v: k for k, v in self._tok2id.items()}

    def _intern(self, p: str) -> int:
        if p not in self._tok2id:
            import zlib

            nxt = 14 + (zlib.crc32(p.encode("utf-8")) % (self.vocab_size - 14))
            while nxt in self._id2tok and self._id2tok[nxt] != p:
                nxt = 14 + ((nxt - 13) % (self.vocab_size - 14))
            self._tok2id[p] = nxt
            self._id2tok[nxt] = p
        return self._tok2id[p]

    def _pieces(self, text: str) -> list[str]:
        out: list[str] = []
        for raw in text.replace("\n", " \n ").split(" "):
            if not raw:
                continue
            if raw == "\n":
                out.append("\n")
            elif len(raw) > 6 and raw.isalpha():
                out.append("▁" + raw[:4])
                out.append(raw[4:])
            else:
                out.append("▁" + raw)
        return out

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False):
        ids = [self._intern(p) for p in self._pieces(text)]
        if add_special_tokens:
            ids = [1] + ids
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def convert_ids_to_tokens(self, ids):
        return [self._id2tok.get(int(i), "<unk>") for i in ids]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return " ".join(self._id2tok.get(int(i), "") for i in ids).replace("▁", "").strip()


def _tiny_llama(num_layers: int = 3) -> LlamaForCausalLM:
    torch.manual_seed(2026)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    cfg._attn_implementation = "eager"
    m = LlamaForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ---------------------------------------------------------------------------
# 1. X-CLIP Multi-Aspect Feature Interface & Chunked Hubness Exactness
# ---------------------------------------------------------------------------

def test_xclip_feature_store_modes_sealed_guard_and_chunked_hubness(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    N_q, P, T, D, N_c = 12, 16, 4, 32, 300
    q_arr = rng.normal(size=(N_q, D)).astype(np.float16)
    I_arr = rng.normal(size=(N_q, P, D)).astype(np.float16)
    F_arr = rng.normal(size=(N_q, T, D)).astype(np.float16)
    vids = [f"video{i}" for i in range(N_q)]

    # Hard sealed-test guard blocks video7010+
    with pytest.raises(RuntimeError, match="SEALED_TEST_VIOLATION"):
        XCLIPMultiAspectFeatureStore(q_array=q_arr, I_array=I_arr, video_ids=["video7010"] + vids[1:])

    store_sp = XCLIPMultiAspectFeatureStore(q_array=q_arr, I_array=I_arr, video_ids=vids, feature_mode="spatial_196")
    store_tm = XCLIPMultiAspectFeatureStore(
        q_array=q_arr, I_array=I_arr, F_temp_array=F_arr, video_ids=vids, feature_mode="temporal_16"
    )
    store_hy = XCLIPMultiAspectFeatureStore(
        q_array=q_arr, I_array=I_arr, F_temp_array=F_arr, video_ids=vids, feature_mode="hybrid_spatial_temporal"
    )
    assert store_sp.get_query("video0").I_patches.shape == (P, D)
    assert store_tm.get_query("video0").I_patches.shape == (T, D)
    assert store_hy.get_query("video0").I_patches.shape == (P + T, D)

    # Chunked hubness exact equivalence regardless of chunk size + disk save/load roundtrip
    E_arr = rng.normal(size=(N_c, D)).astype(np.float16)
    ref_bank = store_sp.get_reference_query_bank(vids[:8])
    act = np.arange(10, 260, dtype=np.int64)
    hb_full = ChunkedHubnessCalibrator(k_hub=5, chunk_size=1000).compute(E_arr, ref_bank, active_row_indices=act, scale_name="sub")
    hb_chunk = ChunkedHubnessCalibrator(k_hub=5, chunk_size=37).compute(E_arr, ref_bank, active_row_indices=act, scale_name="sub")
    assert np.allclose(hb_full.hubness_z, hb_chunk.hubness_z, atol=1e-5)
    assert np.allclose(hb_full.mean_sim, hb_chunk.mean_sim, atol=1e-5)
    assert np.allclose(hb_full.std_sim, hb_chunk.std_sim, atol=1e-5)

    hb_chunk.save(tmp_path / "hub", prefix="test_sub")
    hb_loaded = CorpusHubnessStats.load(tmp_path / "hub", prefix="test_sub")
    assert np.array_equal(hb_loaded.active_row_indices, act)
    assert np.allclose(hb_loaded.hubness_z, hb_chunk.hubness_z, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. SC-VRR Pure-Retriever Math: Zero-Init, Live Step-0 Grad, Chunked Parity, Equal-Param Controls
# ---------------------------------------------------------------------------

def test_sc_vrr_math_zero_init_live_grad_chunked_parity_and_equal_params() -> None:
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    D, P, N, K = 32, 16, 220, 5

    m_full = SCVRRRetrieverTorch(embed_dim=D, rank=8, k_max=K, spec=SC_VRR_ARM_SPECS["sc_vrr_u_smi"])
    m_wres0 = SCVRRRetrieverTorch(embed_dim=D, rank=8, k_max=K, spec=SC_VRR_ARM_SPECS["equal_param_global_adapter_wres0"])
    m_setr = SCVRRRetrieverTorch(embed_dim=D, rank=8, k_max=K, spec=SC_VRR_ARM_SPECS["text_only_setr_wres0"])
    # Exact parameter parity across SC-VRR and its equal-param controls!
    assert m_full.count_parameters() == m_wres0.count_parameters() == m_setr.count_parameters()

    q = torch.randn(D)
    I = torch.randn(P, D)
    E = rng.normal(size=(N, D)).astype(np.float16)
    ref_q = rng.normal(size=(16, D)).astype(np.float32)
    act = np.arange(N, dtype=np.int64)
    hb = ChunkedHubnessCalibrator(k_hub=5, chunk_size=64).compute(E, ref_q, active_row_indices=act, scale_name="full")

    # 1. Exact identity init at step 0 (`W_up = 0`, `lambda_hub = 0`, `lambda_red = 0`)
    m_full.eval()
    with torch.no_grad():
        q_res, _, _ = m_full.compute_residual_state(q, I, None, 0)
        assert float((q_res - torch.nn.functional.normalize(q, dim=-1)).abs().max().item()) < 1e-6
        assert float(m_full.lambda_hub.item()) == 0.0
        assert float(m_full.lambda_red.item()) == 0.0

    # 2. Live non-vanishing step-0 gradients for ALL key parameters including `raw_lambda_hub` and `raw_lambda_red`!
    m_full.train()
    pool_E = torch.as_tensor(E[:20].astype(np.float32))
    pool_H = torch.as_tensor(hb.hubness_z[:20])
    teacher_seq = [([], torch.randn(20)), ([0], torch.randn(20)), ([0, 1], torch.randn(20))]
    loss = m_full.ec_muld_listwise_loss(q, I, pool_E, pool_H, teacher_seq)
    loss.backward()
    assert m_full.res_up.weight.grad is not None and float(m_full.res_up.weight.grad.abs().sum().item()) > 0.0
    assert m_full.raw_lambda_hub.grad is not None and abs(float(m_full.raw_lambda_hub.grad.item())) > 1e-4
    assert m_full.raw_lambda_red.grad is not None and abs(float(m_full.raw_lambda_red.grad.item())) > 1e-4

    # 3. Exact bit-parity between full-pool selection and chunked streaming selection (arbitrary chunk size 37)!
    with torch.no_grad():
        m_full.res_up.weight.normal_(std=0.2)
        m_full.raw_lambda_hub.fill_(0.5)
        m_full.raw_lambda_red.fill_(0.4)
    m_full.eval()
    all_E_t = torch.as_tensor(E.astype(np.float32))
    all_H_t = torch.as_tensor(hb.hubness_z)
    out_pool = m_full.select_from_pool(q, I, all_E_t, all_H_t, pool_global_rows=act.tolist(), k=K)
    out_chunk = m_full.chunked_full_corpus_select(q, I, E, hb, k=K, chunk_size=37)
    assert out_pool.selected_global_rows == out_chunk.selected_global_rows

    # 4. Same-pool zero-param baselines match chunked full-corpus baseline suite
    zp = SamePoolBaselineSuite.chunked_full_corpus_qb_norm_and_orig(q, E, hb, k=K, pool_m=64, chunk_size=37)
    orig_direct = SamePoolBaselineSuite.select_orig_topk_from_pool(q, all_E_t, pool_global_rows=act.tolist(), k=K)
    qb_direct = SamePoolBaselineSuite.select_qb_norm_from_pool(
        q, all_E_t, torch.as_tensor(hb.mean_sim), torch.as_tensor(hb.std_sim), pool_global_rows=act.tolist(), k=K
    )
    assert zp["orig_xclip_topk"] == orig_direct
    assert zp["qb_norm_hubness"] == qb_direct
    assert len(set(zp["qb_norm_mmr"])) == K


# ---------------------------------------------------------------------------
# 3. Nested Expansion-Competition Pool Builder & Source-Leakage Exclusion
# ---------------------------------------------------------------------------

def test_nested_expansion_competition_pool_builder_invariants() -> None:
    rng = np.random.default_rng(19)
    N, D, P = 300, 24, 12
    E = rng.normal(size=(N, D)).astype(np.float16)
    full_rows = np.arange(N, dtype=np.int64)
    nested = build_nested_compliant_scale_rows(full_rows, chain_seed=42, tier_sizes=(("10k", 60), ("100k", 150)))
    assert set(nested["10k"].tolist()).issubset(set(nested["100k"].tolist()))
    assert set(nested["100k"].tolist()).issubset(set(nested["full_isolated"].tolist()))

    ref_q = rng.normal(size=(10, D)).astype(np.float32)
    hb_full = ChunkedHubnessCalibrator(k_hub=5, chunk_size=64).compute(E, ref_q, active_row_indices=nested["full_isolated"], scale_name="full_isolated")

    store = XCLIPMultiAspectFeatureStore(
        q_array=rng.normal(size=(2, D)).astype(np.float16),
        I_array=rng.normal(size=(2, P, D)).astype(np.float16),
        video_ids=["video1", "video2"],
        video_to_source={"video1": "src_query_1", "video2": "src_query_2"},
    )
    q1 = store.get_query("video1")
    # Deliberately mark rows 0..9 as belonging to the query's own source -> MUST be excluded!
    clip_srcs = ["src_query_1" if i < 10 else f"donor_src_{i}" for i in range(N)]
    pb = ExpansionCompetitionPoolBuilder(m_small=12, m_large=20, m_patch=10, max_pool_size=36, chunk_size=43)
    pool = pb.build_pool_for_query(
        q1,
        E,
        small_active_rows=nested["10k"],
        large_hubness=hb_full,
        caption_lookup_fn=lambda r: f"caption {r}",
        clip_source_lookup_fn=lambda r: clip_srcs[r],
    )
    assert len(pool.global_rows) == len(set(pool.global_rows))
    assert all(clip_srcs[r] != "src_query_1" for r in pool.global_rows)
    assert pool.n_small_incumbents > 0
    assert pool.n_expansion_newcomers > 0


# ---------------------------------------------------------------------------
# 4. U-SMI vs Fixed U-IDF Separation, Gate 0R, Gate 1b & End-to-End Unified Pipeline
# ---------------------------------------------------------------------------

def test_usmi_cache_separation_gate0r_gate1b_and_unified_did_pipeline(tmp_path: Path) -> None:
    lock = load_unified_protocol_lock()
    assert lock["primary_method"]["generator_side_gate_default"] is False

    tok = _TinySPTokenizer()
    llama = _tiny_llama(num_layers=2)
    refs_all = {
        f"video{i}": [f"a camel walks on sand {i}", f"man rides camel {i}"] if i % 2 == 0 else [f"a man plays volleyball {i}", f"beach volleyball match {i}"]
        for i in range(10)
    }
    idf = TrainingCorpusIDF.fit_from_training_references(refs_all, [f"video{i}" for i in range(6)])
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    scorer = USMIGenerationUtilityScorer(llama, tok, idf, builder, lambda_intrusion=1.5, cache_dir=tmp_path / "usmi_c")

    vis_map = {f"video{i}": torch.randn(1, 4, 64) for i in range(10)}
    u_res = scorer.score_utility("video0", vis_map["video0"], ["a robotic arm in laboratory"], refs_all["video0"])
    assert u_res["cache_schema_version"] == "u_smi_cache_v1"
    assert u_res["cache_compat_salt"] == SC_VRR_U_SMI_CACHE_SALT
    assert u_res["h_risk"] >= 0.0
    assert abs(u_res["u_smi"] - (u_res["u_idf"] - 1.5 * u_res["h_risk"])) < 1e-6

    # Gate 0R discrimination test
    g0r_items = [
        {
            "video_id": f"video{i}",
            "references": refs_all[f"video{i}"],
            "candidate_sets": [
                {"captions": [f"candidate {c} for video {i}"], "xclip_mean_score": 0.4 - 0.02 * c, "cider_5beam": 65.0 + c}
                for c in range(4)
            ],
        }
        for i in range(6, 9)
    ]
    g0r = run_gate0r_proxy_discrimination(
        video_items=g0r_items,
        scorer=scorer,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_and_cider_fn=lambda v, c, r: 70.0,
        output_dir=tmp_path / "g0r",
    )
    assert (tmp_path / "g0r" / "GATE0R_PROXY_DISCRIMINATION_RECEIPT.json").exists()
    assert set(g0r["mean_within_video_spearman"].keys()) == {"u_nll", "u_idf", "u_smi", "xclip"}

    # Full unified train + same-pool baselines + nested DiD pipeline + Gate 1b probe!
    rng = np.random.default_rng(123)
    D, P, N_c = 24, 8, 120
    E = rng.normal(size=(N_c, D)).astype(np.float16)
    caps_all = [f"a camel walks on sand clip {i}" if i % 2 == 0 else f"volleyball player jumps clip {i}" for i in range(N_c)]
    srcs_all = [f"donor_{i}" for i in range(N_c)]
    vids = [f"video{i}" for i in range(10)]
    store = XCLIPMultiAspectFeatureStore(
        q_array=rng.normal(size=(10, D)).astype(np.float16),
        I_array=rng.normal(size=(10, P, D)).astype(np.float16),
        video_ids=vids,
        video_to_source={v: f"src_{v}" for v in vids},
    )
    train_qs = [store.get_query(f"video{i}") for i in range(4)]
    dev_qs = [store.get_query(f"video{i}") for i in range(6, 10)]
    nested = build_nested_compliant_scale_rows(np.arange(N_c, dtype=np.int64), chain_seed=7, tier_sizes=(("10k", 40),))

    # Gate 1b probe
    hb_full = ChunkedHubnessCalibrator(k_hub=4, chunk_size=50).compute(
        E, store.get_reference_query_bank([q.video_id for q in train_qs]), active_row_indices=nested["full_isolated"], scale_name="full_isolated"
    )
    g1b = run_gate1b_patch_residual_probe(
        dev_queries=dev_qs,
        references_by_vid=refs_all,
        E_source=E,
        hubness_stats=hb_full,
        caption_lookup_fn=lambda r: caps_all[r],
        output_dir=tmp_path / "g1b",
        pool_m=24,
        chunk_size=50,
    )
    assert (tmp_path / "g1b" / "GATE1B_PATCH_RESIDUAL_PROBE_RECEIPT.json").exists()
    assert g1b["mean_ref_content_recall_union"] >= g1b["mean_ref_content_recall_global_q_topM"] - 1e-9

    # Unified train + eval + 4-pillar DiD
    def _mock_gen(vid: str, caps: list[str], refs: list[str]) -> tuple[str, float]:
        score = 68.0 + sum(1.0 for c in caps if "camel" in c)
        return caps[0] if caps else "a video", score

    rec = run_unified_sc_vrr_train_and_eval(
        train_queries=train_qs,
        dev_queries=dev_qs,
        references_by_vid=refs_all,
        E_source=E,
        nested_scale_rows=nested,
        caption_lookup_fn=lambda r: caps_all[r],
        clip_source_lookup_fn=lambda r: srcs_all[r],
        utility_scorer=scorer,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_and_cider_fn=_mock_gen,
        output_dir=tmp_path / "unified_run",
        small_scale_key="10k",
        large_scale_key="full_isolated",
        k_values=(3,),
        rank=8,
        epochs=2,
        pool_m_small=6,
        pool_m_large=10,
        pool_m_patch=4,
        max_pool_size=14,
        n_step_scored_cands=4,
        chunk_size=50,
        n_boot=200,
    )
    assert rec["pure_retriever_default"] is True
    assert "sc_vrr_u_smi" in rec["four_pillar_scaling_did_analysis"]
    assert "equal_param_global_adapter_wres0" in rec["four_pillar_scaling_did_analysis"]
    assert "qb_norm_hubness" in rec["four_pillar_scaling_did_analysis"]
    assert "did_scaling_contribution_vs_orig" in rec["four_pillar_scaling_did_analysis"]["sc_vrr_u_smi"]


# ---------------------------------------------------------------------------
# 5. Strictly Optional Supplements (`IA-VBG`, `Uniform-Ret-Bias`, `RLOO-Lite`) & CLI Smoke
# ---------------------------------------------------------------------------

def test_optional_ia_vbg_uniform_control_rloo_lite_and_cli_opt_in() -> None:
    # 1. Optional IA-VBG (~162 params) + 1-param control on real LlamaForCausalLM
    llama = _tiny_llama(num_layers=3)
    tok = _TinySPTokenizer()
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    vis = torch.randn(1, 6, 64)
    built = builder.build(vis, ["a camel walks on sand", "a robotic arm in lab"])

    ia_32 = IntrinsicAttentionVisualGateTorch(num_llama_layers=32)
    unif_32 = UniformRetBiasControlTorch(num_llama_layers=32)
    assert ia_32.count_parameters() < 200
    assert unif_32.count_parameters() == 1

    ia = IntrinsicAttentionVisualGateTorch(num_llama_layers=3)
    vm, vp = ia.extract_intrinsic_visual_attention(llama, built.prompt_embeds, built.visual_span, probe_layers=2)
    feats = torch.stack([vm, vp, torch.zeros_like(vm), torch.ones_like(vm) * 0.5, torch.ones_like(vm), torch.zeros_like(vm)], dim=-1)
    ia.eval()
    with torch.no_grad():
        b0, sc0 = ia(feats, built.retrieved_token_mask)
        assert float(b0.abs().max().item()) == 0.0
        attn = torch.ones((1, built.prompt_len), dtype=torch.long)
        l_base = llama(inputs_embeds=built.prompt_embeds, attention_mask=attn, use_cache=False).logits
        with ia.apply_to_llama(llama, b0, sc0, prompt_len=built.prompt_len, ret_end=built.ret_end) as ctx0:
            l_z = llama(inputs_embeds=built.prompt_embeds, attention_mask=attn, use_cache=False).logits
        assert float((l_base - l_z).abs().max().item()) == 0.0
        assert ctx0._short_circuited_zero_calls > 0

    # 2. Optional RLOO-Lite 2-sample step on SC-VRR sequential policy
    torch.manual_seed(55)
    model = SCVRRRetrieverTorch(embed_dim=16, rank=4, k_max=3)
    cal = RLOOLiteCalibrator(model, lr=1e-2, tau=0.2, seed=55)
    q = torch.randn(16)
    I = torch.randn(6, 16)
    pE = torch.randn(12, 16)
    pH = torch.randn(12)
    step_out = cal.step_video(q_global=q, I_patches=I, pool_embs=pE, pool_hubness_z=pH, reward_fn=lambda sl: float(sum(sl)), k=3)
    assert len(step_out["pi1"]) == 3 and len(step_out["pi2"]) == 3
    if not step_out["skipped_tie"]:
        assert step_out["grad_norm"] > 0.0

    # 3. CLI smoke test + mandatory opt-in guard for optional extensions
    cli = PKG_ROOT / "scripts" / "uarcap_sc_vrr_cli.py"
    out_p = json.loads(subprocess.check_output([sys.executable, str(cli), "verify-protocol"], text=True))
    assert out_p["status"] == "OK"
    assert out_p["protocol_revision"] == SC_VRR_PROTOCOL_REVISION

    # Without --enable-optional-extension, optional-ia-vbg-check MUST refuse!
    res_fail = subprocess.run([sys.executable, str(cli), "optional-ia-vbg-check"], capture_output=True, text=True)
    assert res_fail.returncode != 0
    out_opt = json.loads(
        subprocess.check_output([sys.executable, str(cli), "optional-ia-vbg-check", "--enable-optional-extension"], text=True)
    )
    assert out_opt["status"] == "OPTIONAL_IA_VBG_READY"
    assert out_opt["ia_vbg_trainable_params"] < 200
    assert out_opt["uniform_ret_bias_control_params"] == 1


# ---------------------------------------------------------------------------
# 6. End-to-End Server-Bundle CLI Wiring (`gate1b-patch-residual-probe`) + Real Vicuna U-SMI
# ---------------------------------------------------------------------------

def test_cli_gate1b_real_server_bundle_wiring_and_real_vicuna_usmi(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    D, P, N_e = 16, 6, 40
    vids = [f"video{i}" for i in range(8)]
    q_p = tmp_path / "q.npy"
    I_p = tmp_path / "I.npy"
    E_p = tmp_path / "E.npy"
    np.save(q_p, rng.normal(size=(8, D)).astype(np.float16))
    np.save(I_p, rng.normal(size=(8, P, D)).astype(np.float16))
    np.save(E_p, rng.normal(size=(N_e, D)).astype(np.float16))

    ids_p = tmp_path / "ids_1683.txt"
    ids_p.write_text("\n".join(vids) + "\n", encoding="utf-8")

    manifest_p = tmp_path / "SOURCE_SPLIT_MANIFEST.json"
    manifest_p.write_text(
        json.dumps(
            {
                "splits_videos": {"train_512": vids[:4]},
                "video_to_cluster": {v: f"CLUSTER::YT::src_{i}" for i, v in enumerate(vids)},
            }
        ),
        encoding="utf-8",
    )

    refs_p = tmp_path / "references.json"
    refs_p.write_text(
        json.dumps({v: [f"a camel walks on sand {v}", f"desert camel clip {v}"] for v in vids}),
        encoding="utf-8",
    )

    cids = [f"donor_{i}.0" for i in range(N_e)]
    brief_p = tmp_path / "videoufo_brief_ids.txt"
    brief_p.write_text("\n".join(cids) + "\n", encoding="utf-8")

    csv_p = tmp_path / "VideoUFO.csv"
    csv_lines = ["ID,Brief Caption"] + [f"{cid},a camel walking across desert sand clip {i}" for i, cid in enumerate(cids)]
    csv_p.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    iso_p = tmp_path / "MEDIA_ISOLATION_RECEIPT.json"
    iso_p.write_text(
        json.dumps({"verdict": "ISOLATION_PASS", "excluded_clip_ids": [cids[0]], "excluded_source_ids": []}),
        encoding="utf-8",
    )

    cfg_p = tmp_path / "server_config.json"
    cfg_p.write_text(
        json.dumps(
            {
                "features": {
                    "ids_train_split1683_path": str(ids_p),
                    "q_train_split1683_path": str(q_p),
                    "I_train_split1683_path": str(I_p),
                    "E_videoufo_path": str(E_p),
                    "source_split_manifest_path": str(manifest_p),
                    "references_json_path": str(refs_p),
                    "videoufo_brief_ids_path": str(brief_p),
                    "videoufo_csv_path": str(csv_p),
                }
            }
        ),
        encoding="utf-8",
    )

    cli = PKG_ROOT / "scripts" / "uarcap_sc_vrr_cli.py"
    out_dir = tmp_path / "g1b_cli_out"
    res = subprocess.check_output(
        [
            sys.executable,
            str(cli),
            "gate1b-patch-residual-probe",
            "--server-config",
            str(cfg_p),
            "--isolation-receipt",
            str(iso_p),
            "--output-dir",
            str(out_dir),
            "--n-dev-videos",
            "4",
            "--pool-size",
            "10",
            "--chunk-size",
            "16",
            "--device",
            "cpu",
        ],
        text=True,
    )
    rec = json.loads(res)
    assert rec["n_dev_videos"] == 4
    assert (out_dir / "GATE1B_PATCH_RESIDUAL_PROBE_RECEIPT.json").exists()

    # CUDA device without --authorize-gpu MUST refuse!
    res_unauth = subprocess.run(
        [
            sys.executable,
            str(cli),
            "gate1b-patch-residual-probe",
            "--server-config",
            str(cfg_p),
            "--isolation-receipt",
            str(iso_p),
            "--output-dir",
            str(out_dir),
            "--device",
            "cuda:0",
        ],
        capture_output=True,
        text=True,
    )
    assert res_unauth.returncode != 0

    # Real Vicuna LlamaTokenizer U-SMI smoke test when V5_VICUNA_TOKENIZER_DIR is configured
    tok_dir = os.environ.get("V5_VICUNA_TOKENIZER_DIR")
    if tok_dir and Path(tok_dir).exists():
        from transformers import LlamaTokenizer

        real_tok = LlamaTokenizer.from_pretrained(tok_dir, local_files_only=True)
        real_tok.pad_token = real_tok.eos_token
        real_tok.padding_side = "right"
        cfg_real = LlamaConfig(
            vocab_size=int(len(real_tok)),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=256,
        )
        tiny_real_vocab_llama = LlamaForCausalLM(cfg_real).eval()
        refs_r = {"video0": ["a camel walks on sand", "people play beach volleyball"]}
        idf_r = TrainingCorpusIDF.fit_from_training_references(refs_r, ["video0"])
        b_r = EVCapPromptBuilder(real_tok, tiny_real_vocab_llama.model.embed_tokens)
        sc_r = USMIGenerationUtilityScorer(
            tiny_real_vocab_llama, real_tok, idf_r, b_r, lambda_intrusion=1.5, cache_dir=tmp_path / "real_usmi_c"
        )
        out_r = sc_r.score_utility(
            "video0",
            torch.randn(1, 4, 32),
            ["A robotic arm is controlled in a laboratory.", "Two women play volleyball on a beach..."],
            refs_r["video0"],
        )
        assert out_r["cache_schema_version"] == "u_smi_cache_v1"
        assert np.isfinite(out_r["u_smi"]) and out_r["h_risk"] >= 0.0
