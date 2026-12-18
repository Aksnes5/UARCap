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

from uarcap_sc_vrr.beam5_cache import (
    BEAM5_GEN_CACHE_SCHEMA,
    Beam5CacheIdentity,
    PersistentBeam5GenerationCache,
)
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
    RESEARCH_ROOT,
    SC_VRR_PROTOCOL_REVISION,
    SC_VRR_U_SMI_CACHE_SALT,
    V5_CACHE_COMPAT_SALT,
    ensure_v5_validity_src_on_path,
    load_unified_protocol_lock,
    read_json,
)
from uarcap_sc_vrr.sc_vrr_model import (
    SC_VRR_ARM_SPECS,
    SCVRRRetrieverTorch,
    SamePoolBaselineSuite,
    UNIFIED_ALL_ARMS,
)
from uarcap_sc_vrr.usmi_distill import (
    USMIGenerationUtilityScorer,
    run_gate0r_proxy_discrimination,
    run_gate1b_patch_residual_probe,
    run_unified_sc_vrr_train_and_eval,
    validate_gate0r_cohort_integrity,
)
from uarcap_sc_vrr.xclip_features import (
    ChunkedHubnessCalibrator,
    CorpusHubnessStats,
    XCLIPMultiAspectFeatureStore,
)

ensure_v5_validity_src_on_path()
from uarcap_next_gen.cohort_builder import verify_media_isolation_and_e_row_mapping  # noqa: E402
from uarcap_next_gen.gpu_ledger import PersistentGPUBudgetLedger, create_gate_authorization_payload  # noqa: E402
from uarcap_next_gen.sc_vrss_torch import XCLIPStage2Conditioner  # noqa: E402
from uarcap_next_gen.server_loaders import safe_torch_load  # noqa: E402
from uarcap_next_gen.u_idf_scorer import EVCapPromptBuilder, TrainingCorpusIDF  # noqa: E402


class _MiniMulitHeadAttention(nn.Module):
    def __init__(self, d: int = 24, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.proj = nn.Linear(d, d, bias=True)

    def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        B, N, D = q_in.shape
        M = k_in.shape[1]
        Q = self.q_proj(q_in).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.k_proj(k_in).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.v_proj(v_in).reshape(B, M, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = torch.softmax((Q @ K.transpose(-2, -1)) * self.scale, dim=-1)
        ctx = (attn @ V).transpose(1, 2).reshape(B, N, D)
        return self.proj(ctx)


class _MiniPromptLayer(nn.Module):
    def __init__(self, d: int = 24, num_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.cross_attn = _MiniMulitHeadAttention(d, num_heads)
        self.norm3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))

    def forward(self, x: torch.Tensor, visual: torch.Tensor) -> torch.Tensor:
        x = x + self.cross_attn(self.norm1(x), visual, visual)
        x = x + self.mlp(self.norm3(x))
        return x


class _MiniExactXCLIP(nn.Module):
    """Exact 2-layer VideoSpecificPrompt structure matching server X-CLIP `prompts_generator`."""

    def __init__(self, d: int = 24, num_heads: int = 4) -> None:
        super().__init__()
        pg = nn.Module()
        pg.norm = nn.LayerNorm(d)
        pg.decoder = nn.ModuleList([_MiniPromptLayer(d, num_heads), _MiniPromptLayer(d, num_heads)])
        pg.alpha = nn.Parameter(torch.full((d,), 0.15))
        self.prompts_generator = pg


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
        generate_and_cider_fn=lambda v, c, r: ("a predicted caption", 70.0),
        output_dir=tmp_path / "g0r",
        enforce_min_sources=3,
    )
    assert (tmp_path / "g0r" / "GATE0R_PROXY_DISCRIMINATION_RECEIPT.json").exists()
    assert (tmp_path / "g0r" / "GATE0R_PER_SLATE_RESULTS.jsonl").exists()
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

    # Unified train + eval + 4-pillar DiD across ALL 8 arms (including REAL v5_sc_vrss_fixed!)
    torch.manual_seed(11)
    xclip_cond = XCLIPStage2Conditioner(_MiniExactXCLIP(d=D, num_heads=4), device="cpu")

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
        xclip_cond=xclip_cond,
        small_scale_key="10k",
        large_scale_key="full_isolated",
        k_values=(3,),
        rank=8,
        epochs=2,
        pool_m_small=6,
        pool_m_large=10,
        pool_m_patch=4,
        max_pool_size=14,
        eval_pool_size=24,
        n_step_scored_cands=4,
        chunk_size=50,
        n_boot=200,
    )
    assert rec["pure_retriever_default"] is True
    assert set(rec["arms_evaluated"]) == set(UNIFIED_ALL_ARMS)
    assert "v5_sc_vrss_fixed" in rec["four_pillar_scaling_did_analysis"]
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


# ---------------------------------------------------------------------------
# 7. Full 8-Arm End-to-End Training, Checkpoint Save/Resume, Multi-k Eval & Real V5 SC-VRSS Fidelity
# ---------------------------------------------------------------------------

def test_full_8_arm_e2e_training_checkpoint_resume_eval_and_v5_sc_vrss_real_fidelity(tmp_path: Path) -> None:
    lock = load_unified_protocol_lock()
    locked_arms = list(lock["same_pool_equal_compute_baselines"])
    assert locked_arms == list(UNIFIED_ALL_ARMS)
    assert len(UNIFIED_ALL_ARMS) == 8
    assert "v5_sc_vrss_fixed" in SC_VRR_ARM_SPECS

    # Verify CLI verify-protocol reports 8/8 arms supported and full default --arms
    cli = PKG_ROOT / "scripts" / "uarcap_sc_vrr_cli.py"
    vp = json.loads(subprocess.check_output([sys.executable, str(cli), "verify-protocol"], text=True))
    assert vp["all_required_arms_supported"] is True
    assert vp["cli_default_arms"] == locked_arms
    assert "v5_sc_vrss_fixed" in vp["learned_supported_in_code"]

    # Approximation guard: SCVRRRetrieverTorch MUST refuse to instantiate v5_sc_vrss_fixed!
    with pytest.raises(ValueError, match="v5_sc_vrss_fixed"):
        SCVRRRetrieverTorch(embed_dim=24, rank=8, spec=SC_VRR_ARM_SPECS["v5_sc_vrss_fixed"])

    rng = np.random.default_rng(2026)
    D, P, N_c = 24, 8, 96
    E = rng.normal(size=(N_c, D)).astype(np.float16)
    caps_all = [
        f"camel walking in sunny desert clip {i}" if i % 3 == 0 else f"beach volleyball match clip {i}"
        for i in range(N_c)
    ]
    srcs_all = [f"donor_{i}" for i in range(N_c)]
    vids = [f"video{i}" for i in range(10)]
    refs_all = {
        v: [f"a camel walks on sand {v}", f"desert camel scene {v}"]
        if idx % 2 == 0
        else [f"players play beach volleyball {v}", f"volleyball match {v}"]
        for idx, v in enumerate(vids)
    }
    store = XCLIPMultiAspectFeatureStore(
        q_array=rng.normal(size=(10, D)).astype(np.float16),
        I_array=rng.normal(size=(10, P, D)).astype(np.float16),
        video_ids=vids,
        video_to_source={v: f"src_{v}" for v in vids},
    )
    train_qs = [store.get_query(f"video{i}") for i in range(4)]
    dev_qs = [store.get_query(f"video{i}") for i in range(6, 10)]
    nested = build_nested_compliant_scale_rows(np.arange(N_c, dtype=np.int64), chain_seed=19, tier_sizes=(("10k", 36),))

    tok = _TinySPTokenizer()
    llama = _tiny_llama(num_layers=2)
    idf = TrainingCorpusIDF.fit_from_training_references(refs_all, [q.video_id for q in train_qs])
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    scorer = USMIGenerationUtilityScorer(llama, tok, idf, builder, lambda_intrusion=1.5, cache_dir=tmp_path / "usmi_8arm")
    vis_map = {v: torch.randn(1, 4, 64) for v in vids}

    # Missing xclip_cond with v5_sc_vrss_fixed MUST raise immediately (no silent skip or empty stub!)
    with pytest.raises(ValueError, match="MISSING_XCLIP_STAGE2_CONDITIONER"):
        run_unified_sc_vrr_train_and_eval(
            train_queries=train_qs,
            dev_queries=dev_qs,
            references_by_vid=refs_all,
            E_source=E,
            nested_scale_rows=nested,
            caption_lookup_fn=lambda r: caps_all[r],
            clip_source_lookup_fn=lambda r: srcs_all[r],
            utility_scorer=scorer,
            get_visual_embeds_fn=lambda v: vis_map[v],
            generate_and_cider_fn=lambda v, c, r: ("cap", 70.0),
            output_dir=tmp_path / "should_fail",
            xclip_cond=None,
            arms=UNIFIED_ALL_ARMS,
        )

    torch.manual_seed(99)
    xclip_cond = XCLIPStage2Conditioner(_MiniExactXCLIP(d=D, num_heads=4), device="cpu")
    auth = create_gate_authorization_payload(
        authorized_gate="sc_vrr_unified_shootout",
        max_wall_seconds=600.0,
        max_beam5_decodes=500,
        max_u_idf_passes=500,
        max_backward_steps=0,
        max_retriever_backward_steps=40,  # Exact: 5 learned arms * 4 train videos * 2 epochs = 40
    )
    ledger = PersistentGPUBudgetLedger.from_authorization(tmp_path / "ledger_8arm.json", auth)
    b5_ident = Beam5CacheIdentity(
        evcap_checkpoint_sha256="ckpt_sha_a",
        evcap_model_file_sha256="model_sha_a",
        vicuna_tokenizer_sha256="tok_sha_a",
        model_dtype="torch.float32",
        prompt_template_sha256=builder.template_sha256,
        official_ptb_verified=True,
        idf_df_sha256="df_sha_a",
        idf_corpus_ids_sha256="cid_sha_a",
        idf_n_corpus_videos=4,
    )
    shared_b5 = PersistentBeam5GenerationCache(tmp_path / "shared_b5", b5_ident)

    gen_calls = {"n": 0}

    def _deterministic_gen(vid: str, caps: list[str], refs: list[str]) -> tuple[str, float]:
        gen_calls["n"] += 1
        base = 65.0 + 1.5 * sum(1 for c in caps if "camel" in c) + 0.1 * len(caps)
        return f"pred for {vid} ({len(caps)}): {caps[0]}", base

    out_dir = tmp_path / "unified_8arm_run"
    rec1 = run_unified_sc_vrr_train_and_eval(
        train_queries=train_qs,
        dev_queries=dev_qs,
        references_by_vid=refs_all,
        E_source=E,
        nested_scale_rows=nested,
        caption_lookup_fn=lambda r: caps_all[r],
        clip_source_lookup_fn=lambda r: srcs_all[r],
        utility_scorer=scorer,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_and_cider_fn=_deterministic_gen,
        output_dir=out_dir,
        xclip_cond=xclip_cond,
        beam5_cache=shared_b5,
        small_scale_key="10k",
        large_scale_key="full_isolated",
        k_values=(2, 3),
        arms=UNIFIED_ALL_ARMS,
        rank=8,
        epochs=2,
        pool_m_small=6,
        pool_m_large=10,
        pool_m_patch=4,
        max_pool_size=14,
        eval_pool_size=24,
        n_step_scored_cands=5,
        chunk_size=32,
        n_boot=200,
        ledger=ledger,
    )

    # Verify ALL 8 arms trained, evaluated across BOTH k=2,3 and BOTH 10k/full_isolated, and bootstrapped!
    assert rec1["arms_evaluated"] == list(UNIFIED_ALL_ARMS)
    assert rec1["k_values"] == [2, 3]
    assert set(rec1["arm_summaries"].keys()) == set(UNIFIED_ALL_ARMS)
    assert set(rec1["summary_cider_means"].keys()) == set(UNIFIED_ALL_ARMS)
    for arm in UNIFIED_ALL_ARMS:
        assert set(rec1["summary_cider_means"][arm].keys()) == {"10k_k2", "10k_k3", "full_isolated_k2", "full_isolated_k3"}
        assert arm in rec1["four_pillar_scaling_did_analysis_by_k"]["k2"]
        assert arm in rec1["four_pillar_scaling_did_analysis_by_k"]["k3"]
    assert "sc_vrr_u_smi_minus_v5_sc_vrss_fixed" in rec1["head_to_head_vs_sc_vrr_u_smi_by_k"]["k2"]
    assert "sc_vrr_u_smi_minus_v5_sc_vrss_fixed" in rec1["head_to_head_vs_sc_vrr_u_smi_by_k"]["k3"]

    # Verify REAL v5_sc_vrss_fixed checkpoint & weights (MultiAspectQueryAdapterTorch + VisualResidualSetSelectorTorch)
    v5_ckpt_p = out_dir / "checkpoints" / "v5_sc_vrss_fixed.pt"
    assert v5_ckpt_p.exists()
    v5_ckpt = safe_torch_load(v5_ckpt_p, map_location="cpu")
    assert v5_ckpt["model_type"] == "sc_vrss"
    assert v5_ckpt["ablation_cfg"]["arm_name"] == "sc_vrss_full"
    assert "stage1_state_dict" in v5_ckpt and "selector_state_dict" in v5_ckpt
    assert rec1["arm_summaries"]["v5_sc_vrss_fixed"]["teacher_signal"] == "steps_u_idf_validity_fixed_no_hrisk"
    assert len(rec1["arm_summaries"]["v5_sc_vrss_fixed"]["loss_history"]) == 2
    assert all(np.isfinite(x) for x in rec1["arm_summaries"]["v5_sc_vrss_fixed"]["loss_history"])

    # Verify ledger tracked physical decodes, U-SMI passes, ZERO LLM backward steps,
    # and EXACT separated lightweight retriever backward steps (5 learned arms * 4 train * 2 epochs = 40)!
    snap = rec1["budget_ledger_snapshot"]
    assert snap["counts"]["physical_beam5_decodes"] == gen_calls["n"] > 0
    assert snap["counts"]["physical_u_idf_passes"] > 0
    assert snap["counts"]["physical_backward_steps"] == 0
    assert snap["counts"]["physical_llm_backward_steps"] == 0
    assert snap["timings_sec"]["cumulative_llm_backward_gpu_sec"] == 0.0
    assert snap["counts"]["physical_retriever_backward_steps"] == 40
    assert snap["timings_sec"]["cumulative_retriever_backward_gpu_sec"] > 0.0
    assert snap["retriever_backward_by_arm"] == {
        "equal_param_global_adapter_wres0": 8,
        "text_only_setr_wres0": 8,
        "v5_sc_vrss_fixed": 8,
        "sc_vrr_u_idf": 8,
        "sc_vrr_u_smi": 8,
    }

    # Verify exact checkpoint & eval cache RESUME: zero new physical decodes or U-SMI passes!
    def _forbid_gen(vid: str, caps: list[str], refs: list[str]) -> tuple[str, float]:
        raise AssertionError("Resume MUST reuse checkpoints & caches without running new 5-beam decodes!")

    ledger_resume = PersistentGPUBudgetLedger.from_authorization(tmp_path / "ledger_8arm.json", auth)
    rec2 = run_unified_sc_vrr_train_and_eval(
        train_queries=train_qs,
        dev_queries=dev_qs,
        references_by_vid=refs_all,
        E_source=E,
        nested_scale_rows=nested,
        caption_lookup_fn=lambda r: caps_all[r],
        clip_source_lookup_fn=lambda r: srcs_all[r],
        utility_scorer=scorer,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_and_cider_fn=_forbid_gen,
        output_dir=out_dir,
        xclip_cond=xclip_cond,
        beam5_cache=shared_b5,
        small_scale_key="10k",
        large_scale_key="full_isolated",
        k_values=(2, 3),
        arms=UNIFIED_ALL_ARMS,
        rank=8,
        epochs=2,
        pool_m_small=6,
        pool_m_large=10,
        pool_m_patch=4,
        max_pool_size=14,
        eval_pool_size=24,
        n_step_scored_cands=5,
        chunk_size=32,
        n_boot=200,
        ledger=ledger_resume,
    )
    assert rec2["summary_cider_means"] == rec1["summary_cider_means"]
    assert rec2["measured_telemetry"]["physical_beam5_decodes"] == 0
    assert rec2["measured_telemetry"]["physical_u_smi_passes"] == 0


# ---------------------------------------------------------------------------
# 8. Strict 7-Axis Persistent Gate 0R 5-Beam Cache, Prewarm Parity, 64-Source Guard & Server Config Audit
# ---------------------------------------------------------------------------

def test_gate0r_persistent_beam5_cache_strict_7axis_isolation_and_64source_guard(tmp_path: Path) -> None:
    # A. Exact 0.0 numerical parity of prewarm_empty_baseline vs fresh non-prewarmed U-SMI
    tok = _TinySPTokenizer()
    llama = _tiny_llama(num_layers=2)
    refs = ["a camel walks on desert sand", "man rides camel on sand"]
    idf = TrainingCorpusIDF.fit_from_training_references({"video0": refs}, ["video0"])
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    vis0 = torch.randn(1, 4, 64)
    cands_list = [
        ["a robotic arm in laboratory", "two players play volleyball"],
        ["two players play volleyball", "a robotic arm in laboratory"],
        ["a camel walks on sand"],
    ]

    sc_cold = USMIGenerationUtilityScorer(llama, tok, idf, builder, lambda_intrusion=1.5, cache_dir=tmp_path / "cold")
    sc_warm = USMIGenerationUtilityScorer(llama, tok, idf, builder, lambda_intrusion=1.5, cache_dir=tmp_path / "warm")
    assert sc_warm.prewarm_empty_baseline("video0", vis0, refs, [c for sl in cands_list for c in sl]) is True
    assert sc_warm.prewarm_empty_baseline("video0", vis0, refs, [c for sl in cands_list for c in sl]) is False
    for sl in cands_list:
        r_c = sc_cold.score_utility("video0", vis0, sl, refs)
        r_w = sc_warm.score_utility("video0", vis0, sl, refs)
        assert abs(r_c["u_idf"] - r_w["u_idf"]) < 1e-6
        assert abs(r_c["u_nll"] - r_w["u_nll"]) < 1e-6
        assert abs(r_c["h_risk"] - r_w["h_risk"]) < 1e-6
        assert abs(r_c["u_smi"] - r_w["u_smi"]) < 1e-6

    # B. Persistent Gate 0R 5-beam cache: cross-run reuse + STRICT 7-axis incompatible rejection!
    base_ident = Beam5CacheIdentity(
        evcap_checkpoint_sha256="evcap_ckpt_v1",
        evcap_model_file_sha256="evcap_code_v1",
        vicuna_tokenizer_sha256="vicuna_tok_v1",
        model_dtype="torch.float16",
        prompt_template_sha256=builder.template_sha256,
        beam_width=5,
        max_len=32,
        decode_seed=42,
        autocast_enabled=True,
        official_ptb_verified=True,
        idf_df_sha256="train512_df_v1",
        idf_corpus_ids_sha256="train512_ids_v1",
        idf_n_corpus_videos=709,
    )
    shared_dir = tmp_path / "shared_beam5"
    cache_g0r = PersistentBeam5GenerationCache(shared_dir, base_ident)
    g0r_items = [
        {
            "video_id": "video0",
            "source_id": "src_0",
            "references": refs,
            "candidate_sets": [
                {"captions": cands_list[0], "xclip_mean_score": 0.42},
                {"captions": cands_list[1], "xclip_mean_score": 0.40},
                {"captions": cands_list[2], "xclip_mean_score": 0.35},
            ],
        }
    ]
    call_cnt = {"n": 0}

    def _gen_once(vid: str, caps: list[str], rfs: list[str]) -> tuple[str, float]:
        call_cnt["n"] += 1
        return f"decoded: {caps[0]}", 71.25 + 0.5 * call_cnt["n"]

    r1 = run_gate0r_proxy_discrimination(
        video_items=g0r_items,
        scorer=sc_warm,
        get_visual_embeds_fn=lambda v: vis0,
        generate_and_cider_fn=_gen_once,
        output_dir=tmp_path / "g0r_run1",
        beam5_cache=cache_g0r,
        enforce_min_sources=1,
    )
    assert call_cnt["n"] == 3
    assert r1["beam5_cache_stats"]["misses"] == 3
    assert r1["beam5_cache_stats"]["hits"] == 0

    # Cross-run / cross-stage exact reuse with identical 7-axis identity -> 100% cache hit!
    cache_reuse = PersistentBeam5GenerationCache(shared_dir, base_ident)
    r2 = run_gate0r_proxy_discrimination(
        video_items=g0r_items,
        scorer=sc_warm,
        get_visual_embeds_fn=lambda v: vis0,
        generate_and_cider_fn=lambda v, c, r: (_ for _ in ()).throw(AssertionError("Must hit persistent 5-beam cache!")),
        output_dir=tmp_path / "g0r_run2",
        beam5_cache=cache_reuse,
        enforce_min_sources=1,
    )
    assert r2["beam5_cache_stats"]["hits"] == 3
    assert r2["beam5_cache_stats"]["misses"] == 0
    assert r2["top1_cider_means"] == r1["top1_cider_means"]

    # Exact candidate order check: [A, B] vs [B, A] MUST have distinct keys and distinct cached predictions!
    hit_ab = cache_reuse.get("video0", cands_list[0], refs, require_prediction=True)
    hit_ba = cache_reuse.get("video0", cands_list[1], refs, require_prediction=True)
    assert hit_ab is not None and hit_ba is not None
    assert hit_ab["cache_key"] != hit_ba["cache_key"]
    assert hit_ab["prediction"] != hit_ba["prediction"]
    # Unseen candidate combination -> MISS
    assert cache_reuse.get("video0", ["a completely unseen caption"], refs) is None
    # Changed reference captions -> MISS
    assert cache_reuse.get("video0", cands_list[0], ["different reference caption"]) is None

    # Mutating ANY identity axis (model, prompt, beam config, scorer protocol, salt) -> STRICT MISS!
    incompatible_variants = [
        Beam5CacheIdentity(**{**base_ident.to_dict(), "evcap_checkpoint_sha256": "different_ckpt"}),
        Beam5CacheIdentity(**{**base_ident.to_dict(), "prompt_template_sha256": "different_prompt"}),
        Beam5CacheIdentity(**{**base_ident.to_dict(), "beam_width": 3}),
        Beam5CacheIdentity(**{**base_ident.to_dict(), "decode_seed": 99}),
        Beam5CacheIdentity(**{**base_ident.to_dict(), "idf_df_sha256": "different_df"}),
        Beam5CacheIdentity(**{**base_ident.to_dict(), "official_ptb_verified": False}),
        Beam5CacheIdentity(**{**base_ident.to_dict(), "cache_compat_salt": "stale_v1_salt"}),
    ]
    for bad_ident in incompatible_variants:
        bad_cache = PersistentBeam5GenerationCache(shared_dir, bad_ident)
        assert bad_cache.get("video0", cands_list[0], refs) is None

    # C. Strict 64-independent-source & 8-distinct-set cohort integrity validation
    def _make_cohort(n_src: int, n_sets: int = 8) -> list[dict]:
        return [
            {
                "video_id": f"video{i}",
                "source_id": f"CLUSTER::YT::src_{i}",
                "references": [f"ref caption {i}"],
                "candidate_sets": [
                    {
                        "captions": [f"cap {i}_{s}_a", f"cap {i}_{s}_b"],
                        "clip_source_ids": [f"donor_{i}_{s}"],
                        "xclip_mean_score": 0.35 - 0.01 * s,
                    }
                    for s in range(n_sets)
                ],
            }
            for i in range(n_src)
        ]

    val64 = validate_gate0r_cohort_integrity(_make_cohort(64, 8), enforce_min_sources=64, required_sets_per_video=8)
    assert val64["valid"] is True and val64["n_unique_sources"] == 64

    with pytest.raises(RuntimeError, match="GATE0R_COHORT_TOO_SMALL"):
        validate_gate0r_cohort_integrity(_make_cohort(63, 8), enforce_min_sources=64, required_sets_per_video=8)

    dup_src = _make_cohort(64, 8)
    dup_src[1]["source_id"] = dup_src[0]["source_id"]
    with pytest.raises(RuntimeError, match="duplicate source_ids"):
        validate_gate0r_cohort_integrity(dup_src, enforce_min_sources=64, required_sets_per_video=8)

    dup_set = _make_cohort(64, 8)
    dup_set[0]["candidate_sets"][7]["captions"] = list(dup_set[0]["candidate_sets"][0]["captions"])
    with pytest.raises(RuntimeError, match="GATE0R_COHORT_DUPLICATE_SET"):
        validate_gate0r_cohort_integrity(dup_set, enforce_min_sources=64, required_sets_per_video=8)

    leak_donor = _make_cohort(64, 8)
    leak_donor[0]["candidate_sets"][0]["clip_source_ids"] = ["src_0"]
    with pytest.raises(RuntimeError, match="GATE0R_COHORT_DONOR_LEAK"):
        validate_gate0r_cohort_integrity(leak_donor, enforce_min_sources=64, required_sets_per_video=8)

    # D. Real server_asset_paths_from_handoff.json key resolution & S4 ISOLATION_VERIFIED verdict compat
    handoff_cfg = RESEARCH_ROOT / "uarcap_v42_frozen_pilot" / "configs" / "server_asset_paths_from_handoff.json"
    handoff_spec = read_json(handoff_cfg)
    assert "E_videoufo_ids_path" in handoff_spec["features"]
    iso_s4 = tmp_path / "receipt_s4_verified.json"
    iso_s4.write_text(json.dumps({"status": "ISOLATION_VERIFIED", "excluded_clip_ids": [], "excluded_source_ids": []}), encoding="utf-8")
    brief_p = tmp_path / "brief.txt"
    brief_p.write_text("d0.0\nd1.0\n", encoding="utf-8")
    iso_chk = verify_media_isolation_and_e_row_mapping(
        isolation_receipt_path=iso_s4,
        E_shape=(2, 16),
        videoufo_brief_ids_path=brief_p,
    )
    assert iso_chk["verified"] is True and iso_chk["n_compliant_active_rows"] == 2


def test_separated_llm_vs_retriever_backward_caps_vram_exception_and_epoch_resume(tmp_path: Path) -> None:
    """Verify strict separation of LLM vs retriever backward ledgers, VRAM caps, exception flush,
    mid-epoch atomic resume (optimizer + RNG state), RLOO-Lite accounting, and CLI issue-gpu-auth.
    """
    import torch.nn.functional as F
    from typing import Sequence
    from uarcap_next_gen.gpu_ledger import (
        PersistentGPUBudgetLedger,
        create_gate_authorization_payload,
        load_and_verify_gpu_authorization,
    )
    from uarcap_next_gen.server_loaders import safe_torch_load
    from uarcap_sc_vrr.optional_extensions import RLOOLiteCalibrator
    from uarcap_sc_vrr.sc_vrr_model import SCVRRRetrieverTorch
    from uarcap_sc_vrr.xclip_features import MultiAspectVisualQuery

    # 1. Fail-closed separation: LLM cap=100 MUST NOT authorize retriever backward (cap=0), and vice versa!
    auth_llm_only = create_gate_authorization_payload(
        authorized_gate="test_sep",
        max_wall_seconds=600.0,
        max_beam5_decodes=10,
        max_u_idf_passes=10,
        max_backward_steps=100,
        max_retriever_backward_steps=0,
        max_vram_gib=10.0,
    )
    led_llm_only = PersistentGPUBudgetLedger.from_authorization(tmp_path / "led_llm_only.json", auth_llm_only)
    with pytest.raises(RuntimeError, match="physical_retriever_backward_steps"):
        led_llm_only.reserve_retriever_backward_step(arm_name="sc_vrr_u_smi")
    assert led_llm_only.snapshot()["counts"]["physical_llm_backward_steps"] == 0

    auth_ret_only = create_gate_authorization_payload(
        authorized_gate="test_sep",
        max_wall_seconds=600.0,
        max_beam5_decodes=10,
        max_u_idf_passes=10,
        max_backward_steps=0,
        max_retriever_backward_steps=10,
        max_vram_gib=10.0,
    )
    led_ret_only = PersistentGPUBudgetLedger.from_authorization(tmp_path / "led_ret_only.json", auth_ret_only)
    with pytest.raises(RuntimeError, match="physical_llm_backward_steps"):
        led_ret_only.reserve_llm_backward_step()
    with pytest.raises(RuntimeError, match="physical_llm_backward_steps"):
        led_ret_only.reserve_backward_step()
    assert led_ret_only.snapshot()["counts"]["physical_retriever_backward_steps"] == 0

    # 2. Pre-step & post-step VRAM ceiling check + atomic exception flush
    with pytest.raises(RuntimeError, match="peak VRAM"):
        led_ret_only.reserve_retriever_backward_step(arm_name="sc_vrr_u_smi", current_vram_gib=12.5)
    disk_after_vram = read_json(tmp_path / "led_ret_only.json")
    assert disk_after_vram["peak_cuda_vram_gib"] == 12.5

    led_fail = PersistentGPUBudgetLedger.from_authorization(tmp_path / "led_fail.json", auth_ret_only)
    led_fail.reserve_retriever_backward_step(arm_name="sc_vrr_u_smi", current_vram_gib=4.0)
    led_fail.record_retriever_backward_failure("SimulatedCUDAOutOfMemory", arm_name="sc_vrr_u_smi", peak_vram_gib=8.2)
    disk_fail = read_json(tmp_path / "led_fail.json")
    assert disk_fail["counts"]["retriever_backward_failures"] == 1
    assert disk_fail["counts"]["physical_retriever_backward_steps"] == 1
    assert disk_fail["counts"]["physical_llm_backward_steps"] == 0

    # 3. RLOO-Lite retriever backward accounting: tie skips consume 0, non-tie consumes 1, cap stops cleanly!
    torch.manual_seed(7)
    rloo_model = SCVRRRetrieverTorch(embed_dim=16, rank=4, k_max=3)
    cal = RLOOLiteCalibrator(rloo_model, lr=1e-2, tau=0.2, seed=11)
    q_g = F.normalize(torch.randn(16), dim=-1)
    I_p = F.normalize(torch.randn(4, 16), dim=-1)
    pool_e = F.normalize(torch.randn(12, 16), dim=-1)
    pool_h = torch.zeros(12)
    rloo_auth = create_gate_authorization_payload(
        authorized_gate="rloo_test",
        max_wall_seconds=600.0,
        max_beam5_decodes=10,
        max_u_idf_passes=10,
        max_backward_steps=0,
        max_retriever_backward_steps=1,
    )
    rloo_led = PersistentGPUBudgetLedger.from_authorization(tmp_path / "led_rloo.json", rloo_auth)

    # Constant reward -> skipped_tie -> 0 retriever backward steps!
    res_tie = cal.step_video(
        q_global=q_g, I_patches=I_p, pool_embs=pool_e, pool_hubness_z=pool_h,
        reward_fn=lambda pi: 1.0, k=3, ledger=rloo_led,
    )
    assert res_tie["skipped_tie"] is True
    assert rloo_led.snapshot()["counts"]["physical_retriever_backward_steps"] == 0

    # Non-constant reward -> consumes exactly 1 retriever backward step, 0 LLM backward!
    call_idx = {"i": 0}
    def _varying_reward(pi: Sequence[int]) -> float:
        call_idx["i"] += 1
        return float(call_idx["i"]) * 0.5 + 0.01 * sum(pi)

    res_step = cal.step_video(
        q_global=q_g, I_patches=I_p, pool_embs=pool_e, pool_hubness_z=pool_h,
        reward_fn=_varying_reward, k=3, ledger=rloo_led,
    )
    assert res_step["skipped_tie"] is False
    snap_rloo = rloo_led.snapshot()
    assert snap_rloo["counts"]["physical_retriever_backward_steps"] == 1
    assert snap_rloo["counts"]["physical_llm_backward_steps"] == 0
    assert snap_rloo["retriever_backward_by_arm"]["rloo_lite"] == 1
    # 2nd non-tie step hits max_retriever_backward_steps=1 -> BUDGET_STOP!
    with pytest.raises(RuntimeError, match="physical_retriever_backward_steps"):
        cal.step_video(
            q_global=q_g, I_patches=I_p, pool_embs=pool_e, pool_hubness_z=pool_h,
            reward_fn=_varying_reward, k=3, ledger=rloo_led,
        )

    # 4. Mid-training epoch interruption & exact optimizer/RNG checkpoint resume in unified runner!
    rng = np.random.default_rng(777)
    D, N = 16, 40
    E = rng.standard_normal((N, D)).astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    caps_all = [f"a dog runs on grass clip {i}" for i in range(N)]
    srcs_all = [f"donor_{i}" for i in range(N)]
    nested = {"10k": np.arange(0, 20, dtype=np.int64), "full_isolated": np.arange(0, N, dtype=np.int64)}
    train_qs = [
        MultiAspectVisualQuery(
            video_id=f"video{300+i}",
            source_id=f"tr_{i}",
            q_global=F.normalize(torch.tensor(rng.standard_normal(D), dtype=torch.float32), dim=-1),
            I_patches=F.normalize(torch.tensor(rng.standard_normal((4, D)), dtype=torch.float32), dim=-1),
            feature_mode="spatial_196",
        )
        for i in range(3)
    ]
    dev_qs = [
        MultiAspectVisualQuery(
            video_id=f"video{400+i}",
            source_id=f"dv_{i}",
            q_global=F.normalize(torch.tensor(rng.standard_normal(D), dtype=torch.float32), dim=-1),
            I_patches=F.normalize(torch.tensor(rng.standard_normal((4, D)), dtype=torch.float32), dim=-1),
            feature_mode="spatial_196",
        )
        for i in range(2)
    ]
    refs_all = {q.video_id: ["a dog runs on grass", "a small dog jumps"] for q in train_qs + dev_qs}
    tok = _TinySPTokenizer()
    llama = _tiny_llama(num_layers=2)
    idf = TrainingCorpusIDF.fit_from_training_references(refs_all, [q.video_id for q in train_qs])
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    scorer = USMIGenerationUtilityScorer(llama, tok, idf, builder, cache_dir=tmp_path / "usmi_res")
    vis_map = {q.video_id: torch.randn(1, 2, 64) for q in train_qs + dev_qs}
    xclip_cond = XCLIPStage2Conditioner(_MiniExactXCLIP(d=D, num_heads=4), device="cpu")

    # Cap at 3 retriever backward steps (1 full epoch of 3 train videos for sc_vrr_u_smi, then BUDGET_STOP on epoch 2!)
    auth_cut = create_gate_authorization_payload(
        authorized_gate="sc_vrr_resume_test",
        max_wall_seconds=600.0,
        max_beam5_decodes=100,
        max_u_idf_passes=300,
        max_backward_steps=0,
        max_retriever_backward_steps=3,
    )
    led_cut = PersistentGPUBudgetLedger.from_authorization(tmp_path / "led_cut.json", auth_cut)
    out_res = tmp_path / "unified_resume_run"
    with pytest.raises(RuntimeError, match="physical_retriever_backward_steps"):
        run_unified_sc_vrr_train_and_eval(
            train_queries=train_qs,
            dev_queries=dev_qs,
            references_by_vid=refs_all,
            E_source=E,
            nested_scale_rows=nested,
            caption_lookup_fn=lambda r: caps_all[r],
            clip_source_lookup_fn=lambda r: srcs_all[r],
            utility_scorer=scorer,
            get_visual_embeds_fn=lambda v: vis_map[v],
            generate_and_cider_fn=lambda v, c, r: ("a dog runs", 70.0),
            output_dir=out_res,
            xclip_cond=xclip_cond,
            small_scale_key="10k",
            large_scale_key="full_isolated",
            k_values=(2,),
            arms=("sc_vrr_u_smi", "v5_sc_vrss_fixed"),
            rank=4,
            epochs=2,
            pool_m_small=5,
            pool_m_large=8,
            pool_m_patch=4,
            max_pool_size=12,
            eval_pool_size=16,
            n_step_scored_cands=4,
            chunk_size=16,
            n_boot=100,
            ledger=led_cut,
        )

    # Confirm in-progress epoch checkpoint saved with optimizer + RNG state!
    inprog_p = out_res / "checkpoints" / "sc_vrr_u_smi_inprogress.pt"
    assert inprog_p.exists()
    ip_obj = safe_torch_load(inprog_p, map_location="cpu")
    assert ip_obj["completed_epochs"] == 1
    assert "optimizer_state_dict" in ip_obj and "torch_rng_state" in ip_obj and "numpy_rng_state" in ip_obj
    assert read_json(tmp_path / "led_cut.json")["counts"]["physical_retriever_backward_steps"] == 3

    # Authorize remaining steps (3 left for sc_vrr_u_smi epoch 2 + 6 for v5_sc_vrss_fixed = 9 new steps!)
    auth_cont = create_gate_authorization_payload(
        authorized_gate="sc_vrr_resume_cont",
        max_wall_seconds=600.0,
        max_beam5_decodes=100,
        max_u_idf_passes=300,
        max_backward_steps=0,
        max_retriever_backward_steps=9,
    )
    led_cont = PersistentGPUBudgetLedger.from_authorization(tmp_path / "led_cont.json", auth_cont)
    rec_done = run_unified_sc_vrr_train_and_eval(
        train_queries=train_qs,
        dev_queries=dev_qs,
        references_by_vid=refs_all,
        E_source=E,
        nested_scale_rows=nested,
        caption_lookup_fn=lambda r: caps_all[r],
        clip_source_lookup_fn=lambda r: srcs_all[r],
        utility_scorer=scorer,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_and_cider_fn=lambda v, c, r: ("a dog runs", 70.0),
        output_dir=out_res,
        xclip_cond=xclip_cond,
        small_scale_key="10k",
        large_scale_key="full_isolated",
        k_values=(2,),
        arms=("sc_vrr_u_smi", "v5_sc_vrss_fixed"),
        rank=4,
        epochs=2,
        pool_m_small=5,
        pool_m_large=8,
        pool_m_patch=4,
        max_pool_size=12,
        eval_pool_size=16,
        n_step_scored_cands=4,
        chunk_size=16,
        n_boot=100,
        ledger=led_cont,
    )
    assert not inprog_p.exists()  # cleaned up after final checkpoint!
    snap_cont = rec_done["budget_ledger_snapshot"]
    # Exactly 3 resumed steps for sc_vrr_u_smi (epoch 2 ONLY!) + 6 steps for v5_sc_vrss_fixed = 9!
    assert snap_cont["counts"]["physical_llm_backward_steps"] == 0
    assert snap_cont["counts"]["physical_retriever_backward_steps"] == 9
    assert snap_cont["retriever_backward_by_arm"] == {"sc_vrr_u_smi": 3, "v5_sc_vrss_fixed": 6}

    # 5. CLI `issue-gpu-auth` writes separated caps cleanly and `load_and_verify_gpu_authorization` parses them!
    v5_cli = RESEARCH_ROOT / "uarcap_next_gen_pytorch" / "scripts" / "uarcap_next_gen_cli.py"
    auth_cli_p = tmp_path / "auth_cli_20480.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(v5_cli),
            "issue-gpu-auth",
            "--gate",
            "sc_vrr_unified_shootout",
            "--max-wall-seconds",
            "25200",
            "--max-beam5-decodes",
            "16500",
            "--max-u-idf-passes",
            "46500",
            "--max-backward-steps",
            "0",
            "--max-retriever-backward-steps",
            "20480",
            "--output-json",
            str(auth_cli_p),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    loaded_auth = load_and_verify_gpu_authorization(auth_cli_p, expected_gate="sc_vrr_unified_shootout")
    assert loaded_auth["limits"]["max_backward_steps"] == 0
    assert loaded_auth["limits"]["max_llm_backward_steps"] == 0
    assert loaded_auth["limits"]["max_retriever_backward_steps"] == 20480
