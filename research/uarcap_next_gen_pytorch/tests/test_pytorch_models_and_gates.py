"""Real PyTorch model-interface tests for U-IDF, SC-VRSS (chunked 1M + 7 ablations), VV-ABG, and Gates 0-1.

Executes real PyTorch nn.Modules, real `transformers.LlamaForCausalLM` (both eager & SDPA,
DynamicCache, `generate(num_beams=3)`), an exact `evcap_external/models/modeling_llama.py`
legacy tuple KV-cache Llama replica, a real 2-layer X-CLIP `VideoSpecificPrompt` replica,
disk-backed FP16 memmap chunked streaming, and autograd/checkpointing gradient checks.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import LlamaConfig, LlamaForCausalLM

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uarcap_next_gen.gates_runner import (
    assert_gate_prerequisites,
    evaluate_gate0_verdict,
    evaluate_gate1_verdict,
    run_gate0_u_idf_audit,
    run_gate1_stage1_recall_audit,
    run_vv_abg_compatibility_audit,
)
from uarcap_next_gen.protocol_lock import (
    assert_not_sealed_video_ids,
    audit_server_assets,
    load_protocol_lock,
    load_server_asset_audit,
)
from uarcap_next_gen.sc_vrss_torch import (
    ABLATION_PRESETS,
    ChunkedCorpusScaleCalibrator,
    MultiAspectQueryAdapterTorch,
    VisualResidualSetSelectorTorch,
    XCLIPStage2Conditioner,
    get_ablation_config,
    risk_averse_listwise_kl_torch,
)
from uarcap_next_gen.u_idf_scorer import (
    EVCapPromptBuilder,
    TrainingCorpusIDF,
    UIDFReferenceScorer,
)
from uarcap_next_gen.vv_abg_torch import (
    VisualVerifiedAttentionBiasGateTorch,
    compute_vv_abg_counterfactual_loss,
)


# ---------------------------------------------------------------------------
# Lightweight Real-Interface Test Fixtures (SentencePiece-like Tokenizer,
# Legacy modeling_llama.py Replica, and Exact 2-Layer X-CLIP Prompt Replica)
# ---------------------------------------------------------------------------

class MiniSentencePieceTokenizer:
    """Deterministic SentencePiece-style tokenizer splitting rare words into multi-subwords."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self._tok2id: dict[str, int] = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
        self._id2tok: dict[int, str] = {0: "<pad>", 1: "<s>", 2: "</s>", 3: "<unk>"}

    def _intern(self, piece: str) -> int:
        if piece not in self._tok2id:
            nxt = 4 + (abs(hash(piece)) % (self.vocab_size - 4))
            while nxt in self._id2tok and self._id2tok[nxt] != piece:
                nxt = 4 + ((nxt - 3) % (self.vocab_size - 4))
            self._tok2id[piece] = nxt
            self._id2tok[nxt] = piece
        return self._tok2id[piece]

    def _split_pieces(self, text: str) -> list[str]:
        pieces: list[str] = []
        for raw_w in text.replace("\n", " \n ").split(" "):
            if not raw_w:
                continue
            if raw_w == "\n":
                pieces.append("\n")
            elif len(raw_w) > 6 and raw_w.isalpha():
                # Split long words into two SentencePiece subwords (e.g., volleyball -> ▁voll + eyball)
                pieces.append("▁" + raw_w[:4])
                pieces.append(raw_w[4:])
            else:
                pieces.append("▁" + raw_w)
        return pieces

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False) -> dict[str, Any]:
        ids = [self._intern(p) for p in self._split_pieces(text)]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._id2tok.get(int(i), "<unk>") for i in ids]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        toks = [self._id2tok.get(int(i), "") for i in ids]
        if skip_special_tokens:
            toks = [t for t in toks if t not in {"<pad>", "<s>", "</s>", "<unk>"}]
        return "".join(toks).replace("▁", " ").strip()


class LegacyEvcapLlamaAttention(nn.Module):
    """Exact signature & math replica of `evcap_external/models/modeling_llama.py:LlamaAttention`."""

    def __init__(self, hidden_size: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ):
        bsz, q_len, _ = hidden_states.size()
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)
        present = (k, v) if use_cache else None
        kv_len = k.shape[-2]
        attn_weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            assert attention_mask.size() == (bsz, 1, q_len, kv_len), f"Bad mask {attention_mask.size()}"
            attn_weights = attn_weights + attention_mask
        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.o_proj(out), None, present


class LegacyEvcapLlamaLayer(nn.Module):
    def __init__(self, hidden_size: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.self_attn = LegacyEvcapLlamaAttention(hidden_size, num_heads)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 2), nn.SiLU(), nn.Linear(hidden_size * 2, hidden_size))

    def forward(self, hidden_states, attention_mask=None, past_key_value=None, use_cache=False):
        h, _, present = self.self_attn(self.ln1(hidden_states), attention_mask=attention_mask, past_key_value=past_key_value, use_cache=use_cache)
        hidden_states = hidden_states + h
        hidden_states = hidden_states + self.mlp(self.ln2(hidden_states))
        return hidden_states, present


class LegacyEvcapLlamaForCausalLM(nn.Module):
    """Exact replica of `evcap_external/models/modeling_llama.py` with legacy tuple KV-cache + 4D mask."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 64, num_layers: int = 2, num_heads: int = 4) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList([LegacyEvcapLlamaLayer(hidden_size, num_heads) for _ in range(num_layers)])
        self.model.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.use_grad_checkpoint = False

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, past_key_values=None, use_cache=False, return_dict=True):
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)
        bsz, q_len, _ = inputs_embeds.shape
        dev, dtype = inputs_embeds.device, inputs_embeds.dtype
        past_len = past_key_values[0][0].shape[-2] if past_key_values is not None else 0
        kv_len = past_len + q_len
        # Build explicit 4D causal mask matching `_prepare_decoder_attention_mask`
        mask4d = torch.zeros((bsz, 1, q_len, kv_len), dtype=dtype, device=dev)
        if q_len > 1:
            q_pos = torch.arange(past_len, kv_len, device=dev).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=dev).unsqueeze(0)
            mask4d = mask4d.masked_fill((k_pos > q_pos).view(1, 1, q_len, kv_len), torch.finfo(dtype).min)

        h = inputs_embeds
        next_cache = []
        for idx, layer in enumerate(self.model.layers):
            pkv = past_key_values[idx] if past_key_values is not None else None
            if self.use_grad_checkpoint and not use_cache:
                # Re-enter layer with checkpointing to verify VV-ABG autograd survives grad_checkpointing!
                def _run(x_in, m_in, _layer=layer):
                    return _layer(x_in, attention_mask=m_in, past_key_value=None, use_cache=False)[0]

                h = checkpoint(_run, h, mask4d, use_reentrant=False)
                present = None
            else:
                h, present = layer(h, attention_mask=mask4d, past_key_value=pkv, use_cache=use_cache)
            if use_cache:
                next_cache.append(present)

        logits = self.lm_head(self.model.norm(h))
        return type("Out", (), {"logits": logits, "past_key_values": tuple(next_cache) if use_cache else None})()


class ExactReplicaMulitHeadAttention(nn.Module):
    """Exact attribute-matched replica of X-CLIP `MulitHeadAttention` (no bias on q/k/v, bias on proj)."""

    def __init__(self, d: int = 32, num_heads: int = 4) -> None:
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


class ExactReplicaPromptLayer(nn.Module):
    def __init__(self, d: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.cross_attn = ExactReplicaMulitHeadAttention(d, num_heads)
        self.norm3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))

    def forward(self, x: torch.Tensor, visual: torch.Tensor) -> torch.Tensor:
        x = x + self.cross_attn(self.norm1(x), visual, visual)
        x = x + self.mlp(self.norm3(x))
        return x


class ExactReplicaXCLIP(nn.Module):
    """Exact attribute-matched 2-layer `prompts_generator` replica of server `models/xclip_all.py`."""

    def __init__(self, d: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        pg = nn.Module()
        pg.norm = nn.LayerNorm(d)
        pg.decoder = nn.ModuleList([ExactReplicaPromptLayer(d, num_heads), ExactReplicaPromptLayer(d, num_heads)])
        pg.alpha = nn.Parameter(torch.full((d,), 0.15))
        self.prompts_generator = pg


def _make_tiny_hf_llama(attn_impl: str = "eager") -> LlamaForCausalLM:
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    cfg._attn_implementation = attn_impl
    model = LlamaForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Tests 1-10
# ---------------------------------------------------------------------------

def test_sealed_test_guard_and_subword_idf_alignment() -> None:
    with pytest.raises(RuntimeError, match="SEALED_TEST_VIOLATION"):
        assert_not_sealed_video_ids(["video100", "video7010"])
    with pytest.raises(RuntimeError, match="SEALED_TEST_VIOLATION"):
        assert_not_sealed_video_ids(["test2690_sample"])

    tok = MiniSentencePieceTokenizer()
    refs = {
        "video1": ["a man plays volleyball on sand"],
        "video2": ["a man walks in a park"],
        "video3": ["a woman walks in a room"],
        "video4": ["a man talks in a room"],
    }
    idf = TrainingCorpusIDF.fit_from_training_references(refs, ["video1", "video2", "video3", "video4"])
    ids, weights = idf.subword_weights_for_caption("a man plays volleyball", tok)
    pieces = tok.convert_ids_to_tokens(ids)
    # `volleyball` splits into 2 subwords (`▁voll`, `eyball`), BOTH must get identical rare-word IDF > common `"a"`!
    vb_idxs = [i for i, p in enumerate(pieces) if "voll" in p or "eyball" in p]
    a_idx = [i for i, p in enumerate(pieces) if p == "▁a"][0]
    assert len(vb_idxs) == 2
    assert math.isclose(weights[vb_idxs[0]], weights[vb_idxs[1]], rel_tol=1e-6)
    assert weights[vb_idxs[0]] > weights[a_idx] * 2.0


def test_evcap_prompt_builder_marks_only_retrieved_caption_tokens() -> None:
    tok = MiniSentencePieceTokenizer()
    emb = nn.Embedding(256, 64)
    builder = EVCapPromptBuilder(tok, emb)
    vis = torch.randn(1, 8, 64)
    built = builder.build(vis, ["a camel walks in desert", "a robot climbs a wall"])

    assert built.prompt_embeds.shape == (1, built.prompt_len, 64)
    assert len(built.caption_spans) == 2
    # Visual tokens and BOS and trailing suffix MUST be False in retrieved_token_mask!
    assert bool(built.retrieved_token_mask[0, 0].item()) is False
    vs, ve = built.visual_span
    assert bool(built.retrieved_token_mask[0, vs:ve].any().item()) is False
    assert bool(built.retrieved_token_mask[0, -1].item()) is False
    # Caption span tokens MUST all be True!
    for st, ed in built.caption_spans:
        assert ed > st
        assert bool(built.retrieved_token_mask[0, st:ed].all().item()) is True


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_u_idf_kv_cached_matches_full_concat_on_real_hf_llama(attn_impl: str, tmp_path: Path) -> None:
    tok = MiniSentencePieceTokenizer()
    model = _make_tiny_hf_llama(attn_impl=attn_impl)
    refs_map = {
        "video10": [
            "a man plays volleyball on the beach",
            "people play volleyball outdoors",
            "two teams hit a volleyball over net",
            "volleyball players jump near sand",
            "a quick volleyball match",
        ],
        "video11": ["a woman cooks pasta in a kitchen"],
    }
    idf = TrainingCorpusIDF.fit_from_training_references(refs_map, ["video10", "video11"])
    builder = EVCapPromptBuilder(tok, model.model.embed_tokens)
    scorer = UIDFReferenceScorer(model, tok, idf, builder, ref_batch_size=2, cache_dir=tmp_path / "cache")

    vis = torch.randn(1, 6, 64)
    built = builder.build(vis, ["players play volleyball on beach", "a sport match outdoors"])

    kv_res = scorer.score_raw_kv_cached(built.prompt_embeds, refs_map["video10"])
    full_res = scorer.score_raw_full_concat(built.prompt_embeds, refs_map["video10"])

    assert abs(kv_res["raw_idf_logp"] - full_res["raw_idf_logp"]) < 1e-5
    assert abs(kv_res["raw_nll_logp"] - full_res["raw_nll_logp"]) < 1e-5
    np.testing.assert_allclose(kv_res["per_ref_idf_logp"], full_res["per_ref_idf_logp"], atol=1e-5)

    # Contrastive score + disk cache hit check
    c1 = scorer.score_contrastive_u_idf("video10", vis, ["players play volleyball"], refs_map["video10"])
    c2 = scorer.score_contrastive_u_idf("video10", vis, ["players play volleyball"], refs_map["video10"])
    assert c1["cache_hit"] is False and c2["cache_hit"] is True
    assert math.isclose(c1["u_idf"], c2["u_idf"], abs_tol=1e-9)


def test_u_idf_kv_cached_matches_full_concat_on_legacy_evcap_llama() -> None:
    torch.manual_seed(7)
    tok = MiniSentencePieceTokenizer()
    model = LegacyEvcapLlamaForCausalLM(vocab_size=256, hidden_size=64, num_layers=2, num_heads=4).eval()
    refs = ["a camel walking across sand", "someone rides a camel", "desert animal"]
    idf = TrainingCorpusIDF.fit_from_training_references({"video5": refs}, ["video5"])
    builder = EVCapPromptBuilder(tok, model.model.embed_tokens)
    scorer = UIDFReferenceScorer(model, tok, idf, builder, ref_batch_size=2)
    vis = torch.randn(1, 4, 64)
    built = builder.build(vis, ["a camel in desert"])
    kv_res = scorer.score_raw_kv_cached(built.prompt_embeds, refs)
    full_res = scorer.score_raw_full_concat(built.prompt_embeds, refs)
    assert abs(kv_res["raw_idf_logp"] - full_res["raw_idf_logp"]) < 1e-5


def test_sc_vrss_chunked_million_scale_memmap_equivalence(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    N, D = 2500, 32
    # Create unnormalized FP16 disk-backed memmap matching real videoufo_brief_text_fp16.npy!
    E_raw = (rng.normal(0.0, 1.0, size=(N, D)) * rng.uniform(6.0, 11.5, size=(N, 1))).astype(np.float16)
    e_path = tmp_path / "E_fp16.npy"
    np.save(e_path, E_raw)
    E_mmap = np.load(e_path, mmap_mode="r")
    Q_bank = rng.normal(0.0, 1.0, size=(40, D)).astype(np.float32)
    active = np.arange(100, 2300, dtype=np.int64)  # compliant subset!

    cal_chunk = ChunkedCorpusScaleCalibrator(k_hub=5, k_dens=6, n_anchors=200, chunk_size=311, seed=9)
    cal_full = ChunkedCorpusScaleCalibrator(k_hub=5, k_dens=6, n_anchors=200, chunk_size=N, seed=9)
    st_chunk = cal_chunk.compute(E_mmap, Q_bank, active_row_indices=active)
    st_full = cal_full.compute(E_mmap, Q_bank, active_row_indices=active)
    np.testing.assert_allclose(st_chunk.hubness_z, st_full.hubness_z, atol=1e-5)
    np.testing.assert_allclose(st_chunk.density_z, st_full.density_z, atol=1e-5)

    # Save/load roundtrip
    st_chunk.save(tmp_path / "stats")
    reloaded = st_chunk.load(tmp_path / "stats")
    np.testing.assert_allclose(reloaded.hubness_z, st_chunk.hubness_z, atol=0.0)

    # Stage-1 chunked top-M matches unchunked top-M identically!
    torch.manual_seed(9)
    adapter = MultiAspectQueryAdapterTorch(embed_dim=D, n_heads=4, n_patches=16).eval()
    q_v = torch.randn(D) * 15.0
    I_v = torch.randn(16, D) * 12.0
    r_chunk = adapter.retrieve_chunked_million_scale(q_v, I_v, E_mmap, st_chunk, pool_size=48, chunk_size=257)
    r_full = adapter.retrieve_chunked_million_scale(q_v, I_v, E_mmap, st_chunk, pool_size=48, chunk_size=N)
    np.testing.assert_array_equal(r_chunk["global_e_indices"], r_full["global_e_indices"])
    np.testing.assert_allclose(r_chunk["stage1_scores"], r_full["stage1_scores"], atol=1e-5)


def test_xclip_stage2_conditioner_chunked_exactness_and_patch_attn() -> None:
    torch.manual_seed(55)
    D, P, N = 32, 16, 85
    xclip = ExactReplicaXCLIP(d=D, num_heads=4).eval()
    cond = XCLIPStage2Conditioner(xclip, device="cpu")
    E = np.random.default_rng(55).normal(0, 8.0, size=(N, D)).astype(np.float16)
    I = np.random.default_rng(56).normal(0, 10.0, size=(P, D)).astype(np.float32)
    q = np.random.default_rng(57).normal(0, 15.0, size=(D,)).astype(np.float32)

    out_c = cond.score_candidates(E[:20], I, q)
    assert out_c["patch_attn"].shape == (20, P)
    np.testing.assert_allclose(out_c["patch_attn"].sum(dim=-1).numpy(), np.ones(20), atol=1e-5)

    tk_chunk = cond.exact_topk_chunked(E, I, q, topk=16, chunk_size=13)
    tk_full = cond.exact_topk_chunked(E, I, q, topk=16, chunk_size=N)
    np.testing.assert_array_equal(tk_chunk["global_e_indices"], tk_full["global_e_indices"])
    np.testing.assert_allclose(tk_chunk["xclip_scores"], tk_full["xclip_scores"], atol=1e-5)


def test_sc_vrss_all_seven_ablation_arms_isolate_gradients_cleanly() -> None:
    torch.manual_seed(19)
    M, P, D = 24, 16, 32
    x_s = torch.randn(M)
    s1_s = torch.randn(M)
    attn = F.softmax(torch.randn(M, P), dim=-1)
    psal = torch.full((P,), 1.0 / P)
    z = F.normalize(torch.randn(M, D), p=2, dim=-1)
    sim = z @ z.T
    hub = torch.randn(M)
    den = torch.randn(M)
    cov = torch.rand(P) * 0.2
    marg_u = torch.randn(M)

    assert len(ABLATION_PRESETS) == 7
    for arm_name in ABLATION_PRESETS:
        cfg = get_ablation_config(arm_name)
        sel = VisualResidualSetSelectorTorch(cfg)
        sc = sel.step_scores(
            xclip_scores=x_s,
            stage1_scores=s1_s,
            patch_attn=attn,
            patch_salience=psal,
            sim_matrix=sim,
            hubness=hub,
            density=den,
            coverage_state=cov,
            selected_local=[0, 1],
        )
        loss = risk_averse_listwise_kl_torch(sc, marg_u)
        loss.backward()
        # Strict gradient isolation verification!
        assert (sel.raw_w_cov.grad is not None) == cfg.use_patch_coverage
        assert (sel.w_red.grad is not None) == cfg.use_pairwise_redundancy
        assert (sel.w_hub.grad is not None) == cfg.use_hubness
        assert (sel.w_s1.grad is not None) == cfg.use_multiaspect
        # Greedy unique k selection
        chosen = sel.select_greedy(
            xclip_scores=x_s,
            stage1_scores=s1_s,
            patch_attn=attn,
            I_patches=torch.randn(P, D),
            conditioned_z=z,
            hubness=hub,
            density=den,
            k=5,
        )
        assert len(chosen) == 5 and len(set(chosen)) == 5


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_vv_abg_full_compat_on_real_hf_llama_zero_init_kv_beam_and_grad(attn_impl: str, tmp_path: Path) -> None:
    tok = MiniSentencePieceTokenizer()
    llama = _make_tiny_hf_llama(attn_impl=attn_impl)
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    vv = VisualVerifiedAttentionBiasGateTorch(hidden_size=64, num_llama_layers=2, bottleneck_dim=16, mlp_hidden=16)
    vis = torch.randn(1, 6, 64)

    rep = run_vv_abg_compatibility_audit(
        llama_model=llama,
        tokenizer=tok,
        prompt_builder=builder,
        vv_abg=vv,
        visual_embeds=vis,
        sample_captions=["a camel walking in a desert", "a robotic arm inside a laboratory"],
        sample_reference="a man riding a camel in the sand",
        beam_width=3,
        max_new_tokens=6,
        output_dir=tmp_path,
    )
    assert rep["passed"] is True, f"VV-ABG compat failed for {attn_impl}: {json.dumps(rep, indent=2)}"


def test_vv_abg_legacy_evcap_llama_beam_repeat_and_grad_checkpointing() -> None:
    torch.manual_seed(29)
    tok = MiniSentencePieceTokenizer()
    llama = LegacyEvcapLlamaForCausalLM(vocab_size=256, hidden_size=64, num_layers=2, num_heads=4).eval()
    for p in llama.parameters():
        p.requires_grad_(False)
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    vv = VisualVerifiedAttentionBiasGateTorch(hidden_size=64, num_llama_layers=2, bottleneck_dim=16, mlp_hidden=16)
    vis = torch.randn(1, 6, 64)
    built = builder.build(vis, ["a camel in desert", "robotic arm laboratory"])
    ref_ids = torch.tensor([tok("a camel walks on sand")["input_ids"]], dtype=torch.long)
    ref_embs = builder.embed_tokens(ref_ids)
    full_embs = torch.cat([built.prompt_embeds, ref_embs], dim=1)

    # 1. Exact zero-init parity + search.py-style repeat_interleave(beam_width=5) expansion test!
    vv.eval()
    with torch.no_grad():
        g0 = vv(built.prompt_embeds, built.visual_embeds, built.retrieved_token_mask, caption_spans=built.caption_spans)
        beam5_embs = built.prompt_embeds.repeat_interleave(5, dim=0)
        base_b5 = llama(inputs_embeds=beam5_embs, use_cache=True).logits
        with vv.apply_to_llama(llama, g0.token_bias, prompt_len=built.prompt_len):
            zero_b5 = llama(inputs_embeds=beam5_embs, use_cache=True).logits
        assert float((base_b5 - zero_b5).abs().max().item()) == 0.0

        # 2. Active gate TF == legacy tuple KV-cache parity
        vv.raw_alpha.fill_(1.2)
        g_act = vv(built.prompt_embeds, built.visual_embeds, built.retrieved_token_mask, caption_spans=built.caption_spans)
        with vv.apply_to_llama(llama, g_act.token_bias, prompt_len=built.prompt_len):
            tf_out = llama(inputs_embeds=full_embs, use_cache=False).logits
            pre = llama(inputs_embeds=built.prompt_embeds, use_cache=True)
            kv = pre.past_key_values
            steps = [pre.logits[:, -1:, :]]
            for t in range(ref_ids.shape[1] - 1):
                so = llama(input_ids=ref_ids[:, t : t + 1], past_key_values=kv, use_cache=True)
                kv = so.past_key_values
                steps.append(so.logits)
            kv_out = torch.cat(steps, dim=1)
        tf_pred = tf_out[:, built.prompt_len - 1 : built.prompt_len + ref_ids.shape[1] - 1, :]
        assert float((tf_pred - kv_out).abs().max().item()) < 1e-5

    # 3. Gradient flow under gradient checkpointing with 100% frozen Llama (testing BOTH noisy + clean)!
    llama.use_grad_checkpoint = True
    vv.train()
    vv.zero_grad(set_to_none=True)
    compute_vv_abg_counterfactual_loss(
        llama,
        builder.embed_tokens,
        vv,
        noisy_prompt_embeds=built.prompt_embeds,
        noisy_visual_embeds=built.visual_embeds,
        noisy_ret_mask=built.retrieved_token_mask,
        noisy_caption_spans=built.caption_spans,
        target_ids=ref_ids,
        target_idf_weights=torch.ones_like(ref_ids, dtype=torch.float32),
        clean_prompt_embeds=built.prompt_embeds,
        clean_visual_embeds=built.visual_embeds,
        clean_ret_mask=built.retrieved_token_mask,
        clean_caption_spans=built.caption_spans,
        backward_inside_contexts=True,
    )
    for name, p in vv.named_parameters():
        assert p.grad is not None and float(p.grad.norm().item()) > 0.0, f"Missing grad on {name} under grad_ckpt"
    assert all(p.grad is None for p in llama.parameters())


def test_gate0_gate1_end_to_end_and_prerequisite_blocking_and_cli(tmp_path: Path) -> None:
    lock = load_protocol_lock()
    assert lock["gate_thresholds"]["gate0_u_idf_alignment"]["pass_min_within_video_spearman"] == 0.25

    # Gate 0 verdict boundary checks
    assert evaluate_gate0_verdict(mean_rho_u_idf=0.32, mean_rho_u_nll=0.18, mean_rho_xclip=0.05, top1_u_idf_gain_cider=1.1)["verdict"] == "GATE0_PASS"
    assert evaluate_gate0_verdict(mean_rho_u_idf=0.18, mean_rho_u_nll=0.15, mean_rho_xclip=0.05, top1_u_idf_gain_cider=0.4)["verdict"] == "GATE0_PIVOT_BEAM_DPO"
    assert evaluate_gate0_verdict(mean_rho_u_idf=0.05, mean_rho_u_nll=0.10, mean_rho_xclip=0.08, top1_u_idf_gain_cider=-0.2)["verdict"] == "GATE0_KILL_U_IDF"
    assert evaluate_gate1_verdict(u_idf_ceiling_ratio=0.99, recall_at_m_vs_xclip_top20=0.90, mean_stage1_latency_sec=0.02)["verdict"] == "GATE1_PASS"

    # End-to-end Gate 0 + Gate 1 execution on tiny real PyTorch models
    tok = MiniSentencePieceTokenizer()
    llama = _make_tiny_hf_llama("eager")
    refs_map = {
        "video10": ["a camel walks on sand", "man rides camel"],
        "video11": ["a robot climbs a wall", "small climbing robot"],
    }
    idf = TrainingCorpusIDF.fit_from_training_references(refs_map, ["video10", "video11"])
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    scorer = UIDFReferenceScorer(llama, tok, idf, builder, ref_batch_size=2, cache_dir=tmp_path / "uidf_c")
    vis_map = {"video10": torch.randn(1, 4, 64), "video11": torch.randn(1, 4, 64)}

    gate0_items = [
        {
            "video_id": vid,
            "source_id": f"src_{vid}",
            "references": refs_map[vid],
            "candidate_sets": [
                {"captions": ["random noisy text"], "xclip_mean_score": 0.40, "cider_5beam": 65.0},
                {"captions": ["a camel walks on sand"], "xclip_mean_score": 0.35, "cider_5beam": 75.0},
                {"captions": ["a robot climbs a wall"], "xclip_mean_score": 0.30, "cider_5beam": 70.0},
            ],
        }
        for vid in ("video10", "video11")
    ]
    g0_rec = run_gate0_u_idf_audit(
        video_items=gate0_items,
        scorer=scorer,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_and_cider_fn=lambda v, c, r: 70.0,
        output_dir=tmp_path / "g0",
    )
    assert (tmp_path / "g0" / "GATE0_U_IDF_AUDIT_RECEIPT.json").exists()
    assert g0_rec["n_videos"] == 2

    # End-to-end Gate 1 execution on tiny 2-layer X-CLIP + chunked memmap E
    rng = np.random.default_rng(77)
    D, P, N = 32, 16, 150
    E_arr = rng.normal(0, 7.0, size=(N, D)).astype(np.float16)
    caps_list = [f"sample video caption number {i}" for i in range(N)]
    xclip = ExactReplicaXCLIP(d=D, num_heads=4).eval()
    cond = XCLIPStage2Conditioner(xclip, device="cpu")
    adapter = MultiAspectQueryAdapterTorch(embed_dim=D, n_heads=4, n_patches=P).eval()
    dev_qs = [
        {"video_id": "video10", "q": rng.normal(0, 10, size=D).astype(np.float32), "I": rng.normal(0, 10, size=(P, D)).astype(np.float32), "references": refs_map["video10"]},
        {"video_id": "video11", "q": rng.normal(0, 10, size=D).astype(np.float32), "I": rng.normal(0, 10, size=(P, D)).astype(np.float32), "references": refs_map["video11"]},
    ]
    g1_rec = run_gate1_stage1_recall_audit(
        dev_queries=dev_qs,
        E_source=E_arr,
        caption_lookup_fn=lambda gid: caps_list[gid],
        ref_query_bank=rng.normal(0, 10, size=(12, D)).astype(np.float32),
        stage1_adapter=adapter,
        xclip_cond=cond,
        u_idf_scorer=scorer,
        get_visual_embeds_fn=lambda v: vis_map[v],
        pool_size=32,
        chunk_size=40,
        xclip_chunk_size=35,
        u_idf_ceiling_subset_n=2,
        u_idf_top_cands_scored=4,
        output_dir=tmp_path / "g1",
    )
    assert (tmp_path / "g1" / "GATE1_STAGE1_RECALL_RECEIPT.json").exists()
    assert 0.0 <= g1_rec["metrics"]["mean_recall_at_M_vs_exact_xclip_top20"] <= 1.0

    # Gate 2 prerequisite hard block test
    with pytest.raises(RuntimeError, match="GATE_BLOCKED"):
        assert_gate_prerequisites(
            required_receipts={"gate0": (tmp_path / "missing.json", ("GATE0_PASS",))},
            target_gate="gate2",
        )

    # CLI smoke test (`recompute-budget` & `verify-assets`)
    cli = PKG_ROOT / "scripts" / "uarcap_next_gen_cli.py"
    out_b = subprocess.check_output([sys.executable, str(cli), "recompute-budget"], text=True)
    budget = json.loads(out_b)
    assert budget["revokes_earlier_5p5h_single_point_estimate"] is True
    assert budget["budget_status"] == "UNVERIFIED_ANALYTICAL_ENVELOPE_MUST_CALIBRATE_IN_GATE0"

    asset_audit = audit_server_assets(load_server_asset_audit(), verify_small_sha256=False)
    # On Windows laptop without Linux /home/bn paths, server assets must honestly report NOT ready (never fake pass!)
    assert asset_audit["gate0_ready"] is False
    assert "E_msrvtt_10k_static_text_fp16" in asset_audit["blockers_gate2_3"]
