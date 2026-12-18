"""Real PyTorch model-interface & end-to-end execution-chain tests for UARCap Next-Gen (V5).

Tests cover ALL 7 engineering closure requirements:
  1. Tie-aware average-midrank Spearman correlation matching `scipy.stats.spearmanr` exactly on heavy CIDEr ties.
  2. Production `FrozenPTBCIDErScorer` import path resolution + strict `train_512`-only IDF isolation.
  3. Compliant Gate 0 candidate-set generator & strict cohort validator rejections.
  4. Gate 1 mandatory media-isolation receipt binding, E-row/CSV mapping check, and hard ban on recall-as-U-IDF PASS.
  5. Full end-to-end Gate 2 (8-arm training, `.pt` checkpoints, crash-resume, pruning, 10k-ready source bootstrap)
     and Gate 3 (zero-init probe, epoch checkpoint + crash-resume, VV-ABG counterfactual training, synergy bootstrap).
  6. Independent per-gate GPU authorization JSON + persistent crash-resumable `PersistentGPUBudgetLedger` cap enforcement.
  7. Server `torch 2.2.0 + transformers 4.46.0` exact `DynamicCache` (`to_legacy_cache`/`from_legacy_cache`) +
     `LlamaSdpaAttention(past_key_value=..., cache_position=..., attention_mask=None)` compatibility + `safe_torch_load`.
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
import scipy.stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import LlamaConfig, LlamaForCausalLM

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uarcap_next_gen.cohort_builder import (
    build_gate0_compliant_cohort,
    extract_source_isolated_splits,
    select_canonical_one_video_per_source,
    validate_gate0_cohort_strict,
    verify_media_isolation_and_e_row_mapping,
)
from uarcap_next_gen.gate2_runner import (
    REPLUGNLLQueryAdapterTorch,
    run_gate2_retriever_shootout,
    source_clustered_paired_bootstrap,
)
from uarcap_next_gen.gate3_runner import run_gate3_vv_abg_audit
from uarcap_next_gen.gates_runner import (
    assert_gate_prerequisites,
    average_ranks_1d,
    evaluate_gate0_verdict,
    evaluate_gate1_verdict,
    run_gate0_u_idf_audit,
    run_gate1_stage1_recall_audit,
    run_vv_abg_compatibility_audit,
    spearman_corr_1d,
)
from uarcap_next_gen.gpu_ledger import (
    PersistentGPUBudgetLedger,
    create_gate_authorization_payload,
    load_and_verify_gpu_authorization,
)
from uarcap_next_gen.protocol_lock import (
    assert_not_sealed_video_ids,
    atomic_write_json,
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
from uarcap_next_gen.server_loaders import (
    resolve_v42_ptb_scorer_class,
    safe_torch_load,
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
# Lightweight Real-Interface Test Fixtures:
#   1. MiniSentencePieceTokenizer
#   2. LegacyEvcapLlamaForCausalLM (`evcap_external/models/modeling_llama.py`)
#   3. Transformers446LlamaForCausalLM (`transformers 4.46.0` exact DynamicCache + SDPA API)
#   4. ExactReplicaXCLIP (`models/xclip_all.py` 2-layer `VideoSpecificPrompt`)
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


class Transformers446DynamicCache:
    """Exact API replica of server `transformers==4.46.0` `DynamicCache`."""

    def __init__(self) -> None:
        self.key_cache: list[torch.Tensor] = []
        self.value_cache: list[torch.Tensor] = []

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if len(self.key_cache) <= layer_idx:
            return 0
        return int(self.key_cache[layer_idx].shape[-2])

    def to_legacy_cache(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        return tuple((k, v) for k, v in zip(self.key_cache, self.value_cache))

    @classmethod
    def from_legacy_cache(cls, past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> "Transformers446DynamicCache":
        cache = cls()
        for l_idx, (k, v) in enumerate(past_key_values):
            cache.update(k, v, l_idx)
        return cache


class Transformers446LlamaSdpaAttention(nn.Module):
    """Exact signature replica of server `transformers==4.46.0` `LlamaSdpaAttention` (singular `past_key_value` + `cache_position`)."""

    def __init__(self, hidden_size: int = 64, num_heads: int = 4, layer_idx: int = 0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.layer_idx = layer_idx
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: Transformers446DynamicCache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ):
        bsz, q_len, _ = hidden_states.size()
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        if past_key_value is not None:
            k, v = past_key_value.update(k, v, self.layer_idx)
        is_causal = True if (attention_mask is None and q_len > 1) else False
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.o_proj(out), None, past_key_value


class Transformers446LlamaLayer(nn.Module):
    def __init__(self, hidden_size: int = 64, num_heads: int = 4, layer_idx: int = 0) -> None:
        super().__init__()
        self.self_attn = Transformers446LlamaSdpaAttention(hidden_size, num_heads, layer_idx=layer_idx)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 2), nn.SiLU(), nn.Linear(hidden_size * 2, hidden_size))

    def forward(self, hidden_states, attention_mask=None, past_key_value=None, use_cache=False, cache_position=None):
        h, _, pkv = self.self_attn(
            self.ln1(hidden_states),
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        hidden_states = hidden_states + h
        hidden_states = hidden_states + self.mlp(self.ln2(hidden_states))
        return hidden_states, pkv


class Transformers446LlamaForCausalLM(nn.Module):
    """Exact API replica of server `transformers==4.46.0` `LlamaForCausalLM` (SDPA `attention_mask=None` + `DynamicCache`)."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 64, num_layers: int = 2, num_heads: int = 4) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList([Transformers446LlamaLayer(hidden_size, num_heads, i) for i in range(num_layers)])
        self.model.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, past_key_values=None, use_cache=False, return_dict=True):
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)
        bsz, q_len, _ = inputs_embeds.shape
        dev, dtype = inputs_embeds.device, inputs_embeds.dtype
        if use_cache and past_key_values is None:
            past_key_values = Transformers446DynamicCache()
        past_len = past_key_values.get_seq_length(0) if past_key_values is not None else 0
        cache_position = torch.arange(past_len, past_len + q_len, device=dev)

        # In transformers 4.46.0 SDPA: when all tokens are unmasked & q_len==1 OR past_len==0,
        # LlamaModel passes causal_mask = None to LlamaSdpaAttention! When past_len > 0 and q_len > 1
        # (e.g. U-IDF KV-cached continuation!), LlamaModel passes explicit 4D additive causal mask.
        if past_len > 0 and q_len > 1:
            kv_len = past_len + q_len
            causal_mask = torch.zeros((bsz, 1, q_len, kv_len), dtype=dtype, device=dev)
            k_pos = torch.arange(kv_len, device=dev).unsqueeze(0)
            future = k_pos > cache_position.unsqueeze(1)
            causal_mask = causal_mask.masked_fill(future.view(1, 1, q_len, kv_len), torch.finfo(dtype).min)
        else:
            causal_mask = None

        h = inputs_embeds
        for layer in self.model.layers:
            h, past_key_values = layer(
                h,
                attention_mask=causal_mask,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
            )
        logits = self.lm_head(self.model.norm(h))
        return type("Out446", (), {"logits": logits, "past_key_values": past_key_values if use_cache else None})()

    @torch.no_grad()
    def generate(self, *, inputs_embeds, attention_mask=None, num_beams=3, max_new_tokens=6, **kwargs):
        """Deterministic beam-expanded greedy/beam decode simulating server transformers 4.46 `generate()`."""
        dev = inputs_embeds.device
        # Expand batch to num_beams to exercise VV-ABG batch-repeat logic exactly like HF beam search!
        beam_embs = inputs_embeds.repeat_interleave(int(num_beams), dim=0)
        pre = self.forward(inputs_embeds=beam_embs, use_cache=True)
        kv = pre.past_key_values
        next_tok = torch.argmax(pre.logits[:, -1, :], dim=-1, keepdim=True)  # [num_beams, 1]
        gen = [next_tok]
        for _ in range(int(max_new_tokens) - 1):
            so = self.forward(input_ids=next_tok, past_key_values=kv, use_cache=True)
            kv = so.past_key_values
            next_tok = torch.argmax(so.logits[:, -1, :], dim=-1, keepdim=True)
            gen.append(next_tok)
        return torch.cat(gen, dim=1)[:1, :]


class ExactReplicaMulitHeadAttention(nn.Module):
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


def _write_passed_isolation_fixture(
    tmp_path: Path,
    n_rows: int,
    *,
    excluded_clips: list[str] | None = None,
    excluded_sources: list[str] | None = None,
) -> tuple[Path, Path, list[str]]:
    clip_ids = [f"donorSrc{i:04d}.01" for i in range(n_rows)]
    ids_p = tmp_path / "videoufo_brief_ids.txt"
    ids_p.write_text("\n".join(clip_ids) + "\n", encoding="utf-8")
    iso_p = tmp_path / "MEDIA_ISOLATION_RECEIPT.json"
    atomic_write_json(
        iso_p,
        {
            "schema_version": "uarcap_media_isolation_receipt_v1",
            "verdict": "DATA_ISOLATION_PASS",
            "excluded_clip_ids": list(excluded_clips or []),
            "excluded_source_ids": list(excluded_sources or []),
        },
    )
    return iso_p, ids_p, clip_ids


# ---------------------------------------------------------------------------
# Requirement 1: Tie-Aware Average-Midrank Spearman Regression Tests
# ---------------------------------------------------------------------------

def test_spearman_average_midrank_ties_matches_scipy_exactly() -> None:
    cases = [
        # 6 of 8 identical CIDEr scores (very common when discrete beam-5 captions match across slates!)
        ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9], [70.0, 70.0, 70.0, 70.0, 70.0, 70.0, 75.0, 80.0]),
        # 7 of 8 identical CIDEr scores
        ([0.15, 0.22, 0.31, 0.44, 0.52, 0.61, 0.72, 0.95], [68.4, 68.4, 68.4, 68.4, 68.4, 68.4, 68.4, 82.5]),
        # Heavy ties in BOTH x and y
        ([0.2, 0.2, 0.2, 0.5, 0.5, 0.9, 0.9, 0.9], [70.0, 70.0, 75.0, 75.0, 75.0, 80.0, 80.0, 80.0]),
        # Negative correlation under ties
        ([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.1], [65.0, 65.0, 65.0, 65.0, 65.0, 65.0, 78.0, 84.0]),
    ]
    for x, y in cases:
        ours = spearman_corr_1d(x, y)
        ref = float(scipy.stats.spearmanr(x, y).statistic)
        assert math.isclose(ours, ref, abs_tol=1e-12), f"Mismatch {ours} vs scipy {ref}"

    # All-8 tied degenerate case -> finite 0.0 (never NaN!)
    assert spearman_corr_1d([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [72.0] * 8) == 0.0

    # Permutation invariance among tied y entries (fails with naive argsort(argsort(y))!)
    x_perm = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.8, 0.9]
    y_tied = [70.0, 70.0, 70.0, 70.0, 70.0, 70.0, 75.0, 80.0]
    r_asc = spearman_corr_1d([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9], y_tied)
    r_desc = spearman_corr_1d(x_perm, y_tied)
    assert math.isclose(r_asc, r_desc, abs_tol=1e-12)
    np.testing.assert_allclose(average_ranks_1d(y_tied), scipy.stats.rankdata(y_tied, method="average"))


# ---------------------------------------------------------------------------
# Requirement 2: Production PTB Scorer Import Path & Strict train_512 IDF
# ---------------------------------------------------------------------------

def test_v42_ptb_scorer_import_path_and_strict_train512_idf_isolation() -> None:
    FrozenPTBCIDErScorer = resolve_v42_ptb_scorer_class()
    assert FrozenPTBCIDErScorer.__name__ == "FrozenPTBCIDErScorer"

    # Test both production `splits_videos` AND legacy `splits.<name>.videos` manifest schemas
    manifest = {
        "splits_videos": {"train_512": ["video1", "video2"]},
        "video_to_cluster": {
            "video1": "src_A",
            "video2": "src_B",
            "video3": "src_A",  # SAME source as video1 -> MUST NOT enter heldout_dev!
            "video4": "src_C",
            "video5": "src_D",
        },
    }
    sp = extract_source_isolated_splits(manifest, ["video1", "video2", "video3", "video4", "video5"])
    assert sp["train_512_vids"] == ["video1", "video2"]
    assert sp["heldout_dev_vids"] == ["video4", "video5"]
    assert "video3" not in sp["heldout_dev_vids"]

    # Fitting IDF strictly on train_512 excludes heldout_dev-only rare tokens
    refs = {
        "video1": ["a man walks on sand"],
        "video2": ["a woman cooks pasta"],
        "video4": ["a platypus plays saxophone"],
    }
    idf = TrainingCorpusIDF.fit_from_training_references(refs, sp["train_512_vids"])
    assert "platypus" not in idf.word_idf
    assert "sand" in idf.word_idf

    # Sealed test IDs rejected
    with pytest.raises(RuntimeError, match="SEALED_TEST_VIOLATION"):
        extract_source_isolated_splits(manifest, ["video1", "video7010"])


# ---------------------------------------------------------------------------
# Requirement 3: Gate 0 Compliant Cohort Generator & Strict Validator
# ---------------------------------------------------------------------------

def test_gate0_compliant_cohort_builder_and_strict_validator_rejections(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    D, P, N = 32, 16, 120
    E_arr = rng.normal(0, 7.0, size=(N, D)).astype(np.float16)
    iso_p, ids_p, clip_ids = _write_passed_isolation_fixture(tmp_path, N)
    caps = [f"unique caption content item {i}" for i in range(N)]

    iso_res = verify_media_isolation_and_e_row_mapping(
        isolation_receipt_path=iso_p,
        E_shape=E_arr.shape,
        videoufo_brief_ids_path=ids_p,
    )
    xclip = ExactReplicaXCLIP(d=D, num_heads=4).eval()
    cond = XCLIPStage2Conditioner(xclip, device="cpu")
    adapter = MultiAspectQueryAdapterTorch(embed_dim=D, n_heads=4, n_patches=P).eval()

    selected = [("video10", "qSrc10"), ("video11", "qSrc11"), ("video12", "qSrc12")]
    q_by_vid = {v: rng.normal(0, 10, size=D).astype(np.float32) for v, _ in selected}
    I_by_vid = {v: rng.normal(0, 10, size=(P, D)).astype(np.float32) for v, _ in selected}
    refs_by_vid = {v: [f"a camel in video {v}", f"desert clip {v}"] for v, _ in selected}
    ref_bank = np.stack(list(q_by_vid.values()), axis=0)

    cohort = build_gate0_compliant_cohort(
        selected_vid_sources=selected,
        q_by_vid=q_by_vid,
        I_by_vid=I_by_vid,
        refs_by_vid=refs_by_vid,
        E_source=E_arr,
        clip_ids_all=clip_ids,
        caption_lookup_fn=lambda gid: caps[gid],
        compliant_active_rows=iso_res["compliant_active_rows"],
        ref_query_bank=ref_bank,
        xclip_cond=cond,
        stage1_adapter=adapter,
        k=5,
        pool_size=48,
        chunk_size=40,
        provenance_meta={"test": True},
        output_json_path=tmp_path / "gate0_cohort.json",
    )
    assert cohort["n_videos"] == 3 and cohort["n_candidate_sets_per_video"] == 8
    val = validate_gate0_cohort_strict(cohort, enforce_full_protocol_size=False)
    assert val["valid"] is True

    # 1. Enforcing full protocol size (128) rejects small 3-video cohort!
    with pytest.raises(RuntimeError, match="GATE0_COHORT_TOO_SMALL"):
        validate_gate0_cohort_strict(cohort, enforce_full_protocol_size=True)

    # 2. Duplicate candidate set rejected!
    bad_dup = json.loads(json.dumps(cohort))
    bad_dup["items"][0]["candidate_sets"][1]["captions"] = list(bad_dup["items"][0]["candidate_sets"][0]["captions"])
    with pytest.raises(RuntimeError, match="GATE0_COHORT_DUPLICATE_SET"):
        validate_gate0_cohort_strict(bad_dup, enforce_full_protocol_size=False)

    # 3. Duplicate source_id rejected!
    bad_src = json.loads(json.dumps(cohort))
    bad_src["items"][1]["source_id"] = bad_src["items"][0]["source_id"]
    with pytest.raises(RuntimeError, match="1-video-per-source"):
        validate_gate0_cohort_strict(bad_src, enforce_full_protocol_size=False)

    # 4. Donor source overlapping query source rejected!
    bad_leak = json.loads(json.dumps(cohort))
    bad_leak["items"][0]["candidate_sets"][0]["clip_source_ids"][0] = "qSrc10"
    with pytest.raises(RuntimeError, match="GATE0_COHORT_DONOR_LEAK"):
        validate_gate0_cohort_strict(bad_leak, enforce_full_protocol_size=False)


# ---------------------------------------------------------------------------
# Requirement 4: Gate 1 Mandatory Isolation Binding & Ban on Recall-as-U-IDF PASS
# ---------------------------------------------------------------------------

def test_gate1_mandatory_isolation_binding_and_ban_on_recall_as_u_idf_fallback(tmp_path: Path) -> None:
    # 1. Missing U-IDF ratio MUST emit GATE1_INCOMPLETE_NO_U_IDF_VERIFICATION even with recall=1.0!
    v_no_uidf = evaluate_gate1_verdict(
        u_idf_ceiling_ratio=None,
        recall_at_m_vs_xclip_top20=1.0,
        mean_stage1_latency_sec=0.001,
    )
    assert v_no_uidf["verdict"] == "GATE1_INCOMPLETE_NO_U_IDF_VERIFICATION"
    assert v_no_uidf["allow_stage1_static_prefilter"] is False

    rng = np.random.default_rng(77)
    D, P, N = 32, 16, 90
    E_arr = rng.normal(0, 7.0, size=(N, D)).astype(np.float16)
    iso_p, ids_p, clip_ids = _write_passed_isolation_fixture(
        tmp_path, N, excluded_clips=[f"donorSrc0003.01"], excluded_sources=["donorSrc0005"]
    )
    caps = [f"caption row {i}" for i in range(N)]

    # 2. Leak in active_row_indices MUST be caught!
    with pytest.raises(RuntimeError, match="ISOLATION_LEAK_DETECTED"):
        verify_media_isolation_and_e_row_mapping(
            isolation_receipt_path=iso_p,
            E_shape=E_arr.shape,
            videoufo_brief_ids_path=ids_p,
            active_row_indices=np.arange(10, dtype=np.int64),
        )

    # 3. CSV clip_id mismatch MUST be caught!
    with pytest.raises(RuntimeError, match="E_ROW_CSV_MISMATCH"):
        verify_media_isolation_and_e_row_mapping(
            isolation_receipt_path=iso_p,
            E_shape=E_arr.shape,
            videoufo_brief_ids_path=ids_p,
            caption_csv_check_rows={0: "WRONG_CLIP_ID.01"},
        )

    # 4. Failed isolation receipt MUST block Gate 1!
    bad_iso_p = tmp_path / "FAILED_ISO.json"
    atomic_write_json(bad_iso_p, {"verdict": "DATA_ISOLATION_BLOCKED"})
    xclip = ExactReplicaXCLIP(d=D, num_heads=4).eval()
    cond = XCLIPStage2Conditioner(xclip, device="cpu")
    adapter = MultiAspectQueryAdapterTorch(embed_dim=D, n_heads=4, n_patches=P).eval()
    dev_qs = [
        {"video_id": "video20", "source_id": "devSrc20", "q": rng.normal(0, 10, size=D).astype(np.float32), "I": rng.normal(0, 10, size=(P, D)).astype(np.float32), "references": ["a man walks"]},
    ]
    with pytest.raises(RuntimeError, match="ISOLATION_GATE_BLOCKED"):
        run_gate1_stage1_recall_audit(
            dev_queries=dev_qs,
            E_source=E_arr,
            caption_lookup_fn=lambda g: caps[g],
            ref_query_bank=rng.normal(0, 10, size=(8, D)).astype(np.float32),
            stage1_adapter=adapter,
            xclip_cond=cond,
            isolation_receipt_path=bad_iso_p,
            videoufo_brief_ids_path=ids_p,
            output_dir=tmp_path / "g1_bad",
        )

    # 5. Calling Gate 1 WITHOUT u_idf_scorer MUST emit GATE1_INCOMPLETE_NO_U_IDF_VERIFICATION (NEVER GATE1_PASS!)
    g1_no_uidf = run_gate1_stage1_recall_audit(
        dev_queries=dev_qs,
        E_source=E_arr,
        caption_lookup_fn=lambda g: caps[g],
        ref_query_bank=rng.normal(0, 10, size=(8, D)).astype(np.float32),
        stage1_adapter=adapter,
        xclip_cond=cond,
        u_idf_scorer=None,
        isolation_receipt_path=iso_p,
        videoufo_brief_ids_path=ids_p,
        pool_size=24,
        chunk_size=30,
        xclip_chunk_size=30,
        output_dir=tmp_path / "g1_incomplete",
    )
    assert g1_no_uidf["decision"]["verdict"] == "GATE1_INCOMPLETE_NO_U_IDF_VERIFICATION"
    assert g1_no_uidf["u_idf_verification_executed"] is False
    assert g1_no_uidf["media_isolation_binding"]["verified"] is True
    assert g1_no_uidf["n_corpus_active_rows"] == N - 2  # automatically excluded clip 3 & source 5!


# ---------------------------------------------------------------------------
# Requirement 5 & 6: End-to-End Gate 2 + Gate 3 + Checkpoints + Resume + Ledger
# ---------------------------------------------------------------------------

def test_gate2_and_gate3_end_to_end_training_checkpoints_resume_and_bootstrap(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    D, P, N = 32, 16, 80
    E_arr = rng.normal(0, 7.0, size=(N, D)).astype(np.float16)
    iso_p, ids_p, _clip_ids = _write_passed_isolation_fixture(tmp_path, N)
    caps = [f"video clip description number {i} with camel or robot" for i in range(N)]

    tok = MiniSentencePieceTokenizer()
    llama = _make_tiny_hf_llama("eager")
    refs_map = {
        "video10": ["a camel walks on sand", "man rides camel"],
        "video11": ["a robot climbs a wall", "small climbing robot"],
        "video12": ["a dog jumps over fence", "brown dog runs"],
        "video20": ["a camel walks across desert", "someone riding camel"],
        "video21": ["a small robot climbs wall", "toy robot on wall"],
        "video22": ["a person cooks pasta", "chef boils noodles"],
    }
    idf = TrainingCorpusIDF.fit_from_training_references(refs_map, ["video10", "video11", "video12"])
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    u_idf_scorer = UIDFReferenceScorer(llama, tok, idf, builder, ref_batch_size=2, cache_dir=tmp_path / "uidf_c")
    vis_map = {v: torch.randn(1, 4, 64) for v in refs_map}

    xclip = ExactReplicaXCLIP(d=D, num_heads=4).eval()
    xclip_cond = XCLIPStage2Conditioner(xclip, device="cpu")

    train_items = [
        {"video_id": v, "source_id": f"trainSrc_{v}", "q": rng.normal(0, 10, size=D).astype(np.float32), "I": rng.normal(0, 10, size=(P, D)).astype(np.float32), "references": refs_map[v]}
        for v in ("video10", "video11", "video12")
    ]
    dev_items = [
        {"video_id": v, "source_id": f"devSrc_{v}", "q": rng.normal(0, 10, size=D).astype(np.float32), "I": rng.normal(0, 10, size=(P, D)).astype(np.float32), "references": refs_map[v]}
        for v in ("video20", "video21", "video22")
    ]

    # Prerequisite PASS receipts for Gate 0, Gate 1, VV-ABG Compat
    g0_p = tmp_path / "GATE0_U_IDF_AUDIT_RECEIPT.json"
    g1_p = tmp_path / "GATE1_STAGE1_RECALL_RECEIPT.json"
    vv_p = tmp_path / "VV_ABG_COMPAT_RECEIPT.json"
    atomic_write_json(g0_p, {"decision": {"verdict": "GATE0_PASS"}})
    atomic_write_json(g1_p, {"decision": {"verdict": "GATE1_PASS", "recommended_pool_size": 32}})
    atomic_write_json(vv_p, {"passed": True})

    # Persistent Gate 2 ledger (strictly 0 LLM backward, independent retriever backward budget!)
    g2_auth = create_gate_authorization_payload(
        authorized_gate="gate2_retriever_shootout",
        max_wall_seconds=3600.0,
        max_beam5_decodes=500,
        max_u_idf_passes=500,
        max_backward_steps=0,
        max_retriever_backward_steps=500,
    )
    g2_ledger = PersistentGPUBudgetLedger.from_authorization(tmp_path / "g2_ledger.json", g2_auth)

    scale_rows = {
        "100k": np.arange(0, 40, dtype=np.int64),
        "full": np.arange(0, N, dtype=np.int64),
    }

    def _gen_score(vid: str, sel_caps: list[str], refs: list[str]) -> tuple[str, float]:
        # Deterministic synthetic score depending on selected captions
        score = 68.0 + 0.05 * (sum(len(c) for c in sel_caps) % 30)
        return f"pred for {vid}", float(score)

    g2_dir = tmp_path / "gate2_out"
    g2_rec = run_gate2_retriever_shootout(
        train_items=train_items,
        dev_items=dev_items,
        E_source=E_arr,
        caption_lookup_fn=lambda g: caps[g],
        scale_active_rows=scale_rows,
        xclip_cond=xclip_cond,
        u_idf_scorer=u_idf_scorer,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_and_cider_fn=_gen_score,
        output_dir=g2_dir,
        gate0_receipt_path=g0_p,
        gate1_receipt_path=g1_p,
        isolation_receipt_path=iso_p,
        videoufo_brief_ids_path=ids_p,
        require_media_isolation=True,
        k_values=(5, 7),
        train_scale_key="full",
        small_scale_key="100k",
        pool_size=24,
        chunk_size=30,
        n_pointwise_cands=6,
        n_seq_steps=3,
        n_step_cands=4,
        epochs=2,
        n_boot=200,
        device="cpu",
        ledger=g2_ledger,
    )
    assert len(g2_rec["arms_evaluated"]) == 8
    assert "replug_nll" in g2_rec["arm_checkpoints"]
    assert "sc_vrss_full" in g2_rec["arm_checkpoints"]
    assert g2_rec["component_pruning_report"]["evaluated"] is True
    for arm in g2_rec["arms_evaluated"]:
        assert Path(g2_rec["arm_checkpoints"][arm]["checkpoint_path"]).exists()

    snap1 = g2_ledger.snapshot(output_dir_for_disk_audit=g2_dir)
    assert snap1["counts"]["physical_beam5_decodes"] > 0
    assert snap1["counts"]["physical_llm_backward_steps"] == 0
    assert snap1["counts"]["physical_backward_steps"] == 0
    assert snap1["counts"]["physical_retriever_backward_steps"] > 0
    assert snap1["output_disk_bytes"] > 0

    # Crash-resume test for Gate 2: re-run on same output_dir -> ZERO new physical decodes or backward steps!
    g2_ledger_resumed = PersistentGPUBudgetLedger.from_authorization(tmp_path / "g2_ledger.json", g2_auth)
    assert g2_ledger_resumed.snapshot()["resume_count"] == 1
    run_gate2_retriever_shootout(
        train_items=train_items,
        dev_items=dev_items,
        E_source=E_arr,
        caption_lookup_fn=lambda g: caps[g],
        scale_active_rows=scale_rows,
        xclip_cond=xclip_cond,
        u_idf_scorer=u_idf_scorer,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_and_cider_fn=_gen_score,
        output_dir=g2_dir,
        gate0_receipt_path=g0_p,
        gate1_receipt_path=g1_p,
        isolation_receipt_path=iso_p,
        videoufo_brief_ids_path=ids_p,
        require_media_isolation=True,
        k_values=(5, 7),
        train_scale_key="full",
        small_scale_key="100k",
        pool_size=24,
        chunk_size=30,
        n_pointwise_cands=6,
        n_seq_steps=3,
        n_step_cands=4,
        epochs=2,
        n_boot=200,
        device="cpu",
        ledger=g2_ledger_resumed,
    )
    snap2 = g2_ledger_resumed.snapshot(output_dir_for_disk_audit=g2_dir)
    assert snap2["counts"]["physical_beam5_decodes"] == snap1["counts"]["physical_beam5_decodes"]
    assert snap2["counts"]["physical_llm_backward_steps"] == 0
    assert snap2["counts"]["physical_backward_steps"] == 0
    assert snap2["counts"]["physical_retriever_backward_steps"] == snap1["counts"]["physical_retriever_backward_steps"]
    assert snap2["counts"]["cached_beam5_hits"] > snap1["counts"]["cached_beam5_hits"]

    # Now run Gate 3 (mark Gate 2 receipt as PASS for Gate 3 integration test)
    g2_pass_p = tmp_path / "GATE2_PASS_FOR_G3.json"
    g2_copy = dict(g2_rec)
    g2_copy["decision"] = dict(g2_rec["decision"], verdict="GATE2_PASS")
    atomic_write_json(g2_pass_p, g2_copy)

    g3_auth = create_gate_authorization_payload(
        authorized_gate="gate3_vv_abg_dual_side",
        max_wall_seconds=3600.0,
        max_beam5_decodes=500,
        max_u_idf_passes=0,
        max_backward_steps=500,
    )
    g3_ledger = PersistentGPUBudgetLedger.from_authorization(tmp_path / "g3_ledger.json", g3_auth)

    def _gen_only(prompt_embeds: torch.Tensor) -> str:
        with torch.no_grad():
            seq = llama.generate(
                inputs_embeds=prompt_embeds,
                attention_mask=torch.ones((1, int(prompt_embeds.shape[1])), dtype=torch.long),
                num_beams=2,
                do_sample=False,
                max_new_tokens=4,
                min_new_tokens=1,
                pad_token_id=0,
                eos_token_id=2,
            )
        return tok.decode(seq[0].tolist())

    g3_dir = tmp_path / "gate3_out"
    # Phase A: Run 1 epoch, verify checkpoint saved
    g3_ep1 = run_gate3_vv_abg_audit(
        train_items=train_items[:2],
        dev_items=dev_items[:2],
        E_source=E_arr,
        caption_lookup_fn=lambda g: caps[g],
        scale_active_rows={"clean": scale_rows["100k"], "full": scale_rows["full"]},
        xclip_cond=xclip_cond,
        llama_model=llama,
        tokenizer=tok,
        corpus_idf=idf,
        prompt_builder=builder,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_fn=_gen_only,
        score_cider_fn=lambda vid, pred, refs: 71.0 + (len(pred) % 5) * 0.2,
        output_dir=g3_dir,
        gate2_receipt_path=g2_pass_p,
        vv_compat_receipt_path=vv_p,
        isolation_receipt_path=iso_p,
        videoufo_brief_ids_path=ids_p,
        require_media_isolation=True,
        k=5,
        pool_size=24,
        chunk_size=30,
        zero_init_probe_n=2,
        epochs=1,
        refs_per_video_per_epoch=1,
        bottleneck_dim=16,
        mlp_hidden=16,
        n_boot=200,
        device="cpu",
        ledger=g3_ledger,
    )
    assert g3_ep1["zero_init_probe"]["passed"] is True
    assert g3_ep1["zero_init_probe"]["exact_beam_match_rate"] == 1.0
    assert g3_ep1["training_summary"]["global_steps_total"] == 2
    assert Path(g3_ep1["training_summary"]["final_checkpoint_path"]).exists()

    # Phase B: Resume with epochs=2 -> resumes from epoch 1, completes 2 more steps = 4 total!
    g3_ledger_res = PersistentGPUBudgetLedger.from_authorization(tmp_path / "g3_ledger.json", g3_auth)
    g3_ep2 = run_gate3_vv_abg_audit(
        train_items=train_items[:2],
        dev_items=dev_items[:2],
        E_source=E_arr,
        caption_lookup_fn=lambda g: caps[g],
        scale_active_rows={"clean": scale_rows["100k"], "full": scale_rows["full"]},
        xclip_cond=xclip_cond,
        llama_model=llama,
        tokenizer=tok,
        corpus_idf=idf,
        prompt_builder=builder,
        get_visual_embeds_fn=lambda v: vis_map[v],
        generate_fn=_gen_only,
        score_cider_fn=lambda vid, pred, refs: 71.0 + (len(pred) % 5) * 0.2,
        output_dir=g3_dir,
        gate2_receipt_path=g2_pass_p,
        vv_compat_receipt_path=vv_p,
        isolation_receipt_path=iso_p,
        videoufo_brief_ids_path=ids_p,
        require_media_isolation=True,
        k=5,
        pool_size=24,
        chunk_size=30,
        zero_init_probe_n=2,
        epochs=2,
        refs_per_video_per_epoch=1,
        bottleneck_dim=16,
        mlp_hidden=16,
        n_boot=200,
        device="cpu",
        ledger=g3_ledger_res,
    )
    assert g3_ep2["training_summary"]["resumed_from_epoch"] == 1
    assert g3_ep2["training_summary"]["global_steps_total"] == 4
    assert g3_ep2["training_summary"]["loss_history"][-1]["raw_alpha"] >= 0.0
    assert g3_ep2["decision"]["verdict"] in ("GATE3_PASS", "GATE3_KILL_VV_ABG")


def test_source_clustered_paired_bootstrap_precision() -> None:
    # 20 unique sources where A consistently beats B by +1.5 -> CI95 strictly positive!
    srcs = [f"s{i // 2}" for i in range(40)]
    b = np.linspace(68.0, 72.0, 40)
    a = b + 1.5
    rep = source_clustered_paired_bootstrap(a, b, srcs, n_boot=2000, seed=42)
    assert rep["n_unique_sources"] == 20
    assert math.isclose(rep["mean_diff"], 1.5, abs_tol=1e-6)
    assert rep["ci95_strictly_positive"] is True


# ---------------------------------------------------------------------------
# Requirement 6: Independent GPU Auth & Persistent Budget Ledger Cap Enforcement
# ---------------------------------------------------------------------------

def test_gpu_authorization_and_persistent_budget_ledger_caps_and_resume(tmp_path: Path) -> None:
    cli = PKG_ROOT / "scripts" / "uarcap_next_gen_cli.py"
    auth_path = tmp_path / "gate0_auth.json"
    subprocess.check_call(
        [
            sys.executable,
            str(cli),
            "issue-gpu-auth",
            "--gate",
            "gate0_u_idf_audit",
            "--max-wall-seconds",
            "100",
            "--max-beam5-decodes",
            "2",
            "--max-u-idf-passes",
            "3",
            "--max-backward-steps",
            "1",
            "--max-vram-gib",
            "40.0",
            "--output-json",
            str(auth_path),
        ]
    )
    auth_rec = load_and_verify_gpu_authorization(auth_path, expected_gate="gate0_u_idf_audit")
    assert auth_rec["approved"] is True

    # Gate mismatch MUST raise!
    with pytest.raises(RuntimeError, match="GPU_AUTH_GATE_MISMATCH"):
        load_and_verify_gpu_authorization(auth_path, expected_gate="gate1_stage1_recall_audit")

    # Exceeding hard 42 GiB cap MUST raise!
    with pytest.raises(ValueError, match="42.0"):
        create_gate_authorization_payload(
            authorized_gate="gate0_u_idf_audit",
            max_wall_seconds=100,
            max_beam5_decodes=10,
            max_u_idf_passes=10,
            max_vram_gib=45.0,
        )

    # Persistent ledger preserves elapsed clock & counters across restart AND enforces caps!
    fake_clock = [1000.0]
    ledger_p = tmp_path / "ledger.json"
    led1 = PersistentGPUBudgetLedger.from_authorization(ledger_p, auth_rec, wall_clock_fn=lambda: fake_clock[0])
    led1.reserve_beam5_decode()
    led1.record_beam5_completion(1.25, peak_vram_gib=20.0)
    led1.reserve_u_idf_pass()
    led1.record_u_idf_completion(0.08, peak_vram_gib=21.0)
    led1.save()

    # Simulate process crash & restart 50 seconds later!
    fake_clock[0] = 1050.0
    led2 = PersistentGPUBudgetLedger.from_authorization(ledger_p, auth_rec, wall_clock_fn=lambda: fake_clock[0])
    assert led2.elapsed_wall_seconds() == 50.0  # clock NEVER reset!
    assert led2.snapshot()["counts"]["physical_beam5_decodes"] == 1
    led2.reserve_beam5_decode()  # 2nd decode reaches cap=2 -> allowed
    with pytest.raises(RuntimeError, match="BUDGET_STOP"):
        led2.reserve_beam5_decode()  # 3rd decode exceeds cap=2 -> HARD STOP!

    # Wall clock limit enforcement
    fake_clock[0] = 1150.0  # 150s > 100s cap
    with pytest.raises(RuntimeError, match="BUDGET_STOP"):
        led2.check_limits("wall_check")


# ---------------------------------------------------------------------------
# Requirement 7: Server PyTorch 2.2.0 + Transformers 4.46.0 Compatibility Suite
# ---------------------------------------------------------------------------

def test_server_transformers_446_dynamic_cache_sdpa_and_safe_torch_load(tmp_path: Path) -> None:
    torch.manual_seed(446)
    tok = MiniSentencePieceTokenizer()
    llama446 = Transformers446LlamaForCausalLM(vocab_size=256, hidden_size=64, num_layers=2, num_heads=4).eval()
    for p in llama446.parameters():
        p.requires_grad_(False)

    refs_map = {
        "video10": [
            "a man plays volleyball on sand",
            "two teams hit volleyball over net",
            "people play beach volleyball",
        ],
        "video11": ["a woman cooks pasta"],
    }
    idf = TrainingCorpusIDF.fit_from_training_references(refs_map, ["video10", "video11"])
    builder = EVCapPromptBuilder(tok, llama446.model.embed_tokens)

    # 1. U-IDF KV-cached continuation parity using exact transformers 4.46.0 DynamicCache!
    scorer = UIDFReferenceScorer(llama446, tok, idf, builder, ref_batch_size=2)
    vis = torch.randn(1, 6, 64)
    built = builder.build(vis, ["volleyball match on beach", "players jump near net"])
    kv_res = scorer.score_raw_kv_cached(built.prompt_embeds, refs_map["video10"])
    full_res = scorer.score_raw_full_concat(built.prompt_embeds, refs_map["video10"])
    assert abs(kv_res["raw_idf_logp"] - full_res["raw_idf_logp"]) < 1e-5
    assert abs(kv_res["raw_nll_logp"] - full_res["raw_nll_logp"]) < 1e-5

    # 2. Full VV-ABG compatibility (zero-init, beam, active TF == KV-cache, step-0 & step-1 autograd) on 4.46.0 SDPA!
    vv = VisualVerifiedAttentionBiasGateTorch(hidden_size=64, num_llama_layers=2, bottleneck_dim=16, mlp_hidden=16)
    rep = run_vv_abg_compatibility_audit(
        llama_model=llama446,
        tokenizer=tok,
        prompt_builder=builder,
        vv_abg=vv,
        visual_embeds=vis,
        sample_captions=["a camel walking in a desert", "a robotic arm inside a laboratory"],
        sample_reference="a man riding a camel in the sand",
        beam_width=3,
        max_new_tokens=5,
        output_dir=tmp_path / "compat446",
    )
    assert rep["passed"] is True, f"Transformers 4.46.0 compat failed: {json.dumps(rep, indent=2)}"

    # 3. `safe_torch_load` compatibility across torch 2.2.0 & 2.6-2.16+ (including dict + tensors + config!)
    ckpt_p = tmp_path / "test_ckpt.pt"
    torch.save({"tensor": torch.arange(5), "meta": {"ver": "4.46.0"}}, ckpt_p)
    loaded = safe_torch_load(ckpt_p, map_location="cpu")
    assert loaded["meta"]["ver"] == "4.46.0"
    assert torch.equal(loaded["tensor"], torch.arange(5))


# ---------------------------------------------------------------------------
# Preserved Core PyTorch Tests (Original 12 Tests, Updated for Strict V2 Gates)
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
    assert bool(built.retrieved_token_mask[0, 0].item()) is False
    vs, ve = built.visual_span
    assert bool(built.retrieved_token_mask[0, vs:ve].any().item()) is False
    assert bool(built.retrieved_token_mask[0, -1].item()) is False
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
    E_raw = (rng.normal(0.0, 1.0, size=(N, D)) * rng.uniform(6.0, 11.5, size=(N, 1))).astype(np.float16)
    e_path = tmp_path / "E_fp16.npy"
    np.save(e_path, E_raw)
    E_mmap = np.load(e_path, mmap_mode="r")
    Q_bank = rng.normal(0.0, 1.0, size=(40, D)).astype(np.float32)
    active = np.arange(100, 2300, dtype=np.int64)

    cal_chunk = ChunkedCorpusScaleCalibrator(k_hub=5, k_dens=6, n_anchors=200, chunk_size=311, seed=9)
    cal_full = ChunkedCorpusScaleCalibrator(k_hub=5, k_dens=6, n_anchors=200, chunk_size=N, seed=9)
    st_chunk = cal_chunk.compute(E_mmap, Q_bank, active_row_indices=active)
    st_full = cal_full.compute(E_mmap, Q_bank, active_row_indices=active)
    np.testing.assert_allclose(st_chunk.hubness_z, st_full.hubness_z, atol=1e-5)
    np.testing.assert_allclose(st_chunk.density_z, st_full.density_z, atol=1e-5)

    st_chunk.save(tmp_path / "stats")
    reloaded = st_chunk.load(tmp_path / "stats")
    np.testing.assert_allclose(reloaded.hubness_z, st_chunk.hubness_z, atol=0.0)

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
        assert (sel.raw_w_cov.grad is not None) == cfg.use_patch_coverage
        assert (sel.w_red.grad is not None) == cfg.use_pairwise_redundancy
        assert (sel.w_hub.grad is not None) == cfg.use_hubness
        assert (sel.w_s1.grad is not None) == cfg.use_multiaspect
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

    vv.eval()
    with torch.no_grad():
        g0 = vv(built.prompt_embeds, built.visual_embeds, built.retrieved_token_mask, caption_spans=built.caption_spans)
        beam5_embs = built.prompt_embeds.repeat_interleave(5, dim=0)
        base_b5 = llama(inputs_embeds=beam5_embs, use_cache=True).logits
        with vv.apply_to_llama(llama, g0.token_bias, prompt_len=built.prompt_len):
            zero_b5 = llama(inputs_embeds=beam5_embs, use_cache=True).logits
        assert float((base_b5 - zero_b5).abs().max().item()) == 0.0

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

    assert evaluate_gate0_verdict(mean_rho_u_idf=0.32, mean_rho_u_nll=0.18, mean_rho_xclip=0.05, top1_u_idf_gain_cider=1.1)["verdict"] == "GATE0_PASS"
    assert evaluate_gate0_verdict(mean_rho_u_idf=0.18, mean_rho_u_nll=0.15, mean_rho_xclip=0.05, top1_u_idf_gain_cider=0.4)["verdict"] == "GATE0_PIVOT_BEAM_DPO"
    assert evaluate_gate0_verdict(mean_rho_u_idf=0.05, mean_rho_u_nll=0.10, mean_rho_xclip=0.08, top1_u_idf_gain_cider=-0.2)["verdict"] == "GATE0_KILL_U_IDF"
    assert evaluate_gate1_verdict(u_idf_ceiling_ratio=0.99, recall_at_m_vs_xclip_top20=0.90, mean_stage1_latency_sec=0.02)["verdict"] == "GATE1_PASS"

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

    # 8 distinct candidate sets per video with heavy CIDEr ties to exercise tie-aware Gate 0!
    gate0_items = [
        {
            "video_id": vid,
            "source_id": f"src_{vid}",
            "references": refs_map[vid],
            "candidate_sets": [
                {"captions": [f"candidate strategy {k} for {vid}"], "xclip_mean_score": 0.45 - 0.03 * k, "cider_5beam": (70.0 if k < 6 else 75.0 + k)}
                for k in range(8)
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
        enforce_full_protocol_size=False,
    )
    assert (tmp_path / "g0" / "GATE0_U_IDF_AUDIT_RECEIPT.json").exists()
    assert g0_rec["spearman_rank_method"] == "average_midrank"
    assert g0_rec["metrics"]["mean_cider_pair_tie_rate"] > 0.5

    # End-to-end Gate 1 execution WITH PASSED isolation receipt AND real U-IDF verification!
    rng = np.random.default_rng(77)
    D, P, N = 32, 16, 150
    E_arr = rng.normal(0, 7.0, size=(N, D)).astype(np.float16)
    iso_p, ids_p, _cids = _write_passed_isolation_fixture(tmp_path, N)
    caps_list = [f"sample video caption number {i}" for i in range(N)]
    xclip = ExactReplicaXCLIP(d=D, num_heads=4).eval()
    cond = XCLIPStage2Conditioner(xclip, device="cpu")
    adapter = MultiAspectQueryAdapterTorch(embed_dim=D, n_heads=4, n_patches=P).eval()
    dev_qs = [
        {"video_id": "video10", "source_id": "devS10", "q": rng.normal(0, 10, size=D).astype(np.float32), "I": rng.normal(0, 10, size=(P, D)).astype(np.float32), "references": refs_map["video10"]},
        {"video_id": "video11", "source_id": "devS11", "q": rng.normal(0, 10, size=D).astype(np.float32), "I": rng.normal(0, 10, size=(P, D)).astype(np.float32), "references": refs_map["video11"]},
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
        isolation_receipt_path=iso_p,
        videoufo_brief_ids_path=ids_p,
        require_media_isolation=True,
        pool_size=32,
        chunk_size=40,
        xclip_chunk_size=35,
        u_idf_ceiling_subset_n=2,
        u_idf_top_cands_scored=4,
        output_dir=tmp_path / "g1",
    )
    assert (tmp_path / "g1" / "GATE1_STAGE1_RECALL_RECEIPT.json").exists()
    assert g1_rec["u_idf_verification_executed"] is True
    assert g1_rec["media_isolation_binding"]["verified"] is True
    assert g1_rec["metrics"]["u_idf_ceiling_ratio"] is not None

    # Gate 2 prerequisite hard block test
    with pytest.raises(RuntimeError, match="GATE_BLOCKED"):
        assert_gate_prerequisites(
            required_receipts={"gate0": (tmp_path / "missing.json", ("GATE0_PASS",))},
            target_gate="gate2",
        )

    # CLI smoke test (`recompute-budget`, `--help` on new subcommands & `verify-assets`)
    cli = PKG_ROOT / "scripts" / "uarcap_next_gen_cli.py"
    out_b = subprocess.check_output([sys.executable, str(cli), "recompute-budget"], text=True)
    budget = json.loads(out_b)
    assert budget["revokes_earlier_5p5h_single_point_estimate"] is True
    for subcmd in ("build-gate0-cohort", "gate2-run-retriever-shootout", "gate3-run-vv-abg-audit", "issue-gpu-auth"):
        help_txt = subprocess.check_output([sys.executable, str(cli), subcmd, "--help"], text=True)
        assert subcmd.replace("-", " ") or "--" in help_txt

    # Environment-independent asset audit check (works on BOTH Windows dev laptop AND Linux A6000 server!)
    asset_audit = audit_server_assets(load_server_asset_audit(), verify_small_sha256=False)
    assert isinstance(asset_audit["gate0_ready"], bool)
    assert "E_msrvtt_10k_static_text_fp16" in asset_audit["blockers_gate2_3"]
    # Explicit missing-path synthetic audit must deterministically report gate0_ready=False
    fake_spec = json.loads(json.dumps(load_server_asset_audit()))
    for a in fake_spec.get("assets", []):
        if a.get("path"):
            a["path"] = str(tmp_path / "nonexistent" / Path(a["path"]).name)
        if isinstance(a.get("paths"), dict):
            a["paths"] = {k: (str(tmp_path / "nonexistent" / Path(v).name) if v else v) for k, v in a["paths"].items()}
    assert audit_server_assets(fake_spec, verify_small_sha256=False)["gate0_ready"] is False


# ---------------------------------------------------------------------------
# P0 Validity-Fix Regression Suite (V5-S1, V5-S2, V5-S3, V5-M1, 280a9510, Cache Lock)
# ---------------------------------------------------------------------------

def _load_real_vicuna_tokenizer_if_available():
    """Load real `lmsys/vicuna-7b-v1.3` `LlamaTokenizer` from local cache or server path."""
    import os

    candidates = [
        os.environ.get("V5_VICUNA_TOKENIZER_DIR", ""),
        r"D:\Antigravity\vicuna_tokenizer_cache",
        "/home/bn/vicuna-7b-v1.3",
        "/home/bn/uarcap_original_baseline_deploy/vicuna-7b-v1.3",
    ]
    for c in candidates:
        if c and (Path(c) / "tokenizer.model").exists():
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(c, local_files_only=True, use_fast=False)
            tok.pad_token = tok.eos_token
            tok.padding_side = "right"
            return tok
    return None


def test_p0_real_vicuna_tokenizer_bit_exact_prompt_parity_across_edge_cases() -> None:
    """P0.3: Verify bit-exact token-ID identity vs production `EVCap.prompt_wrap` on REAL Vicuna tokenizer."""
    tok = _load_real_vicuna_tokenizer_if_available()
    if tok is None:
        pytest.skip("Real Vicuna tokenizer.model not present in environment (set V5_VICUNA_TOKENIZER_DIR).")

    assert len(tok) == 32000
    emb = nn.Embedding(32000, 32)
    builder = EVCapPromptBuilder(tok, emb)
    vis = torch.zeros(1, 32, 32)
    tmpl = "<Video><VideoHere></Video> \nSimilar videos show \n{}.\nThis video shows\n"
    p_before, p_after_tmpl = tmpl.split("<VideoHere>", 1)
    prod_before_ids = tok(p_before, add_special_tokens=False)["input_ids"]

    edge_cases = [
        [],
        ["a camel walks on sand"],
        ["a camel walks on sand."],
        ["a camel walks on sand..."],
        ['a man says "hello!" in a room', "two   men playing volleyball", "robotic arm in lab."],
        ["don't stop running!", "100% pure juice - fresh", "a girl's bike", "cat & dog", "final cap..."],
        ["cap1", "cap2", "cap3", "cap4", "cap5", "cap6", "cap7"],
        ["caption with\ninternal newline", "  extra leading and trailing spaces  ", "hyphenated-word test!"],
    ]
    for caps in edge_cases:
        built = builder.build(vis, caps)
        clean_caps = [" ".join(str(c).splitlines()).strip() for c in caps]
        clean_caps = [c for c in clean_caps if c]
        cap_block = ("\n" + "\n".join(clean_caps)) if clean_caps else ""
        # Exact production `EVCap.prompt_wrap` single-string tokenization
        prod_after_ids = tok(p_after_tmpl.format(cap_block), add_special_tokens=False)["input_ids"]

        assert built.before_token_ids == prod_before_ids
        assert built.after_token_ids == prod_after_ids
        assert built.prompt_len == 1 + len(prod_before_ids) + 32 + len(prod_after_ids)
        assert len(built.caption_spans) == len(clean_caps)

        if clean_caps:
            # Contiguous retrieved_token_mask [ret_start, ret_end) with ZERO unmasked gaps!
            assert built.ret_end > built.ret_start
            assert bool(built.retrieved_token_mask[0, built.ret_start : built.ret_end].all().item()) is True
            assert bool(built.retrieved_token_mask[0, : built.ret_start].any().item()) is False
            assert bool(built.retrieved_token_mask[0, built.ret_end :].any().item()) is False
            # Suffix tokens after ret_end MUST contain '\nThis video shows\n' (at least 5 tokens)!
            assert built.prompt_len - built.ret_end >= 5
        else:
            assert bool(built.retrieved_token_mask.any().item()) is False


def test_p0_word_chain_rule_subword_invariance_and_evcap_end_sym_newline() -> None:
    """P0.1 (V5-S3): Verify EVCap end_sym='\\n' single-call tokenization & exact multi-subword invariance."""
    tok = _load_real_vicuna_tokenizer_if_available()
    refs = {
        "video1": ["a man plays volleyball on sand"],
        "video2": ["a man rides a camel on sand"],
        "video3": ["a woman walks in a room"],
        "video4": ["a person talks in a park"],
    }
    idf = TrainingCorpusIDF.fit_from_training_references(refs, list(refs.keys()))
    if tok is not None:
        tids_vb, wn_vb, wd_vb = idf.word_chain_rule_weights_for_caption("a volleyball", tok, end_sym="\n", eos_weight=1.0)
        pieces_vb = tok.convert_ids_to_tokens(tids_vb)
        # Single-call 'a volleyball\n' MUST end in '<0x0A>' (ID 13) WITHOUT spurious '29871' before it!
        assert tids_vb[-1] == 13 and pieces_vb[-1] == "<0x0A>"
        assert 29871 not in tids_vb[-2:]
        # 'volleyball' splits into 3 subwords ['▁vol', 'ley', 'ball']; sum(w_den) MUST equal 1 * w_IDF!
        vb_idxs = [i for i, p in enumerate(pieces_vb) if p in {"▁vol", "ley", "ball"}]
        assert len(vb_idxs) == 3
        w_vb = idf.word_idf["volleyball"]
        assert all(math.isclose(wn_vb[i], w_vb, rel_tol=1e-6) for i in vb_idxs)
        assert math.isclose(sum(wd_vb[i] for i in vb_idxs), w_vb, rel_tol=1e-6)

        # Compare identical log-prob gain on 3-subword 'volleyball' vs 1-subword 'dog' (same synthetic IDF):
        idf.word_idf["dog"] = w_vb
        tids_dg, wn_dg, wd_dg = idf.word_chain_rule_weights_for_caption("a dog", tok, end_sym="\n", eos_weight=1.0)
        assert math.isclose(sum(wd_vb), sum(wd_dg), rel_tol=1e-6)
    else:
        t_mini = MiniSentencePieceTokenizer()
        tids, wn, wd = idf.word_chain_rule_weights_for_caption("a volleyball", t_mini, end_sym="\n", eos_weight=1.0)
        assert t_mini.convert_ids_to_tokens([tids[-1]])[0] == "\n"
        assert sum(wd) < sum(wn)


def test_p0_vv_abg_zero_multihop_leakage_5_captions_and_prod_search_beam(tmp_path: Path) -> None:
    """P0.1 (V5-S2) & P0.4: Prove exact 0.0 multi-hop leakage across k=5 captions + prod search.py beam_search."""
    from uarcap_next_gen.gates_runner import production_search_beam_search_replica

    llama = _make_tiny_hf_llama("eager")
    tok = MiniSentencePieceTokenizer()
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    vis = torch.randn(1, 6, 64)
    caps_5 = [
        "a camel walks on sand",
        "two people ride camels",
        "a desert animal moves",
        "tourists see a camel",
        "dry sand dunes shine",
    ]
    built = builder.build(vis, caps_5)
    vv = VisualVerifiedAttentionBiasGateTorch(hidden_size=64, num_llama_layers=2, bottleneck_dim=16, mlp_hidden=16)

    # Full compat audit now independently validates TF, KV-cache, multi-hop 0-leak, prod search.py beam_search, AND HF generate!
    rep = run_vv_abg_compatibility_audit(
        llama_model=llama,
        tokenizer=tok,
        prompt_builder=builder,
        vv_abg=vv,
        visual_embeds=vis,
        sample_captions=caps_5,
        sample_reference="a camel walks on sand",
        beam_width=3,
        max_new_tokens=6,
        prod_beam_search_fn=production_search_beam_search_replica,
        output_dir=tmp_path / "compat_p0",
    )
    assert rep["passed"] is True
    assert rep["schema_version"] == "uarcap_next_gen_vv_abg_compat_v3_validity_fixed"
    assert rep["vv_abg_gate_boundary"] == "ret_end"
    assert rep["zero_init_short_circuited"] is True
    assert rep["zero_init_fwd_max_diff"] == 0.0
    assert rep["zero_init_kv_max_diff"] == 0.0
    assert rep["suffix_2hop_leak_under_minus1000"] < 1e-5
    assert rep["prod_beam_zero_exact_match"] is True
    assert rep["prod_beam_active_ran_ok"] is True
    assert rep["prod_beam_used_real_search_fn"] is True


def test_p0_cache_and_protocol_invalidation_forbids_stale_v1_reuse(tmp_path: Path) -> None:
    """P0.6 & P0.7: Verify stale pre-fix v1 caches/protocols are rejected & no new H_risk mixed into V5."""
    lock = load_protocol_lock()
    assert lock["schema_version"] == "uarcap_next_gen_protocol_lock_v2_validity_fixed"
    assert lock["validity_fixes_applied"]["new_algorithm_changes_included"] is False
    assert lock["validity_fixes_applied"]["pre_fix_cache_reuse_forbidden"] is True

    # Old v1 protocol JSON MUST be rejected
    bad_lock = tmp_path / "old_v1_lock.json"
    atomic_write_json(bad_lock, {"schema_version": "uarcap_next_gen_protocol_lock_v1"})
    with pytest.raises(ValueError, match="strictly incompatible"):
        load_protocol_lock(bad_lock)

    # Plant a poisoned stale v1 cache entry at the EXACT target path -> scorer MUST ignore & recompute!
    tok = MiniSentencePieceTokenizer()
    llama = _make_tiny_hf_llama("eager")
    refs = {"video10": ["a camel walks on sand"]}
    idf = TrainingCorpusIDF.fit_from_training_references(refs, ["video10"])
    builder = EVCapPromptBuilder(tok, llama.model.embed_tokens)
    cdir = tmp_path / "uidf_cache"
    scorer = UIDFReferenceScorer(llama, tok, idf, builder, cache_dir=cdir)
    vis = torch.randn(1, 4, 64)
    caps = ["a camel in desert"]
    key = scorer._cache_key("video10", caps, refs["video10"])
    cp = cdir / f"{key[:2]}" / f"{key}.json"
    atomic_write_json(cp, {"video_id": "video10", "u_idf": -9999.0, "u_nll": -9999.0})  # missing v2 schema/salt!

    assert scorer.is_cached("video10", caps, refs["video10"]) is False
    res = scorer.score_contrastive_u_idf("video10", vis, caps, refs["video10"])
    assert res["cache_hit"] is False
    assert res["u_idf"] > -100.0
    assert res["cache_schema_version"] == "u_idf_cache_v2_validity_fixed"
    assert "h_risk" not in res and "u_smi" not in res  # P0.6: strictly NO new algorithm mixed into V5!
    assert scorer.is_cached("video10", caps, refs["video10"]) is True


def test_p0_server_linux_280a9510_compat_and_sc_vrss_honesty_preserved() -> None:
    """P0.2 & P0.5: Confirm 280a9510 server Linux fixes preserved and invalid submodularity claims removed."""
    sl_txt = (PKG_ROOT / "src" / "uarcap_next_gen" / "server_loaders.py").read_text(encoding="utf-8")
    uidf_txt = (PKG_ROOT / "src" / "uarcap_next_gen" / "u_idf_scorer.py").read_text(encoding="utf-8")
    sc_txt = (PKG_ROOT / "src" / "uarcap_next_gen" / "sc_vrss_torch.py").read_text(encoding="utf-8")
    assert "import clip as _xclip_clip_pkg" in sl_txt
    assert "DynamicCache.from_legacy_cache" in uidf_txt
    assert "guarantees monotone submodularity" not in sc_txt
    assert "exact monotone submodularity" not in sc_txt
    assert "NOT a monotone submodular set function" in sc_txt

