"""Production PyTorch Multi-Reference IDF-Weighted Contrastive Log-Likelihood Scorer (U-IDF).

Plugs directly into frozen EVCap + Vicuna-7B (`evcap_external/models/modeling_llama.py`
AND standard HuggingFace `LlamaForCausalLM`), implementing:
  1. `TrainingCorpusIDF`: Frozen word/subword IDF strictly computed on MSR-VTT training
     references (hard-forbidding test2990/test2690 IDs), with SentencePiece (`▁`) & BPE (`Ġ`)
     word-to-subword alignment so multi-subword rare entities keep full rare-word IDF weight.
  2. `EVCapPromptBuilder`: Exact prompt token/embedding builder matching production
     `prompt_evcap_msrvtt_detail_smallcap.txt` (`[BOS] + p_before + 32 visual + p_after`)
     while simultaneously returning `retrieved_token_mask [1, L_p]` and per-caption token
     spans required by VV-ABG.
  3. `UIDFReferenceScorer`: KV-cache shared-prefix multi-reference scorer supporting BOTH
     legacy tuple KV-caches (`evcap_external/models/modeling_llama.py`) and modern HF
     `DynamicCache`, with bounded `ref_batch_size`, contrastive zero-retrieval subtraction,
     uniform NLL comparison, and deterministic disk caching.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .protocol_lock import (
    V5_CACHE_COMPAT_SALT,
    V5_VALIDITY_REVISION,
    assert_not_sealed_video_ids,
    atomic_write_json,
    read_json,
    sha256_json,
    sha256_text,
)

PRODUCTION_PROMPT_TEMPLATE = "<Video><VideoHere></Video> \nSimilar videos show \n{}.\nThis video shows\n"
PRODUCTION_END_SYM = "\n"
UIDF_CACHE_SCHEMA_VERSION = "u_idf_cache_v2_validity_fixed"
WORD_RE = re.compile(r"[A-Za-z0-9']+")


def _extract_words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(str(text))]


class TrainingCorpusIDF:
    """Frozen training-corpus IDF table with SentencePiece/BPE word-to-subword alignment."""

    def __init__(
        self,
        word_idf: Mapping[str, float],
        *,
        n_docs: int,
        default_oov_idf: float,
        corpus_sha256: str,
    ) -> None:
        self.word_idf: dict[str, float] = {str(k).lower(): float(v) for k, v in word_idf.items()}
        self.n_docs = int(n_docs)
        self.default_oov_idf = float(default_oov_idf)
        self.corpus_sha256 = str(corpus_sha256)

    @classmethod
    def fit_from_training_references(
        cls,
        refs_by_vid: Mapping[str, Sequence[str]],
        allowed_train_vids: Sequence[str],
    ) -> "TrainingCorpusIDF":
        """Compute smooth IDF strictly on `allowed_train_vids` (hard-guards against test IDs)."""
        ordered_vids = sorted(str(v) for v in allowed_train_vids)
        assert_not_sealed_video_ids(ordered_vids, context="TrainingCorpusIDF.fit")

        df: dict[str, int] = {}
        n_docs = 0
        for vid in ordered_vids:
            if vid not in refs_by_vid or not refs_by_vid[vid]:
                raise KeyError(f"Missing training references for video_id={vid!r}")
            # Document unit = video (matching CIDEr document frequency semantics)
            vid_words: set[str] = set()
            for cap in refs_by_vid[vid]:
                vid_words.update(_extract_words(cap))
            for w in vid_words:
                df[w] = df.get(w, 0) + 1
            n_docs += 1

        word_idf = {
            w: math.log((n_docs + 1.0) / (cnt + 1.0)) + 0.1
            for w, cnt in df.items()
        }
        default_oov = math.log((n_docs + 1.0) / 1.0) + 0.1
        corpus_sha = sha256_json({"n_docs": n_docs, "vids": ordered_vids})
        return cls(word_idf, n_docs=n_docs, default_oov_idf=default_oov, corpus_sha256=corpus_sha)

    def word_chain_rule_weights_for_caption(
        self,
        caption: str,
        tokenizer: Any,
        *,
        end_sym: str = PRODUCTION_END_SYM,
        eos_weight: float = 1.0,
    ) -> tuple[list[int], list[float], list[float]]:
        """Tokenize `caption + end_sym` in ONE call (matching `EVCap.forward`) and return exact
        word-level chain-rule numerator and denominator subword weights `(token_ids, w_num, w_den)`.

        Fixes Defect V5-S3:
          1. Appends EVCap's true stop token (`end_sym="\\n"`) in a single tokenization call so
             SentencePiece does NOT inject a spurious `29871` dummy prefix before `<0x0A>` (ID 13).
          2. For a word W split into m subwords s_1..s_m with IDF w_W:
               w_num[s_k] = w_W       -> sum_k w_num[s_k] * log P(s_k) = w_W * log P(W) (exact chain rule!)
               w_den[s_k] = w_W / m   -> sum_k w_den[s_k] = w_W        (100% invariant to subword count m!)
        """
        clean_cap = " ".join(str(caption).splitlines()).strip()
        if not clean_cap:
            return [], [], []
        full_text = clean_cap + (str(end_sym) if end_sym else "")
        enc = tokenizer(full_text, add_special_tokens=False)
        token_ids = [int(t) for t in (enc["input_ids"] if isinstance(enc, Mapping) else enc.input_ids)]
        if not token_ids:
            return [], [], []

        if hasattr(tokenizer, "convert_ids_to_tokens"):
            pieces = list(tokenizer.convert_ids_to_tokens(token_ids))
        else:
            pieces = [str(tokenizer.decode([tid])) for tid in token_ids]

        w_num = [0.25] * len(token_ids)
        w_den = [0.25] * len(token_ids)
        cur_chars: list[str] = []
        cur_idxs: list[int] = []

        def _flush() -> None:
            if not cur_idxs:
                return
            w_clean = re.sub(r"[^a-z0-9']", "", "".join(cur_chars).lower())
            w_val = float(self.word_idf.get(w_clean, self.default_oov_idf)) if w_clean else 0.15
            m = float(len(cur_idxs))
            for i in cur_idxs:
                w_num[i] = w_val
                w_den[i] = w_val / m
            cur_chars.clear()
            cur_idxs.clear()

        for idx, piece in enumerate(pieces):
            p_str = str(piece)
            if p_str in {"<pad>", "<s>", "</s>", "<unk>"}:
                _flush()
                w_num[idx] = 0.0
                w_den[idx] = 0.0
                continue
            # Explicit EVCap end_sym ('\n' -> '<0x0A>' in Llama SentencePiece or literal '\n')
            if p_str in {"<0x0A>", "\n", "Ċ"}:
                _flush()
                w_num[idx] = float(eos_weight)
                w_den[idx] = float(eos_weight)
                continue
            starts_word = p_str.startswith("▁") or p_str.startswith("Ġ") or p_str.startswith(" ") or idx == 0
            clean = p_str.lstrip("▁Ġ ")
            if clean and not re.search(r"[A-Za-z0-9]", clean):
                _flush()
                w_num[idx] = 0.15
                w_den[idx] = 0.15
                continue
            if not clean:
                _flush()
                w_num[idx] = 0.0
                w_den[idx] = 0.0
                continue
            if starts_word and cur_idxs:
                _flush()
            cur_chars.append(clean)
            cur_idxs.append(idx)
        _flush()
        return token_ids, w_num, w_den

    def subword_weights_for_caption(self, caption: str, tokenizer: Any) -> tuple[list[int], list[float]]:
        """Backward-compatible helper returning `(token_ids, w_num)` with EVCap `end_sym='\\n'`."""
        tids, w_num, _w_den = self.word_chain_rule_weights_for_caption(caption, tokenizer)
        return tids, w_num

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "uarcap_training_corpus_idf_v1",
            "n_docs": self.n_docs,
            "default_oov_idf": self.default_oov_idf,
            "corpus_sha256": self.corpus_sha256,
            "word_idf": self.word_idf,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainingCorpusIDF":
        return cls(
            word_idf=data["word_idf"],
            n_docs=int(data["n_docs"]),
            default_oov_idf=float(data["default_oov_idf"]),
            corpus_sha256=str(data["corpus_sha256"]),
        )


@dataclass
class BuiltEVCapPrompt:
    """Exact prompt tensor bundle matching production `EVCap.prompt_wrap` + exact VV-ABG span boundaries."""

    prompt_embeds: torch.Tensor  # [1, L_p, H]
    visual_embeds: torch.Tensor  # [1, N_vis, H]
    prompt_len: int
    visual_span: tuple[int, int]  # [start, end) inside prompt_embeds
    retrieved_token_mask: torch.Tensor  # [1, L_p] bool, contiguous True over [ret_start, ret_end)
    caption_spans: list[tuple[int, int]]  # per-caption [start, end) token positions inside prompt_embeds
    rendered_prompt: str
    ret_start: int = 0  # First token index of retrieved captions inside prompt_embeds
    ret_end: int = 0  # Exact first token index AFTER retrieved captions (VV-ABG gate boundary!)
    before_token_ids: list[int] = None  # type: ignore[assignment]
    after_token_ids: list[int] = None  # type: ignore[assignment]


class EVCapPromptBuilder:
    """Builds bit-exact EVCap prompt embeddings matching production `EVCap.prompt_wrap` (fixes Defect V5-S1)."""

    def __init__(
        self,
        tokenizer: Any,
        embed_tokens_layer: torch.nn.Module,
        *,
        prompt_template: str = PRODUCTION_PROMPT_TEMPLATE,
    ) -> None:
        if "<VideoHere>" not in prompt_template or "{}" not in prompt_template:
            raise ValueError(f"Invalid EVCap prompt template: {prompt_template!r}")
        self.tokenizer = tokenizer
        self.embed_tokens = embed_tokens_layer
        self.prompt_template = str(prompt_template)
        self.template_sha256 = sha256_text(self.prompt_template)

    def _encode_ids_list(self, text: str) -> list[int]:
        if not text:
            return []
        enc = self.tokenizer(text, add_special_tokens=False)
        ids = enc["input_ids"] if isinstance(enc, Mapping) else enc.input_ids
        if torch.is_tensor(ids):
            return [int(x) for x in ids.view(-1).tolist()]
        return [int(x) for x in ids]

    def build(
        self,
        visual_embeds: torch.Tensor,  # [1, 32, H] or [32, H]
        evidence_captions: Sequence[str],
    ) -> BuiltEVCapPrompt:
        """Assemble `[BOS] + p_before + visual_embeds + p_after` with SINGLE-STRING `p_after` tokenization.

        Fixes Defect V5-S1:
          - Tokenizes `p_after_full = p_after_head + cap_block + p_after_tail` in ONE call,
            matching `evcap_fix_video_llama_xclip_msrvtt_smallcap_quality.py:prompt_wrap` bit-for-bit
            on real Vicuna `LlamaTokenizer` (no spurious `29871` dummy prefixes!).
          - Recovers exact `caption_spans` and contiguous `[ret_start, ret_end)` mask via cumulative
            prefix alignment without altering a single token ID of `after_token_ids`.
          - Handles SentencePiece punctuation merges across the last-caption / tail boundary
            (e.g., `'lab.' + '.\n'` -> `'..'` ID 636) cleanly so `ret_end` ALWAYS lands strictly
            before `'\nThis video shows\n'` and leaves zero unmasked inter-caption newline gaps!
        """
        vis = visual_embeds.unsqueeze(0) if visual_embeds.ndim == 2 else visual_embeds
        if vis.ndim != 3 or vis.shape[0] != 1:
            raise ValueError(f"Expected visual_embeds [1, N_vis, H], got {tuple(vis.shape)}")
        dev = vis.device
        dtype = self.embed_tokens.weight.dtype

        p_before, p_after_tmpl = self.prompt_template.split("<VideoHere>", 1)
        p_after_head, p_after_tail = p_after_tmpl.split("{}", 1)

        # Normalize internal newlines inside individual captions so '\n' strictly separates captions
        clean_caps = [" ".join(str(c).splitlines()).strip() for c in evidence_captions]
        clean_caps = [c for c in clean_caps if c]
        cap_block = ("\n" + "\n".join(clean_caps)) if clean_caps else ""
        p_after_full = p_after_head + cap_block + p_after_tail
        rendered = p_before + "<VideoHere>" + p_after_full

        bos_id = self.tokenizer.bos_token_id
        if bos_id is None:
            bos_id = 1
        before_ids_list = self._encode_ids_list(p_before)
        after_ids_list = self._encode_ids_list(p_after_full)

        bos_ids = torch.full((1, 1), int(bos_id), dtype=torch.long, device=dev)
        before_ids = (
            torch.tensor([before_ids_list], dtype=torch.long, device=dev)
            if before_ids_list
            else torch.empty((1, 0), dtype=torch.long, device=dev)
        )
        all_after_ids = (
            torch.tensor([after_ids_list], dtype=torch.long, device=dev)
            if after_ids_list
            else torch.empty((1, 0), dtype=torch.long, device=dev)
        )

        vis_start = 1 + len(before_ids_list)
        vis_end = vis_start + int(vis.shape[1])
        after_offset = vis_end

        # Locate exact per-caption spans inside `after_ids_list` without modifying `after_ids_list`
        caption_spans: list[tuple[int, int]] = []
        if clean_caps:
            cum = p_after_head + "\n"
            head_nl_ids = self._encode_ids_list(cum)
            cur_start = len(head_nl_ids) if after_ids_list[: len(head_nl_ids)] == head_nl_ids else len(self._encode_ids_list(p_after_head))
            ret_start_local = cur_start
            for idx_c, cap_txt in enumerate(clean_caps):
                cum_c = cum + cap_txt
                if idx_c < len(clean_caps) - 1:
                    nxt_ids = self._encode_ids_list(cum_c + "\n")
                    nxt_end = min(len(nxt_ids), len(after_ids_list))
                    # Include trailing '\n' delimiter inside span so ret_mask is 100% contiguous
                    # (eliminating any unmasked inter-caption newline 2-hop relay gap!)
                    caption_spans.append((after_offset + cur_start, after_offset + max(nxt_end, cur_start)))
                    cur_start = nxt_end
                    cum = cum_c + "\n"
                else:
                    end_ids = self._encode_ids_list(cum_c)
                    if after_ids_list[: len(end_ids)] == end_ids:
                        cap_end = len(end_ids)
                    elif p_after_tail.startswith(".\n"):
                        # Real Vicuna SentencePiece merges trailing '.' of last caption with '.' of '.\n' -> '..'
                        with_dot_nl = self._encode_ids_list(cum_c + ".\n")
                        if after_ids_list[: len(with_dot_nl)] == with_dot_nl and len(with_dot_nl) >= 1:
                            cap_end = len(with_dot_nl) - 1
                        else:
                            cap_end = min(len(end_ids), len(after_ids_list))
                    else:
                        cap_end = min(len(end_ids), len(after_ids_list))
                    caption_spans.append((after_offset + cur_start, after_offset + max(cap_end, cur_start)))
            ret_start = after_offset + ret_start_local
            ret_end = caption_spans[-1][1]
        else:
            head_len = len(self._encode_ids_list(p_after_head))
            ret_start = after_offset + min(head_len, len(after_ids_list))
            ret_end = ret_start

        with torch.no_grad():
            bos_emb = self.embed_tokens(bos_ids)
            before_emb = (
                self.embed_tokens(before_ids)
                if before_ids.shape[1] > 0
                else torch.empty((1, 0, vis.shape[-1]), dtype=dtype, device=dev)
            )
            after_emb = (
                self.embed_tokens(all_after_ids)
                if all_after_ids.shape[1] > 0
                else torch.empty((1, 0, vis.shape[-1]), dtype=dtype, device=dev)
            )

        vis_cast = vis.to(dtype=dtype)
        prompt_embeds = torch.cat([bos_emb, before_emb, vis_cast, after_emb], dim=1)
        prompt_len = int(prompt_embeds.shape[1])

        ret_mask = torch.zeros((1, prompt_len), dtype=torch.bool, device=dev)
        if clean_caps and ret_end > ret_start:
            # Contiguous [ret_start, ret_end) mask guarantees ZERO unmasked inter-caption relay tokens
            ret_mask[0, ret_start:ret_end] = True

        return BuiltEVCapPrompt(
            prompt_embeds=prompt_embeds,
            visual_embeds=vis_cast,
            prompt_len=prompt_len,
            visual_span=(vis_start, vis_end),
            retrieved_token_mask=ret_mask,
            caption_spans=caption_spans,
            rendered_prompt=rendered,
            ret_start=int(ret_start),
            ret_end=int(ret_end),
            before_token_ids=before_ids_list,
            after_token_ids=after_ids_list,
        )


def _repeat_past_key_values(past_key_values: Any, repeats: int) -> Any:
    """Clone & batch-repeat `past_key_values` for BOTH legacy tuple caches and HF DynamicCache."""
    if repeats == 1:
        # Still clone DynamicCache to prevent in-place mutation across batches!
        if hasattr(past_key_values, "to_legacy_cache"):
            legacy = past_key_values.to_legacy_cache()
            cloned = tuple((k.clone(), v.clone()) for k, v in legacy)
            return type(past_key_values).from_legacy_cache(cloned)
        if hasattr(past_key_values, "layers"):
            # transformers 5.x DynamicCache without to_legacy_cache
            from transformers.cache_utils import DynamicCache

            dc = DynamicCache()
            for l_idx, layer in enumerate(past_key_values.layers):
                dc.update(layer.keys.clone(), layer.values.clone(), l_idx)
            return dc
        return tuple((k.clone(), v.clone()) for k, v in past_key_values)

    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
        rep = tuple(
            (k.repeat_interleave(repeats, dim=0).contiguous(), v.repeat_interleave(repeats, dim=0).contiguous())
            for k, v in legacy
        )
        return type(past_key_values).from_legacy_cache(rep)

    if hasattr(past_key_values, "layers"):
        from transformers.cache_utils import DynamicCache

        dc = DynamicCache()
        for l_idx, layer in enumerate(past_key_values.layers):
            k_rep = layer.keys.repeat_interleave(repeats, dim=0).contiguous()
            v_rep = layer.values.repeat_interleave(repeats, dim=0).contiguous()
            dc.update(k_rep, v_rep, l_idx)
        return dc

    # Legacy tuple[(k, v), ...] used by evcap_external/models/modeling_llama.py
    return tuple(
        (k.repeat_interleave(repeats, dim=0).contiguous(), v.repeat_interleave(repeats, dim=0).contiguous())
        for k, v in past_key_values
    )


class UIDFReferenceScorer:
    """Production KV-cached multi-reference U-IDF and uniform U-NLL scorer on frozen Vicuna/EVCap.

    Validity-fixed v2 semantics (strictly restoring original V5 U-IDF without new H_risk/U-SMI):
      - Single-string `p_after` tokenization matching production `EVCap.prompt_wrap` (V5-S1).
      - Appends EVCap stop token `end_sym="\\n"` in a single tokenization call (V5-S3).
      - Exact word-level chain-rule IDF denominator (`sum_W w_W`, invariant to subword splits; V5-S3).
      - Strictly rejects incompatible pre-fix v1 disk caches via `UIDF_CACHE_SCHEMA_VERSION`.
    """

    CACHE_SCHEMA_VERSION: str = UIDF_CACHE_SCHEMA_VERSION

    def __init__(
        self,
        llama_model: torch.nn.Module,
        tokenizer: Any,
        corpus_idf: TrainingCorpusIDF,
        prompt_builder: EVCapPromptBuilder,
        *,
        ref_batch_size: int = 10,
        cache_dir: str | Path | None = None,
        model_identity_tag: str = "evcap_vicuna7b_fp16",
        end_sym: str = PRODUCTION_END_SYM,
        eos_weight: float = 1.0,
    ) -> None:
        self.llama_model = llama_model
        self.tokenizer = tokenizer
        self.corpus_idf = corpus_idf
        self.prompt_builder = prompt_builder
        self.ref_batch_size = max(1, int(ref_batch_size))
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_identity_tag = str(model_identity_tag)
        self.end_sym = str(end_sym)
        self.eos_weight = float(eos_weight)
        self._empty_baseline_mem: dict[str, dict[str, Any]] = {}

    def _cache_key(self, video_id: str, evidence_captions: Sequence[str], ref_texts: Sequence[str]) -> str:
        return sha256_json(
            {
                "cache_schema_version": self.CACHE_SCHEMA_VERSION,
                "protocol_revision": V5_VALIDITY_REVISION,
                "cache_compat_salt": V5_CACHE_COMPAT_SALT,
                "video_id": str(video_id),
                "evidence": [" ".join(str(c).splitlines()).strip() for c in evidence_captions],
                "refs_sha": sha256_json([" ".join(str(r).splitlines()).strip() for r in ref_texts]),
                "idf_sha": self.corpus_idf.corpus_sha256,
                "tmpl_sha": self.prompt_builder.template_sha256,
                "model_tag": self.model_identity_tag,
                "end_sym": self.end_sym,
                "eos_weight": self.eos_weight,
                "word_chain_rule_norm": True,
                "single_string_p_after": True,
            }
        )

    def _read_validated_cache(self, cp: Path) -> dict[str, Any] | None:
        """Read cache entry ONLY if it matches current validity-fixed schema and protocol salt."""
        if not cp.exists():
            return None
        out = read_json(cp)
        if (
            out.get("cache_schema_version") != self.CACHE_SCHEMA_VERSION
            or out.get("protocol_revision") != V5_VALIDITY_REVISION
            or out.get("cache_compat_salt") != V5_CACHE_COMPAT_SALT
        ):
            return None
        return out

    def is_cached(self, video_id: str, evidence_captions: Sequence[str], ref_texts: Sequence[str]) -> bool:
        """Return True iff a schema-validated contrastive U-IDF entry already exists in disk cache."""
        if self.cache_dir is None:
            return False
        key = self._cache_key(video_id, evidence_captions, ref_texts)
        return self._read_validated_cache(self.cache_dir / f"{key[:2]}" / f"{key}.json") is not None

    def _prepare_reference_tensors(
        self,
        references: Sequence[str],
    ) -> list[tuple[list[int], list[float], list[float]]]:
        prepared: list[tuple[list[int], list[float], list[float]]] = []
        for r in references:
            tids, w_num, w_den = self.corpus_idf.word_chain_rule_weights_for_caption(
                str(r),
                self.tokenizer,
                end_sym=self.end_sym,
                eos_weight=self.eos_weight,
            )
            if tids:
                prepared.append((tids, w_num, w_den))
        if not prepared:
            raise ValueError("No valid non-empty tokenized references available for U-IDF scoring.")
        return prepared

    @torch.no_grad()
    def score_raw_kv_cached(
        self,
        prompt_embeds: torch.Tensor,  # [1, L_p, H]
        references: Sequence[str],
    ) -> dict[str, Any]:
        """Score all R references sharing ONE prompt KV-cache prefill pass."""
        dev = prompt_embeds.device
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        prepared = self._prepare_reference_tensors(references)
        prompt_len = int(prompt_embeds.shape[1])

        # Step 1: Single prefill over prompt [1, L_p, H]
        prompt_attn = torch.ones((1, prompt_len), dtype=torch.long, device=dev)
        prefill_out = self.llama_model(
            inputs_embeds=prompt_embeds,
            attention_mask=prompt_attn,
            use_cache=True,
            return_dict=True,
        )
        prompt_kv = prefill_out.past_key_values
        last_prompt_logits = prefill_out.logits[:, -1:, :].float()  # [1, 1, V] predicts y_{r, 0}

        per_ref_idf_lp: list[float] = []
        per_ref_nll_lp: list[float] = []
        per_ref_token_lps: list[list[float]] = []

        # Step 2: Batched continuation over reference chunks of size <= ref_batch_size
        for st in range(0, len(prepared), self.ref_batch_size):
            batch = prepared[st : st + self.ref_batch_size]
            bsz = len(batch)
            max_len = max(len(tids) for tids, _, _ in batch)

            # Target tensor [B, max_len] + exact word-chain-rule num/den weights [B, max_len]
            tgt_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=dev)
            w_num_mat = torch.zeros((bsz, max_len), dtype=torch.float32, device=dev)
            w_den_mat = torch.zeros((bsz, max_len), dtype=torch.float32, device=dev)
            for b_i, (tids, w_num, w_den) in enumerate(batch):
                L = len(tids)
                tgt_ids[b_i, :L] = torch.tensor(tids, dtype=torch.long, device=dev)
                w_num_mat[b_i, :L] = torch.tensor(w_num, dtype=torch.float32, device=dev)
                w_den_mat[b_i, :L] = torch.tensor(w_den, dtype=torch.float32, device=dev)

            if max_len == 1:
                pred_logits = last_prompt_logits.expand(bsz, 1, -1)
            else:
                # Feed y_{r, 0 .. max_len-2} with prompt KV-cache to predict y_{r, 1 .. max_len-1}
                in_ids = tgt_ids[:, :-1]  # [B, max_len - 1]
                in_len = int(in_ids.shape[1])
                full_attn = torch.ones((bsz, prompt_len + in_len), dtype=torch.long, device=dev)
                kv_batch = _repeat_past_key_values(prompt_kv, bsz)
                # Compatibility fix (Linux server transformers 4.46.0, merged from 280a9510):
                # HF LlamaModel returns a legacy tuple from prefill when past_key_values was None,
                # but its forward rejects a raw tuple when use_cache=False. Convert legacy tuple to
                # DynamicCache only for HF PreTrainedModel (custom evcap_external keeps tuple cache).
                if isinstance(kv_batch, tuple) and type(self.llama_model).__module__.startswith("transformers."):
                    try:
                        from transformers.cache_utils import DynamicCache

                        if hasattr(DynamicCache, "from_legacy_cache"):
                            kv_batch = DynamicCache.from_legacy_cache(kv_batch)
                    except Exception:
                        pass
                cont_out = self.llama_model(
                    input_ids=in_ids,
                    attention_mask=full_attn,
                    past_key_values=kv_batch,
                    use_cache=False,
                    return_dict=True,
                )
                step_logits = cont_out.logits.float()  # [B, max_len - 1, V]
                pred_logits = torch.cat([last_prompt_logits.expand(bsz, 1, -1), step_logits], dim=1)

            log_probs = F.log_softmax(pred_logits, dim=-1)  # [B, max_len, V]
            tok_lps = log_probs.gather(dim=-1, index=tgt_ids.unsqueeze(-1)).squeeze(-1)  # [B, max_len]

            for b_i, (tids, _, _) in enumerate(batch):
                L = len(tids)
                lp_row = tok_lps[b_i, :L]
                wn_row = w_num_mat[b_i, :L]
                wd_row = w_den_mat[b_i, :L]
                w_den_sum = float(wd_row.sum().item())
                idf_val = float((wn_row * lp_row).sum().item() / max(w_den_sum, 1e-8))
                nll_val = float(lp_row.mean().item())
                per_ref_idf_lp.append(idf_val)
                per_ref_nll_lp.append(nll_val)
                per_ref_token_lps.append([float(x) for x in lp_row.detach().cpu().tolist()])

        return {
            "raw_idf_logp": float(np.mean(per_ref_idf_lp)),
            "raw_nll_logp": float(np.mean(per_ref_nll_lp)),
            "per_ref_idf_logp": per_ref_idf_lp,
            "per_ref_nll_logp": per_ref_nll_lp,
            "per_ref_token_lps": per_ref_token_lps,
            "n_references": len(prepared),
            "prompt_len": prompt_len,
        }

    @torch.no_grad()
    def score_raw_full_concat(
        self,
        prompt_embeds: torch.Tensor,  # [1, L_p, H]
        references: Sequence[str],
    ) -> dict[str, Any]:
        """Slow reference implementation (full `[prompt, ref]` concat, zero KV-cache) for exactness unit tests."""
        dev = prompt_embeds.device
        prepared = self._prepare_reference_tensors(references)
        prompt_len = int(prompt_embeds.shape[1])
        emb_layer = self.prompt_builder.embed_tokens

        per_ref_idf_lp: list[float] = []
        per_ref_nll_lp: list[float] = []
        for tids, w_num, w_den in prepared:
            L = len(tids)
            t_tensor = torch.tensor([tids], dtype=torch.long, device=dev)
            ref_embs = emb_layer(t_tensor)
            full_embs = torch.cat([prompt_embeds, ref_embs], dim=1)
            attn = torch.ones((1, prompt_len + L), dtype=torch.long, device=dev)
            out = self.llama_model(inputs_embeds=full_embs, attention_mask=attn, use_cache=False, return_dict=True)
            shift_logits = out.logits[0, prompt_len - 1 : prompt_len + L - 1, :].float()
            lp = F.log_softmax(shift_logits, dim=-1).gather(-1, t_tensor[0].unsqueeze(-1)).squeeze(-1)
            wn_t = torch.tensor(w_num, dtype=torch.float32, device=dev)
            wd_t = torch.tensor(w_den, dtype=torch.float32, device=dev)
            per_ref_idf_lp.append(float((wn_t * lp).sum().item() / max(float(wd_t.sum().item()), 1e-8)))
            per_ref_nll_lp.append(float(lp.mean().item()))

        return {
            "raw_idf_logp": float(np.mean(per_ref_idf_lp)),
            "raw_nll_logp": float(np.mean(per_ref_nll_lp)),
            "per_ref_idf_logp": per_ref_idf_lp,
            "per_ref_nll_logp": per_ref_nll_lp,
            "n_references": len(prepared),
            "prompt_len": prompt_len,
        }

    def score_contrastive_u_idf(
        self,
        video_id: str,
        visual_embeds: torch.Tensor,  # [1, 32, H]
        evidence_captions: Sequence[str],
        references: Sequence[str],
    ) -> dict[str, Any]:
        """Compute exact contrastive U_IDF(V, S) = raw_idf(V, S) - raw_idf(V, empty) and U_NLL(V, S)."""
        assert_not_sealed_video_ids([video_id], context="UIDFReferenceScorer.score_contrastive_u_idf")
        key = self._cache_key(video_id, evidence_captions, references)
        if self.cache_dir is not None:
            cp = self.cache_dir / f"{key[:2]}" / f"{key}.json"
            cached = self._read_validated_cache(cp)
            if cached is not None:
                cached["cache_hit"] = True
                return cached

        # 1. Empty-retrieval vision-only baseline (cached per video_id)
        empty_key = self._cache_key(video_id, [], references)
        if empty_key in self._empty_baseline_mem:
            base = self._empty_baseline_mem[empty_key]
        else:
            base_prompt = self.prompt_builder.build(visual_embeds, [])
            base = self.score_raw_kv_cached(base_prompt.prompt_embeds, references)
            self._empty_baseline_mem[empty_key] = base

        # 2. Evidence-conditioned score
        if not evidence_captions:
            cur = base
        else:
            ev_prompt = self.prompt_builder.build(visual_embeds, evidence_captions)
            cur = self.score_raw_kv_cached(ev_prompt.prompt_embeds, references)

        # Compute exact per-reference contrastive differences
        per_ref_u_idf = [
            float(c - b) for c, b in zip(cur["per_ref_idf_logp"], base["per_ref_idf_logp"])
        ]
        per_ref_u_nll = [
            float(c - b) for c, b in zip(cur["per_ref_nll_logp"], base["per_ref_nll_logp"])
        ]
        result = {
            "cache_schema_version": self.CACHE_SCHEMA_VERSION,
            "protocol_revision": V5_VALIDITY_REVISION,
            "cache_compat_salt": V5_CACHE_COMPAT_SALT,
            "video_id": str(video_id),
            "u_idf": float(np.mean(per_ref_u_idf)),
            "u_nll": float(np.mean(per_ref_u_nll)),
            "raw_idf_logp": cur["raw_idf_logp"],
            "raw_nll_logp": cur["raw_nll_logp"],
            "empty_idf_logp": base["raw_idf_logp"],
            "empty_nll_logp": base["raw_nll_logp"],
            "prompt_len": cur["prompt_len"],
            "n_references": cur["n_references"],
            "end_sym": self.end_sym,
            "word_chain_rule_norm": True,
            "cache_key": key,
            "cache_hit": False,
        }
        if self.cache_dir is not None:
            cp = self.cache_dir / f"{key[:2]}" / f"{key}.json"
            atomic_write_json(cp, result)
        return result
