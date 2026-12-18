"""Zero-Extra-FLOP EOS-Calibrated & Intrusion-Penalized Utility Scorer (`U-VBF`).

Fixes the teacher-forcing verbosity blind spot discovered in `U-IDF` and `U-SMI`:
  In a SINGLE KV-cached prefill + batched reference pass (identical compute to `U-IDF`!),
  `UVBFUtilityScorer` jointly computes:
    1. `u_idf`: word-chain-rule IDF weighted reference log-likelihood gain `LL(v, S) - LL(v, empty)`
    2. `h_risk`: unsupported retrieved content-token intrusion probability mass
    3. `eos_suppression`: `max(0, mean_r [log P(EOS | y_r, v, empty) - log P(EOS | y_r, v, S)])`
       Directly penalizes verbose retrieved captions that suppress the natural stopping token `\\n`
       and cause runaway verbosity (`MeanW: 7.36 -> 8.34` on MSR-VTT, `-7.46` CIDEr on MSVD)!
    4. `u_vbf = u_idf - lambda_intrusion * h_risk - lambda_eos * eos_suppression`

Strict cache isolation (`u_vbf_cache_v1` + dedicated salt) prevents any collision with V5 or SC-VRR caches.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_RESEARCH_ROOT = Path(__file__).resolve().parents[3]
_V5_SRC = _RESEARCH_ROOT / "uarcap_next_gen_pytorch" / "src"
if str(_V5_SRC) not in sys.path:
    sys.path.insert(0, str(_V5_SRC))

from uarcap_next_gen.protocol_lock import atomic_write_json, read_json, sha256_json  # noqa: E402
from uarcap_next_gen.u_idf_scorer import (  # noqa: E402
    EVCapPromptBuilder,
    PRODUCTION_END_SYM,
    TrainingCorpusIDF,
    _repeat_past_key_values,
)

UVBF_CACHE_SCHEMA_VERSION = "u_vbf_cache_v1"
UVBF_CACHE_SALT = "vbf_scale_u_vbf_eos_calibrated_v1_20261219"


class UVBFUtilityScorer:
    """KV-cached multi-reference frozen-LLM scorer with zero-extra-FLOP EOS verbosity calibration."""

    def __init__(
        self,
        llama_model: torch.nn.Module,
        tokenizer: Any,
        corpus_idf: TrainingCorpusIDF,
        prompt_builder: EVCapPromptBuilder,
        *,
        lambda_intrusion: float = 1.5,
        lambda_eos: float = 0.5,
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
        self.lambda_intrusion = float(lambda_intrusion)
        self.lambda_eos = float(lambda_eos)
        self.ref_batch_size = max(1, int(ref_batch_size))
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_identity_tag = str(model_identity_tag)
        self.end_sym = str(end_sym)
        self.eos_weight = float(eos_weight)
        self._empty_cache_mem: dict[str, dict[str, Any]] = {}

    def _encode_ids(self, text: str) -> list[int]:
        if not text:
            return []
        enc = self.tokenizer(text, add_special_tokens=False)
        ids = enc["input_ids"] if isinstance(enc, Mapping) else enc.input_ids
        if torch.is_tensor(ids):
            return [int(x) for x in ids.view(-1).tolist()]
        return [int(x) for x in ids]

    def _unsupported_retrieved_token_ids(
        self,
        evidence_captions: Sequence[str],
        references: Sequence[str],
    ) -> list[int]:
        ref_ids: set[int] = set()
        for r in references:
            ref_ids.update(self._encode_ids(" ".join(str(r).splitlines()).strip()))
        special = {
            t
            for t in (
                getattr(self.tokenizer, "pad_token_id", None),
                getattr(self.tokenizer, "bos_token_id", None),
                getattr(self.tokenizer, "eos_token_id", None),
                getattr(self.tokenizer, "unk_token_id", None),
                13,
                29871,
                29889,
            )
            if t is not None
        }
        ret_ids: set[int] = set()
        for c in evidence_captions:
            tids, w_num, _ = self.corpus_idf.word_chain_rule_weights_for_caption(
                str(c), self.tokenizer, end_sym="", eos_weight=0.0
            )
            for tid, wn in zip(tids, w_num):
                if tid not in special and tid not in ref_ids and wn >= 0.5:
                    ret_ids.add(int(tid))
        return sorted(ret_ids)

    def _cache_key(self, video_id: str, evidence_captions: Sequence[str], ref_texts: Sequence[str]) -> str:
        return sha256_json(
            {
                "schema": UVBF_CACHE_SCHEMA_VERSION,
                "salt": UVBF_CACHE_SALT,
                "video_id": str(video_id),
                "evidence": [" ".join(str(c).splitlines()).strip() for c in evidence_captions],
                "refs_sha": sha256_json([" ".join(str(r).splitlines()).strip() for r in ref_texts]),
                "idf_sha": self.corpus_idf.corpus_sha256,
                "tmpl_sha": self.prompt_builder.template_sha256,
                "model_tag": self.model_identity_tag,
                "end_sym": self.end_sym,
                "eos_weight": self.eos_weight,
                "lambda_intrusion": self.lambda_intrusion,
                "lambda_eos": self.lambda_eos,
            }
        )

    def is_cached(self, video_id: str, evidence_captions: Sequence[str], ref_texts: Sequence[str]) -> bool:
        if self.cache_dir is None:
            return False
        k = self._cache_key(video_id, evidence_captions, ref_texts)
        cp = self.cache_dir / k[:2] / f"{k}.json"
        if not cp.exists():
            return False
        d = read_json(cp)
        return d.get("schema") == UVBF_CACHE_SCHEMA_VERSION and d.get("salt") == UVBF_CACHE_SALT

    @torch.no_grad()
    def _score_raw(
        self,
        prompt_embeds: torch.Tensor,  # [1, L_p, H]
        references: Sequence[str],
        *,
        watch_token_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Single KV-cached prefill + batched continuation extracting IDF LL, EOS log-prob, and intrusion probs."""
        dev = prompt_embeds.device
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0

        prepared: list[tuple[list[int], list[float], list[float]]] = []
        for r in references:
            tids, wn, wd = self.corpus_idf.word_chain_rule_weights_for_caption(
                str(r), self.tokenizer, end_sym=self.end_sym, eos_weight=self.eos_weight
            )
            if tids:
                prepared.append((tids, wn, wd))
        if not prepared:
            raise ValueError("No valid references for U-VBF scoring.")

        prompt_len = int(prompt_embeds.shape[1])
        prefill = self.llama_model(
            inputs_embeds=prompt_embeds,
            attention_mask=torch.ones((1, prompt_len), dtype=torch.long, device=dev),
            use_cache=True,
            return_dict=True,
        )
        prompt_kv = prefill.past_key_values
        last_prompt_logits = prefill.logits[:, -1:, :].float()

        watch_t = torch.tensor(list(watch_token_ids), dtype=torch.long, device=dev) if watch_token_ids else None
        per_ref_idf: list[float] = []
        per_ref_eos_lp: list[float] = []
        per_ref_watch_probs: list[torch.Tensor] = []

        for st in range(0, len(prepared), self.ref_batch_size):
            batch = prepared[st : st + self.ref_batch_size]
            bsz = len(batch)
            max_len = max(len(tids) for tids, _, _ in batch)
            tgt_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=dev)
            wn_mat = torch.zeros((bsz, max_len), dtype=torch.float32, device=dev)
            wd_mat = torch.zeros((bsz, max_len), dtype=torch.float32, device=dev)
            for bi, (tids, wn, wd) in enumerate(batch):
                L = len(tids)
                tgt_ids[bi, :L] = torch.tensor(tids, dtype=torch.long, device=dev)
                wn_mat[bi, :L] = torch.tensor(wn, dtype=torch.float32, device=dev)
                wd_mat[bi, :L] = torch.tensor(wd, dtype=torch.float32, device=dev)

            if max_len == 1:
                pred_logits = last_prompt_logits.expand(bsz, 1, -1)
            else:
                in_ids = tgt_ids[:, :-1]
                kv_batch = _repeat_past_key_values(prompt_kv, bsz)
                if isinstance(kv_batch, tuple) and type(self.llama_model).__module__.startswith("transformers."):
                    try:
                        from transformers.cache_utils import DynamicCache

                        if hasattr(DynamicCache, "from_legacy_cache"):
                            kv_batch = DynamicCache.from_legacy_cache(kv_batch)
                    except Exception:
                        pass
                cont = self.llama_model(
                    input_ids=in_ids,
                    attention_mask=torch.ones((bsz, prompt_len + int(in_ids.shape[1])), dtype=torch.long, device=dev),
                    past_key_values=kv_batch,
                    use_cache=False,
                    return_dict=True,
                )
                pred_logits = torch.cat([last_prompt_logits.expand(bsz, 1, -1), cont.logits.float()], dim=1)

            log_probs = F.log_softmax(pred_logits, dim=-1)
            tok_lps = log_probs.gather(dim=-1, index=tgt_ids.unsqueeze(-1)).squeeze(-1)

            for bi, (tids, _, _) in enumerate(batch):
                L = len(tids)
                lp_row = tok_lps[bi, :L]
                per_ref_idf.append(float((wn_mat[bi, :L] * lp_row).sum().item() / max(float(wd_mat[bi, :L].sum().item()), 1e-8)))
                # Exact terminal EOS/newline log-probability (last target token of reference = end_sym!)
                per_ref_eos_lp.append(float(lp_row[L - 1].item()))
                if watch_t is not None:
                    w_probs = torch.exp(log_probs[bi, :L, :].index_select(dim=-1, index=watch_t))
                    per_ref_watch_probs.append(w_probs.detach().cpu())

        return {
            "mean_idf_ll": float(np.mean(per_ref_idf)),
            "mean_eos_lp": float(np.mean(per_ref_eos_lp)),
            "watch_probs": per_ref_watch_probs,
        }

    @torch.no_grad()
    def score_utility(
        self,
        video_id: str,
        visual_embeds: torch.Tensor,
        evidence_captions: Sequence[str],
        references: Sequence[str],
    ) -> dict[str, Any]:
        """Compute `u_idf`, `h_risk`, `eos_suppression`, and `u_vbf` with persistent caching."""
        ck = self._cache_key(video_id, evidence_captions, references)
        if self.cache_dir is not None:
            cp = self.cache_dir / ck[:2] / f"{ck}.json"
            if cp.exists():
                cached = read_json(cp)
                if cached.get("schema") == UVBF_CACHE_SCHEMA_VERSION and cached.get("salt") == UVBF_CACHE_SALT:
                    return {**cached, "cache_hit": True}

        watch_ids = self._unsupported_retrieved_token_ids(evidence_captions, references)
        empty_key = sha256_json(
            {
                "vid": str(video_id),
                "refs_sha": sha256_json(list(references)),
                "watch_sha": sha256_json(watch_ids),
            }
        )
        if empty_key in self._empty_cache_mem:
            base = self._empty_cache_mem[empty_key]
        else:
            p_empty = self.prompt_builder.build(visual_embeds, [])
            base = self._score_raw(p_empty.prompt_embeds, references, watch_token_ids=watch_ids)
            self._empty_cache_mem[empty_key] = base

        if not evidence_captions:
            res = {
                "schema": UVBF_CACHE_SCHEMA_VERSION,
                "salt": UVBF_CACHE_SALT,
                "video_id": str(video_id),
                "u_idf": 0.0,
                "h_risk": 0.0,
                "eos_suppression": 0.0,
                "u_vbf": 0.0,
                "mean_eos_lp_empty": round(float(base["mean_eos_lp"]), 6),
                "mean_eos_lp_evid": round(float(base["mean_eos_lp"]), 6),
                "n_watch_tokens": 0,
                "cache_hit": False,
            }
        else:
            p_ev = self.prompt_builder.build(visual_embeds, evidence_captions)
            ev = self._score_raw(p_ev.prompt_embeds, references, watch_token_ids=watch_ids)
            u_idf = float(ev["mean_idf_ll"] - base["mean_idf_ll"])
            # Exact zero-extra-FLOP EOS suppression penalty: >0 ONLY when evidence suppresses natural EOS!
            eos_supp = max(0.0, float(base["mean_eos_lp"] - ev["mean_eos_lp"]))

            if watch_ids and ev["watch_probs"] and base["watch_probs"]:
                deltas = [
                    float(torch.clamp(ep - bp, min=0.0).sum(dim=-1).mean().item())
                    for ep, bp in zip(ev["watch_probs"], base["watch_probs"])
                ]
                h_risk = float(np.mean(deltas))
            else:
                h_risk = 0.0

            u_vbf = u_idf - self.lambda_intrusion * h_risk - self.lambda_eos * eos_supp
            res = {
                "schema": UVBF_CACHE_SCHEMA_VERSION,
                "salt": UVBF_CACHE_SALT,
                "video_id": str(video_id),
                "u_idf": round(u_idf, 6),
                "h_risk": round(h_risk, 6),
                "eos_suppression": round(eos_supp, 6),
                "u_vbf": round(u_vbf, 6),
                "mean_eos_lp_empty": round(float(base["mean_eos_lp"]), 6),
                "mean_eos_lp_evid": round(float(ev["mean_eos_lp"]), 6),
                "n_watch_tokens": len(watch_ids),
                "cache_hit": False,
            }

        if self.cache_dir is not None:
            cp = self.cache_dir / ck[:2] / f"{ck}.json"
            cp.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(cp, res)
        return res
