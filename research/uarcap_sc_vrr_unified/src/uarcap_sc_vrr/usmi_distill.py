"""Multi-Reference Generation Utility Distillation (`U-IDF` vs `U-SMI`) + `EC-MULD` Trainer & Unified 8-Arm DiD Evaluator.

Strictly preserves scientific separation (P0.6 / P0.7 / P1 / P2):
  - `u_idf`: exact validity-fixed word-chain-rule + `end_sym="\\n"` score (NO `H_risk`).
  - `u_smi`: `u_idf - lambda_intrusion * h_risk`, where `h_risk` reads unsupported retrieved-token
    probability mass directly from ALREADY-COMPUTED `[B, L, V]` logits (zero extra LLM passes!).
  - Exact empty-baseline prewarming (`prewarm_empty_baseline`) evaluates the empty prompt ONCE per
    video with the union of pool unsupported token IDs, cutting LLM forward passes by 2x with
    0.0 numerical difference!
  - Uses dedicated cache schema `u_smi_cache_v1` + `SC_VRR_U_SMI_CACHE_SALT` so new `U-SMI` caches
    NEVER collide with Branch 1's `u_idf_cache_v2_validity_fixed`!
  - Uses `PersistentBeam5GenerationCache` keyed across all 7 scientific identity axes (model,
    prompt, ordered candidates, beam config, references, scorer protocol, validity salt) so Gate 0R
    and Phase 2 safely reuse exact 5-beam decodes while strictly rejecting incompatible caches!
  - Formally integrates ALL 8 locked arms including REAL validity-fixed V5 `v5_sc_vrss_fixed`
    (`MultiAspectQueryAdapterTorch` + `XCLIPStage2Conditioner` + `VisualResidualSetSelectorTorch`)
    on identical train sources, dev set, nested corpora, candidate pools, generator, scorer, and epochs.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .beam5_cache import (
    Beam5CacheIdentity,
    PersistentBeam5GenerationCache,
    normalize_caption_list,
)
from .expansion_pool import ExpansionCompetitionPool, ExpansionCompetitionPoolBuilder
from .protocol import (
    SC_VRR_PROTOCOL_REVISION,
    SC_VRR_U_SMI_CACHE_SALT,
    V5_CACHE_COMPAT_SALT,
    assert_not_sealed_video_ids,
    atomic_write_json,
    ensure_v5_validity_src_on_path,
    load_unified_protocol_lock,
    read_json,
    sha256_json,
    utc_now_iso,
)
from .sc_vrr_model import (
    SC_VRR_ARM_SPECS,
    SCVRRRetrieverTorch,
    SamePoolBaselineSuite,
    UNIFIED_ALL_ARMS,
    UNIFIED_ZERO_PARAM_ARMS,
)
from .v5_sc_vrss_arm import (
    compute_or_load_v5_scale_stats,
    select_rows_with_v5_sc_vrss_fixed,
    train_or_load_v5_sc_vrss_fixed_arm,
)
from .xclip_features import ChunkedHubnessCalibrator, CorpusHubnessStats, MultiAspectVisualQuery

ensure_v5_validity_src_on_path()
from uarcap_next_gen.gate2_runner import source_clustered_paired_bootstrap  # noqa: E402
from uarcap_next_gen.gates_runner import _pair_tie_rate_1d, spearman_corr_1d  # noqa: E402
from uarcap_next_gen.gpu_ledger import PersistentGPUBudgetLedger  # noqa: E402
from uarcap_next_gen.sc_vrss_torch import XCLIPStage2Conditioner  # noqa: E402
from uarcap_next_gen.server_loaders import safe_torch_load  # noqa: E402
from uarcap_next_gen.u_idf_scorer import (  # noqa: E402
    EVCapPromptBuilder,
    PRODUCTION_END_SYM,
    TrainingCorpusIDF,
    _repeat_past_key_values,
)

USMI_CACHE_SCHEMA_VERSION = "u_smi_cache_v1"


def _cur_cuda_vram_gib() -> float:
    if torch.cuda.is_available():
        try:
            return float(torch.cuda.max_memory_allocated() / (1024.0 ** 3))
        except Exception:
            return 0.0
    return 0.0


def _default_test_beam5_identity(prompt_template_sha256: str = "synthetic_local_test") -> Beam5CacheIdentity:
    return Beam5CacheIdentity(
        evcap_checkpoint_sha256="local_test_only",
        evcap_model_file_sha256="local_test_only",
        vicuna_tokenizer_sha256="local_test_only",
        model_dtype="torch.float32",
        prompt_template_sha256=str(prompt_template_sha256),
        official_ptb_verified=False,
        idf_df_sha256="local_test_only",
        idf_corpus_ids_sha256="local_test_only",
        idf_n_corpus_videos=0,
        cache_compat_salt=V5_CACHE_COMPAT_SALT,
    )


def _select_origin_balanced_candidates(pool: ExpansionCompetitionPool, n_take: int) -> list[int]:
    """Round-robin interleave `small_incumbent`, `expansion_newcomer`, and `patch_deep` candidates.

    Guarantees all three expansion-competition origins are represented inside the LLM-labeled subset!
    """
    M = len(pool.global_rows)
    limit = min(int(n_take), M)
    buckets: dict[str, list[int]] = {
        "small_incumbent": [],
        "expansion_newcomer": [],
        "patch_deep": [],
    }
    other: list[int] = []
    for idx, tag in enumerate(pool.origin_tags):
        if tag in buckets:
            buckets[tag].append(idx)
        else:
            other.append(idx)

    chosen: list[int] = []
    seen: set[int] = set()
    cursors = {k: 0 for k in buckets}
    order_keys = ("small_incumbent", "expansion_newcomer", "patch_deep")
    while len(chosen) < limit:
        progressed = False
        for k in order_keys:
            b = buckets[k]
            if cursors[k] < len(b):
                c = b[cursors[k]]
                cursors[k] += 1
                if c not in seen:
                    seen.add(c)
                    chosen.append(c)
                    progressed = True
                    if len(chosen) >= limit:
                        break
        if not progressed:
            break
    for c in other + list(range(M)):
        if len(chosen) >= limit:
            break
        if c not in seen:
            seen.add(c)
            chosen.append(c)
    return chosen


class USMIGenerationUtilityScorer:
    """KV-cached multi-reference scorer emitting BOTH validity-fixed `U-IDF` AND new `U-SMI (+ H_risk)`.

    Inherits Linux `transformers 4.46.0` `DynamicCache.from_legacy_cache` fix and single-string
    `EVCapPromptBuilder` + `end_sym="\\n"` + exact word-chain-rule IDF normalization from Branch 1.
    """

    CACHE_SCHEMA_VERSION: str = USMI_CACHE_SCHEMA_VERSION

    def __init__(
        self,
        llama_model: torch.nn.Module,
        tokenizer: Any,
        corpus_idf: TrainingCorpusIDF,
        prompt_builder: EVCapPromptBuilder,
        *,
        lambda_intrusion: float = 1.5,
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
        self.ref_batch_size = max(1, int(ref_batch_size))
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_identity_tag = str(model_identity_tag)
        self.end_sym = str(end_sym)
        self.eos_weight = float(eos_weight)
        self._empty_baseline_mem: dict[str, dict[str, Any]] = {}
        self._prewarmed_empty_mem: dict[str, dict[str, Any]] = {}
        self._prewarmed_order: list[str] = []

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
        """Identify content token IDs present in retrieved `evidence_captions` but in ZERO `references`."""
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
                13,  # <0x0A>
                29871,  # ▁
                29889,  # .
            )
            if t is not None
        }
        ret_ids: set[int] = set()
        for c in evidence_captions:
            tids, w_num, _ = self.corpus_idf.word_chain_rule_weights_for_caption(
                str(c), self.tokenizer, end_sym="", eos_weight=0.0
            )
            # Focus intrusion check on content/rare tokens (IDF weight >= 0.5) so stopwords don't dominate H_risk
            for tid, wn in zip(tids, w_num):
                if tid not in special and tid not in ref_ids and wn >= 0.5:
                    ret_ids.add(int(tid))
        return sorted(ret_ids)

    def _cache_key(self, video_id: str, evidence_captions: Sequence[str], ref_texts: Sequence[str]) -> str:
        return sha256_json(
            {
                "cache_schema_version": self.CACHE_SCHEMA_VERSION,
                "protocol_revision": SC_VRR_PROTOCOL_REVISION,
                "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
                "video_id": str(video_id),
                "evidence": [" ".join(str(c).splitlines()).strip() for c in evidence_captions],
                "refs_sha": sha256_json([" ".join(str(r).splitlines()).strip() for r in ref_texts]),
                "idf_sha": self.corpus_idf.corpus_sha256,
                "tmpl_sha": self.prompt_builder.template_sha256,
                "model_tag": self.model_identity_tag,
                "end_sym": self.end_sym,
                "eos_weight": self.eos_weight,
                "lambda_intrusion": self.lambda_intrusion,
            }
        )

    def _read_validated_cache(self, cp: Path) -> dict[str, Any] | None:
        if not cp.exists():
            return None
        out = read_json(cp)
        if (
            out.get("cache_schema_version") != self.CACHE_SCHEMA_VERSION
            or out.get("cache_compat_salt") != SC_VRR_U_SMI_CACHE_SALT
        ):
            return None
        return out

    def is_cached(self, video_id: str, evidence_captions: Sequence[str], ref_texts: Sequence[str]) -> bool:
        if self.cache_dir is None:
            return False
        key = self._cache_key(video_id, evidence_captions, ref_texts)
        return self._read_validated_cache(self.cache_dir / f"{key[:2]}" / f"{key}.json") is not None

    @torch.no_grad()
    def _score_raw_with_optional_intrusion(
        self,
        prompt_embeds: torch.Tensor,  # [1, L_p, H]
        references: Sequence[str],
        *,
        watch_token_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Single KV-cached prefill + batched continuation computing word-chain-rule IDF, NLL, and watch probs."""
        dev = prompt_embeds.device
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0

        prepared: list[tuple[list[int], list[float], list[float]]] = []
        for r in references:
            tids, wn, wd = self.corpus_idf.word_chain_rule_weights_for_caption(
                str(r), self.tokenizer, end_sym=self.end_sym, eos_weight=self.eos_weight
            )
            if tids:
                prepared.append((tids, wn, wd))
        if not prepared:
            raise ValueError("No valid references provided for U-SMI scoring.")

        prompt_len = int(prompt_embeds.shape[1])
        prompt_attn = torch.ones((1, prompt_len), dtype=torch.long, device=dev)
        prefill_out = self.llama_model(
            inputs_embeds=prompt_embeds,
            attention_mask=prompt_attn,
            use_cache=True,
            return_dict=True,
        )
        prompt_kv = prefill_out.past_key_values
        last_prompt_logits = prefill_out.logits[:, -1:, :].float()

        watch_t = (
            torch.tensor(list(watch_token_ids), dtype=torch.long, device=dev)
            if watch_token_ids
            else None
        )

        per_ref_idf: list[float] = []
        per_ref_nll: list[float] = []
        per_ref_watch_probs: list[torch.Tensor] = []  # each [L_r, |watch|] on CPU float32

        for st in range(0, len(prepared), self.ref_batch_size):
            batch = prepared[st : st + self.ref_batch_size]
            bsz = len(batch)
            max_len = max(len(tids) for tids, _, _ in batch)

            tgt_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=dev)
            w_num_mat = torch.zeros((bsz, max_len), dtype=torch.float32, device=dev)
            w_den_mat = torch.zeros((bsz, max_len), dtype=torch.float32, device=dev)
            for bi, (tids, wn, wd) in enumerate(batch):
                L = len(tids)
                tgt_ids[bi, :L] = torch.tensor(tids, dtype=torch.long, device=dev)
                w_num_mat[bi, :L] = torch.tensor(wn, dtype=torch.float32, device=dev)
                w_den_mat[bi, :L] = torch.tensor(wd, dtype=torch.float32, device=dev)

            if max_len == 1:
                pred_logits = last_prompt_logits.expand(bsz, 1, -1)
            else:
                in_ids = tgt_ids[:, :-1]
                in_len = int(in_ids.shape[1])
                full_attn = torch.ones((bsz, prompt_len + in_len), dtype=torch.long, device=dev)
                kv_batch = _repeat_past_key_values(prompt_kv, bsz)
                # Server Linux transformers 4.46.0 compatibility (from 280a9510)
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
                pred_logits = torch.cat([last_prompt_logits.expand(bsz, 1, -1), cont_out.logits.float()], dim=1)

            log_probs = F.log_softmax(pred_logits, dim=-1)  # [B, max_len, V]
            tok_lps = log_probs.gather(dim=-1, index=tgt_ids.unsqueeze(-1)).squeeze(-1)

            for bi, (tids, _, _) in enumerate(batch):
                L = len(tids)
                lp_row = tok_lps[bi, :L]
                wn_row = w_num_mat[bi, :L]
                wd_row = w_den_mat[bi, :L]
                per_ref_idf.append(float((wn_row * lp_row).sum().item() / max(float(wd_row.sum().item()), 1e-8)))
                per_ref_nll.append(float(lp_row.mean().item()))
                if watch_t is not None:
                    # Extract probability mass on unsupported retrieved tokens from ALREADY-COMPUTED log_probs!
                    wp = log_probs[bi, :L, :].index_select(dim=-1, index=watch_t).exp().detach().cpu()
                    per_ref_watch_probs.append(wp)

        return {
            "raw_idf_logp": float(np.mean(per_ref_idf)),
            "raw_nll_logp": float(np.mean(per_ref_nll)),
            "per_ref_idf_logp": per_ref_idf,
            "per_ref_nll_logp": per_ref_nll,
            "per_ref_watch_probs": per_ref_watch_probs,
            "n_references": len(prepared),
            "prompt_len": prompt_len,
        }

    def prewarm_empty_baseline(
        self,
        video_id: str,
        visual_embeds: torch.Tensor,
        references: Sequence[str],
        all_candidate_captions: Sequence[str],
    ) -> bool:
        """Run empty-evidence forward ONCE per video for the union of unsupported pool token IDs.

        Exact 0.0 numerical difference vs recomputing the empty prompt on every slate; cuts total
        LLM forward passes in half with bounded RAM (<500 KB, retains at most 2 videos).
        Returns True if a physical LLM forward was executed, False if already warm.
        """
        assert_not_sealed_video_ids([video_id], context="USMIGenerationUtilityScorer.prewarm_empty_baseline")
        empty_key = self._cache_key(video_id, [], references)
        union_ids = self._unsupported_retrieved_token_ids(all_candidate_captions, references) if all_candidate_captions else []
        existing = self._prewarmed_empty_mem.get(empty_key)
        if existing is not None:
            id_map = existing["watch_id_to_col"]
            if all(tid in id_map for tid in union_ids):
                return False

        base_prompt = self.prompt_builder.build(visual_embeds, [])
        base = self._score_raw_with_optional_intrusion(
            base_prompt.prompt_embeds,
            references,
            watch_token_ids=union_ids if union_ids else None,
        )
        base["watch_id_to_col"] = {int(tid): i for i, tid in enumerate(union_ids)}
        self._prewarmed_empty_mem[empty_key] = base
        if empty_key in self._prewarmed_order:
            self._prewarmed_order.remove(empty_key)
        self._prewarmed_order.append(empty_key)
        while len(self._prewarmed_order) > 2:
            old_k = self._prewarmed_order.pop(0)
            self._prewarmed_empty_mem.pop(old_k, None)
        return True

    def _get_empty_baseline_for_watch_ids(
        self,
        video_id: str,
        visual_embeds: torch.Tensor,
        references: Sequence[str],
        unsup_ids: Sequence[int],
    ) -> dict[str, Any]:
        empty_key = self._cache_key(video_id, [], references)
        warm = self._prewarmed_empty_mem.get(empty_key)
        if warm is not None:
            if not unsup_ids:
                return warm
            id_map = warm["watch_id_to_col"]
            if all(int(tid) in id_map for tid in unsup_ids):
                cols = torch.tensor([id_map[int(tid)] for tid in unsup_ids], dtype=torch.long)
                return {
                    "raw_idf_logp": warm["raw_idf_logp"],
                    "raw_nll_logp": warm["raw_nll_logp"],
                    "per_ref_idf_logp": warm["per_ref_idf_logp"],
                    "per_ref_nll_logp": warm["per_ref_nll_logp"],
                    "per_ref_watch_probs": [wp.index_select(dim=1, index=cols) for wp in warm["per_ref_watch_probs"]],
                    "n_references": warm["n_references"],
                    "prompt_len": warm["prompt_len"],
                }

        if empty_key in self._empty_baseline_mem and not unsup_ids:
            return self._empty_baseline_mem[empty_key]

        base_prompt = self.prompt_builder.build(visual_embeds, [])
        base = self._score_raw_with_optional_intrusion(
            base_prompt.prompt_embeds,
            references,
            watch_token_ids=unsup_ids if unsup_ids else None,
        )
        if not unsup_ids:
            self._empty_baseline_mem[empty_key] = base
        return base

    def score_utility(
        self,
        video_id: str,
        visual_embeds: torch.Tensor,  # [1, N_vis, H]
        evidence_captions: Sequence[str],
        references: Sequence[str],
    ) -> dict[str, Any]:
        """Compute BOTH validity-fixed `u_idf` AND zero-cost intrusion-penalized `u_smi`."""
        assert_not_sealed_video_ids([video_id], context="USMIGenerationUtilityScorer.score_utility")
        key = self._cache_key(video_id, evidence_captions, references)
        if self.cache_dir is not None:
            cp = self.cache_dir / f"{key[:2]}" / f"{key}.json"
            cached = self._read_validated_cache(cp)
            if cached is not None:
                cached["cache_hit"] = True
                return cached

        unsup_ids = self._unsupported_retrieved_token_ids(evidence_captions, references) if evidence_captions else []
        base = self._get_empty_baseline_for_watch_ids(video_id, visual_embeds, references, unsup_ids)

        if not evidence_captions:
            cur = base
            h_risk = 0.0
        else:
            ev_prompt = self.prompt_builder.build(visual_embeds, evidence_captions)
            cur = self._score_raw_with_optional_intrusion(
                ev_prompt.prompt_embeds,
                references,
                watch_token_ids=unsup_ids if unsup_ids else None,
            )
            if unsup_ids and cur["per_ref_watch_probs"] and base["per_ref_watch_probs"]:
                ref_risks = [
                    float(torch.clamp(ps - pe, min=0.0).sum(dim=-1).mean().item())
                    for ps, pe in zip(cur["per_ref_watch_probs"], base["per_ref_watch_probs"])
                ]
                h_risk = float(np.mean(ref_risks))
            else:
                h_risk = 0.0

        u_idf = float(np.mean([c - b for c, b in zip(cur["per_ref_idf_logp"], base["per_ref_idf_logp"])]))
        u_nll = float(np.mean([c - b for c, b in zip(cur["per_ref_nll_logp"], base["per_ref_nll_logp"])]))
        u_smi = float(u_idf - self.lambda_intrusion * h_risk)

        result = {
            "cache_schema_version": self.CACHE_SCHEMA_VERSION,
            "protocol_revision": SC_VRR_PROTOCOL_REVISION,
            "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
            "video_id": str(video_id),
            "u_idf": u_idf,
            "u_nll": u_nll,
            "h_risk": h_risk,
            "u_smi": u_smi,
            "n_unsupported_ret_tokens": len(unsup_ids),
            "lambda_intrusion": self.lambda_intrusion,
            "prompt_len": cur["prompt_len"],
            "n_references": cur["n_references"],
            "cache_key": key,
            "cache_hit": False,
        }
        if self.cache_dir is not None:
            cp = self.cache_dir / f"{key[:2]}" / f"{key}.json"
            atomic_write_json(cp, result)
        return result


# ---------------------------------------------------------------------------
# Gate 0R Cohort Integrity Validator (Strictly Preserves 64 Independent Sources & 8 Distinct Sets)
# ---------------------------------------------------------------------------

def validate_gate0r_cohort_integrity(
    video_items: Sequence[Mapping[str, Any]],
    *,
    enforce_min_sources: int = 64,
    required_sets_per_video: int = 8,
) -> dict[str, Any]:
    """Strictly verify Gate 0R cohort integrity (64 independent sources, 8 distinct sets, zero leakage)."""
    items = list(video_items)
    if not items:
        raise RuntimeError("GATE0R_COHORT_INVALID: 0 video items provided.")

    vids = [str(it["video_id"]) for it in items]
    assert_not_sealed_video_ids(vids, context="validate_gate0r_cohort_integrity")
    if len(set(vids)) != len(vids):
        raise RuntimeError("GATE0R_COHORT_INVALID: duplicate video_ids detected.")

    strict_mode = int(enforce_min_sources) >= 64
    sources: list[str] = []
    for it in items:
        s = str(it.get("source_id", "")).strip()
        if strict_mode and not s:
            raise RuntimeError(f"GATE0R_COHORT_INVALID: video {it['video_id']} missing source_id.")
        sources.append(s or str(it["video_id"]))
    if len(set(sources)) != len(sources):
        raise RuntimeError("GATE0R_COHORT_INVALID: duplicate source_ids violate 1-video-per-source exclusivity.")
    if len(items) < int(enforce_min_sources):
        raise RuntimeError(
            f"GATE0R_COHORT_TOO_SMALL: got {len(items)} independent sources < required {int(enforce_min_sources)}."
        )

    for it in items:
        vid = str(it["video_id"])
        src_full = str(it.get("source_id", "")).strip()
        src_clean = src_full.split("::")[-1].strip() if src_full else ""
        refs = [str(r).strip() for r in it.get("references", []) if str(r).strip()]
        if not refs:
            raise RuntimeError(f"GATE0R_COHORT_INVALID: video {vid} has 0 references.")
        csets = list(it.get("candidate_sets", []))
        if strict_mode and len(csets) != int(required_sets_per_video):
            raise RuntimeError(
                f"GATE0R_COHORT_INVALID: video {vid} has {len(csets)} candidate sets != required {int(required_sets_per_video)}."
            )
        if len(csets) < 2:
            raise RuntimeError(f"GATE0R_COHORT_INVALID: video {vid} has < 2 candidate sets.")
        seen_sets: set[tuple[str, ...]] = set()
        for idx_s, cs in enumerate(csets):
            caps = normalize_caption_list(cs.get("captions", []))
            if not caps or any(not c for c in caps):
                raise RuntimeError(f"GATE0R_COHORT_INVALID: video {vid} set {idx_s} has empty captions.")
            xc = cs.get("xclip_mean_score")
            if xc is None or not math.isfinite(float(xc)):
                raise RuntimeError(f"GATE0R_COHORT_INVALID: video {vid} set {idx_s} missing finite xclip_mean_score.")
            if src_clean:
                for csrc in cs.get("clip_source_ids", []):
                    if str(csrc).strip() in {src_full, src_clean}:
                        raise RuntimeError(
                            f"GATE0R_COHORT_DONOR_LEAK: video {vid} (source {src_clean}) retrieved donor from same source!"
                        )
            ctup = tuple(caps)
            if ctup in seen_sets:
                raise RuntimeError(f"GATE0R_COHORT_DUPLICATE_SET: video {vid} has duplicate candidate set at idx {idx_s}.")
            seen_sets.add(ctup)

    return {
        "valid": True,
        "n_videos": len(items),
        "n_unique_sources": len(set(sources)),
        "strict_64_enforced": strict_mode,
        "required_sets_per_video": int(required_sets_per_video),
    }


# ---------------------------------------------------------------------------
# Minimal Discriminating GPU Gate 0R: Unweighted NLL vs Fixed U-IDF vs U-SMI
# ---------------------------------------------------------------------------

def run_gate0r_proxy_discrimination(
    *,
    video_items: Sequence[Mapping[str, Any]],
    scorer: USMIGenerationUtilityScorer,
    get_visual_embeds_fn: Callable[[str], torch.Tensor],
    generate_and_cider_fn: Callable[[str, Sequence[str], Sequence[str]], tuple[str, float] | float],
    output_dir: str | Path,
    beam5_cache: PersistentBeam5GenerationCache | None = None,
    beam5_identity: Beam5CacheIdentity | None = None,
    enforce_min_sources: int = 64,
    ledger: PersistentGPUBudgetLedger | None = None,
) -> dict[str, Any]:
    """Minimal discriminating Gate 0R comparing Unweighted NLL, Validity-Fixed U-IDF, U-SMI (+ H_risk), & Raw X-CLIP.

    Persists ALL real 5-beam predictions & CIDEr scores into `PersistentBeam5GenerationCache` (keyed
    on model, prompt, ordered candidates, beam config, references, scorer DF/PTB, and validity salt)
    for strictly safe cross-stage reuse!
    """
    lock = load_unified_protocol_lock()
    th = lock["discriminating_gates"]["gate0r_proxy_discriminate"]
    cohort_val = validate_gate0r_cohort_integrity(
        video_items,
        enforce_min_sources=int(enforce_min_sources),
        required_sets_per_video=int(th["n_expansion_slates_per_video"]),
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if beam5_cache is None:
        ident = beam5_identity or _default_test_beam5_identity(scorer.prompt_builder.template_sha256)
        beam5_cache = PersistentBeam5GenerationCache(out_dir / "beam5_gen_cache", ident)

    rhos = {"u_nll": [], "u_idf": [], "u_smi": [], "xclip": []}
    top1_ciders = {"orig": [], "u_nll": [], "u_idf": [], "u_smi": []}
    tie_rates: list[float] = []
    h_risk_means: list[float] = []
    per_slate_rows: list[dict[str, Any]] = []
    beam5_times: list[float] = []
    usmi_times: list[float] = []

    for it in video_items:
        vid = str(it["video_id"])
        refs = [str(r) for r in it["references"]]
        vis = get_visual_embeds_fn(vid)
        csets = list(it["candidate_sets"])
        vals_nll, vals_idf, vals_smi, vals_xc, vals_cider = [], [], [], [], []

        # Exact zero-diff prewarm of empty baseline once per video across all candidate sets!
        all_pool_caps = [str(c) for cs in csets for c in cs["captions"]]
        if any(not scorer.is_cached(vid, [str(c) for c in cs["captions"]], refs) for cs in csets):
            if ledger is not None:
                ledger.reserve_u_idf_pass()
            tw = time.perf_counter()
            did_warm = scorer.prewarm_empty_baseline(vid, vis, refs, all_pool_caps)
            if ledger is not None and did_warm:
                ledger.record_u_idf_completion(time.perf_counter() - tw, _cur_cuda_vram_gib())

        for cs_idx, cs in enumerate(csets):
            caps = [str(c) for c in cs["captions"]]
            if ledger is not None:
                if scorer.is_cached(vid, caps, refs):
                    ledger.record_u_idf_cache_hit()
                else:
                    ledger.reserve_u_idf_pass()
            t0 = time.perf_counter()
            u_res = scorer.score_utility(vid, vis, caps, refs)
            dt_u = time.perf_counter() - t0
            if not u_res.get("cache_hit", False):
                usmi_times.append(dt_u)
                if ledger is not None:
                    ledger.record_u_idf_completion(dt_u, _cur_cuda_vram_gib())

            vals_nll.append(float(u_res["u_nll"]))
            vals_idf.append(float(u_res["u_idf"]))
            vals_smi.append(float(u_res["u_smi"]))
            h_risk_means.append(float(u_res["h_risk"]))
            vals_xc.append(float(cs["xclip_mean_score"]))

            # Strict persistent 5-beam generation cache check (all 7 identity axes verified!)
            cached_gen = beam5_cache.get(vid, caps, refs)
            if cached_gen is not None:
                pred_str = str(cached_gen["prediction"])
                c_val = float(cached_gen["cider_x100"])
                beam_hit = True
                if ledger is not None:
                    ledger.record_beam5_cache_hit()
            elif cs.get("cider_5beam") is not None:
                pred_str = str(cs.get("prediction_5beam", ""))
                c_val = float(cs["cider_5beam"])
                beam_hit = True
                beam5_cache.put(
                    vid,
                    caps,
                    refs,
                    prediction=pred_str,
                    cider_x100=c_val,
                    prediction_recorded=bool(pred_str),
                    source_stage="gate0r_precomputed_cohort",
                )
                if ledger is not None:
                    ledger.record_beam5_cache_hit()
            else:
                if ledger is not None:
                    ledger.reserve_beam5_decode()
                tb = time.perf_counter()
                gen_out = generate_and_cider_fn(vid, caps, refs)
                dt_b = time.perf_counter() - tb
                beam5_times.append(dt_b)
                if isinstance(gen_out, tuple):
                    pred_str = str(gen_out[0])
                    c_val = float(gen_out[1])
                    pred_rec = True
                else:
                    pred_str = ""
                    c_val = float(gen_out)
                    pred_rec = False
                beam5_cache.put(
                    vid,
                    caps,
                    refs,
                    prediction=pred_str,
                    cider_x100=c_val,
                    prediction_recorded=pred_rec,
                    source_stage="gate0r_proxy_discriminate",
                )
                beam_hit = False
                if ledger is not None:
                    ledger.record_beam5_completion(dt_b, _cur_cuda_vram_gib())

            vals_cider.append(c_val)
            per_slate_rows.append(
                {
                    "video_id": vid,
                    "source_id": str(it.get("source_id", vid)),
                    "slate_idx": int(cs_idx),
                    "strategy": str(cs.get("strategy", "")),
                    "ordered_captions": normalize_caption_list(caps),
                    "xclip_mean_score": float(cs["xclip_mean_score"]),
                    "u_nll": float(u_res["u_nll"]),
                    "u_idf": float(u_res["u_idf"]),
                    "u_smi": float(u_res["u_smi"]),
                    "h_risk": float(u_res["h_risk"]),
                    "prediction": pred_str,
                    "cider_5beam": float(c_val),
                    "beam5_cache_hit": bool(beam_hit),
                }
            )

        rhos["u_nll"].append(spearman_corr_1d(vals_nll, vals_cider))
        rhos["u_idf"].append(spearman_corr_1d(vals_idf, vals_cider))
        rhos["u_smi"].append(spearman_corr_1d(vals_smi, vals_cider))
        rhos["xclip"].append(spearman_corr_1d(vals_xc, vals_cider))
        tie_rates.append(_pair_tie_rate_1d(vals_cider))

        top1_ciders["orig"].append(vals_cider[0])
        top1_ciders["u_nll"].append(vals_cider[int(np.argmax(vals_nll))])
        top1_ciders["u_idf"].append(vals_cider[int(np.argmax(vals_idf))])
        top1_ciders["u_smi"].append(vals_cider[int(np.argmax(vals_smi))])

    # Atomic write per-slate audit JSONL
    jsonl_p = out_dir / "GATE0R_PER_SLATE_RESULTS.jsonl"
    tmp_j = jsonl_p.with_suffix(".jsonl.tmp")
    tmp_j.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in per_slate_rows) + "\n", encoding="utf-8")
    tmp_j.replace(jsonl_p)

    mean_rhos = {k: round(float(np.mean(v)), 6) for k, v in rhos.items()}
    best_proxy = "u_smi" if mean_rhos["u_smi"] >= mean_rhos["u_idf"] else "u_idf"
    best_rho = max(mean_rhos["u_smi"], mean_rhos["u_idf"])
    if best_rho >= float(th["pass_min_spearman_rho"]):
        verdict = "GATE0R_PASS_DISTILL"
    elif best_rho < float(th["kill_all_proxies_below_rho"]):
        verdict = "GATE0R_KILL_PROXY_PIVOT_RLOO_LITE"
    else:
        verdict = "GATE0R_MODERATE_DISTILL_PLUS_OPTIONAL_RLOO"

    receipt: dict[str, Any] = {
        "schema_version": "uarcap_sc_vrr_gate0r_receipt_v1",
        "protocol_revision": SC_VRR_PROTOCOL_REVISION,
        "completed_utc": utc_now_iso(),
        "cohort_validation": cohort_val,
        "n_videos": len(video_items),
        "n_slates_total": len(per_slate_rows),
        "per_slate_jsonl_path": str(jsonl_p),
        "mean_within_video_spearman": mean_rhos,
        "mean_cider_pair_tie_rate": round(float(np.mean(tie_rates)), 4),
        "mean_h_risk": round(float(np.mean(h_risk_means)), 6) if h_risk_means else 0.0,
        "top1_cider_means": {k: round(float(np.mean(v)), 4) for k, v in top1_ciders.items()},
        "top1_gains_vs_orig": {
            k: round(float(np.mean(top1_ciders[k]) - np.mean(top1_ciders["orig"])), 4)
            for k in ("u_nll", "u_idf", "u_smi")
        },
        "beam5_cache_stats": beam5_cache.stats(),
        "measured_telemetry": {
            "physical_beam5_decodes": len(beam5_times),
            "mean_beam5_sec": round(float(np.mean(beam5_times)), 5) if beam5_times else 0.0,
            "physical_u_smi_passes": len(usmi_times),
            "mean_u_smi_sec": round(float(np.mean(usmi_times)), 5) if usmi_times else 0.0,
            "peak_cuda_vram_gib": round(_cur_cuda_vram_gib(), 4),
        },
        "decision": {
            "verdict": verdict,
            "recommended_distill_signal": best_proxy,
            "u_smi_beats_u_idf": bool(mean_rhos["u_smi"] > mean_rhos["u_idf"]),
        },
    }
    if ledger is not None:
        ledger.log_event("gate0r_complete", {"verdict": verdict, "mean_within_video_spearman": mean_rhos})
        receipt["budget_ledger_snapshot"] = ledger.snapshot(output_dir_for_disk_audit=out_dir)

    atomic_write_json(out_dir / "GATE0R_PROXY_DISCRIMINATION_RECEIPT.json", receipt)
    return receipt


# ---------------------------------------------------------------------------
# Minimal Discriminating Gate 1b: Frozen Visual Patch Signal Probe (`I` vs `q`)
# ---------------------------------------------------------------------------

def run_gate1b_patch_residual_probe(
    *,
    dev_queries: Sequence[MultiAspectVisualQuery],
    references_by_vid: Mapping[str, Sequence[str]],
    E_source: np.ndarray,
    hubness_stats: CorpusHubnessStats,
    caption_lookup_fn: Callable[[int], str],
    output_dir: str | Path,
    pool_m: int = 128,
    chunk_size: int = 65536,
) -> dict[str, Any]:
    """Minimal Gate 1b probe: verify whether frozen `I: [196, 512]` `UR-MaxSim` discovers reference
    content words missed by frozen global `q_v` Top-M (zero LLM generation cost!).
    """
    assert_not_sealed_video_ids([q.video_id for q in dev_queries], context="run_gate1b_patch_residual_probe")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = load_unified_protocol_lock()
    min_lift = float(lock["discriminating_gates"]["gate1b_patch_residual_probe"]["pass_min_oracle_recall_lift_over_global_q"])

    import re

    word_re = re.compile(r"[a-z]{3,}")
    stopwords = {"the", "and", "with", "that", "this", "from", "are", "for", "his", "her", "into", "over", "while"}

    def _content_words(texts: Sequence[str]) -> set[str]:
        ws: set[str] = set()
        for t in texts:
            ws.update(w for w in word_re.findall(str(t).lower()) if w not in stopwords)
        return ws

    act = hubness_stats.active_row_indices
    N_act = int(len(act))
    m_eff = min(int(pool_m), N_act)

    rec_global: list[float] = []
    rec_patch: list[float] = []
    rec_union: list[float] = []

    for q in dev_queries:
        ref_w = _content_words(references_by_vid.get(q.video_id, []))
        if not ref_w:
            continue
        q_u = F.normalize(q.q_global.float(), dim=-1)
        I_u = F.normalize(q.I_patches.float(), dim=-1)

        g_vals = torch.empty((0,), dtype=torch.float32)
        g_rows = torch.empty((0,), dtype=torch.long)
        p_vals = torch.empty((0,), dtype=torch.float32)
        p_rows = torch.empty((0,), dtype=torch.long)

        for st in range(0, N_act, int(chunk_size)):
            ed = min(N_act, st + int(chunk_size))
            rows_np = act[st:ed]
            ec = F.normalize(torch.as_tensor(np.asarray(E_source[rows_np], dtype=np.float32)), dim=-1)
            r_t = torch.as_tensor(rows_np, dtype=torch.long)
            gs = torch.matmul(ec, q_u)
            ps = torch.matmul(ec, I_u.T).max(dim=1).values

            ck = min(m_eff, ed - st)
            gv, gi = torch.topk(gs, k=ck)
            av = torch.cat([g_vals, gv])
            ar = torch.cat([g_rows, r_t[gi]])
            g_vals, g_idx = torch.topk(av, k=min(m_eff, int(av.numel())))
            g_rows = ar[g_idx]

            pv, pi = torch.topk(ps, k=ck)
            bv = torch.cat([p_vals, pv])
            br = torch.cat([p_rows, r_t[pi]])
            p_vals, p_idx = torch.topk(bv, k=min(m_eff, int(bv.numel())))
            p_rows = br[p_idx]

        gw = _content_words([caption_lookup_fn(int(r)) for r in g_rows.tolist()])
        pw = _content_words([caption_lookup_fn(int(r)) for r in p_rows.tolist()])
        rec_global.append(len(ref_w & gw) / len(ref_w))
        rec_patch.append(len(ref_w & pw) / len(ref_w))
        rec_union.append(len(ref_w & (gw | pw)) / len(ref_w))

    mg = float(np.mean(rec_global)) if rec_global else 0.0
    mp = float(np.mean(rec_patch)) if rec_patch else 0.0
    mu = float(np.mean(rec_union)) if rec_union else 0.0
    lift = mu - mg
    verdict = "GATE1B_SPATIAL_PATCH_PASS" if lift >= min_lift else "GATE1B_TRY_TEMPORAL_16FRAME_FALLBACK"

    receipt = {
        "schema_version": "uarcap_sc_vrr_gate1b_receipt_v1",
        "protocol_revision": SC_VRR_PROTOCOL_REVISION,
        "completed_utc": utc_now_iso(),
        "n_dev_videos": len(rec_global),
        "pool_size_M": m_eff,
        "mean_ref_content_recall_global_q_topM": round(mg, 6),
        "mean_ref_content_recall_patch_max_topM": round(mp, 6),
        "mean_ref_content_recall_union": round(mu, 6),
        "union_recall_lift_over_global_q": round(lift, 6),
        "decision": {
            "verdict": verdict,
            "min_lift_threshold": min_lift,
        },
    }
    atomic_write_json(out_dir / "GATE1B_PATCH_RESIDUAL_PROBE_RECEIPT.json", receipt)
    return receipt


# ---------------------------------------------------------------------------
# Unified End-to-End 8-Arm EC-MULD Training, Real V5 SC-VRSS & Nested DiD Evaluation
# ---------------------------------------------------------------------------

def run_unified_sc_vrr_train_and_eval(
    *,
    train_queries: Sequence[MultiAspectVisualQuery],
    dev_queries: Sequence[MultiAspectVisualQuery],
    references_by_vid: Mapping[str, Sequence[str]],
    E_source: np.ndarray,
    nested_scale_rows: Mapping[str, np.ndarray],  # e.g. {"10k": ..., "100k": ..., "500k": ..., "full_isolated": ...}
    caption_lookup_fn: Callable[[int], str],
    clip_source_lookup_fn: Callable[[int], str] | None,
    utility_scorer: USMIGenerationUtilityScorer,
    get_visual_embeds_fn: Callable[[str], torch.Tensor],
    generate_and_cider_fn: Callable[[str, Sequence[str], Sequence[str]], tuple[str, float]],
    output_dir: str | Path,
    xclip_cond: XCLIPStage2Conditioner | None = None,
    beam5_cache: PersistentBeam5GenerationCache | None = None,
    beam5_identity: Beam5CacheIdentity | None = None,
    small_scale_key: str = "10k",
    large_scale_key: str = "full_isolated",
    k_values: Sequence[int] = (5, 7),
    arms: Sequence[str] = UNIFIED_ALL_ARMS,
    rank: int = 64,
    epochs: int = 8,
    lr: float = 2e-2,
    pool_m_small: int = 16,
    pool_m_large: int = 32,
    pool_m_patch: int = 16,
    max_pool_size: int = 48,
    eval_pool_size: int = 128,
    n_step_scored_cands: int = 10,
    chunk_size: int = 65536,
    seed: int = 42,
    n_boot: int = 10000,
    device: str = "cpu",
    ledger: PersistentGPUBudgetLedger | None = None,
) -> dict[str, Any]:
    """Full resumable 8-arm unified shootout (`SC-VRR`, real `v5_sc_vrss_fixed`, and all 5 strong baselines)."""
    arms_list = [str(a).strip() for a in arms if str(a).strip()]
    unknown_arms = [a for a in arms_list if a not in UNIFIED_ALL_ARMS]
    if unknown_arms:
        raise ValueError(f"Unknown unified arm(s): {unknown_arms}; supported: {list(UNIFIED_ALL_ARMS)}")
    if "v5_sc_vrss_fixed" in arms_list and xclip_cond is None:
        raise ValueError(
            "MISSING_XCLIP_STAGE2_CONDITIONER: arm 'v5_sc_vrss_fixed' requires a real XCLIPStage2Conditioner "
            "(approximations or empty implementations are strictly prohibited)."
        )

    assert_not_sealed_video_ids(
        [q.video_id for q in train_queries] + [q.video_id for q in dev_queries],
        context="run_unified_sc_vrr_train_and_eval",
    )
    train_srcs = {q.source_id for q in train_queries}
    dev_srcs = {q.source_id for q in dev_queries}
    if train_srcs & dev_srcs:
        raise RuntimeError(f"SOURCE_LEAKAGE: train and dev share sources {sorted(train_srcs & dev_srcs)[:5]}")

    out_root = Path(output_dir)
    stats_dir = out_root / "hubness_stats"
    v5_stats_dir = out_root / "v5_scale_stats"
    v5_cond_dir = out_root / "v5_teacher_cond"
    teacher_dir = out_root / "ec_muld_teachers"
    ckpt_dir = out_root / "checkpoints"
    eval_cache_dir = out_root / "eval_cache"
    for d in (stats_dir, v5_stats_dir, v5_cond_dir, teacher_dir, ckpt_dir, eval_cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    if beam5_cache is None:
        ident = beam5_identity or _default_test_beam5_identity(utility_scorer.prompt_builder.template_sha256)
        beam5_cache = PersistentBeam5GenerationCache(out_root / "slate_gen_cache", ident)

    dev_t = torch.device(device)
    ref_q_bank = np.stack([q.q_global.detach().cpu().numpy() for q in train_queries], axis=0)
    k_vals_sorted = sorted({int(k) for k in k_values})
    k_max = max(k_vals_sorted)

    # 1. Per-scale corpus statistics (strictly from train Q_ref, zero dev/test access!)
    hub_cal = ChunkedHubnessCalibrator(k_hub=min(15, len(train_queries)), chunk_size=chunk_size, device=device)
    hub_by_scale: dict[str, CorpusHubnessStats] = {}
    for s_key, act_rows in nested_scale_rows.items():
        pref = f"hub_{s_key}"
        if (stats_dir / f"{pref}.npz").exists() and (stats_dir / f"{pref}_meta.json").exists():
            hub_by_scale[s_key] = CorpusHubnessStats.load(stats_dir, prefix=pref)
        else:
            hb = hub_cal.compute(E_source, ref_q_bank, active_row_indices=act_rows, scale_name=s_key)
            hb.save(stats_dir, prefix=pref)
            hub_by_scale[s_key] = hb

    need_v5 = "v5_sc_vrss_fixed" in arms_list
    v5_scale_stats = (
        compute_or_load_v5_scale_stats(
            E_source=E_source,
            ref_query_bank=ref_q_bank,
            nested_scale_rows=nested_scale_rows,
            stats_dir=v5_stats_dir,
            chunk_size=chunk_size,
            seed=seed,
            device=device,
        )
        if need_v5
        else {}
    )

    # 2. Resumable Nested Expansion-Competition Teacher Labeling (`EC-MULD`) emitting BOTH `u_idf` & `u_smi`
    need_any_learned = any(a not in UNIFIED_ZERO_PARAM_ARMS for a in arms_list)
    large_hub = hub_by_scale[large_scale_key]
    small_rows = nested_scale_rows[small_scale_key]
    teacher_records: list[dict[str, Any]] = []
    usmi_times: list[float] = []

    if need_any_learned:
        pool_builder = ExpansionCompetitionPoolBuilder(
            m_small=pool_m_small,
            m_large=pool_m_large,
            m_patch=pool_m_patch,
            max_pool_size=max_pool_size,
            chunk_size=chunk_size,
            device=device,
        )
        for q in train_queries:
            t_path = teacher_dir / f"{q.video_id}.json"
            if t_path.exists():
                rec = read_json(t_path)
                if (
                    rec.get("schema_version") == "uarcap_sc_vrr_ec_muld_teacher_v2"
                    and rec.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT
                    and int(rec.get("k_train", 0)) >= k_max
                ):
                    teacher_records.append(rec)
                    continue

            t_pool = time.perf_counter()
            pool = pool_builder.build_pool_for_query(
                q,
                E_source,
                small_active_rows=small_rows,
                large_hubness=large_hub,
                caption_lookup_fn=caption_lookup_fn,
                clip_source_lookup_fn=clip_source_lookup_fn,
            )
            if ledger is not None:
                ledger.record_xclip_op(full_scan=False, gpu_sec=time.perf_counter() - t_pool, peak_vram_gib=_cur_cuda_vram_gib())

            refs = list(references_by_vid[q.video_id])
            vis = get_visual_embeds_fn(q.video_id)
            M = len(pool.global_rows)
            cand_order = _select_origin_balanced_candidates(pool, n_step_scored_cands)

            # Exact zero-diff empty baseline prewarm ONCE per training video!
            pool_labeled_caps = [pool.captions[i] for i in cand_order]
            if ledger is not None:
                ledger.reserve_u_idf_pass()
            tw = time.perf_counter()
            did_warm = utility_scorer.prewarm_empty_baseline(q.video_id, vis, refs, pool_labeled_caps)
            if ledger is not None and did_warm:
                ledger.record_u_idf_completion(time.perf_counter() - tw, _cur_cuda_vram_gib())

            def _score_cached_u(caps_try: list[str]) -> dict[str, Any]:
                if ledger is not None:
                    if utility_scorer.is_cached(q.video_id, caps_try, refs):
                        ledger.record_u_idf_cache_hit()
                    else:
                        ledger.reserve_u_idf_pass()
                t0 = time.perf_counter()
                u_r = utility_scorer.score_utility(q.video_id, vis, caps_try, refs)
                dt_u = time.perf_counter() - t0
                if not u_r.get("cache_hit", False):
                    usmi_times.append(dt_u)
                    if ledger is not None:
                        ledger.record_u_idf_completion(dt_u, _cur_cuda_vram_gib())
                return u_r

            # Pointwise pre-score for BOTH validity-fixed u_idf and u_smi
            pw_idf = np.full((M,), -1.0, dtype=np.float32)
            pw_smi = np.full((M,), -1.0, dtype=np.float32)
            for loc_i in cand_order:
                u_res = _score_cached_u([pool.captions[loc_i]])
                pw_idf[loc_i] = float(u_res["u_idf"])
                pw_smi[loc_i] = float(u_res["u_smi"])

            def _build_seq_teacher(pw_arr: np.ndarray, key_name: str) -> list[dict[str, Any]]:
                steps_out: list[dict[str, Any]] = []
                prefix: list[int] = []
                cur_val = 0.0
                for step_i in range(min(k_max, len(cand_order))):
                    avail = [i for i in cand_order if i not in prefix]
                    if not avail:
                        break
                    marg = np.full((M,), -1.0, dtype=np.float32)
                    if step_i == 0:
                        for loc_i in avail:
                            marg[loc_i] = float(pw_arr[loc_i])
                    else:
                        for loc_i in avail:
                            caps_try = [pool.captions[p] for p in prefix] + [pool.captions[loc_i]]
                            u_r = _score_cached_u(caps_try)
                            marg[loc_i] = float(u_r[key_name]) - cur_val
                    steps_out.append(
                        {
                            "prefix": list(prefix),
                            "scored_local": list(avail),
                            "marginal_u": [float(x) for x in marg.tolist()],
                        }
                    )
                    best_i = max(avail, key=lambda i: float(marg[i]))
                    prefix.append(best_i)
                    cur_val = cur_val + float(marg[best_i])
                return steps_out

            rec = {
                "schema_version": "uarcap_sc_vrr_ec_muld_teacher_v2",
                "protocol_revision": SC_VRR_PROTOCOL_REVISION,
                "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
                "k_train": int(k_max),
                "video_id": q.video_id,
                "source_id": q.source_id,
                "pool_global_rows": pool.global_rows,
                "pool_local_in_large": pool.local_in_large,
                "cand_order_scored": cand_order,
                "origin_counts": {
                    "small_incumbent": pool.n_small_incumbents,
                    "expansion_newcomer": pool.n_expansion_newcomers,
                    "patch_deep": pool.n_patch_deep,
                },
                "steps_u_idf": _build_seq_teacher(pw_idf, "u_idf"),
                "steps_u_smi": _build_seq_teacher(pw_smi, "u_smi"),
            }
            atomic_write_json(t_path, rec)
            teacher_records.append(rec)

        if ledger is not None:
            ledger.log_event("teacher_labeling_complete", {"n_train_videos": len(teacher_records), "k_train": k_max})

    # 3. Train ALL learnable arms (`SC-VRR`, equal-param controls, AND real `v5_sc_vrss_fixed`) on identical pools!
    train_q_by_vid = {q.video_id: q for q in train_queries}
    embed_dim = int(train_queries[0].q_global.shape[-1])
    trained_sc_vrr: dict[str, SCVRRRetrieverTorch] = {}
    v5_fixed_ckpt: dict[str, Any] | None = None
    arm_summaries: dict[str, Any] = {}

    for arm in arms_list:
        if arm in UNIFIED_ZERO_PARAM_ARMS:
            arm_summaries[arm] = {
                "arm_name": arm,
                "model_family": "zero_param_baseline",
                "n_trainable_params": 0,
            }
            continue

        if arm == "v5_sc_vrss_fixed":
            assert xclip_cond is not None
            v5_res = train_or_load_v5_sc_vrss_fixed_arm(
                train_queries_by_vid=train_q_by_vid,
                teacher_records=teacher_records,
                E_source=E_source,
                large_v5_stats=v5_scale_stats[large_scale_key],
                xclip_cond=xclip_cond,
                checkpoints_dir=ckpt_dir,
                cond_cache_dir=v5_cond_dir,
                epochs=epochs,
                lr=lr,
                seed=seed,
                device=dev_t,
                ledger=ledger,
                cur_vram_fn=_cur_cuda_vram_gib,
            )
            v5_fixed_ckpt = v5_res["checkpoint"]
            arm_summaries[arm] = v5_res["summary"]
            continue

        spec = SC_VRR_ARM_SPECS[arm]
        ckpt_p = ckpt_dir / f"{arm}.pt"
        inprog_p = ckpt_dir / f"{arm}_inprogress.pt"
        model = SCVRRRetrieverTorch(embed_dim=embed_dim, rank=rank, k_max=max(7, k_max), spec=spec).to(dev_t)
        if ckpt_p.exists():
            saved = safe_torch_load(ckpt_p, map_location=str(dev_t))
            if (
                saved.get("schema_version") == "uarcap_sc_vrr_ckpt_v1"
                and saved.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT
                and saved.get("arm_name") == arm
            ):
                model.load_state_dict(saved["state_dict"])
                model.eval()
                trained_sc_vrr[arm] = model
                arm_summaries[arm] = saved.get("summary", model.export_summary())
                if inprog_p.exists():
                    try:
                        inprog_p.unlink()
                    except OSError:
                        pass
                continue

        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        t_tr = time.perf_counter()
        opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-4)
        step_key = "steps_u_idf" if arm == "sc_vrr_u_idf" else "steps_u_smi"
        loss_hist: list[float] = []
        start_ep = 0
        arm_bwd_steps = 0

        if inprog_p.exists():
            ip = safe_torch_load(inprog_p, map_location=str(dev_t))
            if (
                ip.get("schema_version") == "uarcap_sc_vrr_inprogress_v1"
                and ip.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT
                and ip.get("arm_name") == arm
                and int(ip.get("total_epochs", -1)) == int(epochs)
            ):
                model.load_state_dict(ip["state_dict"])
                opt.load_state_dict(ip["optimizer_state_dict"])
                if ip.get("torch_rng_state") is not None:
                    torch.set_rng_state(ip["torch_rng_state"].cpu())
                if ip.get("numpy_rng_state") is not None:
                    ns = ip["numpy_rng_state"]
                    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), int(ns[2]), int(ns[3]), float(ns[4])))
                start_ep = int(ip.get("completed_epochs", 0))
                loss_hist = list(ip.get("loss_history", []))
                arm_bwd_steps = int(ip.get("retriever_backward_steps_completed", 0))

        def _save_sc_vrr_inprogress(completed_ep: int) -> None:
            ns = np.random.get_state()
            ip_tmp = inprog_p.with_suffix(".pt.tmp")
            torch.save(
                {
                    "schema_version": "uarcap_sc_vrr_inprogress_v1",
                    "protocol_revision": SC_VRR_PROTOCOL_REVISION,
                    "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
                    "arm_name": arm,
                    "completed_epochs": int(completed_ep),
                    "total_epochs": int(epochs),
                    "state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "torch_rng_state": torch.get_rng_state().cpu(),
                    "numpy_rng_state": [ns[0], ns[1].tolist(), int(ns[2]), int(ns[3]), float(ns[4])],
                    "loss_history": list(loss_hist),
                    "retriever_backward_steps_completed": int(arm_bwd_steps),
                },
                ip_tmp,
            )
            ip_tmp.replace(inprog_p)

        model.train()
        for ep_idx in range(start_ep, int(epochs)):
            ep_l: list[float] = []
            for rec in teacher_records:
                q = train_q_by_vid[rec["video_id"]]
                g_rows = rec["pool_global_rows"]
                l_locs = rec["pool_local_in_large"]
                p_embs = torch.as_tensor(np.asarray(E_source[g_rows], dtype=np.float32), device=dev_t)
                p_hub = torch.as_tensor(large_hub.hubness_z[l_locs], dtype=torch.float32, device=dev_t)
                teacher_seq = [
                    (
                        list(st["prefix"]),
                        torch.tensor(st["marginal_u"], dtype=torch.float32, device=dev_t),
                        list(st["scored_local"]) if "scored_local" in st else None,
                    )
                    for st in rec[step_key]
                ]
                opt.zero_grad(set_to_none=True)
                loss = model.ec_muld_listwise_loss(
                    q.q_global.to(dev_t),
                    q.I_patches.to(dev_t),
                    p_embs,
                    p_hub,
                    teacher_seq,
                )
                if ledger is not None:
                    ledger.reserve_retriever_backward_step(arm_name=arm, current_vram_gib=_cur_cuda_vram_gib())
                tb = time.perf_counter()
                try:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    model.clamp_nonnegative_penalties_()
                except Exception as exc:
                    if ledger is not None:
                        ledger.record_retriever_backward_failure(
                            f"{type(exc).__name__}:{exc}",
                            arm_name=arm,
                            peak_vram_gib=_cur_cuda_vram_gib(),
                        )
                    _save_sc_vrr_inprogress(ep_idx)
                    raise
                dt_bwd = time.perf_counter() - tb
                arm_bwd_steps += 1
                if ledger is not None:
                    ledger.record_retriever_backward_completion(dt_bwd, _cur_cuda_vram_gib())
                ep_l.append(float(loss.item()))
            loss_hist.append(round(float(np.mean(ep_l)), 6) if ep_l else 0.0)
            _save_sc_vrr_inprogress(ep_idx + 1)
            if ledger is not None:
                ledger.save()

        model.eval()
        summary = model.export_summary()
        summary["teacher_signal"] = step_key
        summary["epochs"] = int(epochs)
        summary["retriever_backward_steps"] = int(arm_bwd_steps)
        summary["llm_backward_steps"] = 0
        summary["train_sec"] = round(time.perf_counter() - t_tr, 4)
        summary["loss_history"] = loss_hist
        tmp_p = ckpt_p.with_suffix(".pt.tmp")
        torch.save(
            {
                "schema_version": "uarcap_sc_vrr_ckpt_v1",
                "protocol_revision": SC_VRR_PROTOCOL_REVISION,
                "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
                "arm_name": arm,
                "state_dict": model.state_dict(),
                "summary": summary,
            },
            tmp_p,
        )
        tmp_p.replace(ckpt_p)
        if inprog_p.exists():
            try:
                inprog_p.unlink()
            except OSError:
                pass
        trained_sc_vrr[arm] = model
        arm_summaries[arm] = summary

    if ledger is not None:
        ledger.log_event("arm_training_complete", {"arms": arms_list})

    # 4. Resumable Multi-Scale Nested Evaluation with Exact Prefix Retrieval Sharing & Strict 5-Beam Cache
    scores_table: dict[str, dict[str, list[float]]] = {a: {} for a in arms_list}
    means_table: dict[str, dict[str, float]] = {a: {} for a in arms_list}
    dev_sources = [q.source_id for q in dev_queries]
    beam5_times: list[float] = []
    eff_eval_pool_m = max(int(eval_pool_size), int(max_pool_size))

    for s_key, hb in hub_by_scale.items():
        # Retrieve ONCE at k_max per (scale, arm, dev_video); all 8 greedy/top-k arms satisfy exact prefix property!
        retrieved_kmax: dict[str, dict[str, list[int]]] = {a: {} for a in arms_list}

        def _ensure_retrieved(arm_name: str, q_obj: MultiAspectVisualQuery) -> list[int]:
            if q_obj.video_id in retrieved_kmax[arm_name]:
                return retrieved_kmax[arm_name][q_obj.video_id]
            t_ret = time.perf_counter()
            if arm_name in UNIFIED_ZERO_PARAM_ARMS:
                zp = SamePoolBaselineSuite.chunked_full_corpus_qb_norm_and_orig(
                    q_obj.q_global.to(dev_t),
                    E_source,
                    hb,
                    k=k_max,
                    pool_m=eff_eval_pool_m,
                    chunk_size=chunk_size,
                )
                for z_arm in UNIFIED_ZERO_PARAM_ARMS:
                    if z_arm in retrieved_kmax:
                        retrieved_kmax[z_arm][q_obj.video_id] = zp[z_arm]
            elif arm_name == "v5_sc_vrss_fixed":
                assert v5_fixed_ckpt is not None and xclip_cond is not None
                retrieved_kmax[arm_name][q_obj.video_id] = select_rows_with_v5_sc_vrss_fixed(
                    v5_checkpoint=v5_fixed_ckpt,
                    query=q_obj,
                    E_source=E_source,
                    scale_stats=v5_scale_stats[s_key],
                    xclip_cond=xclip_cond,
                    caption_lookup_fn=caption_lookup_fn,
                    k=k_max,
                    pool_size=eff_eval_pool_m,
                    chunk_size=chunk_size,
                    device=dev_t,
                )
            else:
                dec = trained_sc_vrr[arm_name].chunked_full_corpus_select(
                    q_obj.q_global.to(dev_t),
                    q_obj.I_patches.to(dev_t),
                    E_source,
                    hb,
                    k=k_max,
                    chunk_size=chunk_size,
                )
                retrieved_kmax[arm_name][q_obj.video_id] = dec.selected_global_rows
            if ledger is not None:
                ledger.record_xclip_op(full_scan=False, gpu_sec=time.perf_counter() - t_ret, peak_vram_gib=_cur_cuda_vram_gib())
            return retrieved_kmax[arm_name][q_obj.video_id]

        for k_val in k_vals_sorted:
            cond = f"{s_key}_k{int(k_val)}"
            for arm in arms_list:
                a_dir = eval_cache_dir / arm / cond
                a_dir.mkdir(parents=True, exist_ok=True)
                sc_list: list[float] = []
                for q in dev_queries:
                    ev_p = a_dir / f"{q.video_id}.json"
                    if ev_p.exists():
                        er = read_json(ev_p)
                        if (
                            er.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT
                            and er.get("beam5_identity_sha256") == beam5_cache.identity_sha256
                        ):
                            sc_list.append(float(er["cider"]))
                            if ledger is not None:
                                ledger.record_beam5_cache_hit()
                            continue

                    sel_rows = _ensure_retrieved(arm, q)[: int(k_val)]
                    caps = [str(caption_lookup_fn(r)) for r in sel_rows]
                    refs = list(references_by_vid[q.video_id])

                    cached_gen = beam5_cache.get(q.video_id, caps, refs)
                    if cached_gen is not None:
                        pred, cider_v = str(cached_gen["prediction"]), float(cached_gen["cider_x100"])
                        if ledger is not None:
                            ledger.record_beam5_cache_hit()
                    else:
                        if ledger is not None:
                            ledger.reserve_beam5_decode()
                        tb = time.perf_counter()
                        pred, cider_v = generate_and_cider_fn(q.video_id, caps, refs)
                        dt_b = time.perf_counter() - tb
                        beam5_times.append(dt_b)
                        beam5_cache.put(
                            q.video_id,
                            caps,
                            refs,
                            prediction=str(pred),
                            cider_x100=float(cider_v),
                            prediction_recorded=True,
                            source_stage=f"unified_dev_{arm}_{cond}",
                        )
                        if ledger is not None:
                            ledger.record_beam5_completion(dt_b, _cur_cuda_vram_gib())

                    atomic_write_json(
                        ev_p,
                        {
                            "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
                            "beam5_identity_sha256": beam5_cache.identity_sha256,
                            "arm": arm,
                            "condition": cond,
                            "video_id": q.video_id,
                            "source_id": q.source_id,
                            "selected_global_rows": sel_rows,
                            "captions": caps,
                            "prediction": str(pred),
                            "cider": float(cider_v),
                        },
                    )
                    sc_list.append(float(cider_v))
                scores_table[arm][cond] = sc_list
                means_table[arm][cond] = round(float(np.mean(sc_list)), 4)

    # 5. Four-Pillar Scaling Analysis + Direct Head-to-Head Bootstrap (ALL 8 Arms, EVERY k in k_values!)
    did_by_k: dict[str, dict[str, Any]] = {}
    head_to_head_by_k: dict[str, dict[str, Any]] = {}

    for k_val in k_vals_sorted:
        k_tag = f"k{int(k_val)}"
        c_small = f"{small_scale_key}_k{int(k_val)}"
        c_large = f"{large_scale_key}_k{int(k_val)}"
        if c_small in scores_table.get("orig_xclip_topk", {}) and c_large in scores_table.get("orig_xclip_topk", {}):
            orig_exp_per_vid = [
                float(l - s)
                for l, s in zip(scores_table["orig_xclip_topk"][c_large], scores_table["orig_xclip_topk"][c_small])
            ]
            did_k: dict[str, Any] = {}
            for arm in arms_list:
                arm_exp_per_vid = [
                    float(l - s) for l, s in zip(scores_table[arm][c_large], scores_table[arm][c_small])
                ]
                boot_abs = source_clustered_paired_bootstrap(
                    scores_table[arm][c_large],
                    scores_table["orig_xclip_topk"][c_large],
                    dev_sources,
                    n_boot=n_boot,
                    seed=42,
                )
                boot_small = source_clustered_paired_bootstrap(
                    scores_table[arm][c_small],
                    scores_table["orig_xclip_topk"][c_small],
                    dev_sources,
                    n_boot=n_boot,
                    seed=42,
                )
                boot_did = source_clustered_paired_bootstrap(
                    arm_exp_per_vid,
                    orig_exp_per_vid,
                    dev_sources,
                    n_boot=n_boot,
                    seed=42,
                )
                did_k[arm] = {
                    "small_mean": means_table[arm][c_small],
                    "large_mean": means_table[arm][c_large],
                    "expansion_gain_L_minus_S": round(float(np.mean(arm_exp_per_vid)), 4),
                    "abs_large_vs_orig": boot_abs,
                    "small_retention_vs_orig": boot_small,
                    "did_scaling_contribution_vs_orig": boot_did,
                    "passes_small_retention_guard": bool(boot_small["mean_diff"] >= -0.15),
                }
            did_by_k[k_tag] = did_k

            # Direct head-to-head comparisons against primary `sc_vrr_u_smi` on full_isolated!
            if "sc_vrr_u_smi" in scores_table and c_large in scores_table["sc_vrr_u_smi"]:
                h2h_k: dict[str, Any] = {}
                for comp_arm in ("v5_sc_vrss_fixed", "qb_norm_hubness", "equal_param_global_adapter_wres0", "text_only_setr_wres0", "sc_vrr_u_idf"):
                    if comp_arm in scores_table and c_large in scores_table[comp_arm]:
                        h2h_k[f"sc_vrr_u_smi_minus_{comp_arm}"] = source_clustered_paired_bootstrap(
                            scores_table["sc_vrr_u_smi"][c_large],
                            scores_table[comp_arm][c_large],
                            dev_sources,
                            n_boot=n_boot,
                            seed=42,
                        )
                head_to_head_by_k[k_tag] = h2h_k

    k_primary_tag = f"k{int(k_vals_sorted[0])}"
    receipt: dict[str, Any] = {
        "schema_version": "uarcap_sc_vrr_unified_shootout_receipt_v1",
        "protocol_revision": SC_VRR_PROTOCOL_REVISION,
        "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
        "beam5_identity_sha256": beam5_cache.identity_sha256,
        "completed_utc": utc_now_iso(),
        "pure_retriever_default": True,
        "arms_evaluated": arms_list,
        "k_values": k_vals_sorted,
        "scales_evaluated": list(hub_by_scale.keys()),
        "n_train_videos": len(train_queries),
        "n_dev_videos": len(dev_queries),
        "arm_summaries": arm_summaries,
        "summary_cider_means": means_table,
        "four_pillar_scaling_did_analysis": did_by_k.get(k_primary_tag, {}),
        "four_pillar_scaling_did_analysis_by_k": did_by_k,
        "head_to_head_vs_sc_vrr_u_smi_by_k": head_to_head_by_k,
        "beam5_cache_stats": beam5_cache.stats(),
        "measured_telemetry": {
            "physical_beam5_decodes": len(beam5_times),
            "mean_beam5_sec": round(float(np.mean(beam5_times)), 5) if beam5_times else 0.0,
            "physical_u_smi_passes": len(usmi_times),
            "mean_u_smi_sec": round(float(np.mean(usmi_times)), 5) if usmi_times else 0.0,
            "peak_cuda_vram_gib": round(_cur_cuda_vram_gib(), 4),
        },
    }
    if ledger is not None:
        ledger.log_event("unified_eval_complete", {"arms": arms_list, "k_values": k_vals_sorted})
        receipt["budget_ledger_snapshot"] = ledger.snapshot(output_dir_for_disk_audit=out_root)

    atomic_write_json(out_root / "UNIFIED_SC_VRR_SHOOTOUT_RECEIPT.json", receipt)
    return receipt
