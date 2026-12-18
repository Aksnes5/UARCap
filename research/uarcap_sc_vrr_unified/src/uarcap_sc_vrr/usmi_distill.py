"""Multi-Reference Generation Utility Distillation (`U-IDF` vs `U-SMI`) + `EC-MULD` Trainer & Unified DiD Evaluator.

Strictly preserves scientific separation (P0.6 / P0.7 / P1):
  - `u_idf`: exact validity-fixed word-chain-rule + `end_sym="\\n"` score (NO `H_risk`).
  - `u_smi`: `u_idf - lambda_intrusion * h_risk`, where `h_risk` reads unsupported retrieved-token
    probability mass directly from the ALREADY-COMPUTED `[B, L, V]` logits (zero extra LLM passes!).
  - Uses dedicated cache schema `u_smi_cache_v1` + `SC_VRR_U_SMI_CACHE_SALT` so new `U-SMI` caches
    NEVER collide with Branch 1's `u_idf_cache_v2_validity_fixed`!
  - Implements:
      1. `run_gate0r_proxy_discrimination`: minimal discriminating Gate 0R (`U-NLL` vs `U-IDF` vs `U-SMI` vs `X-CLIP`)
      2. `run_gate1b_patch_residual_probe`: minimal discriminating Gate 1b probing `I: [196, 512]` `UR-MaxSim` signal
      3. `run_unified_sc_vrr_train_and_eval`: resumable `EC-MULD` training, same-pool equal-compute baselines,
         nested-corpus scaling evaluation, and 10,000-resample source-clustered paired DiD bootstrap!
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .expansion_pool import ExpansionCompetitionPool, ExpansionCompetitionPoolBuilder
from .protocol import (
    SC_VRR_PROTOCOL_REVISION,
    SC_VRR_U_SMI_CACHE_SALT,
    assert_not_sealed_video_ids,
    atomic_write_json,
    ensure_v5_validity_src_on_path,
    load_unified_protocol_lock,
    read_json,
    sha256_file,
    sha256_json,
    utc_now_iso,
)
from .sc_vrr_model import (
    SC_VRR_ARM_SPECS,
    SCVRRRetrieverTorch,
    SamePoolBaselineSuite,
)
from .xclip_features import ChunkedHubnessCalibrator, CorpusHubnessStats, MultiAspectVisualQuery

ensure_v5_validity_src_on_path()
from uarcap_next_gen.gate2_runner import source_clustered_paired_bootstrap  # noqa: E402
from uarcap_next_gen.gates_runner import _pair_tie_rate_1d, spearman_corr_1d  # noqa: E402
from uarcap_next_gen.gpu_ledger import PersistentGPUBudgetLedger  # noqa: E402
from uarcap_next_gen.server_loaders import safe_torch_load  # noqa: E402
from uarcap_next_gen.u_idf_scorer import (  # noqa: E402
    EVCapPromptBuilder,
    PRODUCTION_END_SYM,
    TrainingCorpusIDF,
    _repeat_past_key_values,
)

USMI_CACHE_SCHEMA_VERSION = "u_smi_cache_v1"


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

        # 1. Empty baseline: cache full log-prob tables only in memory if watch_ids needed, or reuse scalars
        empty_key = self._cache_key(video_id, [], references)
        base_prompt = self.prompt_builder.build(visual_embeds, [])
        if empty_key in self._empty_baseline_mem and not unsup_ids:
            base = self._empty_baseline_mem[empty_key]
        else:
            base = self._score_raw_with_optional_intrusion(
                base_prompt.prompt_embeds,
                references,
                watch_token_ids=unsup_ids if unsup_ids else None,
            )
            if not unsup_ids:
                self._empty_baseline_mem[empty_key] = base

        # 2. Evidence-conditioned forward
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
# Minimal Discriminating GPU Gate 0R: Unweighted NLL vs Fixed U-IDF vs U-SMI
# ---------------------------------------------------------------------------

def run_gate0r_proxy_discrimination(
    *,
    video_items: Sequence[Mapping[str, Any]],
    scorer: USMIGenerationUtilityScorer,
    get_visual_embeds_fn: Callable[[str], torch.Tensor],
    generate_and_cider_fn: Callable[[str, Sequence[str], Sequence[str]], float],
    output_dir: str | Path,
    ledger: PersistentGPUBudgetLedger | None = None,
) -> dict[str, Any]:
    """Minimal discriminating Gate 0R comparing Unweighted NLL, Validity-Fixed U-IDF, U-SMI (+ H_risk), & Raw X-CLIP."""
    assert_not_sealed_video_ids([str(it["video_id"]) for it in video_items], context="run_gate0r_proxy_discrimination")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = load_unified_protocol_lock()
    th = lock["discriminating_gates"]["gate0r_proxy_discriminate"]

    rhos = {"u_nll": [], "u_idf": [], "u_smi": [], "xclip": []}
    top1_ciders = {"orig": [], "u_nll": [], "u_idf": [], "u_smi": []}
    tie_rates: list[float] = []
    h_risk_means: list[float] = []

    for it in video_items:
        vid = str(it["video_id"])
        refs = [str(r) for r in it["references"]]
        vis = get_visual_embeds_fn(vid)
        csets = list(it["candidate_sets"])
        vals_nll, vals_idf, vals_smi, vals_xc, vals_cider = [], [], [], [], []

        for cs in csets:
            caps = [str(c) for c in cs["captions"]]
            if ledger is not None:
                if scorer.is_cached(vid, caps, refs):
                    ledger.record_u_idf_cache_hit()
                else:
                    ledger.reserve_u_idf_pass()
            t0 = time.perf_counter()
            u_res = scorer.score_utility(vid, vis, caps, refs)
            if ledger is not None and not u_res.get("cache_hit", False):
                ledger.record_u_idf_completion(time.perf_counter() - t0, 0.0)
            vals_nll.append(float(u_res["u_nll"]))
            vals_idf.append(float(u_res["u_idf"]))
            vals_smi.append(float(u_res["u_smi"]))
            h_risk_means.append(float(u_res["h_risk"]))
            vals_xc.append(float(cs["xclip_mean_score"]))

            if cs.get("cider_5beam") is not None:
                c_val = float(cs["cider_5beam"])
                if ledger is not None:
                    ledger.record_beam5_cache_hit()
            else:
                if ledger is not None:
                    ledger.reserve_beam5_decode()
                tb = time.perf_counter()
                c_val = float(generate_and_cider_fn(vid, caps, refs))
                if ledger is not None:
                    ledger.record_beam5_completion(time.perf_counter() - tb, 0.0)
            vals_cider.append(c_val)

        rhos["u_nll"].append(spearman_corr_1d(vals_nll, vals_cider))
        rhos["u_idf"].append(spearman_corr_1d(vals_idf, vals_cider))
        rhos["u_smi"].append(spearman_corr_1d(vals_smi, vals_cider))
        rhos["xclip"].append(spearman_corr_1d(vals_xc, vals_cider))
        tie_rates.append(_pair_tie_rate_1d(vals_cider))

        top1_ciders["orig"].append(vals_cider[0])
        top1_ciders["u_nll"].append(vals_cider[int(np.argmax(vals_nll))])
        top1_ciders["u_idf"].append(vals_cider[int(np.argmax(vals_idf))])
        top1_ciders["u_smi"].append(vals_cider[int(np.argmax(vals_smi))])

    mean_rhos = {k: round(float(np.mean(v)), 6) for k, v in rhos.items()}
    best_proxy = "u_smi" if mean_rhos["u_smi"] >= mean_rhos["u_idf"] else "u_idf"
    best_rho = max(mean_rhos["u_smi"], mean_rhos["u_idf"])
    if best_rho >= float(th["pass_min_spearman_rho"]):
        verdict = "GATE0R_PASS_DISTILL"
    elif best_rho < float(th["kill_all_proxies_below_rho"]):
        verdict = "GATE0R_KILL_PROXY_PIVOT_RLOO_LITE"
    else:
        verdict = "GATE0R_MODERATE_DISTILL_PLUS_OPTIONAL_RLOO"

    receipt = {
        "schema_version": "uarcap_sc_vrr_gate0r_receipt_v1",
        "protocol_revision": SC_VRR_PROTOCOL_REVISION,
        "completed_utc": utc_now_iso(),
        "n_videos": len(video_items),
        "mean_within_video_spearman": mean_rhos,
        "mean_cider_pair_tie_rate": round(float(np.mean(tie_rates)), 4),
        "mean_h_risk": round(float(np.mean(h_risk_means)), 6) if h_risk_means else 0.0,
        "top1_cider_means": {k: round(float(np.mean(v)), 4) for k, v in top1_ciders.items()},
        "top1_gains_vs_orig": {
            k: round(float(np.mean(top1_ciders[k]) - np.mean(top1_ciders["orig"])), 4)
            for k in ("u_nll", "u_idf", "u_smi")
        },
        "decision": {
            "verdict": verdict,
            "recommended_distill_signal": best_proxy,
            "u_smi_beats_u_idf": bool(mean_rhos["u_smi"] > mean_rhos["u_idf"]),
        },
    }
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
# Unified End-to-End EC-MULD Training, Same-Pool Baselines & Nested DiD Evaluation
# ---------------------------------------------------------------------------

def run_unified_sc_vrr_train_and_eval(
    *,
    train_queries: Sequence[MultiAspectVisualQuery],
    dev_queries: Sequence[MultiAspectVisualQuery],
    references_by_vid: Mapping[str, Sequence[str]],
    E_source: np.ndarray,
    nested_scale_rows: Mapping[str, np.ndarray],  # e.g. {"10k": ..., "full_isolated": ...}
    caption_lookup_fn: Callable[[int], str],
    clip_source_lookup_fn: Callable[[int], str] | None,
    utility_scorer: USMIGenerationUtilityScorer,
    get_visual_embeds_fn: Callable[[str], torch.Tensor],
    generate_and_cider_fn: Callable[[str, Sequence[str], Sequence[str]], tuple[str, float]],
    output_dir: str | Path,
    small_scale_key: str = "10k",
    large_scale_key: str = "full_isolated",
    k_values: Sequence[int] = (5,),
    arms: Sequence[str] = (
        "orig_xclip_topk",
        "qb_norm_hubness",
        "qb_norm_mmr",
        "equal_param_global_adapter_wres0",
        "text_only_setr_wres0",
        "sc_vrr_u_idf",
        "sc_vrr_u_smi",
    ),
    rank: int = 64,
    epochs: int = 8,
    lr: float = 2e-2,
    pool_m_small: int = 16,
    pool_m_large: int = 32,
    pool_m_patch: int = 16,
    max_pool_size: int = 48,
    n_step_scored_cands: int = 10,
    chunk_size: int = 65536,
    seed: int = 42,
    n_boot: int = 10000,
    device: str = "cpu",
    ledger: PersistentGPUBudgetLedger | None = None,
) -> dict[str, Any]:
    """Full resumable pure-retriever `SC-VRR + EC-MULD` training, same-pool baselines, and nested DiD evaluation."""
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
    teacher_dir = out_root / "ec_muld_teachers"
    ckpt_dir = out_root / "checkpoints"
    eval_cache_dir = out_root / "eval_cache"
    slate_cache_dir = out_root / "slate_gen_cache"
    for d in (stats_dir, teacher_dir, ckpt_dir, eval_cache_dir, slate_cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    dev_t = torch.device(device)
    ref_q_bank = np.stack([q.q_global.detach().cpu().numpy() for q in train_queries], axis=0)

    # 1. Per-scale corpus hubness statistics (computed strictly on train Q_ref, zero dev/test access!)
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

    # 2. Resumable Nested Expansion-Competition Teacher Labeling (`EC-MULD`) emitting BOTH `u_idf` & `u_smi`
    pool_builder = ExpansionCompetitionPoolBuilder(
        m_small=pool_m_small,
        m_large=pool_m_large,
        m_patch=pool_m_patch,
        max_pool_size=max_pool_size,
        chunk_size=chunk_size,
        device=device,
    )
    large_hub = hub_by_scale[large_scale_key]
    small_rows = nested_scale_rows[small_scale_key]
    k_train = max(int(k) for k in k_values)

    teacher_records: list[dict[str, Any]] = []
    for q in train_queries:
        t_path = teacher_dir / f"{q.video_id}.json"
        if t_path.exists():
            rec = read_json(t_path)
            if rec.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT:
                teacher_records.append(rec)
                continue

        pool = pool_builder.build_pool_for_query(
            q,
            E_source,
            small_active_rows=small_rows,
            large_hubness=large_hub,
            caption_lookup_fn=caption_lookup_fn,
            clip_source_lookup_fn=clip_source_lookup_fn,
        )
        refs = list(references_by_vid[q.video_id])
        vis = get_visual_embeds_fn(q.video_id)
        M = len(pool.global_rows)
        cand_order = list(range(min(int(n_step_scored_cands), M)))

        # Pointwise pre-score for BOTH u_idf and u_smi
        pw_idf = np.full((M,), -1.0, dtype=np.float32)
        pw_smi = np.full((M,), -1.0, dtype=np.float32)
        for loc_i in cand_order:
            u_res = utility_scorer.score_utility(q.video_id, vis, [pool.captions[loc_i]], refs)
            pw_idf[loc_i] = float(u_res["u_idf"])
            pw_smi[loc_i] = float(u_res["u_smi"])

        def _build_seq_teacher(pw_arr: np.ndarray, key_name: str) -> list[dict[str, Any]]:
            steps_out: list[dict[str, Any]] = []
            prefix: list[int] = []
            cur_val = 0.0
            for _step in range(min(k_train, len(cand_order))):
                marg = np.full((M,), -1.0, dtype=np.float32)
                for loc_i in cand_order:
                    if loc_i in prefix:
                        continue
                    caps_try = [pool.captions[p] for p in prefix] + [pool.captions[loc_i]]
                    u_r = utility_scorer.score_utility(q.video_id, vis, caps_try, refs)
                    marg[loc_i] = float(u_r[key_name]) - cur_val
                steps_out.append({"prefix": list(prefix), "marginal_u": [float(x) for x in marg.tolist()]})
                avail = [i for i in cand_order if i not in prefix]
                if not avail:
                    break
                best_i = max(avail, key=lambda i: float(marg[i]))
                prefix.append(best_i)
                cur_val = cur_val + float(marg[best_i])
            return steps_out

        rec = {
            "schema_version": "uarcap_sc_vrr_ec_muld_teacher_v1",
            "protocol_revision": SC_VRR_PROTOCOL_REVISION,
            "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
            "video_id": q.video_id,
            "source_id": q.source_id,
            "pool_global_rows": pool.global_rows,
            "pool_local_in_large": pool.local_in_large,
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

    # 3. Train all learnable arms (SC-VRR + Equal-Param Controls) on IDENTICAL expansion pools & compute!
    train_q_by_vid = {q.video_id: q for q in train_queries}
    embed_dim = int(train_queries[0].q_global.shape[-1])
    trained_models: dict[str, SCVRRRetrieverTorch] = {}
    arm_summaries: dict[str, Any] = {}

    for arm in arms:
        if arm not in SC_VRR_ARM_SPECS:
            continue
        spec = SC_VRR_ARM_SPECS[arm]
        ckpt_p = ckpt_dir / f"{arm}.pt"
        model = SCVRRRetrieverTorch(embed_dim=embed_dim, rank=rank, k_max=max(7, k_train), spec=spec).to(dev_t)
        if ckpt_p.exists():
            saved = safe_torch_load(ckpt_p, map_location=str(dev_t))
            if saved.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT:
                model.load_state_dict(saved["state_dict"])
                model.eval()
                trained_models[arm] = model
                arm_summaries[arm] = saved.get("summary", model.export_summary())
                continue

        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-4)
        step_key = "steps_u_idf" if arm == "sc_vrr_u_idf" else "steps_u_smi"
        loss_hist: list[float] = []
        model.train()
        for ep in range(int(epochs)):
            ep_l: list[float] = []
            for rec in teacher_records:
                q = train_q_by_vid[rec["video_id"]]
                g_rows = rec["pool_global_rows"]
                l_locs = rec["pool_local_in_large"]
                p_embs = torch.as_tensor(np.asarray(E_source[g_rows], dtype=np.float32), device=dev_t)
                p_hub = torch.as_tensor(large_hub.hubness_z[l_locs], dtype=torch.float32, device=dev_t)
                teacher_seq = [
                    (list(st["prefix"]), torch.tensor(st["marginal_u"], dtype=torch.float32, device=dev_t))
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
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                model.clamp_nonnegative_penalties_()
                ep_l.append(float(loss.item()))
            loss_hist.append(round(float(np.mean(ep_l)), 6) if ep_l else 0.0)

        model.eval()
        summary = model.export_summary()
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
        trained_models[arm] = model
        arm_summaries[arm] = summary

    # 4. Resumable Multi-Scale Nested Evaluation with Slate Deduplication
    scores_table: dict[str, dict[str, list[float]]] = {a: {} for a in arms}
    means_table: dict[str, dict[str, float]] = {a: {} for a in arms}
    dev_sources = [q.source_id for q in dev_queries]

    for s_key, hb in hub_by_scale.items():
        for k_val in k_values:
            cond = f"{s_key}_k{int(k_val)}"
            # Precompute zero-param baselines in one streaming pass per video
            zero_param_cache: dict[str, dict[str, list[int]]] = {}
            need_zp = any(a in ("orig_xclip_topk", "qb_norm_hubness", "qb_norm_mmr") for a in arms)
            if need_zp:
                for q in dev_queries:
                    zero_param_cache[q.video_id] = SamePoolBaselineSuite.chunked_full_corpus_qb_norm_and_orig(
                        q.q_global.to(dev_t),
                        E_source,
                        hb,
                        k=int(k_val),
                        pool_m=max(64, max_pool_size),
                        chunk_size=chunk_size,
                    )

            for arm in arms:
                a_dir = eval_cache_dir / arm / cond
                a_dir.mkdir(parents=True, exist_ok=True)
                sc_list: list[float] = []
                for q in dev_queries:
                    ev_p = a_dir / f"{q.video_id}.json"
                    if ev_p.exists():
                        er = read_json(ev_p)
                        if er.get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT:
                            sc_list.append(float(er["cider"]))
                            continue

                    if arm in ("orig_xclip_topk", "qb_norm_hubness", "qb_norm_mmr"):
                        sel_rows = zero_param_cache[q.video_id][arm]
                    else:
                        dec = trained_models[arm].chunked_full_corpus_select(
                            q.q_global.to(dev_t),
                            q.I_patches.to(dev_t),
                            E_source,
                            hb,
                            k=int(k_val),
                            chunk_size=chunk_size,
                        )
                        sel_rows = dec.selected_global_rows

                    caps = [str(caption_lookup_fn(r)) for r in sel_rows]
                    refs = list(references_by_vid[q.video_id])
                    s_hash = sha256_json({"salt": SC_VRR_U_SMI_CACHE_SALT, "vid": q.video_id, "caps": caps})
                    sp = slate_cache_dir / f"{s_hash[:2]}" / f"{s_hash}.json"
                    if sp.exists() and read_json(sp).get("cache_compat_salt") == SC_VRR_U_SMI_CACHE_SALT:
                        s_rec = read_json(sp)
                        pred, cider_v = str(s_rec["prediction"]), float(s_rec["cider"])
                    else:
                        pred, cider_v = generate_and_cider_fn(q.video_id, caps, refs)
                        atomic_write_json(
                            sp,
                            {
                                "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
                                "video_id": q.video_id,
                                "captions": caps,
                                "prediction": pred,
                                "cider": float(cider_v),
                            },
                        )
                    atomic_write_json(
                        ev_p,
                        {
                            "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
                            "arm": arm,
                            "condition": cond,
                            "video_id": q.video_id,
                            "source_id": q.source_id,
                            "selected_global_rows": sel_rows,
                            "captions": caps,
                            "prediction": pred,
                            "cider": float(cider_v),
                        },
                    )
                    sc_list.append(float(cider_v))
                scores_table[arm][cond] = sc_list
                means_table[arm][cond] = round(float(np.mean(sc_list)), 4)

    # 5. Four-Pillar Scaling Analysis: Absolute, Expansion Gain (L-S), Method Scaling DiD, & Small Retention Guard!
    did_report: dict[str, Any] = {}
    k_primary = int(k_values[0])
    c_small = f"{small_scale_key}_k{k_primary}"
    c_large = f"{large_scale_key}_k{k_primary}"

    if c_small in scores_table.get("orig_xclip_topk", {}) and c_large in scores_table.get("orig_xclip_topk", {}):
        orig_exp_per_vid = [
            float(l - s)
            for l, s in zip(scores_table["orig_xclip_topk"][c_large], scores_table["orig_xclip_topk"][c_small])
        ]
        for arm in arms:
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
            did_report[arm] = {
                "small_mean": means_table[arm][c_small],
                "large_mean": means_table[arm][c_large],
                "expansion_gain_L_minus_S": round(float(np.mean(arm_exp_per_vid)), 4),
                "abs_large_vs_orig": boot_abs,
                "small_retention_vs_orig": boot_small,
                "did_scaling_contribution_vs_orig": boot_did,
                "passes_small_retention_guard": bool(boot_small["mean_diff"] >= -0.15),
            }

    receipt = {
        "schema_version": "uarcap_sc_vrr_unified_shootout_receipt_v1",
        "protocol_revision": SC_VRR_PROTOCOL_REVISION,
        "cache_compat_salt": SC_VRR_U_SMI_CACHE_SALT,
        "completed_utc": utc_now_iso(),
        "pure_retriever_default": True,
        "n_train_videos": len(train_queries),
        "n_dev_videos": len(dev_queries),
        "arm_summaries": arm_summaries,
        "summary_cider_means": means_table,
        "four_pillar_scaling_did_analysis": did_report,
    }
    atomic_write_json(out_root / "UNIFIED_SC_VRR_SHOOTOUT_RECEIPT.json", receipt)
    return receipt
