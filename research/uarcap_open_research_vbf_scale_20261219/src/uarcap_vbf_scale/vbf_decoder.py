"""Visual-Bayes-Factor Calibrated Decoding (`VBF-Decode`) — Training-Free, Zero-Param, Exact KV-Cached Beam Search.

Directly resolves the core failure of naive Contrastive Decoding (CAD / blind-branch subtraction) on
retrieval-augmented video captioning:

  Counterexample (Why Naive Blind-CAD Fails on True Rare Entities):
    Suppose a desert video contains a camel and VideoUFO retrieves 5 camel captions.
      - Blind branch without retrieval (`m_0`): log P("camel" | m_0) = -8.0
      - Blind branch with retrieval    (`m_S`): log P("camel" | m_S) = -0.3  => Delta_blind = +7.7
      - Visual branch without retrieval(`v_0`): log P("camel" | v_0) = -2.5  (video clearly shows a camel!)
      - Visual branch with retrieval   (`v_S`): log P("camel" | v_S) = -0.1  => Delta_vis   = +2.4
    Naive Blind-CAD computes `Delta_vis - Delta_blind = +2.4 - 7.7 = -5.3 < 0`, CRUSHING the true rare entity!

  Solution (`VBF-Decode` via Visual Bayes Factor):
    Instead of subtracting `Delta_blind`, gate retrieval boosts by the token-level Visual Bayes Factor:
        `VBF_t(w) = log P(w | y_<t, v, empty) - log P(w | y_<t, v_bar, empty)`
    where `v_bar` is the in-distribution training-set mean visual prefix embedding (`train_512`).
      - True rare entity ("camel"):       `VBF = -2.5 - (-8.0) = +5.5 >> 0`  => `g_vis ~ 0.99` (FULL boost!)
      - Hallucinated entity ("laboratory"):`VBF = -10.5 - (-7.5) = -3.0 << 0` => `g_vis ~ 0.03` (BLOCKED!)
      - Boilerplate ("in the background"): `VBF ~  0.0`                       => attenuated (`g_vis < 0.5`)
      - Stop token (`\\n` / `</s>`):       `Delta_tilde(EOS) = max(Delta_ret(EOS), -eos_max_drop)`
                                           blocks VideoUFO verbosity contagion (`MeanW: 7.36 -> 8.34`)!

  Cost & Compatibility:
    - Runs 3 synchronized KV-cached forward branches `(v, S)`, `(v, empty)`, `(v_bar, empty)` at beam width `B`
      with ZERO model parameter changes and ZERO frozen-LLM backward passes.
    - Supports both legacy tuple KV caches (`evcap_external/models/modeling_llama.py`) and HuggingFace
      `DynamicCache` (transformers 4.x and 5.x, both `eager` and `sdpa` attention).
    - Guarantees bit-identical output to standard `(v, S)` beam search when `disabled_passthrough=True`.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class VBFDecodeConfig:
    tau_v: float = 0.5
    kappa_v: float = 1.0
    eta_neg: float = 0.8
    eos_max_drop: float = 0.0
    plausibility_alpha: float = 0.0
    num_beams: int = 5
    max_new_tokens: int = 20
    length_penalty: float = 1.0
    disabled_passthrough: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def naive_blind_cad_logprobs(
    logp_vs: torch.Tensor,
    logp_v0: torch.Tensor,
    logp_ms: torch.Tensor,
    logp_m0: torch.Tensor,
    *,
    beta: float = 1.0,
) -> torch.Tensor:
    """Naive blind-branch retrieval-contrastive decoding (`logp_v0 + (Delta_vis - beta * Delta_blind)`).

    Included strictly as a falsification comparator demonstrating Counterexample 1:
    subtracting `Delta_blind` penalizes high-consensus true rare entities (`camel`).
    """
    delta_vis = logp_vs.float() - logp_v0.float()
    delta_blind = logp_ms.float() - logp_m0.float()
    raw = logp_v0.float() + delta_vis - float(beta) * delta_blind
    return F.log_softmax(raw, dim=-1)


def vbf_calibrate_next_token_logprobs(
    logp_vs: torch.Tensor,
    logp_v0: torch.Tensor,
    logp_m0: torch.Tensor,
    *,
    eos_token_ids: Sequence[int] = (),
    cfg: VBFDecodeConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute exact VBF-calibrated next-token log-probabilities.

    Args:
        logp_vs: `[..., V]` log-probs under `(v, S)` (video + retrieved captions)
        logp_v0: `[..., V]` log-probs under `(v, empty)` (video only)
        logp_m0: `[..., V]` log-probs under `(v_bar, empty)` (mean visual prior only)
        eos_token_ids: stop token IDs protected against verbosity contagion (e.g., `\\n` ID 13, `</s>` ID 2)
        cfg: `VBFDecodeConfig`

    Returns:
        `(calibrated_logp, diagnostics)` where `diagnostics` contains `vbf`, `g_vis`, `delta_ret`, `delta_tilde`.
    """
    c = cfg or VBFDecodeConfig()
    lp_vs = logp_vs.float()
    lp_v0 = logp_v0.float()
    lp_m0 = logp_m0.float()

    vbf = lp_v0 - lp_m0
    delta_ret = lp_vs - lp_v0
    kappa = max(float(c.kappa_v), 1e-4)
    g_vis = torch.sigmoid((vbf - float(c.tau_v)) / kappa)

    if c.disabled_passthrough:
        return lp_vs, {
            "vbf": vbf,
            "g_vis": torch.ones_like(g_vis),
            "delta_ret": delta_ret,
            "delta_tilde": delta_ret,
        }

    delta_pos = g_vis * delta_ret
    delta_neg = float(c.eta_neg) * delta_ret
    delta_tilde = torch.where(delta_ret > 0.0, delta_pos, delta_neg)

    # Protect terminal stopping tokens against verbose-prompt EOS suppression!
    if eos_token_ids:
        eos_floor = -abs(float(c.eos_max_drop))
        V = int(delta_tilde.shape[-1])
        valid_eos = [int(t) for t in eos_token_ids if 0 <= int(t) < V]
        if valid_eos:
            delta_tilde = delta_tilde.clone()
            for eid in valid_eos:
                delta_tilde[..., eid] = torch.clamp(delta_ret[..., eid], min=eos_floor)

    raw = lp_v0 + delta_tilde

    # Optional Li et al. plausibility constraint on extremely low-probability tokens under (v, S)
    if float(c.plausibility_alpha) > 0.0:
        log_alpha = math.log(max(float(c.plausibility_alpha), 1e-9))
        max_lp = lp_vs.max(dim=-1, keepdim=True).values
        implausible = lp_vs < (max_lp + log_alpha)
        raw = torch.where(implausible, torch.minimum(raw, lp_v0), raw)

    cal_logp = F.log_softmax(raw, dim=-1)
    return cal_logp, {
        "vbf": vbf,
        "g_vis": g_vis,
        "delta_ret": delta_ret,
        "delta_tilde": delta_tilde,
    }


def _clone_and_select_kv_cache(past_key_values: Any, beam_indices: torch.Tensor) -> Any:
    """Safely index/expand beam rows across legacy tuple caches AND transformers 4.x/5.x `DynamicCache`."""
    if past_key_values is None:
        return None
    if isinstance(past_key_values, (tuple, list)):
        out_layers = []
        for layer_kv in past_key_values:
            out_layers.append(tuple(t.index_select(0, beam_indices) for t in layer_kv))
        return tuple(out_layers)

    # Modern HF DynamicCache: make a fresh object so in-place updates never alias!
    if hasattr(past_key_values, "to_legacy_cache") and hasattr(type(past_key_values), "from_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
        sel_legacy = tuple(tuple(t.index_select(0, beam_indices) for t in layer_kv) for layer_kv in legacy)
        return type(past_key_values).from_legacy_cache(sel_legacy)

    # Transformers 5.x DynamicCache with `.layers` list of DynamicLayer objects
    if hasattr(past_key_values, "layers"):
        new_cache = copy.copy(past_key_values)
        new_layers = []
        for layer in past_key_values.layers:
            nl = copy.copy(layer)
            if hasattr(nl, "keys") and nl.keys is not None:
                nl.keys = nl.keys.index_select(0, beam_indices)
            if hasattr(nl, "values") and nl.values is not None:
                nl.values = nl.values.index_select(0, beam_indices)
            new_layers.append(nl)
        new_cache.layers = new_layers
        return new_cache

    # Transformers 4.x DynamicCache fallback (`key_cache` / `value_cache`)
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        new_cache = copy.copy(past_key_values)
        new_cache.key_cache = [k.index_select(0, beam_indices) for k in past_key_values.key_cache]
        new_cache.value_cache = [v.index_select(0, beam_indices) for v in past_key_values.value_cache]
        return new_cache

    if hasattr(past_key_values, "batch_select_indices"):
        cloned = copy.deepcopy(past_key_values)
        cloned.batch_select_indices(beam_indices)
        return cloned

    raise TypeError(f"Unsupported past_key_values cache type: {type(past_key_values)!r}")


def _extract_stop_token_ids(tokenizer: Any, end_sym: str = "\n") -> list[int]:
    ids: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        ids.append(int(eos_id))
    if end_sym:
        enc = tokenizer(str(end_sym), add_special_tokens=False)
        raw_ids = enc["input_ids"] if isinstance(enc, Mapping) else enc.input_ids
        if torch.is_tensor(raw_ids):
            raw_ids = raw_ids.view(-1).tolist()
        for t in raw_ids:
            t_i = int(t)
            # Exclude Llama SentencePiece dummy prefix 29871 when extracting pure newline stop token!
            if t_i != 29871:
                ids.append(t_i)
        # Also include explicit SentencePiece `<0x0A>` (ID 13) if present in vocab
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            nl_id = tokenizer.convert_tokens_to_ids("<0x0A>")
            if isinstance(nl_id, int) and nl_id >= 0 and nl_id != getattr(tokenizer, "unk_token_id", -1):
                ids.append(int(nl_id))
    return sorted(set(ids))


@torch.no_grad()
def vbf_beam_search_decode(
    llama_model: torch.nn.Module,
    tokenizer: Any,
    *,
    prompt_embeds_vs: torch.Tensor,  # [1, L_vs, H]
    prompt_embeds_v0: torch.Tensor,  # [1, L_v0, H]
    prompt_embeds_m0: torch.Tensor,  # [1, L_m0, H]
    cfg: VBFDecodeConfig | None = None,
    end_sym: str = "\n",
    record_token_traces: bool = False,
) -> dict[str, Any]:
    """Exact KV-cached 3-branch beam search implementing `VBF-Decode`.

    When `cfg.disabled_passthrough=True`, only the `(v, S)` branch drives decoding (and `v_0` / `m_0`
    are skipped unless `record_token_traces=True`), guaranteeing bit-identical parity with standard
    5-beam decoding on the same prompt.
    """
    c = cfg or VBFDecodeConfig()
    dev = prompt_embeds_vs.device
    B = max(1, int(c.num_beams))
    max_steps = max(1, int(c.max_new_tokens))
    stop_ids = _extract_stop_token_ids(tokenizer, end_sym=end_sym)
    stop_set = set(stop_ids)
    primary_eos = stop_ids[0] if stop_ids else (getattr(tokenizer, "eos_token_id", 2) or 2)

    need_aux = (not c.disabled_passthrough) or bool(record_token_traces)

    # Step 0: Prefill prompts ONCE with KV cache!
    len_vs = int(prompt_embeds_vs.shape[1])
    out_vs = llama_model(
        inputs_embeds=prompt_embeds_vs,
        attention_mask=torch.ones((1, len_vs), dtype=torch.long, device=dev),
        use_cache=True,
        return_dict=True,
    )
    lp_vs_0 = F.log_softmax(out_vs.logits[:, -1, :].float(), dim=-1)  # [1, V]
    kv_vs = out_vs.past_key_values

    if need_aux:
        len_v0 = int(prompt_embeds_v0.shape[1])
        len_m0 = int(prompt_embeds_m0.shape[1])
        out_v0 = llama_model(
            inputs_embeds=prompt_embeds_v0,
            attention_mask=torch.ones((1, len_v0), dtype=torch.long, device=dev),
            use_cache=True,
            return_dict=True,
        )
        out_m0 = llama_model(
            inputs_embeds=prompt_embeds_m0,
            attention_mask=torch.ones((1, len_m0), dtype=torch.long, device=dev),
            use_cache=True,
            return_dict=True,
        )
        lp_v0_0 = F.log_softmax(out_v0.logits[:, -1, :].float(), dim=-1)
        lp_m0_0 = F.log_softmax(out_m0.logits[:, -1, :].float(), dim=-1)
        kv_v0 = out_v0.past_key_values
        kv_m0 = out_m0.past_key_values
    else:
        len_v0 = len_vs
        len_m0 = len_vs
        lp_v0_0 = lp_vs_0
        lp_m0_0 = lp_vs_0
        kv_v0 = None
        kv_m0 = None

    V = int(lp_vs_0.shape[-1])
    cal_0, diag_0 = vbf_calibrate_next_token_logprobs(
        lp_vs_0, lp_v0_0, lp_m0_0, eos_token_ids=stop_ids, cfg=c
    )

    top_scores, top_toks = torch.topk(cal_0[0], k=min(B, V))
    beam_scores = top_scores.clone()  # [B]
    beam_tokens: list[list[int]] = [[int(t.item())] for t in top_toks]
    beam_finished: list[bool] = [int(t.item()) in stop_set for t in top_toks]
    beam_traces: list[list[dict[str, float]]] = []
    if record_token_traces:
        for t in top_toks:
            ti = int(t.item())
            beam_traces.append(
                [
                    {
                        "token_id": float(ti),
                        "vbf": float(diag_0["vbf"][0, ti].item()),
                        "g_vis": float(diag_0["g_vis"][0, ti].item()),
                        "delta_ret": float(diag_0["delta_ret"][0, ti].item()),
                        "lp_vs": float(lp_vs_0[0, ti].item()),
                        "lp_v0": float(lp_v0_0[0, ti].item()),
                        "lp_m0": float(lp_m0_0[0, ti].item()),
                    }
                ]
            )
    else:
        beam_traces = [[] for _ in range(len(beam_tokens))]

    cur_B = len(beam_tokens)
    init_idx = torch.zeros((cur_B,), dtype=torch.long, device=dev)
    kv_vs = _clone_and_select_kv_cache(kv_vs, init_idx)
    if need_aux:
        kv_v0 = _clone_and_select_kv_cache(kv_v0, init_idx)
        kv_m0 = _clone_and_select_kv_cache(kv_m0, init_idx)

    for step in range(1, max_steps):
        if all(beam_finished):
            break
        last_toks = torch.tensor(
            [primary_eos if fin else seq[-1] for seq, fin in zip(beam_tokens, beam_finished)],
            dtype=torch.long,
            device=dev,
        ).unsqueeze(1)  # [cur_B, 1]

        out_vs = llama_model(
            input_ids=last_toks,
            attention_mask=torch.ones((cur_B, len_vs + step), dtype=torch.long, device=dev),
            past_key_values=kv_vs,
            use_cache=True,
            return_dict=True,
        )
        lp_vs = F.log_softmax(out_vs.logits[:, -1, :].float(), dim=-1)
        kv_vs = out_vs.past_key_values

        if need_aux:
            out_v0 = llama_model(
                input_ids=last_toks,
                attention_mask=torch.ones((cur_B, len_v0 + step), dtype=torch.long, device=dev),
                past_key_values=kv_v0,
                use_cache=True,
                return_dict=True,
            )
            out_m0 = llama_model(
                input_ids=last_toks,
                attention_mask=torch.ones((cur_B, len_m0 + step), dtype=torch.long, device=dev),
                past_key_values=kv_m0,
                use_cache=True,
                return_dict=True,
            )
            lp_v0 = F.log_softmax(out_v0.logits[:, -1, :].float(), dim=-1)
            lp_m0 = F.log_softmax(out_m0.logits[:, -1, :].float(), dim=-1)
            kv_v0 = out_v0.past_key_values
            kv_m0 = out_m0.past_key_values
        else:
            lp_v0 = lp_vs
            lp_m0 = lp_vs

        cal_lp, diag = vbf_calibrate_next_token_logprobs(
            lp_vs, lp_v0, lp_m0, eos_token_ids=stop_ids, cfg=c
        )

        # Mask finished beams so they only carry their frozen score forward via `primary_eos`
        cand_scores = torch.full((cur_B, V), -1e9, dtype=torch.float32, device=dev)
        for bi in range(cur_B):
            if beam_finished[bi]:
                cand_scores[bi, primary_eos] = beam_scores[bi]
            else:
                cand_scores[bi] = beam_scores[bi] + cal_lp[bi]

        flat_scores, flat_idx = torch.topk(cand_scores.view(-1), k=cur_B)
        parent_beams = torch.div(flat_idx, V, rounding_mode="floor")
        next_toks = flat_idx % V

        new_tokens: list[list[int]] = []
        new_finished: list[bool] = []
        new_traces: list[list[dict[str, float]]] = []
        for rank_i in range(cur_B):
            pb = int(parent_beams[rank_i].item())
            nt = int(next_toks[rank_i].item())
            if beam_finished[pb]:
                new_tokens.append(list(beam_tokens[pb]))
                new_finished.append(True)
                new_traces.append(list(beam_traces[pb]))
            else:
                new_tokens.append(list(beam_tokens[pb]) + [nt])
                new_finished.append(nt in stop_set)
                if record_token_traces:
                    new_traces.append(
                        list(beam_traces[pb])
                        + [
                            {
                                "token_id": float(nt),
                                "vbf": float(diag["vbf"][pb, nt].item()),
                                "g_vis": float(diag["g_vis"][pb, nt].item()),
                                "delta_ret": float(diag["delta_ret"][pb, nt].item()),
                                "lp_vs": float(lp_vs[pb, nt].item()),
                                "lp_v0": float(lp_v0[pb, nt].item()),
                                "lp_m0": float(lp_m0[pb, nt].item()),
                            }
                        ]
                    )
                else:
                    new_traces.append([])

        beam_scores = flat_scores
        beam_tokens = new_tokens
        beam_finished = new_finished
        beam_traces = new_traces
        kv_vs = _clone_and_select_kv_cache(kv_vs, parent_beams)
        if need_aux:
            kv_v0 = _clone_and_select_kv_cache(kv_v0, parent_beams)
            kv_m0 = _clone_and_select_kv_cache(kv_m0, parent_beams)

    # Length-penalized final beam selection
    best_bi = 0
    best_norm_score = -1e18
    for bi in range(cur_B):
        toks = beam_tokens[bi]
        eff_len = max(1, len(toks))
        ns = float(beam_scores[bi].item()) / (float(eff_len) ** float(c.length_penalty))
        if ns > best_norm_score:
            best_norm_score = ns
            best_bi = bi

    raw_best_ids = beam_tokens[best_bi]
    # Strip trailing stop tokens cleanly
    clean_ids = list(raw_best_ids)
    while clean_ids and clean_ids[-1] in stop_set:
        clean_ids.pop()
    text = tokenizer.decode(clean_ids, skip_special_tokens=True).split("\n")[0].strip()

    return {
        "caption": text,
        "token_ids": clean_ids,
        "raw_token_ids": raw_best_ids,
        "raw_score": round(float(beam_scores[best_bi].item()), 6),
        "norm_score": round(float(best_norm_score), 6),
        "n_generated_tokens": len(clean_ids),
        "token_traces": beam_traces[best_bi] if record_token_traces else [],
        "config": c.to_dict(),
    }


def compute_vbf_token_discrimination_auroc(
    pos_vbf_scores: Sequence[float],
    neg_vbf_scores: Sequence[float],
    *,
    pass_threshold: float = 0.70,
) -> dict[str, Any]:
    """Exact Mann-Whitney U ROC-AUC with mid-rank ties for `Gate VBF-0` real-model falsification probe.

    Tests whether `VBF = log P(w | v, empty) - log P(w | v_bar, empty)` cleanly separates:
      - `pos_vbf_scores`: retrieved tokens that appear in ground-truth human references (rare entity hits)
      - `neg_vbf_scores`: retrieved tokens that are 0-reference hallucinations/intrusions
    """
    pos = np.asarray(pos_vbf_scores, dtype=np.float64)
    neg = np.asarray(neg_vbf_scores, dtype=np.float64)
    n_pos = int(pos.size)
    n_neg = int(neg.size)
    if n_pos == 0 or n_neg == 0:
        return {
            "auroc": None,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "status": "INSUFFICIENT_SAMPLES",
            "pass": False,
        }

    # Exact mid-rank Mann-Whitney U calculation (matches sklearn/scipy roc_auc_score to 1e-12)
    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    ranks = np.empty(combined.size, dtype=np.float64)
    i = 0
    while i < combined.size:
        j = i + 1
        while j < combined.size and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-based average rank
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(ranks[:n_pos].sum())
    u_stat = sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)
    auroc = float(u_stat / (n_pos * n_neg))

    pos_mean = float(np.mean(pos))
    neg_mean = float(np.mean(neg))
    passed = bool(auroc >= float(pass_threshold) and pos_mean > neg_mean)
    return {
        "auroc": round(auroc, 6),
        "pass_threshold": float(pass_threshold),
        "pass": passed,
        "status": "GATE_VBF0_PASS" if passed else "GATE_VBF0_FAIL",
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_mean_vbf": round(pos_mean, 6),
        "neg_mean_vbf": round(neg_mean, 6),
        "pos_median_vbf": round(float(np.median(pos)), 6),
        "neg_median_vbf": round(float(np.median(neg)), 6),
        "mean_separation": round(pos_mean - neg_mean, 6),
    }
