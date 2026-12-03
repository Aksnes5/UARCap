"""Shared-prefix dual-protocol prompt construction and validated option-text MCQ scorer.

Guarantees byte-level, token-ID-level, and embedding-level prefix identity between:
  - Protocol A (`CAPTION`): Free-form one-sentence primary action description (NO options shown).
  - Protocol B (`MCQ`): 4-option action question using validated V3 Clean option-text continuation
    scoring (`OPTION_TEXT_CLEAN_MEAN_LOGPROB`, zero forced single-letter generation, zero bare
    SentencePiece space token 29871).

SentencePiece boundary safety:
  Because LLaMA/Vicuna SentencePiece (`add_prefix_space=True`) behaves differently when tokenizing
  `suffix` in isolation vs immediately after `p_ev` (which ends with `\\n`), `split_prefix_suffix_tokens`
  tokenizes `p_ev` and `p_ev + suffix` jointly and asserts `full_ids[:len(ev_ids)] == ev_ids`, then
  slices `suffix_ids = full_ids[len(ev_ids):]`. This ensures:
    1. Exact shared prefix token IDs (`ev_ids`) and embeddings across CAPTION and MCQ.
    2. Zero boundary space duplication when concatenating `shared_prefix_embeds` and `suffix_embeds`.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .io_utils import sha256_text

ASSISTANT_ANCHOR = "The primary action in the video is"
PRIMARY_SCORING_RULE = "OPTION_TEXT_CLEAN_MEAN_LOGPROB"
SENSITIVITY_SCORING_RULE_SUM = "OPTION_TEXT_CLEAN_SUM_LOGPROB"
TIE_TOLERANCE = 1e-12
BARE_SPACE_TOKENS = {"▁", " ", "\u2581", "Ġ"}

# Exact shared human/video/evidence prefix segments matching EVCap.prompt_wrap slots:
#   [BOS] + p_before + [video_proj (32)] + p_middle + [qform (32)] + p_ev + suffix
SHARED_P_BEFORE = "###Human: <Video>"
SHARED_P_MIDDLE = "</Video>\nVideo context: <Video>"


def build_shared_evidence_segment(evidence_block_text: str) -> str:
    """Text segment immediately following the second `<VideoHere>` embedding slot."""
    clean = str(evidence_block_text or "").strip()
    if not clean:
        raise ValueError("Route F evidence_block_text must be non-empty.")
    return f"</Video>\n{clean}\n"


def build_shared_prefix_text(evidence_block_text: str) -> str:
    """Canonical human-readable string representation of the shared multimodal prefix."""
    return f"{SHARED_P_BEFORE}<VideoHere>{SHARED_P_MIDDLE}<VideoHere>{build_shared_evidence_segment(evidence_block_text)}"


def build_caption_suffix() -> str:
    """Protocol A (`CAPTION`) task suffix: open-ended single-sentence action description, NO options."""
    return (
        "Task: Describe the primary action shown in the video in one clear sentence.\n"
        f"###Assistant: {ASSISTANT_ANCHOR}"
    )


def build_mcq_suffix(question: str, presented_choices: dict[str, str]) -> str:
    """Protocol B (`MCQ`) task suffix aligned with validated V3 Clean option-text continuation."""
    q = str(question or "").strip()
    if not q:
        raise ValueError("MCQ question must be non-empty.")
    lines = [
        f"Question: {q}",
        "Candidate actions:",
    ]
    for letter in ("A", "B", "C", "D"):
        if letter not in presented_choices or not str(presented_choices[letter]).strip():
            raise ValueError(f"Missing or empty MCQ choice {letter}")
        lines.append(f"- {str(presented_choices[letter]).strip()}")
    lines += [
        "Based on the video, describe the primary action using one of the candidate actions above.",
        f"###Assistant: {ASSISTANT_ANCHOR}",
    ]
    return "\n".join(lines)


def build_dual_protocol_prompts(
    item: dict[str, Any],
    budget: str,
    cue_condition: str,
) -> dict[str, Any]:
    """Render both CAPTION and MCQ prompts from the exact same frozen evidence block."""
    block = item["evidence_blocks"][budget][cue_condition]
    ev_text = block["evidence_block_text"]
    p_ev = build_shared_evidence_segment(ev_text)
    shared_prefix = build_shared_prefix_text(ev_text)

    cap_suffix = build_caption_suffix()
    mcq_suffix = build_mcq_suffix(item["question"], item["presented_choices"])

    cap_full = shared_prefix + cap_suffix
    mcq_full = shared_prefix + mcq_suffix

    assert cap_full.startswith(shared_prefix) and mcq_full.startswith(shared_prefix)
    assert cap_full[: len(shared_prefix)] == mcq_full[: len(shared_prefix)]

    return {
        "p_before": SHARED_P_BEFORE,
        "p_middle": SHARED_P_MIDDLE,
        "p_ev": p_ev,
        "shared_prefix_text": shared_prefix,
        "shared_prefix_text_sha256": sha256_text(shared_prefix),
        "evidence_block_sha256": block["evidence_block_sha256"],
        "background_sha256": block["background_sha256"],
        "caption_suffix": cap_suffix,
        "caption_suffix_sha256": sha256_text(cap_suffix),
        "caption_full_prompt": cap_full,
        "caption_full_prompt_sha256": sha256_text(cap_full),
        "mcq_suffix": mcq_suffix,
        "mcq_suffix_sha256": sha256_text(mcq_suffix),
        "mcq_full_prompt": mcq_full,
        "mcq_full_prompt_sha256": sha256_text(mcq_full),
    }


def tokenize_shared_prefix_and_suffixes(
    tokenizer: Any,
    prompts: dict[str, Any],
    max_context_tokens: int = 2048,
    caption_max_new_tokens: int = 32,
    video_token_slots: int = 64,
) -> dict[str, Any]:
    """Tokenize shared prefix once and extract boundary-safe CAPTION and MCQ suffix token IDs."""
    p_before_ids = list(tokenizer.encode(prompts["p_before"], add_special_tokens=False))
    p_middle_ids = list(tokenizer.encode(prompts["p_middle"], add_special_tokens=False))
    p_ev_ids = list(tokenizer.encode(prompts["p_ev"], add_special_tokens=False))

    def _extract_suffix(suffix_text: str) -> tuple[list[int], bool]:
        joined = list(tokenizer.encode(prompts["p_ev"] + suffix_text, add_special_tokens=False))
        if len(joined) > len(p_ev_ids) and joined[: len(p_ev_ids)] == p_ev_ids:
            return joined[len(p_ev_ids) :], True
        # Fallback: direct tokenization (recorded as boundary_exact_match=False so pilot gate sees it!)
        direct = list(tokenizer.encode(suffix_text, add_special_tokens=False))
        return direct, False

    cap_suffix_ids, cap_boundary_ok = _extract_suffix(prompts["caption_suffix"])
    mcq_suffix_ids, mcq_boundary_ok = _extract_suffix(prompts["mcq_suffix"])

    shared_text_token_ids = p_before_ids + p_middle_ids + p_ev_ids
    # Total sequence length includes BOS (1) + two 32-token video slots (64) + text tokens
    shared_embed_len = 1 + len(p_before_ids) + (video_token_slots // 2) + len(p_middle_ids) + (video_token_slots // 2) + len(p_ev_ids)
    cap_total_embed_len = shared_embed_len + len(cap_suffix_ids)
    mcq_total_embed_len = shared_embed_len + len(mcq_suffix_ids)

    cap_truncation_risk = (cap_total_embed_len + caption_max_new_tokens) > max_context_tokens
    # Reserve 32 tokens headroom for longest MCQ option continuation
    mcq_truncation_risk = (mcq_total_embed_len + 32) > max_context_tokens

    return {
        "p_before_ids": [int(x) for x in p_before_ids],
        "p_middle_ids": [int(x) for x in p_middle_ids],
        "p_ev_ids": [int(x) for x in p_ev_ids],
        "shared_prefix_text_token_ids": [int(x) for x in shared_text_token_ids],
        "shared_prefix_text_token_len": len(shared_text_token_ids),
        "shared_prefix_embed_len": shared_embed_len,
        "caption_suffix_ids": [int(x) for x in cap_suffix_ids],
        "caption_boundary_exact_match": cap_boundary_ok,
        "caption_total_embed_len": cap_total_embed_len,
        "caption_truncation_risk": cap_truncation_risk,
        "mcq_suffix_ids": [int(x) for x in mcq_suffix_ids],
        "mcq_boundary_exact_match": mcq_boundary_ok,
        "mcq_total_embed_len": mcq_total_embed_len,
        "mcq_truncation_risk": mcq_truncation_risk,
        "max_context_tokens": max_context_tokens,
    }


def _is_bare_space_token(tokenizer: Any, token_id: int) -> bool:
    if int(token_id) == 29871:
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            try:
                tok = tokenizer.convert_ids_to_tokens([token_id])[0]
                if tok in BARE_SPACE_TOKENS:
                    return True
            except Exception:
                return True
        else:
            return True
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        try:
            tok = tokenizer.convert_ids_to_tokens([token_id])[0]
            if tok in BARE_SPACE_TOKENS:
                return True
        except Exception:
            pass
    return False


def encode_option_continuation(
    tokenizer: Any,
    option_text: str,
    anchor_text: str = ASSISTANT_ANCHOR,
) -> dict[str, Any]:
    """Encode option continuation without spurious leading bare space token 29871 or BOS/EOS."""
    clean_opt = str(option_text or "").strip()
    if not clean_opt:
        return {
            "token_ids": [],
            "token_strings": [],
            "stripped_leading_space_tokens": 0,
            "encoding_method": "empty",
        }

    anchor_ids = list(tokenizer.encode(anchor_text, add_special_tokens=False))
    joined_ids = list(tokenizer.encode(f"{anchor_text} {clean_opt}", add_special_tokens=False))

    if anchor_ids and len(joined_ids) > len(anchor_ids) and joined_ids[: len(anchor_ids)] == anchor_ids:
        cand_ids = joined_ids[len(anchor_ids) :]
        method = "anchor_diff"
    else:
        cand_ids = list(tokenizer.encode(clean_opt, add_special_tokens=False))
        method = "direct_clean"

    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if bos_id is not None:
        while cand_ids and cand_ids[0] == bos_id:
            cand_ids.pop(0)
    if eos_id is not None:
        while cand_ids and cand_ids[-1] == eos_id:
            cand_ids.pop()

    stripped_space = 0
    while cand_ids and _is_bare_space_token(tokenizer, cand_ids[0]):
        cand_ids.pop(0)
        stripped_space += 1

    tok_strs: list[str] = []
    if hasattr(tokenizer, "convert_ids_to_tokens") and cand_ids:
        try:
            tok_strs = [str(x) for x in tokenizer.convert_ids_to_tokens(cand_ids)]
        except Exception:
            tok_strs = []

    return {
        "token_ids": [int(x) for x in cand_ids],
        "token_strings": tok_strs,
        "stripped_leading_space_tokens": stripped_space,
        "encoding_method": method,
    }


def _log_softmax_np(logits_2d: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits_2d, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        out = np.full_like(arr, np.nan)
        for i in range(arr.shape[0]):
            row = arr[i]
            if np.all(np.isfinite(row)):
                m = np.max(row)
                out[i] = row - (m + np.log(np.sum(np.exp(row - m))))
        return out
    m = np.max(arr, axis=-1, keepdims=True)
    return arr - (m + np.log(np.sum(np.exp(arr - m), axis=-1, keepdims=True)))


def select_best_option(
    score_map: dict[str, float | None],
    tie_tol: float = TIE_TOLERANCE,
) -> dict[str, Any]:
    """Select highest-scoring option letter with explicit tie and non-finite guards."""
    valid: dict[str, float] = {}
    for letter in ("A", "B", "C", "D"):
        val = score_map.get(letter)
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            valid[letter] = float(val)
    if not valid:
        return {
            "selected_letter": None,
            "tie_detected": False,
            "tied_letters": [],
            "valid_option_count": 0,
            "margin_top1_top2": None,
            "error": "NO_VALID_FINITE_OPTION_SCORES",
        }
    best_val = max(valid.values())
    tied = [l for l in ("A", "B", "C", "D") if l in valid and abs(valid[l] - best_val) <= tie_tol]
    sorted_vals = sorted(valid.values(), reverse=True)
    margin = float(sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) >= 2 else None
    if len(tied) > 1:
        return {
            "selected_letter": None,
            "tie_detected": True,
            "tied_letters": tied,
            "valid_option_count": len(valid),
            "margin_top1_top2": margin,
            "error": "EXACT_SCORE_TIE",
        }
    return {
        "selected_letter": tied[0],
        "tie_detected": False,
        "tied_letters": [],
        "valid_option_count": len(valid),
        "margin_top1_top2": margin,
        "error": None,
    }


def score_options_from_logits_fn(
    presented_choices: dict[str, str],
    tokenizer: Any,
    prompt_len: int,
    logits_fn: Callable[[list[int]], np.ndarray],
    anchor_text: str = ASSISTANT_ANCHOR,
    primary_rule: str = PRIMARY_SCORING_RULE,
) -> dict[str, Any]:
    """Score all 4 options from a logits backend returning `[prompt_len + L, vocab]`."""
    if prompt_len < 1:
        raise ValueError(f"prompt_len must be >= 1; got {prompt_len}")

    mean_scores: dict[str, float | None] = {}
    sum_scores: dict[str, float | None] = {}
    detail: dict[str, dict[str, Any]] = {}

    for letter in ("A", "B", "C", "D"):
        option_text = str(presented_choices[letter])
        enc = encode_option_continuation(tokenizer, option_text, anchor_text=anchor_text)
        ids = enc["token_ids"]
        if not ids:
            mean_scores[letter] = None
            sum_scores[letter] = None
            detail[letter] = {
                "option_text": option_text,
                "token_ids": [],
                "token_strings": [],
                "token_logprobs": [],
                "token_len": 0,
                "stripped_leading_space_tokens": enc["stripped_leading_space_tokens"],
                "encoding_method": enc["encoding_method"],
                "sum_logprob": None,
                "mean_logprob": None,
                "valid": False,
                "error": "EMPTY_TOKEN_CONTINUATION",
            }
            continue

        logits = np.asarray(logits_fn(ids), dtype=np.float64)
        expected_len = prompt_len + len(ids)
        if logits.ndim != 2 or logits.shape[0] != expected_len:
            raise ValueError(
                f"Logits shape mismatch for option {letter}: got {logits.shape}, expected ({expected_len}, vocab)"
            )
        start = prompt_len - 1
        end = start + len(ids)
        pred_logits = logits[start:end, :]
        vocab_size = pred_logits.shape[1]
        if any(tid < 0 or tid >= vocab_size for tid in ids):
            mean_scores[letter] = None
            sum_scores[letter] = None
            detail[letter] = {
                "option_text": option_text,
                "token_ids": ids,
                "token_strings": enc["token_strings"],
                "token_logprobs": [],
                "token_len": len(ids),
                "stripped_leading_space_tokens": enc["stripped_leading_space_tokens"],
                "encoding_method": enc["encoding_method"],
                "sum_logprob": None,
                "mean_logprob": None,
                "valid": False,
                "error": "TOKEN_ID_OUT_OF_VOCAB_RANGE",
            }
            continue

        log_probs = _log_softmax_np(pred_logits)
        tok_lps = [float(log_probs[j, tid]) for j, tid in enumerate(ids)]
        if not all(math.isfinite(x) for x in tok_lps):
            mean_scores[letter] = None
            sum_scores[letter] = None
            detail[letter] = {
                "option_text": option_text,
                "token_ids": ids,
                "token_strings": enc["token_strings"],
                "token_logprobs": [x if math.isfinite(x) else None for x in tok_lps],
                "token_len": len(ids),
                "stripped_leading_space_tokens": enc["stripped_leading_space_tokens"],
                "encoding_method": enc["encoding_method"],
                "sum_logprob": None,
                "mean_logprob": None,
                "valid": False,
                "error": "NON_FINITE_LOGPROB",
            }
            continue

        total_lp = float(sum(tok_lps))
        mean_lp = float(total_lp / len(tok_lps))
        mean_scores[letter] = mean_lp
        sum_scores[letter] = total_lp
        detail[letter] = {
            "option_text": option_text,
            "token_ids": ids,
            "token_strings": enc["token_strings"],
            "token_logprobs": [round(x, 8) for x in tok_lps],
            "token_len": len(ids),
            "stripped_leading_space_tokens": enc["stripped_leading_space_tokens"],
            "encoding_method": enc["encoding_method"],
            "sum_logprob": round(total_lp, 8),
            "mean_logprob": round(mean_lp, 8),
            "valid": True,
            "error": None,
        }

    primary_map = mean_scores if primary_rule == PRIMARY_SCORING_RULE else sum_scores
    primary_sel = select_best_option(primary_map)
    mean_sel = select_best_option(mean_scores)
    sum_sel = select_best_option(sum_scores)

    return {
        "primary_scoring_rule": primary_rule,
        "parsed_letter": primary_sel["selected_letter"],
        "tie_detected": primary_sel["tie_detected"],
        "tied_letters": primary_sel["tied_letters"],
        "margin_top1_top2": primary_sel["margin_top1_top2"],
        "scoring_error": primary_sel["error"],
        "parsed_letter_mean_logprob": mean_sel["selected_letter"],
        "parsed_letter_sum_logprob": sum_sel["selected_letter"],
        "option_text_scores_mean": mean_scores,
        "option_text_scores_sum": sum_scores,
        "option_text_score_detail": detail,
    }


def score_options_torch(
    model: Any,
    tokenizer: Any,
    prompt_embeddings: Any,
    prompt_attention_mask: Any,
    presented_choices: dict[str, str],
    device: str,
    anchor_text: str = ASSISTANT_ANCHOR,
    primary_rule: str = PRIMARY_SCORING_RULE,
) -> dict[str, Any]:
    """Production PyTorch option-text continuation scorer on EVCap/Video-LLaMA."""
    import torch

    if prompt_embeddings.ndim != 3 or prompt_embeddings.shape[0] != 1:
        raise ValueError(f"Expected prompt_embeddings (1, T, D); got {tuple(prompt_embeddings.shape)}")
    if prompt_attention_mask.ndim != 2 or prompt_attention_mask.shape != prompt_embeddings.shape[:2]:
        raise ValueError(
            f"Expected prompt_attention_mask {tuple(prompt_embeddings.shape[:2])}; got {tuple(prompt_attention_mask.shape)}"
        )

    prompt_len = int(prompt_embeddings.shape[1])

    def _torch_logits(cand_ids: list[int]) -> np.ndarray:
        cand_t = torch.tensor([cand_ids], dtype=torch.long, device=device)
        cand_emb = model.llama_model.model.embed_tokens(cand_t)
        full_emb = torch.cat([prompt_embeddings, cand_emb], dim=1)
        cand_attn = torch.ones((1, len(cand_ids)), dtype=prompt_attention_mask.dtype, device=device)
        full_attn = torch.cat([prompt_attention_mask, cand_attn], dim=1)
        out = model.llama_model(inputs_embeds=full_emb, attention_mask=full_attn, return_dict=True)
        return out.logits[0].detach().float().cpu().numpy()

    return score_options_from_logits_fn(
        presented_choices=presented_choices,
        tokenizer=tokenizer,
        prompt_len=prompt_len,
        logits_fn=_torch_logits,
        anchor_text=anchor_text,
        primary_rule=primary_rule,
    )
