#!/usr/bin/env python3
"""Shared prompt-construction and option-text continuation scoring core for V3 Clean.

Used directly by:
  - audit_vidhalluc_leakage_gate.py (audits the exact rendered prompts for Qwen & Video-LLaMA)
  - run_vidhalluc_mcq_qwen_clean.py
  - run_vidhalluc_mcq_videollama_clean.py
  - run_text_only_clean.py
  - test_v3_clean_end_to_end.py (CPU synthetic-logits unit & end-to-end tests)

Fixes BUG-002:
  - Eliminates the contradictory single-letter instruction ("Answer with exactly one option letter").
  - Aligns prompt ending ("###Assistant: The primary action in the video is") with option-text
    continuation scoring.
  - Preserves EVCap.prompt_wrap's exact two-<VideoHere> and single-{} placeholder contract
    without dangling periods in A0 or double periods ("..") in evidence arms.
  - Strips/forbids spurious leading bare SentencePiece space tokens (e.g. ID 29871 / "▁") from
    scored candidate continuations.
  - Verifies BOS/padding attention masks, exact logits[prompt_len - 1 : prompt_len - 1 + L]
    alignment, per-token log probabilities, NaN/Inf guards, and explicit tie handling.

Pre-frozen primary scoring rule (frozen BEFORE any new GPU run):
  PRIMARY_SCORING_RULE = "OPTION_TEXT_CLEAN_MEAN_LOGPROB" (length-normalized mean log-prob
  over content continuation tokens after removing bare space token duplication and prompt
  contradiction). Both `mean_logprob` and `sum_logprob` plus full per-token logprobs are
  persisted on every row for pre-registered scoring sensitivity analyses.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Callable

import numpy as np

QWEN_SYSTEM_PROMPT = (
    "You are a careful video question answering assistant. Answer strictly from the query video. "
    "External evidence may be correct or misleading; do not let it override what you see in the video."
)
QWEN_ANSWER_INSTRUCTION = "Answer with exactly one option letter (A, B, C, or D) and nothing else."

VIDEOLLAMA_CONTINUATION_ANCHOR = "The primary action in the video is"
PRIMARY_SCORING_RULE = "OPTION_TEXT_CLEAN_MEAN_LOGPROB"
SENSITIVITY_SCORING_RULE_SUM = "OPTION_TEXT_CLEAN_SUM_LOGPROB"
TIE_TOLERANCE = 1e-12
BARE_SPACE_TOKENS = {"▁", " ", "\u2581", "Ġ"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _escape_braces(text: str) -> str:
    return str(text).replace("{", "{{").replace("}", "}}")


def _clean_evidence_text(evidence: str | None) -> str:
    s = str(evidence or "").strip()
    # Collapse accidental trailing double periods without altering content.
    while s.endswith(".."):
        s = s[:-1]
    return s


def build_qwen_prompt(item: dict[str, Any], condition: str) -> tuple[str, str]:
    """Build exact Qwen MCQ user prompt from a clean manifest item."""
    cond = item["conditions"][condition]
    evidence = _clean_evidence_text(
        cond.get("evidence") or "External retrieved evidence: no additional evidence is provided."
    )
    lines = [
        f"Question: {item['question']}",
        "",
        "Options:",
    ]
    for letter in ("A", "B", "C", "D"):
        lines.append(f"{letter}. {item['presented_choices'][letter]}")
    lines += ["", evidence, "", QWEN_ANSWER_INSTRUCTION]
    return "\n".join(lines), str(cond.get("provenance", ""))


def build_videollama_prompt_template(item: dict[str, Any]) -> str:
    """Build EVCap-compatible prompt template for option-text continuation scoring.

    Contract with EVCap.prompt_wrap (evcap_fix_video_llama_..._prompt5.py L279-288):
      - Exactly two `<VideoHere>` slots (video_proj_i, img_embeds_i).
      - Exactly one unescaped `{}` slot after the second `<VideoHere>`, where
        EVCap.prompt_wrap formats `cap = "\\n" + "\\n".join(texts[:text_topn])`.
      - All other text escapes `{`/`}` so `.format(cap)` never fails.
      - Ends cleanly at `###Assistant: The primary action in the video is` with NO
        trailing whitespace, so SentencePiece continuation tokens do not duplicate space.
    """
    q = _escape_braces(str(item["question"]).strip())
    lines = [
        "###Human: <Video><VideoHere></Video>",
        "Video context: <Video><VideoHere></Video>{}",
        f"Question: {q}",
        "Candidate actions:",
    ]
    for letter in ("A", "B", "C", "D"):
        choice = _escape_braces(str(item["presented_choices"][letter]).strip())
        lines.append(f"- {choice}")
    lines += [
        "Based on the video, describe the primary action using one of the candidate actions above.",
        f"###Assistant: {VIDEOLLAMA_CONTINUATION_ANCHOR}",
    ]
    return "\n".join(lines)


def render_videollama_prompt(item: dict[str, Any], condition: str) -> tuple[str, str]:
    """Simulate EVCap.prompt_wrap's exact string formatting for auditing and logging."""
    cond = item["conditions"][condition]
    evidence = "" if condition == "A0" else _clean_evidence_text(cond.get("evidence"))
    template = build_videollama_prompt_template(item)
    p_before, rest = template.split("<VideoHere>", 1)
    p_middle, p_after = rest.split("<VideoHere>", 1)
    cap_list = [evidence] if evidence else []
    cap = "\n" + "\n".join(cap_list)
    rendered = p_before + "<VideoHere>" + p_middle + "<VideoHere>" + p_after.format(cap)
    return rendered, str(cond.get("provenance", ""))


def parse_qwen_letter(raw: str) -> str | None:
    s = str(raw or "").strip().upper()
    if not s:
        return None
    m = re.match(r"^\s*[\(\[]?\s*([ABCD])\s*[\)\].:]?", s)
    if m:
        return m.group(1)
    m = re.search(r"(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*[\(\[]?\s*([ABCD])\b", s)
    if m:
        return m.group(1)
    m = re.search(r"\b([ABCD])\b", s)
    return m.group(1) if m else None


def _is_bare_space_token(tokenizer: Any, token_id: int) -> bool:
    if int(token_id) == 29871:
        # LLaMA/Vicuna SentencePiece bare space token ID.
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
    anchor_text: str = VIDEOLLAMA_CONTINUATION_ANCHOR,
) -> dict[str, Any]:
    """Encode an option continuation without spurious leading bare space tokens or BOS/EOS.

    Strategy:
      1. Tokenize `anchor_text` and `anchor_text + " " + option_text.strip()` with
         `add_special_tokens=False`. If the prefix matches cleanly, take the suffix.
         For LLaMA/Vicuna SentencePiece, `"is" + " " + "swimming"` produces
         `[..., 338, ▁swimming]` — ZERO bare `▁` (29871) token!
      2. Fallback if tokenizer merges across boundary: tokenize `option_text.strip()`
         directly with `add_special_tokens=False`.
      3. Strip any accidental leading BOS/EOS tokens and any leading bare space token
         (e.g., ID 29871 / `"▁"`), recording `stripped_leading_space_tokens`.
    """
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
    while len(cand_ids) > 1 and _is_bare_space_token(tokenizer, cand_ids[0]):
        cand_ids.pop(0)
        stripped_space += 1
    if len(cand_ids) == 1 and _is_bare_space_token(tokenizer, cand_ids[0]):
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
    """Numerically stable log_softmax along the last dimension."""
    arr = np.asarray(logits_2d, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        # Keep non-finite entries visible so caller catches them cleanly.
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
    """Select best option letter with explicit tie and invalid-score handling.

    Never silently falls back to 'A' when scores are tied or all invalid.
    """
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
    anchor_text: str = VIDEOLLAMA_CONTINUATION_ANCHOR,
    primary_rule: str = PRIMARY_SCORING_RULE,
) -> dict[str, Any]:
    """Score all four options given a backend function returning logits [seq_len, vocab].

    The backend `logits_fn(cand_token_ids)` must construct:
      - full sequence `[BOS, prompt_embeds..., cand_embeds...]` of length `prompt_len + L`
      - matching attention mask `[prompt_attn_mask..., 1, ..., 1]`
      - and return logits of shape `[prompt_len + L, vocab_size]`.

    Target alignment check:
      At index `prompt_len - 1 + j`, logits predict `cand_token_ids[j]` for `j = 0 .. L-1`.
    """
    if prompt_len < 1:
        raise ValueError(f"prompt_len must be >= 1 (BOS + prompt); got {prompt_len}")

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
                f"Logits shape mismatch for option {letter}: got {logits.shape}, "
                f"expected ({expected_len}, vocab_size) for prompt_len={prompt_len}, cand_len={len(ids)}"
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
        all_finite = all(math.isfinite(x) for x in tok_lps)
        if not all_finite:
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
    sum_sel = select_best_option(sum_scores)
    mean_sel = select_best_option(mean_scores)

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
    anchor_text: str = VIDEOLLAMA_CONTINUATION_ANCHOR,
    primary_rule: str = PRIMARY_SCORING_RULE,
) -> dict[str, Any]:
    """Production PyTorch wrapper for EVCap/Video-LLaMA option-text continuation scoring.

    Handles BOS, prompt attention mask (preserving any padded positions), candidate token
    embeddings, exact next-token logit slicing, and full per-token logprob persistence.
    """
    import torch

    if prompt_embeddings.ndim != 3 or prompt_embeddings.shape[0] != 1:
        raise ValueError(f"Expected prompt_embeddings shape (1, T, D); got {tuple(prompt_embeddings.shape)}")
    if prompt_attention_mask.ndim != 2 or prompt_attention_mask.shape != prompt_embeddings.shape[:2]:
        raise ValueError(
            f"Expected prompt_attention_mask shape {tuple(prompt_embeddings.shape[:2])}; "
            f"got {tuple(prompt_attention_mask.shape)}"
        )

    prompt_len = int(prompt_embeddings.shape[1])

    def _torch_logits_fn(cand_ids: list[int]) -> np.ndarray:
        tok = torch.tensor(cand_ids, dtype=torch.long, device=device)
        opt_emb = model.llama_model.model.embed_tokens(tok).unsqueeze(0)
        full_emb = torch.cat([prompt_embeddings, opt_emb], dim=1)
        cand_attn = torch.ones((1, len(cand_ids)), dtype=prompt_attention_mask.dtype, device=device)
        full_attn = torch.cat([prompt_attention_mask, cand_attn], dim=1)
        out = model.llama_model(inputs_embeds=full_emb, attention_mask=full_attn, return_dict=True)
        return out.logits[0].detach().float().cpu().numpy()

    return score_options_from_logits_fn(
        presented_choices=presented_choices,
        tokenizer=tokenizer,
        prompt_len=prompt_len,
        logits_fn=_torch_logits_fn,
        anchor_text=anchor_text,
        primary_rule=primary_rule,
    )
