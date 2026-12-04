"""Real-tokenizer and verbatim model-specific prompt preflight auditor (fixes P0 #4).

Uses the EXACT verbatim prompt rendering verified from 4037461f formal predictions:
  - Video-LLaMA (OPTION_TEXT_CLEAN_MEAN_LOGPROB scoring interface):
      ###Human: <Video><VideoHere></Video>\nVideo context: <Video><VideoHere></Video>\n
      {evidence}\nQuestion: {question}\nCandidate actions:\n- {opt_a}\n- {opt_b}\n- {opt_c}\n- {opt_d}\n
      Based on the video, describe the primary action using one of the candidate actions above.\n
      ###Assistant: The primary action in the video is
    Plus explicit visual embedding tokens (64 = 32 image + 32 video Q-Former tokens) and
    scored candidate option continuation tokens (max over A..D) vs Vicuna 2048 context limit!
  - Mistral-Small-3.2-24B-Instruct & Qwen3.5-9B (vLLM single-letter MCQ interface):
      Question: {question}\n\nOptions:\nA. {opt_a}\nB. {opt_b}\nC. {opt_c}\nD. {opt_d}\n\n
      {evidence}\n\nAnswer with exactly one option letter (A, B, C, or D) and nothing else.
    Plus explicit 16-frame visual token allowance logged alongside exact text tokens vs 32768!
  - Track A (EVCap prompt_evcap_msrvtt_detail_smallcap_prompt5.txt):
    Reads the real prompt template + adds 64 visual query embedding tokens vs 2048!

Hard Cue-Lookup Rule: ANY failure to locate the exact NEU/NEG cue sentence increments
`cue_lookup_failures` and FAILS preflight (never silently skipped).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .block_exchange_builder import get_local_token_counter
from .protocol import (
    TOKEN_PREFLIGHT_MAX_P95_DIFF,
    TOKEN_STRICT_TOLERANCE,
    TRACK_B_ALL_CONDITIONS,
)

# Exact verbatim prompt templates verified from 4037461f real production JSONL outputs!
TRACK_B_VIDEOLLAMA_PROMPT_TEMPLATE = (
    "###Human: <Video><VideoHere></Video>\n"
    "Video context: <Video><VideoHere></Video>\n"
    "{evidence}\n"
    "Question: {question}\n"
    "Candidate actions:\n"
    "- {opt_a}\n"
    "- {opt_b}\n"
    "- {opt_c}\n"
    "- {opt_d}\n"
    "Based on the video, describe the primary action using one of the candidate actions above.\n"
    "###Assistant: The primary action in the video is"
)

TRACK_B_MODERN_VLM_PROMPT_TEMPLATE = (
    "Question: {question}\n\n"
    "Options:\n"
    "A. {opt_a}\n"
    "B. {opt_b}\n"
    "C. {opt_c}\n"
    "D. {opt_d}\n\n"
    "{evidence}\n\n"
    "Answer with exactly one option letter (A, B, C, or D) and nothing else."
)

# Exact frozen prompt_evcap_msrvtt_detail_smallcap_prompt5.txt wrapper
TRACK_A_EVCAP_PROMPT_TEMPLATE = (
    "###Human: <Video><VideoHere></Video><Video><VideoHere></Video> "
    "Similar videos show:\n{captions}\n"
    "Provide a one-sentence caption for the video. ###Assistant: "
)

MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "videollama": 2048,
    "mistral": 32768,
    "qwen35_9b": 32768,
}

# Fixed visual embedding token counts inserted by each architecture:
# - Video-LLaMA/EVCap: 32 image Q-Former tokens + 32 video Q-Former tokens = 64 embeddings
# - Mistral-3.2 / Qwen3.5 (16 frames @ 448x252): ~4,096 upper-bound visual tokens (well inside 32,768)
MODEL_VISUAL_EMBED_TOKENS_EST: dict[str, int] = {
    "videollama": 64,
    "mistral": 4096,
    "qwen35_9b": 4096,
}


def _dist_summary(vals: list[int | float]) -> dict[str, Any]:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {}
    return {
        "n": n,
        "min": s[0],
        "mean": round(sum(s) / n, 3),
        "median": s[n // 2],
        "p90": s[min(n - 1, int(0.90 * n))],
        "p95": s[min(n - 1, int(0.95 * n))],
        "p99": s[min(n - 1, int(0.99 * n))],
        "max": s[-1],
        "pct_le_2": round(100.0 * sum(x <= 2 for x in s) / n, 2),
        "pct_le_5": round(100.0 * sum(x <= 5 for x in s) / n, 2),
        "pct_le_10": round(100.0 * sum(x <= 10 for x in s) / n, 2),
    }


def load_real_hf_tokenizer(model_dir: Path | str) -> Callable[[str], int]:
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def render_track_b_prompt_for_model(item: dict[str, Any], condition: str, model_key: str) -> tuple[str, str, str, list[str]]:
    """Return (exact_model_prompt, evidence_block, cue_sentence, candidate_continuations)."""
    pc = item["presented_choices"]
    cond = item["conditions"][condition]
    ev = str(cond["evidence"])
    cue_pol = cond.get("cue_polarity", "NEU")
    cue_action = item["ereal_meta"]["neu_action"] if cue_pol == "NEU" else item["ereal_meta"]["neg_action"]
    cue_sent = f"The primary action in a related video is {cue_action.strip().rstrip('.')}."

    if model_key == "videollama":
        prompt = TRACK_B_VIDEOLLAMA_PROMPT_TEMPLATE.format(
            evidence=ev,
            question=item["question"],
            opt_a=pc["A"],
            opt_b=pc["B"],
            opt_c=pc["C"],
            opt_d=pc["D"],
        )
        continuations = [f" {pc[l]}." for l in ("A", "B", "C", "D")]
        return prompt, ev, cue_sent, continuations

    prompt = TRACK_B_MODERN_VLM_PROMPT_TEMPLATE.format(
        question=item["question"],
        opt_a=pc["A"],
        opt_b=pc["B"],
        opt_c=pc["C"],
        opt_d=pc["D"],
        evidence=ev,
    )
    return prompt, ev, cue_sent, []


def audit_track_b_tokenization(
    items: list[dict[str, Any]],
    tokenizers: dict[str, tuple[Callable[[str], int], str, bool]],
) -> dict[str, Any]:
    """Audit exact per-model prompts, visual embedding tokens, cue positions/distances, and truncation."""
    per_model: dict[str, Any] = {}
    strict_pass_flags: dict[str, bool] = {it["item_id"]: True for it in items}
    preflight_ok = True

    for mkey, (tok_fn, tok_label, is_real) in tokenizers.items():
        ctx_limit = MODEL_CONTEXT_LIMITS.get(mkey, 2048)
        vis_toks = MODEL_VISUAL_EMBED_TOKENS_EST.get(mkey, 64)
        cond_stats: dict[str, Any] = {}
        ev_toks_by_cond: dict[str, list[int]] = {}
        full_toks_by_cond: dict[str, list[int]] = {}
        cue_dist_by_cond: dict[str, list[int]] = {}
        truncated_rows = 0
        cue_lookup_failures = 0

        for cond in TRACK_B_ALL_CONDITIONS:
            text_list, eff_total_list, ev_list, cue_pos_list, cue_dist_list, vid_pos_list = [], [], [], [], [], []
            for it in items:
                prompt, ev, cue_sent, continuations = render_track_b_prompt_for_model(it, cond, mkey)
                ft_text = tok_fn(prompt)
                max_cont = max((tok_fn(c) for c in continuations), default=0)
                eff_total = ft_text + vis_toks + max_cont
                et = tok_fn(ev)
                if eff_total >= ctx_limit:
                    truncated_rows += 1

                # Video placeholder token offset (Video-LLaMA has explicit <VideoHere>; vLLM prepends 16 frames at pos 0)
                v_idx = prompt.find("<VideoHere>")
                vp = tok_fn(prompt[:v_idx]) if v_idx >= 0 else 0

                # Strict cue-sentence lookup: NEVER silently drop failures!
                c_idx = prompt.find(cue_sent)
                if c_idx < 0:
                    cue_lookup_failures += 1
                    cp, cd = -1, -1
                else:
                    # For Video-LLaMA, the 64 visual tokens sit BEFORE evidence in the prompt!
                    vis_before_cue = vis_toks if mkey == "videollama" else vis_toks
                    cp = vis_before_cue + tok_fn(prompt[:c_idx])
                    cd = tok_fn(prompt[c_idx + len(cue_sent):])

                text_list.append(ft_text)
                eff_total_list.append(eff_total)
                ev_list.append(et)
                if cp >= 0:
                    cue_pos_list.append(cp)
                    cue_dist_list.append(cd)
                else:
                    cue_dist_list.append(-1)
                vid_pos_list.append(vp)

            ev_toks_by_cond[cond] = ev_list
            full_toks_by_cond[cond] = text_list
            cue_dist_by_cond[cond] = cue_dist_list
            cond_stats[cond] = {
                "prompt_text_tokens": _dist_summary(text_list),
                "effective_total_tokens_incl_visual_and_option": _dist_summary(eff_total_list),
                "evidence_block_tokens": _dist_summary(ev_list),
                "cue_start_token_pos_incl_visual": _dist_summary(cue_pos_list),
                "cue_to_answer_token_dist": _dist_summary([x for x in cue_dist_list if x >= 0]),
                "video_placeholder_text_token_offset": _dist_summary(vid_pos_list),
            }

        paired_diffs: dict[str, Any] = {}
        for pol in ("NEU", "NEG"):
            for slot in ("TOP1", "TOP7"):
                rc = f"R6_{pol}_{slot}"
                for regime in ("SWAP_COH", "SWAP_DISP"):
                    sc = f"{regime}_{pol}_{slot}"
                    ev_d = [abs(a - b) for a, b in zip(ev_toks_by_cond[rc], ev_toks_by_cond[sc])]
                    full_d = [abs(a - b) for a, b in zip(full_toks_by_cond[rc], full_toks_by_cond[sc])]
                    dist_d = [
                        abs(a - b)
                        for a, b in zip(cue_dist_by_cond[rc], cue_dist_by_cond[sc])
                        if a >= 0 and b >= 0
                    ]
                    for idx_i, dval in enumerate(ev_d):
                        if dval > TOKEN_STRICT_TOLERANCE:
                            strict_pass_flags[items[idx_i]["item_id"]] = False
                    ev_sum = _dist_summary(ev_d)
                    full_sum = _dist_summary(full_d)
                    if ev_sum.get("p95", 0) > TOKEN_PREFLIGHT_MAX_P95_DIFF or full_sum.get("p95", 0) > TOKEN_PREFLIGHT_MAX_P95_DIFF:
                        preflight_ok = False
                    paired_diffs[f"{rc}_vs_{sc}"] = {
                        "evidence_abs_delta_tokens": ev_sum,
                        "full_prompt_text_abs_delta_tokens": full_sum,
                        "cue_to_answer_dist_abs_delta_tokens": _dist_summary(dist_d),
                    }

        if truncated_rows > 0 or cue_lookup_failures > 0:
            preflight_ok = False

        per_model[mkey] = {
            "tokenizer_label": tok_label,
            "is_real_model_tokenizer": is_real,
            "prompt_interface": "OPTION_TEXT_CLEAN_MEAN_LOGPROB" if mkey == "videollama" else "VLLM_SINGLE_LETTER_MCQ",
            "context_window_limit": ctx_limit,
            "visual_embedding_tokens_accounted": vis_toks,
            "truncated_rows": truncated_rows,
            "truncation_zero_verified": (truncated_rows == 0),
            "cue_lookup_failures": cue_lookup_failures,
            "cue_lookup_zero_failures_verified": (cue_lookup_failures == 0),
            "per_condition": cond_stats,
            "paired_real_vs_swap_diffs": paired_diffs,
        }

    n_strict = sum(1 for v in strict_pass_flags.values() if v)
    return {
        "preflight_token_gate_pass": preflight_ok,
        "all_real_tokenizers_verified": all(v["is_real_model_tokenizer"] for v in per_model.values()),
        "strict_tolerance_tokens": TOKEN_STRICT_TOLERANCE,
        "n_items_within_strict_tolerance_all_models": n_strict,
        "pct_items_within_strict_tolerance_all_models": round(100.0 * n_strict / max(1, len(items)), 2),
        "strict_sensitivity_item_ids": [iid for iid, ok in strict_pass_flags.items() if ok],
        "per_model": per_model,
    }


def audit_track_a_tokenization(
    ext_real_cap: dict[str, Any],
    cap_coh: dict[str, Any],
    cap_disp: dict[str, Any],
    heldout_keys: list[str],
    tok_fn: Callable[[str], int],
    tok_label: str,
    is_real: bool,
    *,
    prompt_template_text: str | None = None,
) -> dict[str, Any]:
    """Audit Track A exact prompt text tokens + 64 visual embedding tokens + tail-6 diffs on test2690."""
    ctx_limit = MODEL_CONTEXT_LIMITS["videollama"]
    vis_toks = MODEL_VISUAL_EMBED_TOKENS_EST["videollama"]
    tmpl = prompt_template_text or TRACK_A_EVCAP_PROMPT_TEMPLATE

    def _render(caps: list[str]) -> str:
        block = "\n" + "\n".join(caps)
        if "{captions}" in tmpl:
            return tmpl.format(captions="\n".join(caps))
        return f"###Human: {tmpl.format(block)} ###Assistant: "

    arms = {
        "A1": lambda k: ext_real_cap[k][0][:1],
        "A7_REAL": lambda k: ext_real_cap[k][0][:7],
        "A7_SWAP_COH": lambda k: cap_coh[k][0][:7],
        "A7_SWAP_DISP": lambda k: cap_disp[k][0][:7],
    }
    full_by_arm: dict[str, list[int]] = {}
    eff_by_arm: dict[str, list[int]] = {}
    tail_by_arm: dict[str, list[int]] = {}
    truncated_rows = 0
    for arm, fn in arms.items():
        fl, el, tl = [], [], []
        for k in heldout_keys:
            caps = fn(k)
            prompt = _render(caps)
            ft = tok_fn(prompt)
            eff = ft + vis_toks + 32  # +32 max_new_tokens generation headroom
            tt = tok_fn("\n".join(caps[1:])) if len(caps) > 1 else 0
            if eff >= ctx_limit:
                truncated_rows += 1
            fl.append(ft)
            el.append(eff)
            tl.append(tt)
        full_by_arm[arm] = fl
        eff_by_arm[arm] = el
        tail_by_arm[arm] = tl

    d_coh_tail = [abs(a - b) for a, b in zip(tail_by_arm["A7_REAL"], tail_by_arm["A7_SWAP_COH"])]
    d_disp_tail = [abs(a - b) for a, b in zip(tail_by_arm["A7_REAL"], tail_by_arm["A7_SWAP_DISP"])]
    d_coh_full = [abs(a - b) for a, b in zip(full_by_arm["A7_REAL"], full_by_arm["A7_SWAP_COH"])]
    d_disp_full = [abs(a - b) for a, b in zip(full_by_arm["A7_REAL"], full_by_arm["A7_SWAP_DISP"])]

    strict_keys = [
        k for i, k in enumerate(heldout_keys)
        if d_coh_tail[i] <= TOKEN_STRICT_TOLERANCE and d_disp_tail[i] <= TOKEN_STRICT_TOLERANCE
    ]
    s_coh = _dist_summary(d_coh_tail)
    s_disp = _dist_summary(d_disp_tail)
    s_coh_full = _dist_summary(d_coh_full)
    s_disp_full = _dist_summary(d_disp_full)
    gate_pass = (
        truncated_rows == 0
        and s_coh.get("p95", 0) <= TOKEN_PREFLIGHT_MAX_P95_DIFF
        and s_disp.get("p95", 0) <= TOKEN_PREFLIGHT_MAX_P95_DIFF
        and s_coh_full.get("p95", 0) <= TOKEN_PREFLIGHT_MAX_P95_DIFF
        and s_disp_full.get("p95", 0) <= TOKEN_PREFLIGHT_MAX_P95_DIFF
    )
    return {
        "preflight_token_gate_pass": gate_pass,
        "tokenizer_label": tok_label,
        "is_real_model_tokenizer": is_real,
        "context_window_limit": ctx_limit,
        "visual_embedding_tokens_accounted": vis_toks,
        "truncated_rows": truncated_rows,
        "n_videos_test2690": len(heldout_keys),
        "n_videos_within_strict_tolerance": len(strict_keys),
        "pct_videos_within_strict_tolerance": round(100.0 * len(strict_keys) / max(1, len(heldout_keys)), 2),
        "strict_sensitivity_video_keys": strict_keys,
        "per_arm_full_prompt_text_tokens": {a: _dist_summary(v) for a, v in full_by_arm.items()},
        "per_arm_effective_total_tokens_incl_visual": {a: _dist_summary(v) for a, v in eff_by_arm.items()},
        "per_arm_tail6_tokens": {a: _dist_summary(v) for a, v in tail_by_arm.items() if a != "A1"},
        "paired_A7_REAL_vs_A7_SWAP_COH": {
            "tail6_abs_delta_tokens": s_coh,
            "full_prompt_text_abs_delta_tokens": s_coh_full,
        },
        "paired_A7_REAL_vs_A7_SWAP_DISP": {
            "tail6_abs_delta_tokens": s_disp,
            "full_prompt_text_abs_delta_tokens": s_disp_full,
        },
    }


def build_server_tokenizers_or_local_proxy(
    model_dirs: dict[str, str | Path] | None = None,
    *,
    require_real: bool = False,
) -> dict[str, tuple[Callable[[str], int], str, bool]]:
    out: dict[str, tuple[Callable[[str], int], str, bool]] = {}
    proxy_fn, proxy_name = get_local_token_counter()
    for mkey in ("videollama", "mistral", "qwen35_9b"):
        mdir = (model_dirs or {}).get(mkey)
        if mdir and Path(mdir).exists():
            try:
                fn = load_real_hf_tokenizer(mdir)
                out[mkey] = (fn, f"real_hf_tokenizer:{Path(mdir).name}", True)
                continue
            except Exception as exc:
                if require_real:
                    raise RuntimeError(f"Failed to load real tokenizer for {mkey} from {mdir}: {exc}") from exc
        if require_real:
            raise FileNotFoundError(f"Real tokenizer directory required on BN server for {mkey}: {mdir}")
        out[mkey] = (proxy_fn, proxy_name, False)
    return out
