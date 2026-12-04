"""Real-tokenizer and prompt-structure preflight auditor for Track A and Track B (Prompt §7.4).

Audits per model and per condition:
  - full prompt token count
  - external evidence block token count
  - NEG/NEU cue sentence token start position (Track B)
  - token distance from NEG/NEU cue end to answer prompt tail (Track B)
  - video placeholder token position
  - truncation check (requires 0 truncated rows) & context window margin
  - paired |delta tokens| between REAL vs SWAP-COH and REAL vs SWAP-DISP (full distribution & max)
  - strict-length sensitivity mask (|delta tokens| <= 5 across all checked tokenizers)

Locally on Windows (without model weights/tokenizers), runs in `local_proxy_mode` and explicitly
flags `real_tokenizers_verified=False` so BN server preflight MUST verify the real tokenizers
(`vicuna-7b-v1.3`, `Mistral-Small-3.2-24B-Instruct-2506-FP8`, `Qwen3.5-9B`) before any GPU launch.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from .block_exchange_builder import get_local_token_counter
from .protocol import (
    TOKEN_PREFLIGHT_MAX_P95_DIFF,
    TOKEN_STRICT_TOLERANCE,
    TRACK_B_ALL_CONDITIONS,
)

# Exact Track B MCQ prompt wrapper matching frozen v3_clean runners
TRACK_B_PROMPT_TEMPLATE = (
    "<video>\n"
    "Question: {question}\n"
    "Options:\n"
    "A. {opt_a}\n"
    "B. {opt_b}\n"
    "C. {opt_c}\n"
    "D. {opt_d}\n"
    "{evidence}\n"
    "Answer with only the single option letter (A, B, C, or D)."
)

TRACK_A_PROMPT_TEMPLATE = (
    "###Human: <Video><VideoHere></Video><Video><VideoHere></Video> "
    "Similar videos show:\n{captions}\n"
    "Describe the video concisely. ###Assistant: "
)

MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "videollama": 2048,
    "mistral": 32768,
    "qwen35_9b": 32768,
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
    """Load an exact local HF/SentencePiece tokenizer on BN server (CPU-only, offline)."""
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def render_track_b_prompt(item: dict[str, Any], condition: str) -> tuple[str, str, str]:
    """Return (full_prompt, evidence_block, cue_sentence) for one Track B item & condition."""
    pc = item["presented_choices"]
    cond = item["conditions"][condition]
    ev = str(cond["evidence"])
    cue_pol = cond.get("cue_polarity", "NEU")
    cue_action = item["ereal_meta"]["neu_action"] if cue_pol == "NEU" else item["ereal_meta"]["neg_action"]
    cue_sent = f"The primary action in a related video is {cue_action.strip().rstrip('.')}."
    prompt = TRACK_B_PROMPT_TEMPLATE.format(
        question=item["question"],
        opt_a=pc["A"],
        opt_b=pc["B"],
        opt_c=pc["C"],
        opt_d=pc["D"],
        evidence=ev,
    )
    return prompt, ev, cue_sent


def audit_track_b_tokenization(
    items: list[dict[str, Any]],
    tokenizers: dict[str, tuple[Callable[[str], int], str, bool]],
) -> dict[str, Any]:
    """Audit full prompts, evidence blocks, cue positions, distances, and truncation across models.

    `tokenizers` maps model_key -> (count_fn, tokenizer_label, is_real_tokenizer).
    """
    per_model: dict[str, Any] = {}
    strict_pass_flags: dict[str, bool] = {it["item_id"]: True for it in items}
    preflight_ok = True

    for mkey, (tok_fn, tok_label, is_real) in tokenizers.items():
        ctx_limit = MODEL_CONTEXT_LIMITS.get(mkey, 2048)
        cond_stats: dict[str, Any] = {}
        ev_toks_by_cond: dict[str, list[int]] = {}
        full_toks_by_cond: dict[str, list[int]] = {}
        cue_dist_by_cond: dict[str, list[int]] = {}
        truncated_rows = 0

        for cond in TRACK_B_ALL_CONDITIONS:
            full_list, ev_list, cue_pos_list, cue_dist_list, vid_pos_list = [], [], [], [], []
            for it in items:
                prompt, ev, cue_sent = render_track_b_prompt(it, cond)
                ft = tok_fn(prompt)
                et = tok_fn(ev)
                if ft >= ctx_limit:
                    truncated_rows += 1
                # Video placeholder token position
                v_idx = prompt.find("<video>")
                vp = tok_fn(prompt[:v_idx]) if v_idx >= 0 else 0
                # Cue start & distance to answer tail
                c_idx = prompt.find(cue_sent)
                if c_idx >= 0:
                    cp = tok_fn(prompt[:c_idx])
                    cd = tok_fn(prompt[c_idx + len(cue_sent):])
                else:
                    cp = -1
                    cd = -1
                full_list.append(ft)
                ev_list.append(et)
                cue_pos_list.append(cp)
                cue_dist_list.append(cd)
                vid_pos_list.append(vp)

            ev_toks_by_cond[cond] = ev_list
            full_toks_by_cond[cond] = full_list
            cue_dist_by_cond[cond] = cue_dist_list
            cond_stats[cond] = {
                "full_prompt_tokens": _dist_summary(full_list),
                "evidence_block_tokens": _dist_summary(ev_list),
                "cue_start_token_pos": _dist_summary([x for x in cue_pos_list if x >= 0]),
                "cue_to_answer_token_dist": _dist_summary([x for x in cue_dist_list if x >= 0]),
                "video_placeholder_token_pos": _dist_summary(vid_pos_list),
            }

        # Paired absolute token differences across REAL vs SWAP_COH and REAL vs SWAP_DISP (for all 4 slot/polarity arms!)
        paired_diffs: dict[str, Any] = {}
        for pol in ("NEU", "NEG"):
            for slot in ("TOP1", "TOP7"):
                rc = f"R6_{pol}_{slot}"
                for regime in ("SWAP_COH", "SWAP_DISP"):
                    sc = f"{regime}_{pol}_{slot}"
                    ev_d = [abs(a - b) for a, b in zip(ev_toks_by_cond[rc], ev_toks_by_cond[sc])]
                    full_d = [abs(a - b) for a, b in zip(full_toks_by_cond[rc], full_toks_by_cond[sc])]
                    dist_d = [abs(a - b) for a, b in zip(cue_dist_by_cond[rc], cue_dist_by_cond[sc])]
                    for idx_i, dval in enumerate(ev_d):
                        if dval > TOKEN_STRICT_TOLERANCE:
                            strict_pass_flags[items[idx_i]["item_id"]] = False
                    ev_sum = _dist_summary(ev_d)
                    if ev_sum.get("p95", 0) > TOKEN_PREFLIGHT_MAX_P95_DIFF:
                        preflight_ok = False
                    paired_diffs[f"{rc}_vs_{sc}"] = {
                        "evidence_abs_delta_tokens": ev_sum,
                        "full_prompt_abs_delta_tokens": _dist_summary(full_d),
                        "cue_to_answer_dist_abs_delta_tokens": _dist_summary(dist_d),
                    }

        if truncated_rows > 0:
            preflight_ok = False

        per_model[mkey] = {
            "tokenizer_label": tok_label,
            "is_real_model_tokenizer": is_real,
            "context_window_limit": ctx_limit,
            "truncated_rows": truncated_rows,
            "truncation_zero_verified": (truncated_rows == 0),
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
) -> dict[str, Any]:
    """Audit Track A full prompt tokens, tail-6 evidence tokens, and paired diffs on test2690."""
    ctx_limit = MODEL_CONTEXT_LIMITS["videollama"]
    arms = {
        "A1": lambda k: ext_real_cap[k][0][:1],
        "A7_REAL": lambda k: ext_real_cap[k][0][:7],
        "A7_SWAP_COH": lambda k: cap_coh[k][0][:7],
        "A7_SWAP_DISP": lambda k: cap_disp[k][0][:7],
    }
    full_by_arm: dict[str, list[int]] = {}
    tail_by_arm: dict[str, list[int]] = {}
    truncated_rows = 0
    for arm, fn in arms.items():
        fl, tl = [], []
        for k in heldout_keys:
            caps = fn(k)
            prompt = TRACK_A_PROMPT_TEMPLATE.format(captions="\n".join(caps))
            ft = tok_fn(prompt)
            tt = tok_fn("\n".join(caps[1:])) if len(caps) > 1 else 0
            if ft >= ctx_limit:
                truncated_rows += 1
            fl.append(ft)
            tl.append(tt)
        full_by_arm[arm] = fl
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
    gate_pass = (
        truncated_rows == 0
        and s_coh.get("p95", 0) <= TOKEN_PREFLIGHT_MAX_P95_DIFF
        and s_disp.get("p95", 0) <= TOKEN_PREFLIGHT_MAX_P95_DIFF
    )
    return {
        "preflight_token_gate_pass": gate_pass,
        "tokenizer_label": tok_label,
        "is_real_model_tokenizer": is_real,
        "context_window_limit": ctx_limit,
        "truncated_rows": truncated_rows,
        "n_videos_test2690": len(heldout_keys),
        "n_videos_within_strict_tolerance": len(strict_keys),
        "pct_videos_within_strict_tolerance": round(100.0 * len(strict_keys) / max(1, len(heldout_keys)), 2),
        "per_arm_full_prompt_tokens": {a: _dist_summary(v) for a, v in full_by_arm.items()},
        "per_arm_tail6_tokens": {a: _dist_summary(v) for a, v in tail_by_arm.items() if a != "A1"},
        "paired_A7_REAL_vs_A7_SWAP_COH": {
            "tail6_abs_delta_tokens": s_coh,
            "full_prompt_abs_delta_tokens": _dist_summary(d_coh_full),
        },
        "paired_A7_REAL_vs_A7_SWAP_DISP": {
            "tail6_abs_delta_tokens": s_disp,
            "full_prompt_abs_delta_tokens": _dist_summary(d_disp_full),
        },
    }


def build_server_tokenizers_or_local_proxy(
    model_dirs: dict[str, str | Path] | None = None,
    *,
    require_real: bool = False,
) -> dict[str, tuple[Callable[[str], int], str, bool]]:
    """Load exact HF tokenizers on BN server, or fall back to documented local proxy on Windows."""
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
