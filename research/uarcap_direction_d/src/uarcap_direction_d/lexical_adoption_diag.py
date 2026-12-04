"""Fair, chance-baseline-corrected lexical adoption diagnostic for Track A (Prompt §9).

Corrects the coverage-inflation bias of naive 7-caption vs 1-caption word overlap by computing:
  1. Newly generated content words: `new_words = content_words(gen_A7) - content_words(gen_A1)`
     (isolating tokens actually introduced relative to the single-caption baseline!).
  2. Tail-6-exclusive vocabulary: `tail_only = content_words(shown_tail6) - content_words(slot1)`
     (excluding any word already present in the shared query-aligned slot 1!).
  3. Coverage-matched chance baseline: compare `new_words` (and `all_gen_words`) against an
     UNSHOWN donor tail-6 packet of matched unique-word vocabulary size drawn deterministically
     from the same exchange block (`unshown_tail_only`), yielding **excess lexical adoption above chance**.
  4. Bigram (2-word phrase) adoption from `shown_tail6` excluding bigrams in `slot1` and `gen_A1`.

Identical rules are applied across A7_REAL, A7_SWAP_COH, and A7_SWAP_DISP.
Governance note: Strictly an auxiliary behavioral proxy — NOT semantic accuracy or internal attention proof.
"""
from __future__ import annotations

import random
import re
from typing import Any

_STOP = {
    "a", "an", "the", "in", "on", "of", "to", "is", "are", "with", "and", "at", "for",
    "from", "by", "as", "into", "over", "his", "her", "their", "its", "up", "out",
    "down", "off", "person", "people", "man", "woman", "video",
}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", str(text or "").lower())


def _cwords(text: str) -> set[str]:
    return {t for t in _tokens(text) if len(t) >= 3 and t not in _STOP}


def _bigrams(text: str) -> set[tuple[str, str]]:
    toks = [t for t in _tokens(text) if len(t) >= 2]
    return {(toks[i], toks[i + 1]) for i in range(len(toks) - 1)}


def _pick_size_matched_unshown_tail(
    target_size: int,
    shown_caps: list[str],
    slot1_words: set[str],
    candidate_pool: list[list[str]],
    rng: random.Random,
) -> tuple[set[str], set[tuple[str, str]]]:
    """Select an UNSHOWN tail-6 packet from candidate_pool whose tail-only vocab size closely matches target_size."""
    shown_set = {c.strip().lower() for c in shown_caps}
    best_words: set[str] | None = None
    best_bg: set[tuple[str, str]] = set()
    best_diff = 10**9
    sample = candidate_pool if len(candidate_pool) <= 20 else rng.sample(candidate_pool, 20)
    for cand in sample:
        if any(c.strip().lower() in shown_set for c in cand):
            continue
        cw = set().union(*(_cwords(c) for c in cand)) - slot1_words
        diff = abs(len(cw) - target_size)
        if diff < best_diff:
            best_diff = diff
            best_words = cw
            best_bg = set().union(*(_bigrams(c) for c in cand))
            if diff <= 1:
                break
    return (best_words or set()), best_bg


def compute_track_a_lexical_adoption(
    *,
    video_keys: list[str],
    preds_by_arm: dict[str, dict[str, str]],
    shown_caps_by_arm: dict[str, dict[str, list[str]]],
    seed: int = 20261204,
) -> dict[str, Any]:
    """Compute chance-baseline-corrected lexical adoption across A7_REAL, A7_SWAP_COH, A7_SWAP_DISP."""
    rng = random.Random(seed)
    a1_preds = preds_by_arm["A1"]

    results: dict[str, Any] = {
        "governance_note": (
            "Auxiliary lexical behavioral diagnostic ONLY. Does NOT measure semantic/factual accuracy "
            "or directly prove internal attention mechanisms."
        ),
        "n_videos": len(video_keys),
        "a1_mean_word_len": round(
            sum(len(a1_preds[k].split()) for k in video_keys) / max(1, len(video_keys)), 3
        ),
        "per_arm": {},
    }

    for arm in ("A7_REAL", "A7_SWAP_COH", "A7_SWAP_DISP"):
        if arm not in preds_by_arm or arm not in shown_caps_by_arm:
            continue
        arm_preds = preds_by_arm[arm]
        arm_caps = shown_caps_by_arm[arm]
        all_tails = [arm_caps[k][1:7] for k in video_keys]

        gen_lens = []
        len_deltas = []
        n_changed_strings = 0
        new_word_counts = []
        new_in_tail_only_rates = []
        new_in_chance_null_rates = []
        excess_new_adoption = []
        kept_from_a1_rates = []
        new_bigram_tail_rates = []
        new_bigram_null_rates = []
        tail_only_vocab_sizes = []
        null_vocab_sizes = []

        for k in video_keys:
            p_a1 = a1_preds[k]
            p_arm = arm_preds[k]
            caps = arm_caps[k]
            slot1 = caps[0]
            tail6 = caps[1:7]

            gen_lens.append(len(p_arm.split()))
            len_deltas.append(len(p_arm.split()) - len(p_a1.split()))
            if " ".join(p_arm.lower().split()) != " ".join(p_a1.lower().split()):
                n_changed_strings += 1

            w_a1 = _cwords(p_a1)
            w_arm = _cwords(p_arm)
            w_new = w_arm - w_a1
            w_kept = w_arm & w_a1
            w_slot1 = _cwords(slot1)
            w_tail_only = set().union(*(_cwords(c) for c in tail6)) - w_slot1

            bg_a1 = _bigrams(p_a1)
            bg_arm = _bigrams(p_arm)
            bg_new = bg_arm - bg_a1
            bg_slot1 = _bigrams(slot1)
            bg_tail_only = set().union(*(_bigrams(c) for c in tail6)) - bg_slot1

            null_w, null_bg_raw = _pick_size_matched_unshown_tail(len(w_tail_only), tail6, w_slot1, all_tails, rng)
            null_bg = null_bg_raw - bg_slot1

            tail_only_vocab_sizes.append(len(w_tail_only))
            null_vocab_sizes.append(len(null_w))
            kept_from_a1_rates.append(len(w_kept) / max(1, len(w_arm)))
            new_word_counts.append(len(w_new))

            if w_new:
                obs_r = len(w_new & w_tail_only) / len(w_new)
                null_r = len(w_new & null_w) / len(w_new)
                new_in_tail_only_rates.append(obs_r)
                new_in_chance_null_rates.append(null_r)
                excess_new_adoption.append(obs_r - null_r)

            if bg_new:
                new_bigram_tail_rates.append(len(bg_new & bg_tail_only) / len(bg_new))
                new_bigram_null_rates.append(len(bg_new & null_bg) / len(bg_new))

        n_v = max(1, len(video_keys))
        n_with_new = len(new_in_tail_only_rates)
        n_with_bg = len(new_bigram_tail_rates)
        results["per_arm"][arm] = {
            "mean_word_len": round(sum(gen_lens) / n_v, 3),
            "mean_len_delta_vs_A1": round(sum(len_deltas) / n_v, 3),
            "string_changed_vs_A1_n": n_changed_strings,
            "string_changed_vs_A1_pct": round(100.0 * n_changed_strings / n_v, 2),
            "mean_retained_A1_content_word_share_pct": round(100.0 * sum(kept_from_a1_rates) / n_v, 2),
            "mean_novel_content_words_vs_A1": round(sum(new_word_counts) / n_v, 3),
            "n_videos_with_novel_words": n_with_new,
            "mean_shown_tail_only_vocab_size": round(sum(tail_only_vocab_sizes) / n_v, 2),
            "mean_chance_null_vocab_size": round(sum(null_vocab_sizes) / n_v, 2),
            "novel_words_in_shown_tail_only_pct": round(100.0 * sum(new_in_tail_only_rates) / max(1, n_with_new), 2),
            "novel_words_in_size_matched_null_pct": round(100.0 * sum(new_in_chance_null_rates) / max(1, n_with_new), 2),
            "excess_novel_word_adoption_over_null_pp": round(100.0 * sum(excess_new_adoption) / max(1, n_with_new), 2),
            "novel_bigrams_in_shown_tail_only_pct": round(100.0 * sum(new_bigram_tail_rates) / max(1, n_with_bg), 2),
            "novel_bigrams_in_size_matched_null_pct": round(100.0 * sum(new_bigram_null_rates) / max(1, n_with_bg), 2),
            "excess_novel_bigram_adoption_over_null_pp": round(
                100.0 * (sum(new_bigram_tail_rates) - sum(new_bigram_null_rates)) / max(1, n_with_bg), 2
            ),
        }

    return results
