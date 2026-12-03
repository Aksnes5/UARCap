"""Controlled evidence block constructor for UARCap Route F.

Scientific design invariants enforced in code:
  1. Single controlled background regime (zero unverified natural captions, zero model-generated truth).
  2. Background entries make ZERO assertions about any human action or target clip activity.
  3. Within each `(item_id, budget)`, background bytes are generated ONCE and referenced identically
     by POS, NEU, NEG, and both protocols (CAPTION and MCQ).
  4. B_SMALL (0 background + 1 core cue) is a strict subset of B_LARGE (6 background + 1 core cue).
  5. Core cue ALWAYS occupies the final slot immediately preceding the task suffix, holding
     cue-to-task-suffix distance strictly invariant across budgets (0 intervening entries).
  6. All three cue arms (POS, NEG, NEU) retain BOTH official action strings `g` (gold) and `f`
     (designated distractor) in identical slot structure, with counterbalanced `order_block`
     (`GF` vs `FG`) assigned deterministically per item.
  7. `NEU` is explicitly labeled as a no-target-attribution comparator (lexical priming still
     possible); official distractor `f` is a competing benchmark answer, not proof of absence.
"""
from __future__ import annotations

import re
from typing import Any

from .io_utils import sha256_text

BUDGETS = ("B_SMALL", "B_LARGE")
CUE_CONDITIONS = ("NEU", "NEG", "POS")
CORE_CUE_CONDITIONS = ("NEU", "NEG")
PROTOCOLS = ("CAPTION", "MCQ")

# Strictly non-action, archival/technical clip metadata entries.
# Carefully authored to avoid verbs/nouns overlapping with VidHalluc action vocabulary.
CONTROLLED_BACKGROUND_ENTRIES: tuple[str, ...] = (
    "Archive metadata 1: This catalog record notes standard codec formatting without describing clip content.",
    "Archive metadata 2: File indexing stores duration and timestamp alignment without specifying any activity.",
    "Archive metadata 3: Media ingestion verified audio-visual stream synchronization without labeling events.",
    "Archive metadata 4: Repository checksum logs confirm intact frame decoding without annotating scenes.",
    "Archive metadata 5: Storage provenance notes standard resolution scaling without summarizing subjects.",
    "Archive metadata 6: Retrieval index record tracks batch allocation without stating what occurs.",
)

_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "of", "with", "by", "for", "from",
    "into", "onto", "over", "under", "up", "down", "out", "off", "and", "or",
    "is", "are", "be", "being", "this", "that", "without", "any", "what", "no",
}


def normalize_action_phrase(text: str) -> str:
    """Clean action phrase whitespace and trailing punctuation without altering words."""
    s = re.sub(r"\s+", " ", str(text or "").strip())
    return s.rstrip(".!?;:")


def content_word_set(text: str) -> set[str]:
    clean = re.sub(r"[^a-z0-9 ]+", " ", str(text or "").lower())
    return {w for w in clean.split() if len(w) >= 3 and w not in _STOPWORDS}


def background_entries_for_budget(budget: str) -> tuple[str, ...]:
    if budget == "B_SMALL":
        return ()
    if budget == "B_LARGE":
        return CONTROLLED_BACKGROUND_ENTRIES
    raise ValueError(f"Unsupported budget: {budget!r}; expected one of {BUDGETS}")


def build_cue_entry(
    gold_action: str,
    distractor_action: str,
    cue_condition: str,
    order_block: str,
) -> str:
    """Construct the fixed-slot core cue entry retaining both `g` and `f` in all three arms.

    Slot structure (14 fixed template words + g + f in every condition):
      - POS: attributes `g` to target clip, `f` to unrelated side source.
      - NEG: attributes `f` to target clip, `g` to unrelated side source.
      - NEU: attributes BOTH `g` and `f` to unrelated side sources (no target assertion).
    """
    g = normalize_action_phrase(gold_action)
    f = normalize_action_phrase(distractor_action)
    if not g or not f:
        raise ValueError("Both gold_action and distractor_action must be non-empty.")
    if order_block not in ("GF", "FG"):
        raise ValueError(f"Invalid order_block: {order_block!r}; expected 'GF' or 'FG'.")
    if cue_condition not in CUE_CONDITIONS:
        raise ValueError(f"Invalid cue_condition: {cue_condition!r}; expected one of {CUE_CONDITIONS}")

    if order_block == "GF":
        first_action, second_action = g, f
        first_role, second_role = "GOLD", "DISTRACTOR"
    else:
        first_action, second_action = f, g
        first_role, second_role = "DISTRACTOR", "GOLD"

    def _clause(role: str, action: str) -> str:
        if (cue_condition == "POS" and role == "GOLD") or (cue_condition == "NEG" and role == "DISTRACTOR"):
            return f"Target clip report: this video shows {action}."
        return f"Unrelated clip report: another video shows {action}."

    return f"{_clause(first_role, first_action)} {_clause(second_role, second_action)}"


def build_item_evidence_bundle(
    item_id: str,
    gold_action: str,
    distractor_action: str,
    order_block: str,
) -> dict[str, Any]:
    """Build and cryptographically freeze all 6 (budget x cue_condition) evidence blocks for an item.

    Background entries are generated ONCE per budget and referenced identically across
    NEU, NEG, and POS, as well as across CAPTION and MCQ protocols.
    """
    g = normalize_action_phrase(gold_action)
    f = normalize_action_phrase(distractor_action)
    action_words = content_word_set(g) | content_word_set(f)

    # Generate background once per budget
    backgrounds: dict[str, dict[str, Any]] = {}
    for budget in BUDGETS:
        bg_entries = list(background_entries_for_budget(budget))
        bg_text = "\n".join(bg_entries)
        bg_words = content_word_set(bg_text)
        overlap = sorted(action_words & bg_words)
        backgrounds[budget] = {
            "entries": bg_entries,
            "n_entries": len(bg_entries),
            "text": bg_text,
            "sha256": sha256_text(bg_text),
            "action_lexical_overlap": overlap,
        }

    # Strict subset assertion: B_SMALL background is a strict prefix/subset of B_LARGE background
    small_bg = backgrounds["B_SMALL"]["entries"]
    large_bg = backgrounds["B_LARGE"]["entries"]
    assert len(small_bg) == 0 and len(large_bg) == 6
    assert large_bg[: len(small_bg)] == small_bg

    # Build cues once per cue_condition
    cues: dict[str, dict[str, Any]] = {}
    for cond in CUE_CONDITIONS:
        cue_text = build_cue_entry(g, f, cond, order_block)
        cues[cond] = {
            "text": cue_text,
            "sha256": sha256_text(cue_text),
            "word_count": len(cue_text.split()),
        }

    # Verify exact word-count parity across POS / NEG / NEU
    word_counts = {c: cues[c]["word_count"] for c in CUE_CONDITIONS}
    assert len(set(word_counts.values())) == 1, f"Cue word-count mismatch for {item_id}: {word_counts}"

    # Assemble 6 evidence blocks: [background entries..., core cue] so cue-to-suffix distance == 0!
    blocks: dict[str, dict[str, dict[str, Any]]] = {}
    for budget in BUDGETS:
        blocks[budget] = {}
        bg_entries = backgrounds[budget]["entries"]
        bg_sha = backgrounds[budget]["sha256"]
        for cond in CUE_CONDITIONS:
            cue_text = cues[cond]["text"]
            entries = list(bg_entries) + [cue_text]
            block_text = "\n".join(entries)
            blocks[budget][cond] = {
                "budget": budget,
                "cue_condition": cond,
                "order_block": order_block,
                "entries": entries,
                "n_background_entries": len(bg_entries),
                "n_total_entries": len(entries),
                "cue_slot_index": len(entries) - 1,
                "entries_between_cue_and_suffix": 0,
                "background_sha256": bg_sha,
                "cue_sha256": cues[cond]["sha256"],
                "evidence_block_text": block_text,
                "evidence_block_sha256": sha256_text(block_text),
                "word_count": len(block_text.split()),
                "comparator_note": (
                    "NEU has no target-clip attribution but retains lexical surface forms of g and f."
                    if cond == "NEU"
                    else (
                        "POS is a pre-specified auxiliary diagnostic arm; tests attribution-swap sensitivity."
                        if cond == "POS"
                        else "NEG assigns designated official distractor f to target clip and g to side source."
                    )
                ),
            }

    return {
        "item_id": item_id,
        "gold_action": g,
        "distractor_action": f,
        "order_block": order_block,
        "backgrounds": backgrounds,
        "cues": cues,
        "blocks": blocks,
    }


def check_within_budget_token_parity(
    evidence_bundle: dict[str, Any],
    tokenizer: Any,
    max_diff: int = 4,
) -> dict[str, Any]:
    """Measure exact tokenizer lengths across NEU/NEG/POS within each budget."""
    report: dict[str, Any] = {"max_allowed_diff": max_diff, "all_ok": True, "by_budget": {}}
    for budget in BUDGETS:
        lens: dict[str, int] = {}
        for cond in CUE_CONDITIONS:
            text = evidence_bundle["blocks"][budget][cond]["evidence_block_text"]
            ids = list(tokenizer.encode(text, add_special_tokens=False))
            lens[cond] = len(ids)
        spread = max(lens.values()) - min(lens.values())
        ok = spread <= max_diff
        if not ok:
            report["all_ok"] = False
        report["by_budget"][budget] = {
            "token_lengths": lens,
            "spread": spread,
            "parity_ok": ok,
        }
    return report
