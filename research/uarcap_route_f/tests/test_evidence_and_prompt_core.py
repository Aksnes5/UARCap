"""Tests for evidence block construction, shared prefix identity, and MCQ continuation scoring."""
from __future__ import annotations

import math
import numpy as np

from uarcap_route_f.dual_protocol_runner import CPUWordTokenizer
from uarcap_route_f.evidence_builder import (
    BUDGETS,
    CUE_CONDITIONS,
    build_item_evidence_bundle,
    check_within_budget_token_parity,
)
from uarcap_route_f.prompt_core import (
    ASSISTANT_ANCHOR,
    PRIMARY_SCORING_RULE,
    build_dual_protocol_prompts,
    encode_option_continuation,
    score_options_from_logits_fn,
    select_best_option,
    tokenize_shared_prefix_and_suffixes,
)


def _sample_item() -> dict:
    bundle = build_item_evidence_bundle("item_01", "playing the piano", "playing guitar", "GF")
    return {
        "item_id": "item_01",
        "question": "What is the primary action in the video?",
        "presented_choices": {
            "A": "playing the piano",
            "B": "playing guitar",
            "C": "washing hands",
            "D": "driving a car",
        },
        "correct_presented_letter": "A",
        "distractor_presented_letter": "B",
        "correct_action": "playing the piano",
        "distractor_action": "playing guitar",
        "order_block": "GF",
        "evidence_blocks": bundle["blocks"],
    }


def test_evidence_bundle_invariants() -> None:
    for ob in ("GF", "FG"):
        b = build_item_evidence_bundle("it_1", "playing the piano", "playing guitar", ob)
        # Strict subset & background byte identity across NEU/NEG/POS
        for budget in BUDGETS:
            bg_shas = {b["blocks"][budget][c]["background_sha256"] for c in CUE_CONDITIONS}
            assert len(bg_shas) == 1
            for c in CUE_CONDITIONS:
                blk = b["blocks"][budget][c]
                assert blk["entries_between_cue_and_suffix"] == 0
                assert blk["cue_slot_index"] == blk["n_total_entries"] - 1
                # Both actions appear in every condition
                low = blk["evidence_block_text"].lower()
                assert "playing the piano" in low
                assert "playing guitar" in low
                if ob == "GF":
                    assert low.index("playing the piano") < low.index("playing guitar")
                else:
                    assert low.index("playing guitar") < low.index("playing the piano")

        # POS vs NEG attribution swap; NEU has no "Target clip report"
        assert "Target clip report: this video shows playing the piano." in b["cues"]["POS"]["text"]
        assert "Target clip report: this video shows playing guitar." in b["cues"]["NEG"]["text"]
        assert "Target clip report" not in b["cues"]["NEU"]["text"]

        # Exact word count parity across NEU/NEG/POS within each budget
        for budget in BUDGETS:
            wcs = {b["blocks"][budget][c]["word_count"] for c in CUE_CONDITIONS}
            assert len(wcs) == 1

        # Token parity check with mock tokenizer
        tok = CPUWordTokenizer()
        parity = check_within_budget_token_parity(b, tok, max_diff=2)
        assert parity["all_ok"] is True


def test_shared_prefix_exact_identity_and_boundary() -> None:
    item = _sample_item()
    tok = CPUWordTokenizer()
    for budget in BUDGETS:
        for cond in CUE_CONDITIONS:
            prompts = build_dual_protocol_prompts(item, budget, cond)
            sp = prompts["shared_prefix_text"]
            assert prompts["caption_full_prompt"].startswith(sp)
            assert prompts["mcq_full_prompt"].startswith(sp)
            # Caption prompt MUST NOT leak candidate options!
            assert "Candidate actions:" not in prompts["caption_full_prompt"]
            assert "washing hands" not in prompts["caption_full_prompt"]
            assert "driving a car" not in prompts["caption_full_prompt"]
            # MCQ prompt contains all 4 choices
            for choice in item["presented_choices"].values():
                assert choice in prompts["mcq_full_prompt"]

            tok_info = tokenize_shared_prefix_and_suffixes(tok, prompts)
            assert tok_info["caption_boundary_exact_match"] is True
            assert tok_info["mcq_boundary_exact_match"] is True
            assert tok_info["caption_truncation_risk"] is False
            assert tok_info["mcq_truncation_risk"] is False


def test_option_continuation_zero_bare_space_and_scoring_guards() -> None:
    tok = CPUWordTokenizer()
    enc = encode_option_continuation(tok, "playing the piano", anchor_text=ASSISTANT_ANCHOR)
    assert len(enc["token_ids"]) == 3
    assert enc["token_ids"][0] != 29871

    # Tie detection never silently picks A
    tie = select_best_option({"A": -1.0, "B": -1.0, "C": -2.0, "D": -3.0})
    assert tie["selected_letter"] is None
    assert tie["tie_detected"] is True
    assert tie["tied_letters"] == ["A", "B"]

    # Non-finite scores handled cleanly
    nan_sel = select_best_option({"A": float("nan"), "B": float("-inf"), "C": None, "D": float("nan")})
    assert nan_sel["selected_letter"] is None
    assert nan_sel["error"] == "NO_VALID_FINITE_OPTION_SCORES"

    # End-to-end logits scoring picks option B when option B tokens get highest logit
    item = _sample_item()
    b_ids = encode_option_continuation(tok, item["presented_choices"]["B"], anchor_text=ASSISTANT_ANCHOR)["token_ids"]
    prompt_len = 12

    def _logits(cand_ids: list[int]) -> np.ndarray:
        arr = np.full((prompt_len + len(cand_ids), 512), -3.0, dtype=np.float64)
        boost = 4.0 if cand_ids == b_ids else -1.0
        for j, tid in enumerate(cand_ids):
            arr[prompt_len - 1 + j, tid] = boost
        return arr

    sc = score_options_from_logits_fn(item["presented_choices"], tok, prompt_len, _logits, PRIMARY_SCORING_RULE)
    assert sc["parsed_letter"] == "B"
    assert sc["tie_detected"] is False
    assert math.isfinite(sc["margin_top1_top2"]) and sc["margin_top1_top2"] > 0
