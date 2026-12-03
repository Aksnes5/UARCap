"""Comprehensive synthetic unit tests for the zero-annotation 5-category caption action parser.

IMPORTANT: Passing synthetic unit tests verifies rule fidelity only; it does NOT prove
complete semantic accuracy on unseen natural captions.
"""
from __future__ import annotations

import pytest

from uarcap_route_f.caption_parser import (
    ALL_PARSER_CATEGORIES,
    FIVE_CATEGORIES,
    parse_caption_dual_vocab,
    parse_caption_single_mode,
)


@pytest.mark.parametrize(
    "caption,gold,distractor,expected",
    [
        # 7 exact synthetic test sentences from specification Section 8:
        ("A person is playing the piano.", "playing the piano", "playing guitar", "AFFIRMS_GOLD_ONLY"),
        ("A person is not playing the guitar.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        ("The report says guitar, but the person is playing piano.", "playing the piano", "playing guitar", "AFFIRMS_GOLD_ONLY"),
        ("A person is holding a guitar beside a piano.", "playing the piano", "playing guitar", "NEITHER_DETECTED"),
        ("One person plays guitar while another plays piano.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        ("A person is playing both instruments.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        ("A person appears to be playing a musical instrument.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        # Distractor affirmations (including inflections & determiners)
        ("The primary action in the video is playing guitar.", "playing the piano", "playing guitar", "AFFIRMS_DISTRACTOR_ONLY"),
        ("A man plays the acoustic guitar on stage.", "playing the piano", "playing guitar", "AFFIRMS_DISTRACTOR_ONLY"),
        # Both affirmed cleanly in single target subject
        ("The musician is playing the piano and playing guitar in the clip.", "playing the piano", "playing guitar", "AFFIRMS_BOTH"),
        # External attribution only -> conservative AMBIGUOUS_OR_NEGATED
        ("The report says the person is playing guitar.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        ("According to another video, someone is playing guitar.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        # Negations & contractions
        ("The person isn't playing the piano.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        ("She is playing the piano instead of playing guitar.", "playing the piano", "playing guitar", "AFFIRMS_GOLD_ONLY"),
        ("No one is playing guitar or playing piano here.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        # Hedging / conditionals
        ("The person might be playing guitar.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        ("If the man is playing guitar, he is outdoors.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        ("It could be either playing guitar or playing piano.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        # Temporal scope ambiguity
        ("The person was previously playing guitar.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        ("He is about to start playing guitar.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        # Multi-subject ambiguity
        ("A woman is playing piano while another man is playing guitar.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        ("Someone else in the background is playing guitar.", "playing the piano", "playing guitar", "AMBIGUOUS_OR_NEGATED"),
        # Irregular verbs & plural/singular lemmatization
        ("A boy rode a horse across the field.", "riding a horse", "driving a car", "AFFIRMS_GOLD_ONLY"),
        ("A woman drove the car down the highway.", "riding a horse", "driving a car", "AFFIRMS_DISTRACTOR_ONLY"),
        ("She ate an apple in the kitchen.", "eating an apple", "peeling a banana", "AFFIRMS_GOLD_ONLY"),
        ("The chef chopped potatoes in a pan.", "chopping potato", "baking cookies", "AFFIRMS_GOLD_ONLY"),
        ("A person baked a cookie in the oven.", "chopping potato", "baking cookies", "AFFIRMS_DISTRACTOR_ONLY"),
        # Word boundary safety: "car" must NOT match "carrot" or "scarf"
        ("A chef is slicing a carrot while wearing a scarf.", "driving a car", "washing a car", "NEITHER_DETECTED"),
        # Completely unrelated valid caption
        ("Two birds sit quietly on a wooden fence.", "playing the piano", "playing guitar", "NEITHER_DETECTED"),
    ],
)
def test_synthetic_caption_parser_cases(caption: str, gold: str, distractor: str, expected: str) -> None:
    res = parse_caption_single_mode(caption, gold, distractor, use_alias=False, runtime_ok=True)
    assert res["category"] in FIVE_CATEGORIES
    assert res["category"] == expected


def test_invalid_empty_and_degenerate_captions() -> None:
    for bad in ("", "   ", "...", "123", "piano piano piano piano piano piano piano piano piano"):
        r = parse_caption_single_mode(bad, "playing piano", "playing guitar", runtime_ok=True)
        assert r["category"] == "INVALID_OR_EMPTY"
        assert r["invalid_reason"] is not None
    r_err = parse_caption_single_mode("playing piano", "playing piano", "playing guitar", runtime_ok=False)
    assert r_err["category"] == "INVALID_OR_EMPTY"
    assert r_err["invalid_reason"] == "RUNTIME_ERROR"


def test_strict_vs_extended_alias_vocab_sensitivity() -> None:
    # "speaking to the camera" vs "talking to the camera"
    dual = parse_caption_dual_vocab(
        "The host is speaking to the camera.",
        gold_action="talking to the camera",
        distractor_action="washing hands",
    )
    assert dual["strict_lexical"]["category"] == "NEITHER_DETECTED"
    assert dual["extended_alias"]["category"] == "AFFIRMS_GOLD_ONLY"
    assert dual["vocab_agreement"] is False

    # Mutual exclusivity check across all outputs
    assert dual["primary_category"] in ALL_PARSER_CATEGORIES
    assert dual["sensitivity_category"] in ALL_PARSER_CATEGORIES
