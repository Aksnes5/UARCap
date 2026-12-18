"""D07 Production PTB CIDEr Scorer & Strict Training-Only Reference Isolation Tests."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.frozen_ptb_scorer import (
    FrozenPTBCIDErScorer,
    load_training_only_references_strict,
    validate_query_feature_rows_strict,
)


def _ptb_contract_tokenizer_stub(captions_by_id: dict[str, list[str]]) -> dict[str, list[str]]:
    """Deterministic PTB-style tokenization contract stub for offline Windows tests without Java/pycocoevalcap.

    NOTE: Used strictly with `require_official_ptb=False` (`official_ptb_verified=False`).
    Production Linux server MUST use `require_official_ptb=True` with real Java `PTBTokenizer`!
    """
    out: dict[str, list[str]] = {}
    for k, caps in captions_by_id.items():
        toks = []
        for c in caps:
            s = str(c).lower()
            s = re.sub(r"n't\b", " n't", s)
            s = re.sub(r"'s\b", " 's", s)
            s = re.sub(r"[^\w\s']", " ", s)
            toks.append(" ".join(s.split()))
        out[k] = toks
    return out


def test_production_ptb_fails_closed_when_pycocoevalcap_missing(tmp_path: Path) -> None:
    refs = {"v1": ["a dog runs"], "v2": ["a cat sleeps"]}
    # Production default (`require_official_ptb=True`) MUST NEVER silently fall back to regex!
    with pytest.raises(RuntimeError, match="OFFICIAL_PTB_TOKENIZER_UNAVAILABLE"):
        FrozenPTBCIDErScorer(
            training_refs_by_vid=refs,
            idf_corpus_video_ids=["v1", "v2"],
            cocoeval_dir=tmp_path / "nonexistent_cocoeval",
            require_official_ptb=True,
        )


def test_frozen_ptb_scorer_single_batch_splithalf_empty_contractions_and_permutation_invariance() -> None:
    train_refs = {
        "v1": ["a man isn't playing guitar on stage", "a man is not playing a guitar"],
        "v2": ["a woman's dog runs across the park", "the dog runs fast in a park"],
        "v3": ["two boys are playing soccer outside", "boys play soccer on grass"],
        "v4": ["a chef chops carrots in a kitchen", "someone is chopping carrots"],
    }
    scorer = FrozenPTBCIDErScorer(
        training_refs_by_vid=train_refs,
        idf_corpus_video_ids=["v1", "v2", "v3", "v4"],
        require_official_ptb=False,
        ptb_tokenizer_fn=_ptb_contract_tokenizer_stub,
    )
    assert scorer.official_ptb_verified is False  # Explicitly marked non-official when stubbed!

    # 1. Single-video scoring MUST NOT collapse to 0 (no log(1)=0 bug!)
    s_good = scorer.score_single("v1", "a man isn't playing guitar on stage", refs=train_refs["v1"])
    s_bad = scorer.score_single("v1", "elephant swimming underwater in space", refs=train_refs["v1"])
    assert s_good > 200.0 and s_good > s_bad + 150.0

    # 2. Empty string & whitespace -> exact 0.0
    assert scorer.score_single("v1", "", refs=train_refs["v1"]) == 0.0
    assert scorer.score_single("v1", "   ", refs=train_refs["v1"]) == 0.0

    # 3. Repeated words penalty (should score lower than exact match)
    s_rep = scorer.score_single("v1", "guitar guitar guitar guitar guitar guitar guitar", refs=train_refs["v1"])
    assert s_rep < s_good

    # 4. Split-half scoring works cleanly under identical frozen training DF
    h1 = scorer.score_single("v2", "a woman's dog runs across the park", refs=[train_refs["v2"][0]])
    h2 = scorer.score_single("v2", "a woman's dog runs across the park", refs=[train_refs["v2"][1]])
    assert h1 > h2 > 0.0

    # 5. Batch permutation invariance & exact single-vs-batch match (<= 1e-12)
    preds_a = {"v1": "a man plays guitar", "v2": "a dog runs in the park", "v3": ""}
    preds_b = {"v3": "", "v2": "a dog runs in the park", "v1": "a man plays guitar"}
    ba = scorer.score_batch(preds_a, {k: train_refs[k] for k in preds_a})
    bb = scorer.score_batch(preds_b, {k: train_refs[k] for k in preds_b})
    assert abs(ba["mean_cider_x100"] - bb["mean_cider_x100"]) <= 1e-12
    for vid in preds_a:
        assert abs(ba["per_video_cider_x100"][vid] - scorer.score_single(vid, preds_a[vid], train_refs[vid])) <= 1e-12


def test_upstream_training_only_refs_strict_and_missing_q_i_rows_rejected(tmp_path: Path) -> None:
    # 1. Mixed file containing a prohibited eval ID -> MUST raise INTEGRITY_HOLD (no silent filtering!)
    mixed_p = tmp_path / "mixed_refs.json"
    mixed_p.write_text(json.dumps({"tr1": ["a"], "tr2": ["b"], "test999": ["eval caption"]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="PROHIBITED_EVAL_IDS_IN_TRAINING_REFS_FILE"):
        load_training_only_references_strict(
            mixed_p,
            allowed_train_video_ids=["tr1", "tr2"],
            prohibited_eval_video_ids=["test999"],
        )

    # 2. Pure upstream training-only file -> passes cleanly
    clean_p = tmp_path / "train_only_refs.json"
    clean_p.write_text(json.dumps({"tr1": ["a"], "tr2": ["b"]}), encoding="utf-8")
    loaded = load_training_only_references_strict(
        clean_p,
        allowed_train_video_ids=["tr1", "tr2"],
        prohibited_eval_video_ids=["test999"],
    )
    assert sorted(loaded.keys()) == ["tr1", "tr2"]

    # 3. Missing q/I row or zero-norm q -> MUST raise ENGINEERING_STOP (zero silent zero-vector fallback!)
    q_mat = np.ones((2, 512), dtype=np.float32)
    I_mat = np.ones((2, 196, 512), dtype=np.float32)
    with pytest.raises(RuntimeError, match="MISSING_Q_I_ROWS"):
        validate_query_feature_rows_strict(
            required_video_ids=["tr1", "tr2", "tr_missing"],
            vid_to_row={"tr1": 0, "tr2": 1},
            q_matrix=q_mat,
            I_matrix=I_mat,
        )
    q_zero = q_mat.copy()
    q_zero[1] = 0.0
    with pytest.raises(RuntimeError, match="INVALID_Q_OR_I_FEATURES"):
        validate_query_feature_rows_strict(
            required_video_ids=["tr1", "tr2"],
            vid_to_row={"tr1": 0, "tr2": 1},
            q_matrix=q_zero,
            I_matrix=I_mat,
        )
