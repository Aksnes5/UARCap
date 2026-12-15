"""Section 9.3: Source Isolation, Nested Chain, Exact Token Budget, Fallback, and Dual-Identity Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uarcap_v42_pilot.cohort_chain import (
    build_compliant_nested_chain,
    build_frozen_pilot_cohort,
    chain_donor_rank_hash,
)
from uarcap_v42_pilot.data_isolation import (
    STATE_CHECKED_NO_MATCH,
    STATE_KNOWN_NEAR_DUPLICATE,
    STATE_KNOWN_SAME_SOURCE,
    STATE_UNCHECKED,
    STATE_UNKNOWN_SOURCE,
    STATUS_DATA_ISOLATION_BLOCKED,
    STATUS_ISOLATION_VERIFIED,
    compute_visual_dhash_64,
    plan_media_fingerprint_scan,
    run_source_isolation_audit,
)
from uarcap_v42_pilot.exact_pl_gradient import exact_pl_log_prob_and_prefix_logz
from uarcap_v42_pilot.generator_interface import (
    ExactNewlineAwareLocalTokenizer,
    LEGACY_V2_DEFAULT_PROMPT_TEMPLATE,
    ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
    V42GenerationCache,
    V42_CACHE_SCHEMA_VERSION,
    build_feasible_original_prompt,
    calibrate_budget_B_no_reward,
    count_exact_model_input_tokens,
    resolve_prompt_with_cap_and_fallback,
    verify_model_input_length_against_embeds,
)


def _yt(idx: int) -> str:
    return f"VID{idx:08d}"


def test_source_isolation_linked_donors_near_dups_unknown_and_missing_media_block() -> None:
    """Verifies 5-state classification, connected-component near-dup exclusion, unknown source, and DATA_ISOLATION_BLOCKED."""
    queries = [
        {"video_id": "video1", "source_key": f"YT::{_yt(1)}"},
        {"video_id": "video2", "source_key": f"YT::{_yt(2)}"},
    ]
    eval_sources = [f"YT::{_yt(99)}"]

    # Donors:
    # - _yt(1).0: exact same source as query video1 -> KNOWN_SAME_SOURCE
    # - _yt(99).0: exact same source as eval -> KNOWN_SAME_SOURCE
    # - _yt(10).0: different YouTube ID, but IDENTICAL content_sha256 to query video2 -> KNOWN_NEAR_DUPLICATE
    # - _yt(11).0: transitively linked to _yt(10) via near-dup -> KNOWN_NEAR_DUPLICATE
    # - _yt(20).0: clean donor with verified fingerprint -> CHECKED_NO_MATCH
    # - malformed_id: -> UNKNOWN_SOURCE
    donors = [
        {"row_idx": 0, "clip_id": f"{_yt(1)}.0", "brief_caption": "cap a"},
        {"row_idx": 1, "clip_id": f"{_yt(99)}.0", "brief_caption": "cap b"},
        {"row_idx": 2, "clip_id": f"{_yt(10)}.0", "brief_caption": "shared cap"},
        {"row_idx": 3, "clip_id": f"{_yt(11)}.0", "brief_caption": "cap c"},
        {"row_idx": 4, "clip_id": f"{_yt(20)}.0", "brief_caption": "shared cap"},
        {"row_idx": 5, "clip_id": "BAD_CLIP_ID", "brief_caption": "cap bad"},
    ]
    e_ids = [d["clip_id"] for d in donors]

    # Case A: missing donor media fingerprints -> MUST emit DATA_ISOLATION_BLOCKED (UNCHECKED != CHECKED_NO_MATCH)
    res_blocked = run_source_isolation_audit(
        query_records=queries,
        eval_source_keys=eval_sources,
        donor_rows=donors,
        e_ids=e_ids,
        e_shape=(len(donors), 512),
        query_fingerprints={f"YT::{_yt(1)}": {"content_sha256": "aaa"}, f"YT::{_yt(2)}": {"content_sha256": "bbb"}},
        donor_fingerprints={},  # missing donor fingerprints!
        require_donor_media_coverage=True,
    )
    assert res_blocked.status == STATUS_DATA_ISOLATION_BLOCKED
    assert res_blocked.donor_states[f"{_yt(20)}.0"] == STATE_UNCHECKED
    assert res_blocked.donor_states["BAD_CLIP_ID"] == STATE_UNKNOWN_SOURCE

    # Case B: complete fingerprints -> connected-component propagation excludes _yt(10) AND _yt(11)
    q_fps = {
        f"YT::{_yt(1)}": {"content_sha256": "hash_q1"},
        f"YT::{_yt(2)}": {"content_sha256": "hash_q2_dup"},
    }
    d_fps = {
        f"YT::{_yt(1)}": {"content_sha256": "hash_q1"},
        f"YT::{_yt(99)}": {"content_sha256": "hash_eval"},
        f"YT::{_yt(10)}": {"content_sha256": "hash_q2_dup"},  # exact media dup of video2!
        f"YT::{_yt(11)}": {"content_sha256": "hash_11"},
        f"YT::{_yt(20)}": {"content_sha256": "hash_clean_20"},
    }
    res_ok = run_source_isolation_audit(
        query_records=queries,
        eval_source_keys=eval_sources,
        donor_rows=donors,
        e_ids=e_ids,
        e_shape=(len(donors), 512),
        query_fingerprints=q_fps,
        donor_fingerprints=d_fps,
        explicit_near_dup_pairs=[(f"YT::{_yt(10)}", f"YT::{_yt(11)}", "perceptual_link")],
        require_donor_media_coverage=True,
    )
    assert res_ok.status == STATUS_ISOLATION_VERIFIED
    assert res_ok.donor_states[f"{_yt(1)}.0"] == STATE_KNOWN_SAME_SOURCE
    assert res_ok.donor_states[f"{_yt(99)}.0"] == STATE_KNOWN_SAME_SOURCE
    assert res_ok.donor_states[f"{_yt(10)}.0"] == STATE_KNOWN_NEAR_DUPLICATE
    assert res_ok.donor_states[f"{_yt(11)}.0"] == STATE_KNOWN_NEAR_DUPLICATE
    assert res_ok.donor_states[f"{_yt(20)}.0"] == STATE_CHECKED_NO_MATCH
    assert res_ok.donor_states["BAD_CLIP_ID"] == STATE_UNKNOWN_SOURCE
    assert res_ok.compliant_donor_sources == [f"YT::{_yt(20)}"]
    # Multi-source shared text: "shared cap" was linked to excluded _yt(10) AND clean _yt(20)
    assert res_ok.text_multi_source_audit["n_multi_source_texts"] == 1


def test_nested_chain_whole_source_order_dedup_and_cohort_gating() -> None:
    """Verify whole-source SHA256('42-A|'+src) ordering, multi-source dedup, strict nesting, and cohort gate."""
    train_videos = [{"video_id": f"video{i}", "source_key": f"YT::{_yt(i)}"} for i in range(1, 25)]
    q_fps = {f"YT::{_yt(i)}": {"content_sha256": f"qh_{i}"} for i in range(1, 25)}

    donor_rows = []
    d_fps = {}
    row_idx = 0
    # Create 35 compliant donor sources with 2 clips each (70 clips total), plus shared duplicate text
    for s in range(100, 135):
        yt = _yt(s)
        d_fps[f"YT::{yt}"] = {"content_sha256": f"dh_{s}"}
        for c in range(2):
            cap = "common shared caption" if (s % 10 == 0 and c == 0) else f"donor {s} clip {c} caption"
            donor_rows.append({"row_idx": row_idx, "clip_id": f"{yt}.{c}", "brief_caption": cap})
            row_idx += 1

    # Matching embeddings for duplicate text
    rng = np.random.Generator(np.random.PCG64(55))
    E_mat = rng.standard_normal((len(donor_rows), 512)).astype(np.float32)
    shared_vec = E_mat[0].copy()
    for r in donor_rows:
        if r["brief_caption"] == "common shared caption":
            E_mat[r["row_idx"]] = shared_vec

    iso = run_source_isolation_audit(
        query_records=train_videos,
        eval_source_keys=[],
        donor_rows=donor_rows,
        e_ids=[r["clip_id"] for r in donor_rows],
        e_shape=E_mat.shape,
        query_fingerprints=q_fps,
        donor_fingerprints=d_fps,
        require_donor_media_coverage=True,
    )
    assert iso.status == STATUS_ISOLATION_VERIFIED

    cohort = build_frozen_pilot_cohort(train_videos=train_videos, isolation_audit=iso, n_pilot=12, n_calibration=4)
    assert len(cohort.pilot_sources) == 12
    assert len(cohort.calibration_sources) == 4
    pilot_keys = {x["canonical_component_key"] for x in cohort.pilot_sources}
    calib_keys = {x["canonical_component_key"] for x in cohort.calibration_sources}
    assert pilot_keys.isdisjoint(calib_keys)

    chain = build_compliant_nested_chain(
        donor_rows=donor_rows,
        isolation_audit=iso,
        target_levels=(20, 50),
        e_matrix=E_mat,
    )
    assert chain.nesting_verified is True
    assert chain.relative_order_verified is True
    assert chain.embedding_equivalence_verified is True
    lv20 = chain.levels["20"]
    lv50 = chain.levels["50"]
    assert lv20.n_clips >= 20 and lv50.n_clips >= 50
    # Verify exact SHA256('42-A|' + donor_source) ordering
    hashes50 = [chain_donor_rank_hash(s) for s in lv50.included_sources]
    assert hashes50 == sorted(hashes50)


def test_exact_token_budget_trailing_newline_fallback_and_dual_identity(tmp_path: Path) -> None:
    """Verifies exact model input tokens (1+before+32+after), trailing newline (+1), cap fallback, and dual identity."""
    tok = ExactNewlineAwareLocalTokenizer()
    sample_caps = [
        "dog is licking a cat",
        "a dog is staring at its owner",
        "affecting shown by dog to the cat",
        "a cat is panting at the camera",
        "a cat sneaks up to its owner",
    ]
    c_prod = count_exact_model_input_tokens(sample_caps, tok, prompt_template=ORIGINAL_PRODUCTION_PROMPT_TEMPLATE)
    c_v2 = count_exact_model_input_tokens(sample_caps, tok, prompt_template=LEGACY_V2_DEFAULT_PROMPT_TEMPLATE)
    # Exact formula check
    assert c_prod.total_model_input_tokens == 1 + c_prod.before_tokens + 32 + c_prod.after_tokens
    # Trailing newline MUST change token count by +1!
    assert c_prod.total_model_input_tokens == c_v2.total_model_input_tokens + 1
    assert c_prod.has_trailing_newline is True and c_v2.has_trailing_newline is False
    verify_model_input_length_against_embeds(c_prod, c_prod.total_model_input_tokens)

    # 8-source budget calibration: p95 nearest-rank on 8 sources == exact maximum
    calib_map = {f"s{i}": [f"word " * (i + 2)] * 5 for i in range(8)}
    cal = calibrate_budget_B_no_reward(calib_map, tok, prompt_template=ORIGINAL_PRODUCTION_PROMPT_TEMPLATE)
    assert cal["p95_calib_tokens"] == max(cal["sorted_calibration_lengths"])
    assert cal["budget_B"] <= 2048 - 64

    # Feasible greedy baseline + over-budget fallback + no-retrieval fallback
    ranked = [
        {"text_id": "t0", "text": "very " * 40 + "long sentence"},
        {"text_id": "t1", "text": "short one"},
        {"text_id": "t2", "text": "short two"},
        {"text_id": "t3", "text": "short three"},
        {"text_id": "t4", "text": "short four"},
        {"text_id": "t5", "text": "short five"},
    ]
    tight_B = count_exact_model_input_tokens(["short one", "short two", "short three", "short four", "short five"], tok).total_model_input_tokens
    fb = build_feasible_original_prompt(ranked, tight_B, tok)
    assert fb.has_five_sentence_baseline is True
    assert fb.used_no_retrieval_fallback is False
    assert fb.skipped_over_budget_count == 1
    assert fb.text_ids == ("t1", "t2", "t3", "t4", "t5")

    # Impossibly tiny B -> common no-retrieval fallback
    fb_nr = build_feasible_original_prompt(ranked, 10, tok)
    assert fb_nr.has_five_sentence_baseline is False
    assert fb_nr.used_no_retrieval_fallback is True
    assert fb_nr.captions == ()

    # Dual identity: two DIFFERENT over-budget raw lists fall back to the SAME effective prompt!
    # They MUST have DISTINCT raw_list_identity_key (and distinct PL log-probs) while sharing effective_input_identity_key!
    dcfg = {"profile_id": "original_production_v3_beam5", "beam_width": 5, "seed": 42}
    rec1 = resolve_prompt_with_cap_and_fallback(
        video_id="video1",
        corpus_id="500K",
        raw_ordered_text_ids=["t0", "t1", "t2", "t3", "t4"],
        raw_ordered_captions=[ranked[0]["text"], "short one", "short two", "short three", "short four"],
        budget_B=tight_B,
        fixed_fallback=fb,
        tokenizer=tok,
        frame_features_sha256="fsha",
        full_model_weights_sha256="wsha",
        precision_mode="fp16",
        decode_cfg=dcfg,
    )
    rec2 = resolve_prompt_with_cap_and_fallback(
        video_id="video1",
        corpus_id="500K",
        raw_ordered_text_ids=["t0", "t2", "t1", "t3", "t5"],
        raw_ordered_captions=[ranked[0]["text"], "short two", "short one", "short three", "short five"],
        budget_B=tight_B,
        fixed_fallback=fb,
        tokenizer=tok,
        frame_features_sha256="fsha",
        full_model_weights_sha256="wsha",
        precision_mode="fp16",
        decode_cfg=dcfg,
    )
    assert rec1.over_budget and rec2.over_budget
    assert rec1.used_cap_fallback and rec2.used_cap_fallback
    assert rec1.raw_list_identity_key != rec2.raw_list_identity_key
    assert rec1.effective_input_identity_key == rec2.effective_input_identity_key

    # Raw PL log-probs remain distinct (never renormalized on fallback)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    lp1, _ = exact_pl_log_prob_and_prefix_logz(scores, (0, 1, 2, 3, 4), 0.1)
    lp2, _ = exact_pl_log_prob_and_prefix_logz(scores, (0, 2, 1, 3, 5), 0.1)
    assert abs(lp1 - lp2) > 1e-4

    # Cache hit works on shared effective_input_identity_key
    cache = V42GenerationCache(tmp_path / "v42_cache")
    cache.put(
        rec1.effective_input_identity_key,
        {
            "cache_schema_version": V42_CACHE_SCHEMA_VERSION,
            "effective_input_identity_key": rec1.effective_input_identity_key,
            "caption": "a generated caption",
            "identity": {
                "cache_schema_version": V42_CACHE_SCHEMA_VERSION,
                "video_id": "video1",
                "frame_features_sha256": "fsha",
                "full_model_weights_sha256": "wsha",
                "prompt_template_sha256": rec1.effective_token_count.template_sha256,
                "tokenizer_sha256": tok.tokenizer_sha256,
                "effective_prompt_sha256": rec1.effective_token_count.rendered_prompt_sha256,
                "precision_mode": "fp16",
                "decode_cfg": dcfg,
            },
        },
    )
    hit = cache.get(rec2.effective_input_identity_key)
    assert hit is not None and hit["caption"] == "a generated caption"


def test_visual_dhash64_and_media_scan_plan(tmp_path: Path) -> None:
    """Deterministic dHash64 distinguishes distinct frames and media planner never downloads."""
    f1 = np.tile(np.linspace(0, 1, 18), (16, 1))
    f2 = np.tile(np.linspace(1, 0, 18), (16, 1))
    assert compute_visual_dhash_64(f1) != compute_visual_dhash_64(f2)

    existing = tmp_path / "v1.mp4"
    existing.write_bytes(b"0" * 1024)
    plan = plan_media_fingerprint_scan([existing, tmp_path / "missing.mp4"])
    assert plan["existing_media_count"] == 1
    assert plan["missing_media_count"] == 1
    assert plan["auto_download_permitted"] is False
