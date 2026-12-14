"""Stage 0 Unit Tests: Source Isolation, Real-Tokenizer Interface, Causal Shift & Stats."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from uarcap_next.common.evcap_bridge import (
    align_content_words_to_subwords,
    compute_masked_causal_log_likelihood_numpy,
)
from uarcap_next.common.source_isolation import (
    VideoSourceRecord,
    create_source_isolated_splits,
    filter_retrieval_candidates_by_source,
)
from uarcap_next.common.stats_eval import evaluate_paired_systems
from uarcap_next.common.token_budget import (
    audit_token_budget_feasibility,
    evaluate_slot_replacement_budget,
    load_production_prompt_tokenizer,
)


def test_source_isolation_clusters_shared_youtube_hash_and_overlap() -> None:
    records = []
    # 20 distinct verified sources, with first 4 having duplicate/overlapping clips
    for i in range(20):
        records.append(
            VideoSourceRecord(
                video_id=f"vid_{i}_a",
                split_origin="msrvtt_train",
                url=f"https://www.youtube.com/watch?v=SRCID{i:06d}",
                start_time=0.0,
                end_time=10.0,
            )
        )
    # Overlapping clip on source 0 -> MUST land in same cluster as vid_0_a
    records.append(
        VideoSourceRecord(
            video_id="vid_0_overlap",
            split_origin="msrvtt_train",
            url="https://youtu.be/SRCID000000",
            start_time=5.0,
            end_time=15.0,
        )
    )
    # Unverified source -> MUST be excluded when require_verified_sources=True
    records.append(VideoSourceRecord(video_id="vid_unver", split_origin="msrvtt_train"))
    # Contaminated source touching official test split -> MUST be excluded from internal splits
    records.append(
        VideoSourceRecord(
            video_id="vid_1_test_leak",
            split_origin="msrvtt_test",
            url="https://www.youtube.com/watch?v=SRCID000001",
            start_time=2.0,
            end_time=8.0,
        )
    )

    manifest = create_source_isolated_splits(
        records,
        split_source_counts={"probe_96": 4, "train_512": 6, "dev_300": 4, "replication_300": 4},
        seed=123,
    )
    assert manifest["status"] == "PASS"
    assert manifest["leakage_audit"]["is_disjoint"] is True
    assert manifest["summary"]["n_temporal_overlap_pairs_detected"] >= 1
    assert manifest["summary"]["n_unverified_videos"] == 1

    # Contaminated source 1 (vid_1_a) and unverified vid_unver must NOT appear in any internal split
    all_assigned = set()
    for vids in manifest["splits_videos"].values():
        all_assigned.update(vids)
    assert "vid_1_a" not in all_assigned
    assert "vid_unver" not in all_assigned
    # vid_0_a and vid_0_overlap must be in the EXACT same split
    v2c = manifest["video_to_cluster"]
    assert v2c["vid_0_a"] == v2c["vid_0_overlap"]

    # Retrieval filter must exclude self AND same-source clip AND external same-YouTube clip
    cands = [
        {"video_id": "vid_0_a", "caption": "self hit"},
        {"video_id": "vid_0_overlap", "caption": "same source hit"},
        {"video_id": "ufo_999", "url": "https://youtu.be/SRCID000000", "caption": "external same yt"},
        {"video_id": "vid_2_a", "caption": "valid clean hit"},
    ]
    kept, stats = filter_retrieval_candidates_by_source("vid_0_a", cands, v2c)
    assert len(kept) == 1 and kept[0]["video_id"] == "vid_2_a"
    assert stats["n_excluded_self"] == 1
    assert stats["n_excluded_same_source"] == 2


def test_real_tokenizer_offline_fail_and_budget_audit() -> None:
    # Offline production mode MUST hard-fail when certified local Vicuna directory is missing
    with pytest.raises(FileNotFoundError):
        load_production_prompt_tokenizer("/nonexistent/vicuna-7b-v1.3", allow_local_proxy=False)

    tok = load_production_prompt_tokenizer(None, allow_local_proxy=True)
    assert tok.provenance == "local_cpu_subword_proxy_test_only"
    assert tok.is_real_vicuna is False

    base = ["a tall man is playing volleyball on a sunny beach", "two women talk inside an office"]
    chk_shorter = evaluate_slot_replacement_budget(base, 0, "a man plays volleyball", tok, budget_mode="non_increasing")
    assert chk_shorter["allowed"] is True and chk_shorter["delta_tokens"] <= 0
    chk_longer = evaluate_slot_replacement_budget(
        base, 0, "a very tall athletic man is energetically playing championship volleyball on a bright beach", tok, budget_mode="non_increasing"
    )
    assert chk_longer["allowed"] is False and chk_longer["delta_tokens"] > 0

    audit = audit_token_budget_feasibility(
        ["v1", "v2"],
        {"v1": base, "v2": base},
        {"v1": [{"caption": "a man plays volleyball"}], "v2": [{"caption": "people play sports"}]},
        {"v1": [{"caption": "a man hits a ball"}], "v2": [{"caption": "a game on beach"}]},
        tok,
    )
    assert audit["status"] == "PASS"
    assert audit["coverage"]["either_actionable_rate"] == 1.0


def test_subword_alignment_padding_exclusion_and_causal_shift() -> None:
    tok = load_production_prompt_tokenizer(None, allow_local_proxy=True)
    # "volleyball" (>7 chars) splits into 2 subwords in LocalProxySubwordTokenizer -> both must be masked!
    aligned = align_content_words_to_subwords("a man playing volleyball outside", ["volleyball"], tok)
    assert aligned["n_masked_tokens"] >= 2
    assert "volleyball" in aligned["aligned_words"]

    # Verify exact causal shift: logits[prefix_len + t - 1] predicts target_ids[t], NOT logits[prefix_len + t]
    prefix_len = 5
    target_ids = [10, 11, 0, 12]  # index 2 is pad_token_id=0
    target_mask = [True, False, True, True]  # index 2 masked True but MUST be excluded because pad!
    vocab = 20
    logits = np.full((prefix_len + len(target_ids), vocab), -10.0, dtype=np.float64)
    # Put high logit at exact causal-shifted positions (prefix_len + t - 1) for t=0 and t=3
    logits[prefix_len + 0 - 1, 10] = 10.0
    logits[prefix_len + 3 - 1, 12] = 10.0
    # Put misleading high logit at unshifted position to ensure unshifted indexing would fail
    logits[prefix_len + 0, 10] = -10.0

    res = compute_masked_causal_log_likelihood_numpy(logits, prefix_len, target_ids, target_mask, pad_token_id=0)
    assert res["n_valid_tokens"] == 2
    assert res["n_pad_excluded"] == 1
    assert res["mean_log_likelihood"] > -0.01  # nearly 0 log-prob -> prob ~ 1.0


def test_source_clustered_paired_bootstrap_full_denominator() -> None:
    topics = ["guitar", "volleyball", "camel", "robot", "kitchen", "bicycle"]
    vids = [f"v{i}" for i in range(12)]
    v2c = {f"v{i}": f"C{i // 2}" for i in range(12)}
    refs = {
        f"v{i}": [
            f"a person uses {topics[i % len(topics)]} outside",
            f"someone with {topics[i % len(topics)]} in video",
        ]
        for i in range(12)
    }
    base = {v: "an unrelated quiet scene" for v in vids}
    cand = {
        f"v{i}": (f"a person uses {topics[i % len(topics)]} outside" if i % 2 == 0 else base[f"v{i}"])
        for i in range(12)
    }

    ev = evaluate_paired_systems(base, cand, refs, vids, v2c, n_boot=500, seed=42)
    assert ev["cider_x100"]["n_videos_full_denominator"] == 12
    assert ev["cider_x100"]["n_source_clusters"] == 6
    assert ev["cider_x100"]["paired_delta"] > 0.0
