"""Tests for P3 independent nested manifests and fixed strict-membership retrieval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uarcap_120h.constants import REPO_ROOT
from uarcap_120h.nested_manifests import (
    compute_chain_independence_audit,
    generate_nested_chain,
    verify_nested_chain_files,
)
from uarcap_120h.retrieval_nested_fixed import (
    audit_top20_strict_manifest_membership,
    compare_top20_set_vs_rank,
    retrieve_nested_cpu_reference,
    verify_duplicate_caption_embedding_equivalence,
)


def _make_synthetic_corpus(n_clips: int = 300) -> list[tuple[str, str, str, str]]:
    topics = ["sports", "cooking", "music", "nature", "tech"]
    rows = []
    for i in range(n_clips):
        src = f"src_{i // 3:03d}"
        cid = f"{src}.{i % 3}"
        topic = topics[i % len(topics)]
        # Intentionally share identical brief captions across multiple clips/sources
        cap = f"a {topic} scene showing activity number {i % 60}"
        rows.append((cid, src, topic, cap))
    return rows


def test_independent_nested_chains_strict_nesting_and_independence(tmp_path: Path) -> None:
    rows = _make_synthetic_corpus(300)
    st_b = generate_nested_chain(rows, "chain_b", "seed_B", [30, 120, 240, None], tmp_path / "b")
    st_c = generate_nested_chain(rows, "chain_c", "seed_C", [30, 120, 240, None], tmp_path / "c")

    assert st_b["strictly_nested_verified"] is True
    assert st_c["strictly_nested_verified"] is True
    assert st_b["levels"]["30"]["clips"] == 30
    assert st_b["levels"]["120"]["clips"] == 120
    assert st_b["levels"]["full"]["clips"] == 300

    # Independently verify manifest TSV nesting
    verify_nested_chain_files(
        [
            tmp_path / "b" / "clips_chain_b_30.tsv",
            tmp_path / "b" / "clips_chain_b_120.tsv",
            tmp_path / "b" / "clips_chain_b_240.tsv",
            tmp_path / "b" / "clips_chain_b_full.tsv",
        ]
    )

    # Check independence between Chain B and Chain C at small scale
    ind = compute_chain_independence_audit(
        {"chain_b": tmp_path / "b" / "clips_chain_b_30.tsv", "chain_c": tmp_path / "c" / "clips_chain_c_30.tsv"}
    )
    jacc = ind["pairwise"]["chain_b__vs__chain_c"]["jaccard"]
    assert jacc < 0.5, f"Expected independent chains to have low Jaccard at 10% scale, got {jacc}"


def test_fixed_nested_retrieval_zero_out_of_manifest_clip_leakage() -> None:
    rows = _make_synthetic_corpus(180)
    ids = [r[0] for r in rows]
    topics = [r[2] for r in rows]
    briefs = [r[3] for r in rows]
    id2row = {c: i for i, c in enumerate(ids)}

    # Identical brief captions get identical text embeddings
    rng = np.random.default_rng(42)
    cap_vec = {cap: rng.normal(size=16).astype(np.float32) for cap in sorted(set(briefs))}
    emb = np.stack([cap_vec[b] for b in briefs], axis=0)

    scale_sets = {
        "small": set(ids[:40]),
        "medium": set(ids[:100]),
        "full": set(ids),
    }
    q_vecs = rng.normal(size=(5, 16)).astype(np.float32)
    outputs, audits = retrieve_nested_cpu_reference(
        query_ids=[f"video{i}" for i in range(5)],
        query_vectors=q_vecs,
        full_ids=ids,
        scale_sets=scale_sets,
        id2row=id2row,
        brief_captions=briefs,
        topics=topics,
        text_embeddings=emb,
        topk=10,
    )
    assert audits["embedding_equivalence"]["exact_equivalence"] is True
    for s in ("small", "medium", "full"):
        sa = audits["scale_audits"][s]
        assert sa["passed"] is True
        assert sa["leaked_entries"] == 0
        assert sa["leaked_clips"] == 0
        # Double-check every clip_id directly
        for qk, entries in outputs[s].items():
            for e in entries:
                assert e["clip_ids"], f"Empty clip_ids in {s}/{qk}"
                assert all(c in scale_sets[s] for c in e["clip_ids"])


def test_duplicate_caption_embedding_divergence_detected() -> None:
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    groups = {"same caption": ["c1", "c2"], "other": ["c3"]}
    id2row = {"c1": 0, "c2": 1, "c3": 2}
    res = verify_duplicate_caption_embedding_equivalence(emb, groups, id2row, atol=1e-6)
    assert res["exact_equivalence"] is False
    assert res["n_divergent_groups"] == 1


def test_top20_set_vs_rank_fp16_near_tie_comparison() -> None:
    a = {"q1": [{"caption": "cap A", "score": 0.3000}, {"caption": "cap B", "score": 0.2999}]}
    b = {"q1": [{"caption": "cap B", "score": 0.29995}, {"caption": "cap A", "score": 0.29990}]}
    cmp = compare_top20_set_vs_rank(a, b, tie_tol=5e-4)
    assert cmp["top20_set_exact"] == 1
    assert cmp["top20_rank_exact"] == 0
    assert cmp["top1_exact"] == 0
    assert cmp["top1_diff_explained_by_fp16_tie"] == 1


def test_repo_real_manifests_strictly_nested() -> None:
    paths = [REPO_ROOT / "manifests" / f"clips_{s}.tsv" for s in ("10k", "50k", "100k", "250k", "500k", "full")]
    if all(p.exists() for p in paths):
        res = verify_nested_chain_files(paths)
        assert res["strictly_nested"] is True
        assert [lv["n_clips"] for lv in res["levels"]] == [10000, 50000, 100000, 250000, 500000, 1091712]
