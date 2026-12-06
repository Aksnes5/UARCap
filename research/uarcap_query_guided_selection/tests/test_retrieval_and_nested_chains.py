"""Tests for strict nested chains, zero clip_id leakage, embedding equiv, diff classifier, & FP16 ties."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uarcap_qfes.constants import REPO_ROOT
from uarcap_qfes.nested_manifests import (
    compute_chain_independence_audit,
    generate_nested_chain,
    verify_nested_chain_files,
)
from uarcap_qfes.preflight import check_legacy_10k_leakage
from uarcap_qfes.retrieval_nested_fixed import (
    audit_top20_strict_manifest_membership,
    classify_retrieval_repair_impact,
    compare_top20_set_vs_rank,
    retrieve_nested_cpu_reference,
    verify_duplicate_caption_embedding_equivalence,
)


def _synthetic_rows(n: int = 300) -> list[tuple[str, str, str, str]]:
    topics = ("sports", "cooking", "music", "nature", "travel")
    rows = []
    for i in range(n):
        src = f"src_{i // 3:03d}"
        cid = f"{src}.{i % 3}"
        topic = topics[i % len(topics)]
        # Intentional duplicate brief captions across distinct clips to test strict scale filtering
        brief = f"a person doing activity {i % 60} in a {topic} scene"
        rows.append((cid, src, topic, brief))
    return rows


def test_nested_chain_strict_nesting_and_independence(tmp_path: Path) -> None:
    rows = _synthetic_rows(300)
    st_b = generate_nested_chain(rows, "chain_b", "seed_B_2026", [30, 100, 200, None], tmp_path / "b")
    st_c = generate_nested_chain(rows, "chain_c", "seed_C_2026", [30, 100, 200, None], tmp_path / "c")
    assert st_b["strictly_nested_verified"] is True
    assert st_c["strictly_nested_verified"] is True

    ver = verify_nested_chain_files(
        [tmp_path / "b" / f"clips_chain_b_{lv}.tsv" for lv in ("30", "100", "200", "full")]
    )
    assert ver["strictly_nested"] is True
    assert [lv["n_clips"] for lv in ver["levels"]] == [30, 100, 200, 300]

    ind = compute_chain_independence_audit(
        {"chain_b_100": tmp_path / "b" / "clips_chain_b_100.tsv", "chain_c_100": tmp_path / "c" / "clips_chain_c_100.tsv"}
    )
    jac = ind["pairwise"]["chain_b_100__vs__chain_c_100"]["jaccard"]
    assert 0.0 < jac < 0.85


def test_retrieval_fixed_eliminates_clip_id_leakage_and_checks_embedding_equiv() -> None:
    rows = _synthetic_rows(180)
    full_ids = [r[0] for r in rows]
    id2row = {r[0]: idx for idx, r in enumerate(rows)}
    briefs = [r[3] for r in rows]
    topics = [r[2] for r in rows]

    rng = np.random.default_rng(7)
    # Assign identical embedding per unique brief caption
    cap_vec = {b: rng.normal(size=16).astype(np.float32) for b in set(briefs)}
    embs = np.stack([cap_vec[b] for b in briefs], axis=0)
    qvecs = rng.normal(size=(5, 16)).astype(np.float32)

    scale_sets = {"small": set(full_ids[:60]), "full": set(full_ids)}
    outputs, audits = retrieve_nested_cpu_reference(
        query_ids=[f"video{i}" for i in range(5)],
        query_vectors=qvecs,
        full_ids=full_ids,
        scale_sets=scale_sets,
        id2row=id2row,
        brief_captions=briefs,
        topics=topics,
        text_embeddings=embs,
        topk=10,
    )
    assert audits["embedding_equivalence"]["exact_equivalence"] is True
    assert audits["scale_audits"]["small"]["passed"] is True
    assert audits["scale_audits"]["small"]["leaked_clips"] == 0
    assert audits["scale_audits"]["full"]["passed"] is True

    # Perturb one duplicate caption embedding and assert hard rejection
    bad_embs = embs.copy()
    bad_embs[60] += 0.5  # shares brief caption with row 0
    with pytest.raises(RuntimeError, match="diverge in embedding space"):
        retrieve_nested_cpu_reference(
            query_ids=["video0"],
            query_vectors=qvecs[:1],
            full_ids=full_ids,
            scale_sets=scale_sets,
            id2row=id2row,
            brief_captions=briefs,
            topics=topics,
            text_embeddings=bad_embs,
            topk=10,
        )


def test_legacy_committed_10k_clip_leakage_is_reproduced() -> None:
    audit = check_legacy_10k_leakage(REPO_ROOT)
    assert audit["status"] == "CONFIRMED_LEGACY_BUG_FIXED"
    assert audit["audit"]["passed"] is False
    assert audit["audit"]["leaked_entries"] == 2107
    assert audit["audit"]["leaked_clips"] == 68983


def test_repair_impact_classifier_distinguishes_metadata_vs_rank_vs_text_and_fp16_ties() -> None:
    legacy = {
        "q1": [{"caption": f"cap {i}", "score": 0.9 - 0.01 * i, "clip_ids": [f"full_{i}"]} for i in range(20)],
        "q2": [{"caption": f"cap {i}", "score": 0.9 - 0.01 * i, "clip_ids": [f"ok_{i}"]} for i in range(20)],
        "q3": [{"caption": f"cap {i}", "score": 0.9 - 0.01 * i, "clip_ids": [f"ok_{i}"]} for i in range(20)],
    }
    # q1: metadata-only change (clip_ids fixed, captions identical)
    # q2: top20 tail rank swapped (rank 15/16), top-7 text identical
    # q3: top-7 caption text actually changed
    fixed = {
        "q1": [{"caption": f"cap {i}", "score": 0.9 - 0.01 * i, "clip_ids": [f"in10k_{i}"]} for i in range(20)],
        "q2": list(legacy["q2"][:15]) + [legacy["q2"][16], legacy["q2"][15]] + list(legacy["q2"][17:]),
        "q3": [{"caption": "brand new top1 caption", "score": 0.95, "clip_ids": ["in10k_0"]}] + list(legacy["q3"][1:]),
    }
    imp = classify_retrieval_repair_impact(legacy, fixed, k=7)
    assert imp["n_metadata_only_changed"] == 1
    assert imp["n_top20_rank_changed_topk_same"] == 1
    assert imp["n_actual_topk_text_changed"] == 1
    assert imp["requires_textonly_rerun"] is True
    assert imp["requires_visual_fusion_rerun"] is True

    # Pure metadata-only change must NOT force unnecessary Text-only rerun
    imp_meta = classify_retrieval_repair_impact({"q1": legacy["q1"]}, {"q1": fixed["q1"]}, k=7)
    assert imp_meta["requires_textonly_rerun"] is False
    assert imp_meta["requires_visual_fusion_rerun"] is True

    # FP16 near-tie diagnostic
    a = {"q1": [{"caption": "alpha", "score": 0.50000}, {"caption": "beta", "score": 0.49995}]}
    b = {"q1": [{"caption": "beta", "score": 0.50000}, {"caption": "alpha", "score": 0.49995}]}
    cmp_res = compare_top20_set_vs_rank(a, b)
    assert cmp_res["top1_exact"] == 0
    assert cmp_res["top1_diff_within_fp16_tie"] == 1
    assert cmp_res["top20_set_exact"] == 1
