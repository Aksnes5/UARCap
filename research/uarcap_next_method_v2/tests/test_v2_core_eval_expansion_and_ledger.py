"""V2 Core Tests: Fixed Official Callable Scorer, Reserve Source Expansion & Real-Throughput Ledger."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_V2_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _V2_ROOT.parents[1]
for _p in (str(_V2_ROOT / "src"), str(_REPO_ROOT / "research" / "uarcap_next_method" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.source_isolation import VideoSourceRecord, create_source_isolated_splits
from uarcap_v2.common.official_eval import evaluate_paired_v2, invoke_official_scorer_safe
from uarcap_v2.common.reserve_expansion import build_reserve_source_expansion_manifest
from uarcap_v2.common.throughput_ledger import write_all_capacity_planning_artifacts


def test_fixed_official_callable_scorer_regression_for_ea436a7() -> None:
    # Mirrors exact signature of uarcap_qfes.eval_adapter.build_official_pycocoevalcap_scorer
    def _mock_official_callable(preds, refs, qids):
        return {
            "evaluator": "official_pycocoevalcap",
            "CIDEr": 0.72,
            "CIDEr_x100": 72.0,
            "per_sample_cider": {q: (0.85 if "robot" in preds[q] else 0.40) for q in qids},
        }

    refs = {"v0": ["a robot climbs a wall"], "v1": ["a camel walks in desert"]}
    base = {"v0": "a person stands", "v1": "a camel walks"}
    cand = {"v0": "a robot climbs a wall", "v1": "a camel walks"}
    res = invoke_official_scorer_safe(_mock_official_callable, cand, refs, ["v0", "v1"])
    assert res["per_sample_cider"]["v0"] == 0.85

    ev = evaluate_paired_v2(
        base, cand, refs, ["v0", "v1"], {"v0": "C0", "v1": "C1"},
        n_boot=200, require_official_scorer=True, official_scorer_override=_mock_official_callable,
    )
    assert ev["scorer_provenance"] == "official_pycocoevalcap"
    assert ev["cider_x100"]["paired_delta"] > 10.0

    # Refuses silent fallback when require_official_scorer=True and callable fails
    def _broken_callable(*_a):
        raise ImportError("missing java")

    with pytest.raises(RuntimeError, match="silent fallback is prohibited"):
        evaluate_paired_v2(
            base, cand, refs, ["v0", "v1"], {"v0": "C0", "v1": "C1"},
            require_official_scorer=True, official_scorer_override=_broken_callable,
        )


def test_reserve_expansion_disjoint_from_protected_splits() -> None:
    recs = [
        VideoSourceRecord(video_id=f"vid_{i}", split_origin="msrvtt_train", source_id=f"SRC_{i:04d}")
        for i in range(60)
    ]
    base_manifest = create_source_isolated_splits(
        recs, split_source_counts={"probe_96": 5, "train_512": 10, "dev_300": 8, "replication_300": 7}, seed=42
    )
    exp = build_reserve_source_expansion_manifest(
        base_manifest, tier_target_source_counts=(10, 25, 40)
    )
    assert exp["summary"]["zero_overlap_with_protected_splits"] is True
    assert exp["summary"]["tier_counts"]["train_10"]["n_source_clusters"] == 10
    assert exp["summary"]["tier_counts"]["train_25"]["n_source_clusters"] == 25
    assert exp["summary"]["tier_counts"]["train_40"]["n_source_clusters"] == 40
    # Protected videos never appear in expanded training tiers
    protected = set(base_manifest["splits_videos"]["probe_96"] + base_manifest["splits_videos"]["dev_300"] + base_manifest["splits_videos"]["replication_300"])
    assert not (set(exp["tiers_videos"]["train_40"]) & protected)


def test_real_throughput_ledger_and_multi_scenario_capacity(tmp_path: Path) -> None:
    out = write_all_capacity_planning_artifacts(tmp_path)
    for fname in (
        "REAL_THROUGHPUT_PROFILE.json",
        "UNIQUE_COMPUTATION_LEDGER.json",
        "CAPACITY_BY_SCIENTIFIC_OUTCOME.json",
        "RESERVE_SOURCE_EXPANSION_PLAN.json",
        "CODEX_CAPACITY_EXTENSION_REQUEST.json",
    ):
        assert (tmp_path / fname).is_file()
    cap = out["capacity"]
    assert cap["hard_cap_gpu_hours"] == 36.0
    assert cap["scenarios"]["1_A_pass_C_pass_full_normal"]["meets_24h_fast"] is True
    assert cap["scenarios"]["1_A_pass_C_pass_full_normal"]["meets_24h_medium"] is True
    assert cap["scenarios"]["2_A_fail_C_pass"]["meets_24h_fast"] is True
    assert cap["total_conditional_reserve_pool_gpu_hours"]["medium"] >= 36.0
