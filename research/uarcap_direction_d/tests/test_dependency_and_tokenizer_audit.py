"""Tests for donor dependency graphs, block isolation, and tokenizer preflight logic."""
from __future__ import annotations

from pathlib import Path
import sys

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from uarcap_direction_d.dependency_and_power_audit import connected_components_summary
from uarcap_direction_d.io_utils import read_json, read_jsonl
from uarcap_direction_d.tokenizer_audit import audit_track_b_tokenization, build_server_tokenizers_or_local_proxy


def test_dependency_audit_no_giant_component_in_design_graphs() -> None:
    dep = read_json(PKG_ROOT / "manifests" / "audits" / "DONOR_DEPENDENCY_AND_POWER_AUDIT.json")
    tb = dep["track_b"]
    ta = dep["track_a"]

    assert tb["block_isolation_verified"] is True
    assert tb["cross_block_design_edges"] == 0
    assert tb["dependency_graphs"]["joint_design_Q_NEG_COH_DISP"]["giant_component_flag"] is False
    assert tb["dependency_graphs"]["joint_design_Q_NEG_COH_DISP"]["n_connected_components"] == tb["n_exchange_blocks"]
    assert tb["dependency_graphs"]["swap_coh_donor_only"]["n_connected_components"] == 300

    assert ta["block_isolation_verified"] is True
    assert ta["cross_block_design_edges"] == 0
    assert ta["dependency_graphs"]["joint_design_Q_COH_DISP"]["giant_component_flag"] is False
    assert ta["dependency_graphs"]["joint_design_Q_COH_DISP"]["n_connected_components"] == ta["n_exchange_blocks"]
    assert ta["dependency_graphs"]["swap_coh_donor_only"]["n_connected_components"] == 1345


def test_connected_components_detects_giant_component() -> None:
    chain = [(i, i + 1) for i in range(99)]
    res = connected_components_summary(100, chain)
    assert res["n_connected_components"] == 1
    assert res["giant_component_flag"] is True


def test_tokenizer_audit_checks_positions_distances_and_truncation() -> None:
    items = read_jsonl(PKG_ROOT / "manifests" / "EREAL_DIRECTION_D_SMOKE30_MANIFEST.jsonl")
    toks = build_server_tokenizers_or_local_proxy(None, require_real=False)
    res = audit_track_b_tokenization(items, toks)
    assert res["all_real_tokenizers_verified"] is False  # Honest local proxy disclosure
    for m in ("videollama", "mistral", "qwen35_9b"):
        pm = res["per_model"][m]
        assert pm["truncation_zero_verified"] is True
        # TOP1 cue distance to answer must exceed TOP7 cue distance to answer!
        d_top1 = pm["per_condition"]["SWAP_COH_NEG_TOP1"]["cue_to_answer_token_dist"]["mean"]
        d_top7 = pm["per_condition"]["SWAP_COH_NEG_TOP7"]["cue_to_answer_token_dist"]["mean"]
        assert d_top1 > d_top7 + 40
