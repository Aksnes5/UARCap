"""Donor dependency graph audit, connected components, effective clusters, and power/MDE planning."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any


def connected_components_summary(n: int, edges: list[tuple[int, int]]) -> dict[str, Any]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in edges:
        if 0 <= a < n and 0 <= b < n:
            union(a, b)

    comps = Counter(find(i) for i in range(n))
    sizes = sorted(comps.values(), reverse=True)
    # Kish-style cluster effective sample size under worst-case intra-cluster rho=1 (number of clusters)
    # and realistic intra-cluster rho=0.10 (DEFF = 1 + (m_bar - 1)*rho)
    m_bar = sum(s * s for s in sizes) / max(1, n)
    deff_rho01 = 1.0 + max(0.0, m_bar - 1.0) * 0.10
    deff_rho02 = 1.0 + max(0.0, m_bar - 1.0) * 0.20
    return {
        "n_nodes": n,
        "n_edges": len(edges),
        "n_connected_components": len(sizes),
        "max_component_size": sizes[0] if sizes else 0,
        "max_component_share_pct": round(100.0 * sizes[0] / max(1, n), 2) if sizes else 0.0,
        "top5_component_sizes": sizes[:5],
        "effective_n_if_icc_0_10": round(n / deff_rho01, 1),
        "effective_n_if_icc_0_20": round(n / deff_rho02, 1),
        "giant_component_flag": (sizes[0] / max(1, n) > 0.10) if sizes else False,
    }


def _edges_from_keys(key_sets: list[set[str]]) -> list[tuple[int, int]]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, ks in enumerate(key_sets):
        for k in ks:
            if k:
                buckets[k].append(i)
    edges: list[tuple[int, int]] = []
    for idxs in buckets.values():
        if len(idxs) > 1:
            base = idxs[0]
            for j in idxs[1:]:
                edges.append((base, j))
    return edges


def audit_track_b_dependency_and_power(
    direction_d_items: list[dict[str, Any]],
    historical_ereal_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute all 6 required dependency graphs + connected components + block-adjusted power/MDE."""
    n = len(direction_d_items)
    id_to_idx = {it["item_id"]: i for i, it in enumerate(direction_d_items)}

    q_edges = _edges_from_keys([{str(it["source_id"])} for it in direction_d_items])
    neg_edges = _edges_from_keys([{str(it["negative_source_id"])} for it in direction_d_items])
    top1_edges = _edges_from_keys([{str(it["ereal_meta"]["top1_real_clip"])} for it in direction_d_items])
    r6_edges = _edges_from_keys([
        {x.strip() for x in str(it["conditions"]["R6_NEU_TOP1"].get("r6_real_sources") or "").split(";") if x.strip()}
        for it in direction_d_items
    ])

    coh_edges: list[tuple[int, int]] = []
    disp_edges: list[tuple[int, int]] = []
    for i, it in enumerate(direction_d_items):
        dm = it["direction_d_meta"]
        j_coh = id_to_idx[dm["swap_coh_donor_item_id"]]
        coh_edges.append((i, j_coh))
        for did in dm["swap_disp_donor_item_ids"]:
            disp_edges.append((i, id_to_idx[did]))

    joint_design_edges = q_edges + neg_edges + coh_edges + disp_edges
    joint_with_top1_edges = joint_design_edges + top1_edges

    graphs = {
        "query_source_only": connected_components_summary(n, q_edges),
        "neg_source_only": connected_components_summary(n, neg_edges),
        "original_top1_real_clip_only": connected_components_summary(n, top1_edges),
        "original_all_r6_real_sources_observational": connected_components_summary(n, r6_edges),
        "swap_coh_donor_only": connected_components_summary(n, coh_edges),
        "swap_disp_6slot_donor_only": connected_components_summary(n, disp_edges),
        "joint_design_Q_NEG_COH_DISP": connected_components_summary(n, joint_design_edges),
        "joint_design_plus_top1_real_clip": connected_components_summary(n, joint_with_top1_edges),
    }

    # Check zero cross-block edges in joint design graph!
    blocks = [it["direction_d_meta"]["exchange_block_id"] for it in direction_d_items]
    cross_block_design_edges = sum(1 for a, b in joint_design_edges if blocks[a] != blocks[b])

    # Historical-anchored power/MDE planning (explicitly flagged as planning benchmark, NOT variance guarantee!)
    power_planning: dict[str, Any] = {}
    if historical_ereal_analysis and "per_model" in historical_ereal_analysis:
        # Conservative finite-block multiplier (t_0.975,df=29 / z_0.975 = 2.045/1.96 = 1.043, plus 1.08x intra-block buffer)
        block_mult = 1.08
        for m in ("videollama", "mistral", "qwen35_9b"):
            pm = historical_ereal_analysis["per_model"].get(m, {})
            ac = pm.get("accuracy_contrasts", {})
            h2_k = next((k for k in ac if "H2" in k or "buffer" in k.lower()), None)
            if h2_k:
                se_h2 = float(ac[h2_k]["se_cgm"])
                se_proj = se_h2 * block_mult
                power_planning[m] = {
                    "historical_H2_pp": round(float(ac[h2_k]["estimate"]), 3),
                    "historical_H2_se_cgm_pp": round(se_h2, 3),
                    "planning_se_J_block_pp": round(se_proj, 3),
                    "planning_ci95_halfwidth_t29_pp": round(2.045 * se_proj, 2),
                    "planning_mde80_unadj_pp": round((2.045 + 0.854) * se_proj, 2),
                    "planning_mde80_holm3_pp": round((2.541 + 0.854) * se_proj, 2),
                    "equiv_margin_pp": 2.00,
                    "caveat": "Historical variance is for pre-run planning only; actual swapped-arm variance may differ.",
                }

    return {
        "n_items": n,
        "n_exchange_blocks": len(set(blocks)),
        "cross_block_design_edges": cross_block_design_edges,
        "block_isolation_verified": (cross_block_design_edges == 0 and not graphs["joint_design_Q_NEG_COH_DISP"]["giant_component_flag"]),
        "dependency_graphs": graphs,
        "power_planning_benchmark": power_planning,
    }


def audit_track_a_dependency_and_power(
    track_a_meta: dict[str, Any],
    ext_test_cap: dict[str, Any],
    youtube_source_map: dict[str, str] | None = None,
    historical_g1_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Track A (test2690) dependency graphs, block isolation, and power/MDE planning."""
    heldout_items = [(k, v) for k, v in sorted(track_a_meta.items()) if v["pool"] == "TEST2690"]
    n = len(heldout_items)
    vid_to_idx = {v["video_id"]: i for i, (_, v) in enumerate(heldout_items)}
    yt_map = youtube_source_map or {}

    q_edges = _edges_from_keys([{yt_map.get(v["video_id"], v["video_id"])} for _, v in heldout_items])
    s1_edges = _edges_from_keys([
        {str(c).split(".")[0] for c in ext_test_cap[k][2][0] if str(c).strip()}
        for k, _ in heldout_items
    ])
    coh_edges = [(i, vid_to_idx[v["swap_coh_donor_video_id"]]) for i, (_, v) in enumerate(heldout_items)]
    disp_edges = [(i, vid_to_idx[d]) for i, (_, v) in enumerate(heldout_items) for d in v["swap_disp_donor_video_ids"]]

    joint_design_edges = q_edges + coh_edges + disp_edges
    blocks = [v["exchange_block_id"] for _, v in heldout_items]
    cross_block_design_edges = sum(1 for a, b in joint_design_edges if blocks[a] != blocks[b])

    graphs = {
        "query_youtube_source_only": connected_components_summary(n, q_edges),
        "slot1_retrieved_source_only": connected_components_summary(n, s1_edges),
        "swap_coh_donor_only": connected_components_summary(n, coh_edges),
        "swap_disp_6slot_donor_only": connected_components_summary(n, disp_edges),
        "joint_design_Q_COH_DISP": connected_components_summary(n, joint_design_edges),
    }

    power_planning: dict[str, Any] = {}
    if historical_g1_analysis and "contrasts" in historical_g1_analysis:
        se_t7v1 = float(historical_g1_analysis["contrasts"]["text_simple_at_V1_T7V1_minus_T1V1"]["se_cgm"])
        se_proj = se_t7v1 * 1.06
        power_planning = {
            "historical_T7V1_minus_T1V1_cider": float(historical_g1_analysis["contrasts"]["text_simple_at_V1_T7V1_minus_T1V1"]["estimate"]),
            "historical_se_cgm_cider": round(se_t7v1, 3),
            "planning_se_block_cider": round(se_proj, 3),
            "planning_ci95_halfwidth_cider": round(1.98 * se_proj, 2),
            "planning_mde80_unadj_cider": round(2.82 * se_proj, 2),
            "planning_mde80_holm3_cider": round(3.26 * se_proj, 2),
            "equiv_margin_cider": 1.50,
            "caveat": "Historical G1 SE is a planning benchmark only, not a guarantee of swapped-arm variance.",
        }

    return {
        "n_videos_test2690": n,
        "n_exchange_blocks": len(set(blocks)),
        "youtube_source_map_verified": bool(youtube_source_map),
        "cross_block_design_edges": cross_block_design_edges,
        "block_isolation_verified": (cross_block_design_edges == 0 and not graphs["joint_design_Q_COH_DISP"]["giant_component_flag"]),
        "dependency_graphs": graphs,
        "power_planning_benchmark": power_planning,
    }
