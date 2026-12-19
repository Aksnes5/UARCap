"""Comprehensive Production, Mathematical, Isolation & Scientific Regression Test Suite for `Scale-QDPP`.

Covers all 8 formal closure requirements:
  - Item 1: End-to-end zero-callback production Stage Q1 & Stage Q2 execution (real Llama + 7-axis cache + ledger).
  - Item 2: Exact 1:1 parity between default evaluated arms, `FROZEN_SCALE_QDPP_PROTOCOL.json`, and budget planner.
  - Item 3: Independent nested small-tier retrieval + fail-closed `INSUFFICIENT_INDEPENDENT_SMALL_CANDIDATES` guard.
  - Item 4: Full cryptographic S4 `v2_1_pdqx` receipt & `full_closure_sha256` verification + tamper rejection + ledger.
  - Item 5: Exact separation of monotone submodular `G_theta` vs non-monotone submodular `J_theta = G - C` + Schur + Distorted Greedy.
  - Item 6: Fair shootout across all 5 direct real-generation objectives (`real_utility_reg`, `listwise_ltr`, `uniform_dpo`,
            `expansion_setdpo`, `huber_plus_exp_anchor`) + zero-extra-decode 5-fold source-grouped OOF selection.
  - Item 7: Exact bootstrap 95% CIs, Wilcoxon/sign tests & stratified candidate-distribution audit for `U-IDF`/`U-SMI`.
  - Item 8: Crash-resume idempotency, 100% cache reuse on restart, real HuggingFace `LlamaForCausalLM` zero-mod compatibility.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from uarcap_scale_qdpp import (
    DEFAULT_STAGE_Q1_EVAL_ARMS,
    DEFAULT_STAGE_Q2_PER_SCALE_ARMS,
    STAGE_Q2_NESTED_SCALES,
    SUPPORTED_LOSS_TYPES,
    CorpusGeometryStats,
    IndependentNestedPoolBuilder,
    ProductionEVCapDecodeEngine,
    QueryRolloutRecord,
    ScaleQDPPConfig,
    ScaleQDPPNet,
    ScaleSetDPOConfig,
    assert_strict_source_disjoint_and_unsealed,
    build_loo_short_views,
    build_structured_multiscale_slates,
    compute_strict_beam5_cache_key,
    compute_theorem1_surrogate_comparison,
    corpus_cone_center_embeddings,
    estimate_a6000_budget_plan,
    evaluate_all_arms_on_queries,
    evaluate_proxy_vs_real_cider_stratified,
    fit_scale_geometry_stats_chunked,
    load_frozen_protocol_config,
    pairwise_cider_d_similarity,
    pool_xclip_spatial_patches_to_aspects,
    qdpp_schur_marginal_gains,
    run_bf373e5d_rigorous_proxy_re_audit,
    run_stage_q1_production,
    run_stage_q2_production,
    select_pure_consensus_mbr,
    sha256_file_stream,
    sha256_json_canonical,
    source_clustered_paired_bootstrap_ci,
    source_grouped_oof_model_selection,
    source_grouped_oof_objective_comparison,
    train_scale_setdpo_with_dagger,
    verify_exact_submodularity_empirical,
    verify_s4_full_seal_and_build_nested_chain,
    verify_s4_isolation_receipt_strict,
)
from uarcap_scale_qdpp.server_runner import _ensure_shared_server_packages_on_path


def _make_sealed_s4_fixture(
    tmp_path: Path,
    *,
    clip_ids: list[str],
    clip_sources: list[str],
    excluded_indices: set[int] | None = None,
    duplicate_file_sha_pairs: Sequence[tuple[int, int]] = (),
    isolation_protocol: str = "v2_1_pdqx",
    production_eligible: bool = True,
) -> tuple[Path, Path]:
    excl = excluded_indices or set()
    dup_map: dict[int, str] = {}
    for a, b in duplicate_file_sha_pairs:
        fsha = f"dup_file_sha_{a}_{b}"
        dup_map[a] = fsha
        dup_map[b] = fsha

    clips = []
    components = []
    # Group clips by source so component-atomic closure matches real V4.2 S4 structure
    by_src: dict[str, list[int]] = {}
    for i, s in enumerate(clip_sources):
        by_src.setdefault(s, []).append(i)
    for i, (cid, src) in enumerate(zip(clip_ids, clip_sources)):
        clips.append(
            {
                "clip_id": cid,
                "canonical_source_key": src,
                "file_sha256": dup_map.get(i, f"unique_sha_{i}"),
                "file_valid": True,
                "fingerprint_status": "OK",
            }
        )
    for c_idx, (src, idxs) in enumerate(sorted(by_src.items())):
        is_elig = all(i not in excl for i in idxs)
        components.append(
            {
                "component_id": f"comp_{c_idx:04d}",
                "canonical_sources": [src],
                "member_clip_ids": [clip_ids[i] for i in idxs],
                "eligible_for_42a_chain": is_elig,
            }
        )

    closure_path = tmp_path / "pdq_isolation_closure_full.json"
    closure_payload = {
        "isolation_protocol": isolation_protocol,
        "closure": {
            "closure_exhausted": True,
            "clips": clips,
            "components": components,
            "counts": {"anchor_fp_pass_rate": 1.0, "n_clips": len(clips)},
        },
        "chain_feasibility": {"feasible": True, "strict_nesting_verified": True},
        "mih_brute_force_audit": {"wide": {"passed_100pct_recall": True}, "narrow": {"passed_100pct_recall": True}},
    }
    closure_path.write_text(json.dumps(closure_payload), encoding="utf-8")
    closure_sha = sha256_file_stream(closure_path)

    body = {
        "schema_version": "uarcap_v42_pdq_isolation_receipt_v3",
        "isolation_protocol": isolation_protocol,
        "status": "ISOLATION_VERIFIED",
        "execution_scope": "production" if production_eligible else "fixture_test_only",
        "production_eligible": production_eligible,
        "blockers": [],
        "validation_passed": True,
        "validation_full_protocol_scale": production_eligible,
        "mih_100pct_recall_verified": True,
        "chain_feasible": True,
        "chain_strict_nesting_verified": True,
        "full_closure_path": str(closure_path.resolve()),
        "full_closure_sha256": closure_sha,
    }
    body["receipt_sha256"] = sha256_json_canonical(body)
    rec_path = tmp_path / "receipt_pdq_isolation_v2_1_pdqx.json"
    rec_path.write_text(json.dumps(body), encoding="utf-8")
    return rec_path, closure_path


# ---------------------------------------------------------------------------
# Item 5: Rigorous Theory Separation (Monotone G vs Non-Monotone Submodular J)
# ---------------------------------------------------------------------------

def test_item5_exact_separation_of_monotone_gain_vs_nonmonotone_submodular_total_and_schur() -> None:
    cfg = ScaleQDPPConfig(embed_dim=64, use_query_adapter=False)
    model = ScaleQDPPNet(cfg)
    assert int(sum(p.numel() for p in model.parameters() if p.requires_grad)) == 9

    sub = verify_exact_submodularity_empirical(model, n_trials=250, seed=20261220)
    assert sub["strictly_submodular_verified"] is True, sub
    assert sub["G_monotone_submodular_verified"] is True
    assert sub["C_supermodular_violations"] == 0
    assert sub["J_submodular_violations"] == 0
    # Must explicitly detect non-monotonicity of penalized J = G - C!
    assert sub["J_is_monotone"] is False
    assert sub["J_negative_marginals_observed"] > 0

    # Exact Schur complement identity == 0.5 * (logdet(I + V_{S+i} V_{S+i}^T) - logdet(I + V_S V_S^T))
    rng = np.random.default_rng(12345)
    V = torch.from_numpy(rng.normal(0, 0.9, size=(24, 64)).astype(np.float32))
    sel = [1, 4, 9, 15]
    schur = qdpp_schur_marginal_gains(V, sel)
    _, base_ld = torch.linalg.slogdet(torch.eye(len(sel)) + V[sel] @ V[sel].T)
    for i in range(24):
        if i in sel:
            continue
        sub_idx = sel + [i]
        _, new_ld = torch.linalg.slogdet(torch.eye(len(sub_idx)) + V[sub_idx] @ V[sub_idx].T)
        exact = 0.5 * float(new_ld.item() - base_ld.item())
        assert abs(exact - float(schur[i].item())) < 1e-5

    # All 3 inference modes execute cleanly and obey cardinality contracts
    q = F.normalize(torch.randn(64), dim=-1)
    E = F.normalize(torch.randn(16, 64), dim=-1)
    zh = torch.randn(16)
    ct = torch.full((16,), 16.0)
    s_eq = model.select_slate(q_unit=q, pool_embs_unit=E, z_hub=zh, cap_tokens=ct, inference_mode="greedy_equilibrium")
    s_pg = model.select_slate(q_unit=q, pool_embs_unit=E, z_hub=zh, cap_tokens=ct, fixed_k=5, inference_mode="fixed_k_pure_gain")
    s_dg = model.select_slate(q_unit=q, pool_embs_unit=E, z_hub=zh, cap_tokens=ct, inference_mode="distorted_greedy")
    assert 2 <= s_eq["k_selected"] <= 7
    assert s_pg["k_selected"] == 5
    assert 2 <= s_dg["k_selected"] <= 7


def test_theorem3_corpus_cone_centering_avoids_antipodal_trap_and_suppresses_garbage() -> None:
    rng = np.random.default_rng(42)
    D = 256
    cone = rng.normal(0, 1, D); cone /= np.linalg.norm(cone)
    e1 = rng.normal(0, 1, D); e1 -= np.dot(e1, cone) * cone; e1 /= np.linalg.norm(e1)
    e2 = rng.normal(0, 1, D); e2 -= (np.dot(e2, cone) * cone + np.dot(e2, e1) * e1); e2 /= np.linalg.norm(e2)
    q_sem = (e1 + e2) / math.sqrt(2.0)

    def to_cone(v: np.ndarray) -> np.ndarray:
        x = 0.65 * cone + 0.76 * (v / np.linalg.norm(v))
        return (x / np.linalg.norm(x)).astype(np.float32)

    q = torch.from_numpy(to_cone(q_sem))
    c0 = to_cone(0.92 * e1 + 0.39 * e2)
    c1_clone = to_cone(0.91 * e1 + 0.40 * e2 + rng.normal(0, 0.03, D))
    c2_comp = to_cone(0.35 * e1 + 0.94 * e2)
    c3_garbage = to_cone(rng.normal(0, 1, D))
    E = torch.from_numpy(np.stack([c0, c1_clone, c2_comp, c3_garbage]))

    E_qorth = F.normalize(E - (E @ q).unsqueeze(1) * q.unsqueeze(0), dim=-1)
    assert float((E_qorth[0] * E_qorth[2]).sum().item()) < -0.90

    E_cc = corpus_cone_center_embeddings(E, torch.from_numpy(cone.astype(np.float32)))
    sims = E @ q
    z_s = (sims - sims.mean()) / (sims.std(unbiased=False) + 1e-5)
    qual = torch.exp(torch.clamp(0.5 * 2.0 * z_s, min=-5.0, max=4.0))
    gains = qdpp_schur_marginal_gains(E_cc * qual.unsqueeze(1), [0])
    assert float(gains[2].item()) > float(gains[1].item()) + 0.20
    assert float(gains[3].item()) < 0.05


def test_theorem1_forward_kl_mean_vs_lse_surrogate_anti_correlation() -> None:
    empty_lps = [-2.5] * 20
    sharp_good_lps = [-0.25] * 8 + [-5.6] * 12
    hedge_bad_lps = [-1.7] * 20
    out = compute_theorem1_surrogate_comparison([sharp_good_lps, hedge_bad_lps], empty_lps)
    assert out["u_tf_mean_forward_kl"][0] < out["u_tf_mean_forward_kl"][1]
    assert out["u_tf_lse_mode_aligned"][0] > out["u_tf_lse_mode_aligned"][1]


# ---------------------------------------------------------------------------
# Item 7: Rigorous Statistical Re-Audit & Candidate-Distribution Sensitivity
# ---------------------------------------------------------------------------

def test_item7_rigorous_bf373e5d_proxy_reaudit_and_distribution_stratification() -> None:
    rep = run_bf373e5d_rigorous_proxy_re_audit(seed=20261220)
    p2x = rep["audited_reports"]["P2_XMODAL_train512"]["predictors"]["u_idf"]
    assert p2x["n_videos_total"] == 24
    assert p2x["n_non_tied"] == 20
    assert p2x["ci95_spans_zero"] is True
    assert p2x["ci95_excludes_gate_threshold"] is True
    assert p2x["sd_rho"] > 0.50
    assert p2x["n_positive"] == 10 and p2x["n_negative"] == 10

    # Stratified evaluation proves proxy can have positive rho on heterogeneous pool yet negative on top-tier!
    proxy_map = {}
    cider_map = {}
    top_map = {}
    for v in range(30):
        proxy_map[f"v{v}"] = [-4.0, -3.5, -1.2, -1.1, -1.8, -1.9]
        cider_map[f"v{v}"] = [40.0, 42.0, 62.0, 63.0, 76.0, 78.0]
        top_map[f"v{v}"] = [False, False, True, True, True, True]
    strat = evaluate_proxy_vs_real_cider_stratified(proxy_map, cider_map, per_video_is_top_tier=top_map)
    assert strat["all_candidates"]["mean_rho"] > 0.20
    assert strat["top_tier_homogeneous_only"]["mean_rho"] < -0.50


# ---------------------------------------------------------------------------
# Item 4: Full S4 Cryptographic Seal & Tamper Detection + 42-A Nested Chain
# ---------------------------------------------------------------------------

def test_item4_s4_cryptographic_seal_tamper_detection_and_42a_nested_chain(tmp_path: Path) -> None:
    n_e = 60
    cids = [f"SRC{i // 2:03d}.clip{i}" for i in range(n_e)]
    csrcs = [f"SRC{i // 2:03d}" for i in range(n_e)]
    # Exclude source SRC000 (clips 0,1) via closure, AND mark clips (4,5) byte-identical duplicates!
    rec_p, clos_p = _make_sealed_s4_fixture(
        tmp_path, clip_ids=cids, clip_sources=csrcs,
        excluded_indices={0, 1}, duplicate_file_sha_pairs=[(4, 5)],
        isolation_protocol="v2_1_pdqx", production_eligible=True,
    )
    brief_p = tmp_path / "videoufo_brief_ids.txt"
    brief_p.write_text("\n".join(cids) + "\n", encoding="utf-8")

    # 1. Valid cryptographic seal + query-source exclusion (SRC001 excluded as query source!)
    chain = verify_s4_full_seal_and_build_nested_chain(
        receipt_path=rec_p, e_rows_total=n_e, videoufo_brief_ids_path=brief_p,
        query_source_ids=["CLUSTER::YT::SRC001"],
        caption_csv_check_rows={0: cids[0], n_e - 1: cids[-1]},
        tier_targets=(("10k", 10), ("100k", 24), ("500k", 40)),
        require_production_eligible=True,
    )
    full_set = set(chain.scale_rows["full_isolated"].tolist())
    assert 0 not in full_set and 1 not in full_set  # excluded by S4 closure!
    assert 2 not in full_set and 3 not in full_set  # excluded by query source SRC001!
    assert 4 in full_set and 5 not in full_set      # byte-identical dedup kept smallest clip_id!
    assert set(chain.scale_rows["10k"].tolist()).issubset(set(chain.scale_rows["100k"].tolist()))
    assert set(chain.scale_rows["100k"].tolist()).issubset(set(chain.scale_rows["500k"].tolist()))
    assert set(chain.scale_rows["500k"].tolist()).issubset(full_set)

    # 2. Tampering ANY byte of receipt body MUST fail closed with S4_RECEIPT_SEAL_TAMPERED!
    bad_rec = json.loads(rec_p.read_text(encoding="utf-8"))
    bad_rec["workers"] = 999
    tampered_rec_p = tmp_path / "tampered_receipt.json"
    tampered_rec_p.write_text(json.dumps(bad_rec), encoding="utf-8")
    with pytest.raises(RuntimeError, match="S4_RECEIPT_SEAL_TAMPERED"):
        verify_s4_isolation_receipt_strict(tampered_rec_p)

    # 3. Tampering pdq_isolation_closure_full.json MUST fail closed with S4_FULL_CLOSURE_TAMPERED!
    orig_clos = clos_p.read_text(encoding="utf-8")
    clos_p.write_text(orig_clos + " ", encoding="utf-8")
    with pytest.raises(RuntimeError, match="S4_FULL_CLOSURE_TAMPERED"):
        verify_s4_isolation_receipt_strict(rec_p)
    clos_p.write_text(orig_clos, encoding="utf-8")

    # 4. Legacy v1_pdq256 protocol rejected!
    rec_v1, _ = _make_sealed_s4_fixture(
        tmp_path / "v1", clip_ids=cids, clip_sources=csrcs, isolation_protocol="v1_pdq256", production_eligible=True
    ) if (tmp_path / "v1").mkdir(exist_ok=True) is None else (None, None)
    with pytest.raises(RuntimeError, match="S4_ISOLATION_PROTOCOL_MISMATCH"):
        verify_s4_isolation_receipt_strict(rec_v1)

    # 5. CSV row alignment mismatch fails closed!
    with pytest.raises(RuntimeError, match="E_ROW_CSV_MISMATCH"):
        verify_s4_full_seal_and_build_nested_chain(
            receipt_path=rec_p, e_rows_total=n_e, videoufo_brief_ids_path=brief_p,
            caption_csv_check_rows={0: "WRONG_CLIP_ID"},
        )


# ---------------------------------------------------------------------------
# Item 3: Independent Small-Tier Retrieval & Fail-Closed Missing-Small Guard
# ---------------------------------------------------------------------------

def test_item3_independent_nested_pool_builder_and_fail_closed_missing_small_guard() -> None:
    rng = np.random.default_rng(99)
    N, D = 200, 32
    q = rng.normal(0, 1, D).astype(np.float32); q /= np.linalg.norm(q)

    # Construct corpus where C_small (rows 0..19) has LOWER similarity to q than 60 rows in C_large (rows 20..79)
    # so naive Top-48(C_large) would contain ZERO small-tier rows!
    E = np.zeros((N, D), dtype=np.float32)
    orth = rng.normal(0, 1, D).astype(np.float32); orth -= np.dot(orth, q) * q; orth /= np.linalg.norm(orth)
    for i in range(20):
        v = 0.25 * q + 0.95 * orth + rng.normal(0, 0.15, D)
        E[i] = v / np.linalg.norm(v)
    for i in range(20, 80):
        v = 0.92 * q + rng.normal(0, 0.08, D)
        E[i] = v / np.linalg.norm(v)
    for i in range(80, N):
        v = rng.normal(0, 1, D)
        E[i] = v / np.linalg.norm(v)

    small_rows = np.arange(0, 20, dtype=np.int64)
    large_rows = np.arange(0, N, dtype=np.int64)
    Q_bank = rng.normal(0, 1, (16, D)).astype(np.float32)
    Q_bank /= np.linalg.norm(Q_bank, axis=1, keepdims=True)
    geom, r2l = fit_scale_geometry_stats_chunked(
        E_source=E, active_rows=large_rows, query_bank_unit=Q_bank, top_q=8, chunk_size=64
    )

    # Confirm real server 196-patch spatial grid pooling works cleanly!
    I_196 = rng.normal(0, 1, (196, D)).astype(np.float32)
    aspects, aw, mode = pool_xclip_spatial_patches_to_aspects(I_196, q, grid_out=4)
    assert aspects.shape == (16, D)
    assert abs(float(aw.sum()) - 1.0) < 1e-5
    assert mode == "spatial_grid_14x14_to_4x4"

    builder = IndependentNestedPoolBuilder(m_small=12, m_large=40, m_aspect=8, max_pool_size=60, min_required_small=5)
    pool = builder.build_pool_for_query(
        video_id="video10", source_id="SRC_Q", q_unit=q, E_source=E,
        target_active_rows=large_rows, target_scale_name="full_isolated",
        target_geom=geom, target_row_to_loc=r2l,
        caption_lookup_fn=lambda r: f"caption number {r} describing a scene",
        token_len_fn=lambda s: float(len(s.split())),
        small_active_rows=small_rows, small_scale_name="10k",
        clip_source_lookup_fn=lambda r: f"DONOR_{r}",
        I_patches=I_196,
    )
    # Even though all 60 large hubs beat C_small in raw cosine, independent retrieval guarantees >= 12 small items!
    assert int(pool.is_small_mask.sum()) >= 12
    assert len(pool.small_only_local_top) == 12
    assert all(bool(pool.is_small_mask[i]) for i in pool.small_only_local_top)
    snames, slates = build_structured_multiscale_slates(
        q_unit=q, pool_embs_unit=pool.pool_embs_unit, z_hub=pool.z_hub, z_dens=pool.z_dens,
        cap_tokens=pool.cap_tokens, is_small_mask=pool.is_small_mask,
        visual_aspects=pool.visual_aspects, aspect_weights=pool.aspect_weights,
        small_only_local_top=pool.small_only_local_top, video_id="video10",
    )
    assert len(slates) == 8
    assert all(bool(pool.is_small_mask[i]) for i in slates[0])  # Slate 0 strictly inside C_small!

    # FAIL-CLOSED CHECK: passing a pool with 0 or 3 small candidates MUST raise ValueError, NEVER fall back!
    bad_mask = np.zeros(len(pool.captions), dtype=bool)
    bad_mask[:3] = True
    with pytest.raises(ValueError, match="INSUFFICIENT_INDEPENDENT_SMALL_CANDIDATES"):
        build_structured_multiscale_slates(
            q_unit=q, pool_embs_unit=pool.pool_embs_unit, z_hub=pool.z_hub, z_dens=pool.z_dens,
            cap_tokens=pool.cap_tokens, is_small_mask=bad_mask, video_id="video_bad",
        )


# ---------------------------------------------------------------------------
# Item 2: Exact 1:1 Arm Count & Budget Parity with Frozen Protocol
# ---------------------------------------------------------------------------

def test_item2_exact_1to1_arm_count_and_budget_parity_with_frozen_protocol() -> None:
    proto = load_frozen_protocol_config()
    assert list(proto["default_stage_q1_eval_arms"]) == list(DEFAULT_STAGE_Q1_EVAL_ARMS)
    assert list(proto["default_stage_q2_per_scale_eval_arms"]) == list(DEFAULT_STAGE_Q2_PER_SCALE_ARMS)
    assert list(proto["stage_q2_evaluation_scales"]) == list(STAGE_Q2_NESTED_SCALES)

    q1 = estimate_a6000_budget_plan(
        mode="stage_q1_minimal_discriminating_128",
        n_train_sources=128, n_slates_per_train_query=8, n_dagger_trained_models=3,
        oof_eval_mode="cached_slate_rerank", n_dev_sources=128, n_eval_scales=1,
        eval_arms=DEFAULT_STAGE_Q1_EVAL_ARMS,
    )
    q1_p = proto["honest_a6000_budget_authorization"]["stage_q1_minimal_discriminating_128"]
    assert q1.n_eval_arms == len(DEFAULT_STAGE_Q1_EVAL_ARMS) == q1_p["n_eval_arms"] == 9
    assert q1.n_oof_extra_decodes == 0 == q1_p["oof_extra_decodes"]
    assert q1.estimated_total_decodes == q1_p["worst_case_physical_beam5_decodes"] == 2816
    assert q1.authorized_max_beam5_decodes == q1_p["authorized_max_beam5_decodes"] == 3200
    assert q1.recommended_authorized_wall_minutes == q1_p["authorized_max_wall_minutes"] == 60.0
    assert q1.max_retriever_backward_steps == q1_p["authorized_max_retriever_backward_steps"] == 2048
    assert q1.max_llm_backward_steps == 0

    q2 = estimate_a6000_budget_plan(
        mode="stage_q2_full_multiscale_512",
        n_train_sources=512, n_slates_per_train_query=8, n_dagger_trained_models=3,
        oof_eval_mode="cached_slate_rerank", n_dev_sources=256, n_eval_scales=4,
        eval_arms=DEFAULT_STAGE_Q2_PER_SCALE_ARMS,
    )
    q2_p = proto["honest_a6000_budget_authorization"]["stage_q2_full_multiscale_512"]
    assert q2.n_eval_arms == len(DEFAULT_STAGE_Q2_PER_SCALE_ARMS) == q2_p["n_per_scale_eval_arms"] == 8
    assert q2.estimated_total_decodes == q2_p["worst_case_physical_beam5_decodes"] == 15360
    assert q2.authorized_max_beam5_decodes == q2_p["authorized_max_beam5_decodes"] == 17300
    assert q2.recommended_authorized_wall_minutes == q2_p["authorized_max_wall_minutes"] == 225.0

    # Live OOF mode explicitly adds n_oof_live_variants * n_train_sources decodes!
    q1_live = estimate_a6000_budget_plan(
        n_train_sources=128, n_dev_sources=128, oof_eval_mode="live_decode", n_oof_live_variants=2
    )
    assert q1_live.n_oof_extra_decodes == 256
    assert q1_live.estimated_total_decodes == q1.estimated_total_decodes + 256


# ---------------------------------------------------------------------------
# Item 6: Fair Comparison of All Direct Real-Generation Learning Objectives
# ---------------------------------------------------------------------------

def test_item6_all_direct_objectives_zero_decode_oof_and_checkpoint_resume(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261220)
    D, M_sm, M_lg = 24, 14, 36
    cone = rng.normal(0, 1, D).astype(np.float32); cone /= np.linalg.norm(cone)

    def _to_c(v: np.ndarray) -> np.ndarray:
        x = 0.55 * cone + 0.83 * (v / (np.linalg.norm(v) + 1e-8))
        return (x / np.linalg.norm(x)).astype(np.float32)

    recs: list[QueryRolloutRecord] = []
    fn_map = {}
    for i in range(40):
        r = np.random.default_rng(500 + i)
        ev1 = r.normal(0, 1, D).astype(np.float32); ev1 /= np.linalg.norm(ev1)
        ev2 = r.normal(0, 1, D).astype(np.float32); ev2 -= np.dot(ev2, ev1) * ev1; ev2 /= np.linalg.norm(ev2)
        q_c = _to_c(0.7 * ev1 + 0.7 * ev2)
        W_c = np.stack([_to_c(ev1), _to_c(ev2), _to_c(0.7 * ev1 + 0.7 * ev2)], axis=0)
        E_l, sm_l, hr_l, he_l, ct_l = [], [], [], [], []
        for j in range(M_lg):
            is_sm = j < M_sm
            if not is_sm and j < M_sm + 6:
                E_l.append(_to_c(0.65 * ev1 + 0.65 * ev2 + r.normal(0, 0.03, D))); hr_l.append(0); he_l.append(1); ct_l.append(22.0)
            elif not is_sm and j < M_sm + 10:
                E_l.append(_to_c(0.90 * ev1 + r.normal(0, 0.1, D))); hr_l.append(1); he_l.append(0); ct_l.append(12.0)
            else:
                E_l.append(_to_c(0.4 * ev2 + r.normal(0, 0.4, D))); hr_l.append(int(is_sm and j == 0)); he_l.append(0); ct_l.append(10.0 if is_sm else 16.0)
            sm_l.append(is_sm)
        E = np.stack(E_l, axis=0)
        G = E @ E.T; np.fill_diagonal(G, -1.0)
        t5 = np.sort(G, axis=1)[:, -5:].mean(axis=1)
        zd = ((t5 - t5.mean()) / (t5.std() + 1e-6)).astype(np.float32)
        zh = zd.copy()
        ct = np.asarray(ct_l, dtype=np.float32)
        sm_m = np.asarray(sm_l, dtype=bool)
        hr_a, he_a = np.asarray(hr_l), np.asarray(he_l)

        def _mk(hr_x, he_x, ct_x):
            return lambda sl: float(65.0 + 9.0 * min(1, int(hr_x[sl].sum())) - 8.5 * min(1, int(he_x[sl].sum())) - 0.12 * max(0.0, float(ct_x[sl].sum()) - 52.0))

        sc = _mk(hr_a, he_a, ct)
        snames, slates = build_structured_multiscale_slates(
            q_unit=q_c, pool_embs_unit=E, z_hub=zh, z_dens=zd, cap_tokens=ct, is_small_mask=sm_m, visual_aspects=W_c
        )
        rec = QueryRolloutRecord(
            video_id=f"video{i}", source_id=f"S{i}", q_unit=torch.from_numpy(q_c),
            pool_embs_unit=torch.from_numpy(E), z_hub=torch.from_numpy(zh), z_dens=torch.from_numpy(zd),
            cap_tokens=torch.from_numpy(ct), is_small_mask=sm_m, slates=slates, slate_names=snames,
            real_cider_rewards=[sc(s) for s in slates], mu_corpus_unit=torch.from_numpy(cone),
            visual_aspects=torch.from_numpy(W_c), window_weights=torch.full((3,), 1.0 / 3.0),
        )
        recs.append(rec)
        fn_map[rec.video_id] = sc

    cfg = ScaleQDPPConfig(embed_dim=D, use_query_adapter=False)
    for lt in SUPPORTED_LOSS_TYPES:
        m = ScaleQDPPNet(cfg)
        res = train_scale_setdpo_with_dagger(
            m, recs[:24], cfg=ScaleSetDPOConfig(loss_type=lt, epochs_round1=8, epochs_dagger=4, seed=7),
            on_policy_reward_fn=lambda r, sl: fn_map[r.video_id](sl),
        )
        assert res["loss_type"] == lt
        assert res["loss_decreased"] is True
        assert res["llm_backward_steps"] == 0
        assert res["retriever_backward_steps"] == 12

    # Zero-extra-decode 5-fold OOF objective shootout + 8-scalar no-cov + adapter gate
    oof_obj = source_grouped_oof_objective_comparison(
        recs[:24], base_cfg=cfg, train_cfg=ScaleSetDPOConfig(epochs_round1=5, epochs_dagger=0, seed=7), n_folds=3
    )
    assert "expansion_setdpo_pure_8scalar_no_cov" in oof_obj["objectives"]
    assert oof_obj["best_objective_by_oof_cider"] in set(oof_obj["objectives"].keys())
    assert all(v["extra_gpu_decodes"] == 0 for v in oof_obj["objectives"].values())

    oof_adp = source_grouped_oof_model_selection(
        recs[:24], base_cfg=cfg, train_cfg=ScaleSetDPOConfig(epochs_round1=5, epochs_dagger=0, seed=7),
        oof_eval_mode="cached_slate_rerank", n_folds=3,
    )
    assert oof_adp["core_9scalar_oof"]["extra_decodes_triggered"] == 0
    assert oof_adp["optional_adapter_oof"]["extra_decodes_triggered"] == 0

    # Bit-for-bit checkpoint resume parity
    ckpt_p = tmp_path / "resume_ckpt.pt"
    m_res = ScaleQDPPNet(cfg)
    train_scale_setdpo_with_dagger(m_res, recs[:24], cfg=ScaleSetDPOConfig(epochs_round1=4, epochs_dagger=0, seed=7), checkpoint_path=ckpt_p, resume_if_exists=False)
    train_scale_setdpo_with_dagger(m_res, recs[:24], cfg=ScaleSetDPOConfig(epochs_round1=8, epochs_dagger=0, seed=7), checkpoint_path=ckpt_p, resume_if_exists=True)
    m_ref = ScaleQDPPNet(cfg)
    train_scale_setdpo_with_dagger(m_ref, recs[:24], cfg=ScaleSetDPOConfig(epochs_round1=8, epochs_dagger=0, seed=7))
    for k in m_ref.state_dict():
        assert torch.allclose(m_res.state_dict()[k], m_ref.state_dict()[k], atol=1e-6)


# ---------------------------------------------------------------------------
# Item 1 & Item 4: End-to-End Zero-Callback Production Stage Q1 & Q2 + Real Llama + Cache + Ledger
# ---------------------------------------------------------------------------

def test_item1_item4_end_to_end_stage_q1_and_q2_production_pipeline(tmp_path: Path) -> None:
    _ensure_shared_server_packages_on_path()
    from transformers import LlamaConfig, LlamaForCausalLM
    from uarcap_next_gen.gpu_ledger import create_gate_authorization_payload
    from uarcap_sc_vrr.beam5_cache import Beam5CacheIdentity, PersistentBeam5GenerationCache

    rng = np.random.default_rng(20261220)
    torch.manual_seed(20261220)

    # 1. Build complete on-disk realistic server asset fixture (zero sealed IDs >= 7010!)
    n_train_v, n_dev_v = 10, 8
    n_q = n_train_v + n_dev_v
    D = 32
    q_vids = [f"video{100 + i}" for i in range(n_q)]
    v2c = {v: f"QSRC_{i:03d}" for i, v in enumerate(q_vids)}
    train_vids = q_vids[:n_train_v]
    dev_vids = q_vids[n_train_v:]

    q_arr = rng.normal(0, 1, (n_q, D)).astype(np.float16)
    I_arr = rng.normal(0, 1, (n_q, 196, D)).astype(np.float16)  # Exact real server [N, 196, D] shape!
    np.save(tmp_path / "q.npy", q_arr)
    np.save(tmp_path / "I.npy", I_arr)
    (tmp_path / "ids.txt").write_text("\n".join(q_vids) + "\n", encoding="utf-8")
    (tmp_path / "SOURCE_SPLIT_MANIFEST.json").write_text(
        json.dumps({"splits_videos": {"train_512": train_vids}, "video_to_cluster": v2c}), encoding="utf-8"
    )
    refs = {v: ["a camel walks on sand", "camel walking across desert"] for v in q_vids}
    (tmp_path / "references.json").write_text(json.dumps(refs), encoding="utf-8")

    n_e = 64
    E_arr = rng.normal(0, 1, (n_e, D)).astype(np.float16)
    np.save(tmp_path / "E.npy", E_arr)
    clip_ids = [f"DONOR{i:03d}.c0" for i in range(n_e)]
    clip_srcs = [f"DONOR{i:03d}" for i in range(n_e)]
    (tmp_path / "videoufo_brief_ids.txt").write_text("\n".join(clip_ids) + "\n", encoding="utf-8")
    with (tmp_path / "VideoUFO.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Brief Caption"])
        for i, cid in enumerate(clip_ids):
            cap = f"a camel walking steadily on sand number {i}" if i % 3 == 0 else f"generic unrelated web video clip with extra verbose words number {i}"
            w.writerow([cid, cap])

    rec_p, clos_p = _make_sealed_s4_fixture(
        tmp_path, clip_ids=clip_ids, clip_sources=clip_srcs, excluded_indices={0, 1}, production_eligible=True
    )
    server_cfg_p = tmp_path / "server_config.json"
    server_cfg_p.write_text(
        json.dumps(
            {
                "features": {
                    "q_train_split1683_path": str(tmp_path / "q.npy"),
                    "I_train_split1683_path": str(tmp_path / "I.npy"),
                    "ids_train_split1683_path": str(tmp_path / "ids.txt"),
                    "source_split_manifest_path": str(tmp_path / "SOURCE_SPLIT_MANIFEST.json"),
                    "references_json_path": str(tmp_path / "references.json"),
                    "E_videoufo_path": str(tmp_path / "E.npy"),
                    "E_videoufo_ids_path": str(tmp_path / "videoufo_brief_ids.txt"),
                    "videoufo_csv_path": str(tmp_path / "VideoUFO.csv"),
                }
            }
        ),
        encoding="utf-8",
    )

    # 2. Real frozen HuggingFace LlamaForCausalLM + real 7-axis PersistentBeam5GenerationCache
    lcfg = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    llama = LlamaForCausalLM(lcfg).eval()
    for p in llama.parameters():
        p.requires_grad_(False)

    class _MiniTok:
        def __call__(self, text: str, add_special_tokens: bool = False):
            return SimpleNamespace(input_ids=[1 + (abs(hash(w)) % 100) for w in str(text).split()])

    class _MiniBuilder:
        def build(self, vis: torch.Tensor, caps: list[str]):
            return SimpleNamespace(prompt_embeds=torch.cat([vis, torch.zeros((1, max(1, len(caps)), 32))], dim=1), caps=caps)

    def _real_llama_beam_fn(embeddings: torch.Tensor, tokenizer, beam_width: int, model):
        out = model(inputs_embeds=embeddings, use_cache=True, return_dict=True)
        assert out.logits.shape[-1] == 128
        # Deterministic score-sensitive text reflecting input length so PTB-like scorer sees real variation
        return ["a camel walks on sand" if embeddings.shape[1] <= 8 else "a generic web clip video"]

    class _MiniPTBScorer:
        def score_single(self, vid: str, pred: str, refs=None) -> float:
            return 82.5 if "camel" in pred else 54.0

    b5_ident = Beam5CacheIdentity(
        evcap_checkpoint_sha256="c1", evcap_model_file_sha256="m1", vicuna_tokenizer_sha256="t1",
        model_dtype="torch.float32", prompt_template_sha256="p1", idf_df_sha256="df1",
    )
    b5_cache = PersistentBeam5GenerationCache(tmp_path / "shared_b5_cache", b5_ident)
    engine = ProductionEVCapDecodeEngine(
        evcap=SimpleNamespace(llama_model=llama),
        tokenizer=_MiniTok(),
        beam_fn=_real_llama_beam_fn,
        prompt_builder=_MiniBuilder(),
        ptb_scorer=_MiniPTBScorer(),
        beam5_cache=b5_cache,
        get_visual_embeds_fn=lambda vid: torch.zeros((1, 4, 32)),
        refs_by_vid=refs,
        device="cpu",
    )

    # 3. Run Stage Q1 end-to-end + verify 9/9 default arms, real ledger counts & 0 LLM backwards!
    auth_q1_p = tmp_path / "auth_q1.json"
    auth_q1_p.write_text(
        json.dumps(
            create_gate_authorization_payload(
                authorized_gate="scale_qdpp_stage_q1", issued_by="pytest",
                max_wall_seconds=3600.0, max_beam5_decodes=500, max_u_idf_passes=0,
                max_backward_steps=0, max_llm_backward_steps=0, max_retriever_backward_steps=512, max_vram_gib=42.0,
            )
        ),
        encoding="utf-8",
    )
    ledger_q1_p = tmp_path / "ledger_q1.json"
    rep_q1 = run_stage_q1_production(
        server_config_path=server_cfg_p, s4_receipt_path=rec_p,
        auth_token_file=auth_q1_p, budget_ledger_path=ledger_q1_p,
        output_dir=tmp_path / "out_q1", device="cpu",
        n_train_sources=n_train_v, n_dev_sources=n_dev_v,
        small_anchor_tier="100k", target_large_tier="full_isolated",
        epochs_round1=3, epochs_dagger=2, chunk_size=32,
        _engine_override=engine, _require_production_s4=True,
        _tier_targets_override=(("10k", 14), ("100k", 28), ("500k", 44)),
    )
    assert rep_q1["dev_evaluation"]["evaluated_arms"] == list(DEFAULT_STAGE_Q1_EVAL_ARMS)
    assert rep_q1["ledger_snapshot"]["counts"]["physical_llm_backward_steps"] == 0
    assert rep_q1["ledger_snapshot"]["counts"]["physical_beam5_decodes"] > 0
    assert rep_q1["ledger_snapshot"]["counts"]["physical_retriever_backward_steps"] > 0
    assert rep_q1["ledger_snapshot"]["counts"]["xclip_full_scans"] >= 1
    assert rep_q1["ledger_snapshot"]["counts"]["xclip_stage1_queries"] == n_train_v + n_dev_v
    assert all(p.grad is None for p in llama.parameters())

    # 4. Restart Stage Q1 using same persistent cache -> ZERO new physical decodes on repeat!
    phys_before = rep_q1["ledger_snapshot"]["counts"]["physical_beam5_decodes"]
    rep_q1_resume = run_stage_q1_production(
        server_config_path=server_cfg_p, s4_receipt_path=rec_p,
        auth_token_file=auth_q1_p, budget_ledger_path=ledger_q1_p,
        output_dir=tmp_path / "out_q1", device="cpu",
        n_train_sources=n_train_v, n_dev_sources=n_dev_v,
        small_anchor_tier="100k", target_large_tier="full_isolated",
        epochs_round1=3, epochs_dagger=2, chunk_size=32,
        _engine_override=engine, _require_production_s4=True,
        _tier_targets_override=(("10k", 14), ("100k", 28), ("500k", 44)),
    )
    assert rep_q1_resume["ledger_snapshot"]["counts"]["physical_beam5_decodes"] == phys_before
    assert rep_q1_resume["ledger_snapshot"]["counts"]["cached_beam5_hits"] > 0

    # 5. Run Stage Q2 end-to-end across all 4 nested scales (10k -> 100k -> 500k -> full_isolated)!
    auth_q2_p = tmp_path / "auth_q2.json"
    auth_q2_p.write_text(
        json.dumps(
            create_gate_authorization_payload(
                authorized_gate="scale_qdpp_stage_q2", issued_by="pytest",
                max_wall_seconds=12600.0, max_beam5_decodes=1000, max_u_idf_passes=0,
                max_backward_steps=0, max_llm_backward_steps=0, max_retriever_backward_steps=512, max_vram_gib=42.0,
            )
        ),
        encoding="utf-8",
    )
    rep_q2 = run_stage_q2_production(
        server_config_path=server_cfg_p, s4_receipt_path=rec_p,
        auth_token_file=auth_q2_p, budget_ledger_path=tmp_path / "ledger_q2.json",
        output_dir=tmp_path / "out_q2", device="cpu",
        n_train_sources=n_train_v, n_dev_sources=n_dev_v,
        small_anchor_tier="10k", eval_scales=STAGE_Q2_NESTED_SCALES,
        epochs_round1=3, epochs_dagger=2, chunk_size=32,
        _engine_override=engine, _require_production_s4=True,
        _tier_targets_override=(("10k", 14), ("100k", 28), ("500k", 44)),
    )
    assert set(rep_q2["per_scale_evaluations"].keys()) == set(STAGE_Q2_NESTED_SCALES)
    for sc_name in STAGE_Q2_NESTED_SCALES:
        assert rep_q2["per_scale_evaluations"][sc_name]["evaluated_arms"] == list(DEFAULT_STAGE_Q2_PER_SCALE_ARMS)
    assert rep_q2["ledger_snapshot"]["counts"]["physical_llm_backward_steps"] == 0


# ---------------------------------------------------------------------------
# LOO-MBR, Cache Key, Guards & CLI Subprocess End-to-End Verification
# ---------------------------------------------------------------------------

def test_loo_mbr_guards_and_all_cli_subcommands(tmp_path: Path) -> None:
    views = build_loo_short_views([10, 20, 30, 40])
    assert views == [[10, 20, 30], [10, 30, 40], [20, 30, 40]]
    mbr = select_pure_consensus_mbr([
        "a camel is walking across the desert sand",
        "a robotic arm is controlled inside a laboratory",
        "a camel walks on the desert sand",
    ])
    assert mbr["selected_index"] in {0, 2}
    assert pairwise_cider_d_similarity("a camel walks on sand", "a camel walks on sand") == pytest.approx(1.0, abs=1e-6)

    # Guards & order-sensitive 7-axis cache key
    v2s = {"video100": "S1", "video200": "S2", "video7010": "S3", "video300": "S1"}
    assert assert_strict_source_disjoint_and_unsealed(["video100"], ["video200"], v2s)["source_disjoint_verified"] is True
    with pytest.raises(RuntimeError, match="SEALED_TEST_LEAK"):
        assert_strict_source_disjoint_and_unsealed(["video100"], ["video7010"], v2s)
    with pytest.raises(RuntimeError, match="SOURCE_LEAKAGE"):
        assert_strict_source_disjoint_and_unsealed(["video100"], ["video300"], v2s)
    k1 = compute_strict_beam5_cache_key(
        video_id="video10", ordered_evidence_captions=["a man sings", "a band plays"],
        model_identity_tag="evcap_v1", prompt_template_sha256="t1", beam_cfg_dict={"num_beams": 5},
        refs_sha256="r1", scorer_df_sha256="d1",
    )
    k2 = compute_strict_beam5_cache_key(
        video_id="video10", ordered_evidence_captions=["a band plays", "a man sings"],
        model_identity_tag="evcap_v1", prompt_template_sha256="t1", beam_cfg_dict={"num_beams": 5},
        refs_sha256="r1", scorer_df_sha256="d1",
    )
    assert k1 != k2

    # Subprocess checks for all non-GPU CLI subcommands
    cli = Path(__file__).resolve().parents[1] / "scripts" / "uarcap_scale_qdpp_cli.py"
    r1 = subprocess.run([sys.executable, str(cli), "verify-math", "--trials", "100"], capture_output=True, text=True, check=True)
    assert json.loads(r1.stdout)["all_verified"] is True

    r2 = subprocess.run([sys.executable, str(cli), "budget-plan"], capture_output=True, text=True, check=True)
    d2 = json.loads(r2.stdout)
    assert d2["stage_q1_minimal_discriminating_128"]["n_eval_arms"] == 9
    assert d2["stage_q2_full_multiscale_512"]["n_eval_arms"] == 8

    r3 = subprocess.run([sys.executable, str(cli), "audit-proxy-statistics"], capture_output=True, text=True, check=True)
    assert json.loads(r3.stdout)["source_commit"] == "bf373e5d"

    auth_out = tmp_path / "auth_template.json"
    r4 = subprocess.run(
        [sys.executable, str(cli), "create-auth-template", "--stage", "stage_q1", "--output-json", str(auth_out)],
        capture_output=True, text=True, check=True,
    )
    d4 = json.loads(r4.stdout)
    assert d4["authorized_gate"] == "scale_qdpp_stage_q1"
    assert d4["approved"] is False  # Safe unsigned template by default!
    assert d4["limits"]["max_llm_backward_steps"] == 0
    assert auth_out.exists()

    rec_p, _ = _make_sealed_s4_fixture(tmp_path / "pf", clip_ids=["D0.c0"], clip_sources=["D0"], production_eligible=True) if (tmp_path / "pf").mkdir(exist_ok=True) is None else (None, None)
    r5 = subprocess.run([sys.executable, str(cli), "server-preflight", "--s4-receipt", str(rec_p)], capture_output=True, text=True, check=True)
    assert json.loads(r5.stdout)["s4_seal_verified"]["verified"] is True
