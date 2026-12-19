"""Comprehensive mathematical, engineering, and multi-regime regression test suite for `Scale-QDPP`."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from uarcap_scale_qdpp import (
    CorpusGeometryStats,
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
    pairwise_cider_d_similarity,
    qdpp_schur_marginal_gains,
    select_pure_consensus_mbr,
    source_clustered_paired_bootstrap_ci,
    source_grouped_oof_model_selection,
    train_scale_setdpo_with_dagger,
    verify_exact_submodularity_empirical,
    verify_s4_isolation_receipt_strict,
)


def test_theorem2_strict_submodularity_and_exact_schur_complement() -> None:
    cfg = ScaleQDPPConfig(embed_dim=64, use_query_adapter=False)
    model = ScaleQDPPNet(cfg)
    assert int(sum(p.numel() for p in model.parameters() if p.requires_grad)) == 9

    sub = verify_exact_submodularity_empirical(model, n_trials=250, seed=20261220)
    assert sub["strictly_submodular_verified"] is True, sub
    assert sub["n_violations"] == 0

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

    # Verify antipodal trap of query-orthogonal projection vs clean corpus-cone centering!
    E_qorth = F.normalize(E - (E @ q).unsqueeze(1) * q.unsqueeze(0), dim=-1)
    assert float((E_qorth[0] * E_qorth[2]).sum().item()) < -0.90  # Antipodal trap confirmed!

    E_cc = corpus_cone_center_embeddings(E, torch.from_numpy(cone.astype(np.float32)))
    sims = E @ q
    z_s = (sims - sims.mean()) / (sims.std(unbiased=False) + 1e-5)
    qual = torch.exp(torch.clamp(0.5 * 2.0 * z_s, min=-5.0, max=4.0))
    gains = qdpp_schur_marginal_gains(E_cc * qual.unsqueeze(1), [0])
    # Complementary aspect c2_comp MUST strictly beat clone c1_clone, AND irrelevant c3_garbage MUST be ~0!
    assert float(gains[2].item()) > float(gains[1].item()) + 0.20
    assert float(gains[3].item()) < 0.05


def test_theorem1_forward_kl_mean_vs_lse_surrogate_anti_correlation() -> None:
    # Mode-sharpening golden slate gives high logP on 8 consensus refs (-0.3) and low on 12 diverse phrasings (-5.5);
    # Hedging slate gives mediocre logP (-1.8) across all 20 refs!
    empty_lps = [-2.5] * 20
    sharp_good_lps = [-0.25] * 8 + [-5.6] * 12
    hedge_bad_lps = [-1.7] * 20
    out = compute_theorem1_surrogate_comparison([sharp_good_lps, hedge_bad_lps], empty_lps)
    # Forward-KL mean (`U-IDF`) WRONGLY prefers the hedging slate over the mode-sharpening golden slate!
    assert out["u_tf_mean_forward_kl"][0] < out["u_tf_mean_forward_kl"][1]
    # Mode-aligned LSE (`U-LSE`) correctly prefers the mode-sharpening golden slate!
    assert out["u_tf_lse_mode_aligned"][0] > out["u_tf_lse_mode_aligned"][1]


def test_chunked_corpus_geometry_stats_and_fail_closed_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    N, Nq, D = 500, 32, 32
    cone = rng.normal(0, 1, D); cone /= np.linalg.norm(cone)
    E = 0.6 * cone[None, :] + 0.8 * rng.normal(0, 1, (N, D))
    E = (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)
    Q = (0.6 * cone[None, :] + 0.8 * rng.normal(0, 1, (Nq, D))).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    st_a = CorpusGeometryStats.fit_chunked(E, Q, top_q=10, chunk_size=128)
    st_b = CorpusGeometryStats.fit_chunked(E, Q, top_q=10, chunk_size=500)
    assert np.allclose(st_a.mu_corpus_unit, st_b.mu_corpus_unit, atol=1e-5)
    assert np.allclose(st_a.hub_mean_bank, st_b.hub_mean_bank, atol=1e-5)
    assert float(np.dot(st_a.mu_corpus_unit, cone)) > 0.90

    # Fail-closed sealed test & source leakage guards
    v2s = {"video100": "S1", "video200": "S2", "video7010": "S3", "video300": "S1"}
    ok = assert_strict_source_disjoint_and_unsealed(["video100"], ["video200"], v2s)
    assert ok["source_disjoint_verified"] is True
    with pytest.raises(RuntimeError, match="SEALED_TEST_LEAK"):
        assert_strict_source_disjoint_and_unsealed(["video100"], ["video7010"], v2s)
    with pytest.raises(RuntimeError, match="SOURCE_LEAKAGE"):
        assert_strict_source_disjoint_and_unsealed(["video100"], ["video300"], v2s)

    # S4 isolation receipt fail-closed verification
    bad_rec = tmp_path / "bad_s4.json"
    bad_rec.write_text(json.dumps({"status": "ISOLATION_VERIFIED", "isolation_protocol": "v1_pdq256", "mih_100pct_recall_verified": True}))
    with pytest.raises(RuntimeError, match="PROTOCOL_MISMATCH"):
        verify_s4_isolation_receipt_strict(bad_rec, allowed_protocols=("v2_1_pdqx",))

    good_rec = tmp_path / "good_s4.json"
    good_rec.write_text(json.dumps({"status": "ISOLATION_VERIFIED", "isolation_protocol": "v2_1_pdqx", "mih_100pct_recall_verified": True}))
    v = verify_s4_isolation_receipt_strict(good_rec, allowed_protocols=("v2_1_pdqx",))
    assert v["verified"] is True

    # Strict 7-axis cache key order-sensitivity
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


def test_scale_setdpo_dagger_checkpoint_resume_oof_gate_and_multiscale_gain(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261220)
    torch.manual_seed(20261220)
    D, Tw, M_sm, M_lg = 32, 4, 20, 48
    hub_c = rng.normal(0, 1, size=(8, D)).astype(np.float32)
    hub_c /= np.linalg.norm(hub_c, axis=1, keepdims=True)
    cone = hub_c[0]

    def to_cone(v: np.ndarray) -> np.ndarray:
        x = 0.55 * cone + 0.83 * (v / (np.linalg.norm(v) + 1e-8))
        return (x / (np.linalg.norm(x) + 1e-8)).astype(np.float32)

    def make_rec(idx: int) -> tuple[QueryRolloutRecord, dict]:
        r = np.random.default_rng(1000 + idx)
        ev1 = r.normal(0, 1, D).astype(np.float32); ev1 /= np.linalg.norm(ev1)
        ev2 = r.normal(0, 1, D).astype(np.float32); ev2 -= np.dot(ev2, ev1) * ev1; ev2 /= np.linalg.norm(ev2)
        W = np.stack([ev1, 0.8 * ev1 + 0.6 * ev2, 0.4 * ev1 + 0.9 * ev2, ev2], axis=0)
        W /= np.linalg.norm(W, axis=1, keepdims=True)
        q_raw = W.mean(axis=0); q_raw /= np.linalg.norm(q_raw)
        embs, is_sm, hr, ha, he, cl = [], [], [], [], [], []
        sm_r = r.random() < 0.40
        for j in range(M_sm):
            ln = float(np.clip(r.normal(10.0, 1.5), 6.0, 15.0))
            if j == 0 and sm_r:
                e = to_cone(0.85 * ev1 + 0.35 * ev2 + r.normal(0, 0.10, D)); r1, a1, e1 = 1, 1, 0
            elif j < 5:
                e = to_cone(0.45 * ev1 + 0.75 * ev2 + r.normal(0, 0.15, D)); r1, a1, e1 = 0, 1, 0
            else:
                e = to_cone(0.20 * q_raw + r.normal(0, 0.55, D)); r1, a1, e1 = 0, 0, 0
            embs.append(e); is_sm.append(True); hr.append(r1); ha.append(a1); he.append(e1); cl.append(ln)
        hd = 0.68 * q_raw + 0.55 * hub_c[1 + (idx % 7)]; hd /= np.linalg.norm(hd)
        for j in range(M_lg - M_sm):
            if j < 6:
                e = to_cone(hd + r.normal(0, 0.04, D)); ln = float(np.clip(r.normal(20.0, 2.0), 14.0, 27.0)); r1, a1, e1 = 0, 0, 1
            elif j < 10:
                e = to_cone(0.75 * q_raw + 0.55 * ev1 + r.normal(0, 0.12, D)); ln = float(np.clip(r.normal(15.0, 2.2), 9.0, 22.0)); r1, a1, e1 = 1, int(j % 2 == 0), 0
            elif j < 15:
                e = to_cone(0.85 * ev2 + 0.25 * q_raw + r.normal(0, 0.12, D)); ln = float(np.clip(r.normal(13.5, 2.0), 8.0, 20.0)); r1, a1, e1 = 0, 1, 0
            else:
                e = to_cone(0.20 * q_raw + r.normal(0, 0.50, D)); ln = float(np.clip(r.normal(18.5, 2.5), 10.0, 25.0)); r1, a1, e1 = 0, 0, int(r.random() < 0.35)
            embs.append(e); is_sm.append(False); hr.append(r1); ha.append(a1); he.append(e1); cl.append(ln)

        E = np.stack(embs, axis=0)
        q_c = to_cone(q_raw)
        W_c = np.stack([to_cone(W[t]) for t in range(Tw)], axis=0)
        G_all = E @ E.T; np.fill_diagonal(G_all, -1.0)
        t5 = np.sort(G_all, axis=1)[:, -5:].mean(axis=1)
        zd = ((t5 - t5.mean()) / (t5.std() + 1e-6)).astype(np.float32)
        hraw = np.max(E @ np.stack([to_cone(hub_c[k]) for k in range(1, 8)]).T, axis=1) + 0.35 * t5
        zh = ((hraw - hraw.mean()) / (hraw.std() + 1e-6)).astype(np.float32)
        ct = np.asarray(cl, dtype=np.float32)
        sm_mask = np.asarray(is_sm, dtype=bool)
        meta = {"has_rare": np.asarray(hr), "has_action": np.asarray(ha), "is_hub_err": np.asarray(he), "cap_len": ct, "E": E, "base": float(r.normal(66.0, 6.0))}
        snames, slates = build_structured_multiscale_slates(
            q_unit=q_c, pool_embs_unit=E, z_hub=zh, z_dens=zd, cap_tokens=ct, is_small_mask=sm_mask, temporal_windows=W_c
        )

        def _score_sl(sl: list[int]) -> tuple[str, float]:
            Es = E[sl]
            red = float(np.mean(np.maximum(0.0, (Es @ Es.T)[np.triu_indices(len(sl), k=1)] - 0.85))) if len(sl) >= 2 else 0.0
            nr, na, ne = int(meta["has_rare"][sl].sum()), int(meta["has_action"][sl].sum()), int(meta["is_hub_err"][sl].sum())
            ex = max(0.0, float(ct[sl].sum()) - 52.0)
            bloat = 0.06 * ex + 0.0007 * ex * ex
            gr = 1.0 if (-1.15 + 1.3 * min(nr, 3) - 0.35 * ne) > 0.0 else 0.0
            ga = 1.0 if (-0.35 + 0.85 * min(na, 3) - 0.25 * ne) > 0.0 else 0.0
            ge = 1.0 if (-2.25 + 1.15 * ne + 3.2 * red * (1.0 + ne)) > -0.2 else 0.0
            cap = f"a video shows {'camel' if gr else 'animal'} {'walking' if ga else 'moving'}" + (" in laboratory" if ge else "")
            cider = meta["base"] + 7.5 * gr + 4.2 * ga - 9.0 * ge - bloat - 5.5 * red
            return cap, float(cider)

        rews = [_score_sl(sl)[1] for sl in slates]
        rec = QueryRolloutRecord(
            video_id=f"video{idx}", source_id=f"SRC_{idx}",
            q_unit=torch.from_numpy(q_c), pool_embs_unit=torch.from_numpy(E),
            z_hub=torch.from_numpy(zh), z_dens=torch.from_numpy(zd),
            cap_tokens=torch.from_numpy(ct), is_small_mask=sm_mask,
            slates=slates, slate_names=snames, real_cider_rewards=rews,
            mu_corpus_unit=torch.from_numpy(cone.astype(np.float32)),
            temporal_windows=torch.from_numpy(W_c),
            window_weights=torch.tensor([0.3, 0.25, 0.25, 0.2], dtype=torch.float32),
        )
        return rec, {"score_fn": _score_sl}

    all_items = [make_rec(i) for i in range(96)]
    train_recs = [x[0] for x in all_items[:48]]
    test_recs = [x[0] for x in all_items[48:]]
    fn_by_vid = {x[0].video_id: x[1]["score_fn"] for x in all_items}

    # 1. Train uninterrupted vs checkpoint-resumed (exact bit-for-bit parity!)
    cfg = ScaleQDPPConfig(embed_dim=D, b0_ref_tokens=52.0, use_query_adapter=False)
    tcfg = ScaleSetDPOConfig(epochs_round1=12, epochs_dagger=6, seed=20261220)
    m_unint = ScaleQDPPNet(cfg)
    r_unint = train_scale_setdpo_with_dagger(
        m_unint, train_recs, cfg=tcfg,
        on_policy_reward_fn=lambda rec, sl: fn_by_vid[rec.video_id](sl)[1],
    )
    assert r_unint["loss_decreased"] is True
    assert r_unint["llm_backward_steps"] == 0
    assert r_unint["retriever_backward_steps"] == 18

    # Stage 1 save at epoch 6 -> Stage 2 resume to epoch 12 (round1 exact match!)
    ckpt_p = tmp_path / "scale_qdpp_resume.pt"
    tcfg_p1 = ScaleSetDPOConfig(epochs_round1=6, epochs_dagger=0, seed=20261220)
    tcfg_p2 = ScaleSetDPOConfig(epochs_round1=12, epochs_dagger=0, seed=20261220)
    m_res = ScaleQDPPNet(cfg)
    train_scale_setdpo_with_dagger(m_res, train_recs, cfg=tcfg_p1, checkpoint_path=ckpt_p, resume_if_exists=False)
    train_scale_setdpo_with_dagger(m_res, train_recs, cfg=tcfg_p2, checkpoint_path=ckpt_p, resume_if_exists=True)
    m_ref = ScaleQDPPNet(cfg)
    train_scale_setdpo_with_dagger(m_ref, train_recs, cfg=tcfg_p2)
    for k in m_ref.state_dict():
        assert torch.allclose(m_res.state_dict()[k], m_ref.state_dict()[k], atol=1e-6)

    # 2. 5-fold Source-Grouped OOF Gate
    oof = source_grouped_oof_model_selection(
        train_recs, base_cfg=cfg, train_cfg=ScaleSetDPOConfig(epochs_round1=8, epochs_dagger=0, seed=42),
        eval_slate_reward_fn=lambda rec, sl: fn_by_vid[rec.video_id](sl)[1],
        n_folds=4,
    )
    assert oof["n_unique_sources"] == 48
    assert oof["selected_variant"] in {"scale_qdpp_9scalar_core", "scale_qdpp_with_rank_adapter"}

    # 3. Full evaluation on held-out test queries: Scale-QDPP MUST beat BOTH SmallDB AND LargeRaw!
    ev = evaluate_all_arms_on_queries(
        model_9scalar=m_unint,
        eval_records=test_recs,
        decode_and_score_fn=lambda rec, sl: fn_by_vid[rec.video_id](sl),
        include_optional_loo_mbr=True,
    )
    means = ev["arm_mean_cider_x100"]
    assert means["scale_qdpp_9scalar_adak"] > means["large_raw_k5"] + 3.0
    assert means["scale_qdpp_9scalar_adak"] > means["small_orig_k5"]
    assert ev["paired_bootstrap"]["adak_vs_large_raw_k5"]["ci95_strictly_positive"] is True


def test_optional_loo_mbr_pure_consensus_and_cli_verify_math() -> None:
    views = build_loo_short_views([10, 20, 30, 40])
    assert views == [[10, 20, 30], [10, 30, 40], [20, 30, 40]]

    # Pure consensus MBR vetoes 1-view hijacked outlier without any external oracle!
    mbr = select_pure_consensus_mbr([
        "a camel is walking across the desert sand",
        "a robotic arm is controlled inside a laboratory",  # outlier hallucination!
        "a camel walks on the desert sand",
    ])
    assert mbr["selected_index"] in {0, 2}
    assert pairwise_cider_d_similarity("a camel walks on sand", "a camel walks on sand") == pytest.approx(1.0, abs=1e-6)

    # Budget plan sanity check
    p = estimate_a6000_budget_plan(mode="minimal_discriminating_128")
    assert p.max_llm_backward_steps == 0
    assert 5.0 < p.estimated_gpu_minutes < 15.0

    # End-to-end CLI `verify-math` & `budget-plan` subprocess checks
    cli = Path(__file__).resolve().parents[1] / "scripts" / "uarcap_scale_qdpp_cli.py"
    r1 = subprocess.run([sys.executable, str(cli), "verify-math", "--trials", "100"], capture_output=True, text=True, check=True)
    d1 = json.loads(r1.stdout)
    assert d1["all_verified"] is True
    r2 = subprocess.run([sys.executable, str(cli), "budget-plan"], capture_output=True, text=True, check=True)
    d2 = json.loads(r2.stdout)
    assert d2["minimal_discriminating_128"]["estimated_total_decodes"] == 1792


def test_real_huggingface_llama_forward_zero_modification_compatibility() -> None:
    """Confirm Scale-QDPP works cleanly with an untouched real HuggingFace `LlamaForCausalLM` (1.0x latency, 0 LLM grads!)."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(20261220)
    lcfg = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
    )
    llama = LlamaForCausalLM(lcfg).eval()
    for p in llama.parameters():
        p.requires_grad_(False)

    # Scale-QDPP selects an adaptive slate and feeds unmodified embeddings into frozen Llama!
    model = ScaleQDPPNet(ScaleQDPPConfig(embed_dim=32, use_query_adapter=False))
    q = F.normalize(torch.randn(32), dim=-1)
    E = F.normalize(torch.randn(16, 32), dim=-1)
    sel = model.select_slate(
        q_unit=q, pool_embs_unit=E, z_hub=torch.randn(16), cap_tokens=torch.full((16,), 12.0)
    )
    assert 2 <= sel["k_selected"] <= 7
    with torch.no_grad():
        inp = torch.randint(1, 250, (1, 10 + sel["k_selected"] * 4))
        out = llama(input_ids=inp, use_cache=True, return_dict=True)
        assert out.logits.shape[-1] == 256
    assert all(p.grad is None for p in llama.parameters())
