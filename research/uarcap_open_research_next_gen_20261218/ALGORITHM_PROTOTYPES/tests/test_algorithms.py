"""Automated mathematical, invariant, compliance, and integration test suite for ALGORITHM_PROTOTYPES."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

PROTO_DIR = Path(__file__).resolve().parents[1]
if str(PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(PROTO_DIR))

from a6000_resource_model import estimate_all_methods
from baselines import (
    REPLUGPointwiseNLLRetriever,
    V42ECPLRetriever,
    retrieve_lexical_mmr,
    retrieve_orig_topk,
    retrieve_static_hubness_debiased,
)
from objectives import (
    compute_u_idf_from_logprobs,
    plackett_luce_logprob_and_grad,
    plackett_luce_sample,
    risk_averse_listwise_kl_loss_and_grad,
    set_dpo_loss_and_grad,
    v42_antithetic_involution_estimator,
)
from sc_vrss import SCVRSSModel, VisualResidualSetSelector, precompute_corpus_scale_stats
from simulator import MultiScaleCaptionWorld, SimulatorConfig
from u0_compliant_replay import run_u0_compliant_replay
from vc_dpp import VisualConditionedDPP
from vv_abg import VisualVerifiedAttentionBiasGate


def test_u_idf_emphasizes_rare_tokens_over_common_syntax() -> None:
    # Two candidates:
    #   Cand A improves common words (low IDF) and hurts rare entity (high IDF)
    #   Cand B improves rare entity (high IDF) and leaves common words flat
    lp0 = [np.array([-2.0, -2.0, -5.0])]
    w_idf = [np.array([0.3, 0.3, 5.0])]
    lp_A = [np.array([-1.0, -1.0, -5.4])]  # uniform mean = +0.533, IDF-weighted < 0!
    lp_B = [np.array([-2.0, -2.0, -3.5])]  # uniform mean = +0.500, IDF-weighted >> 0!

    u_A = compute_u_idf_from_logprobs(lp_A, lp0, w_idf)
    u_B = compute_u_idf_from_logprobs(lp_B, lp0, w_idf)
    assert u_A < 0.0
    assert u_B > 1.0
    assert u_B > u_A


def test_risk_averse_kl_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(1)
    scores = rng.normal(0.0, 1.0, size=10)
    utils = rng.normal(-0.2, 1.0, size=10)
    _, g_ana = risk_averse_listwise_kl_loss_and_grad(scores, utils, tau_score=0.4, beta_util=0.2, neg_penalty=2.5)
    eps = 1e-6
    g_num = np.zeros_like(scores)
    for i in range(len(scores)):
        s_p = scores.copy()
        s_m = scores.copy()
        s_p[i] += eps
        s_m[i] -= eps
        l_p, _ = risk_averse_listwise_kl_loss_and_grad(s_p, utils, tau_score=0.4, beta_util=0.2, neg_penalty=2.5)
        l_m, _ = risk_averse_listwise_kl_loss_and_grad(s_m, utils, tau_score=0.4, beta_util=0.2, neg_penalty=2.5)
        g_num[i] = (l_p - l_m) / (2 * eps)
    np.testing.assert_allclose(g_ana, g_num, rtol=1e-5, atol=1e-6)


def test_set_dpo_gradient_matches_finite_difference() -> None:
    lp_p, lp_n, ref_p, ref_n = -3.2, -4.1, -3.5, -3.6
    _, dp, dn = set_dpo_loss_and_grad(lp_p, lp_n, ref_p, ref_n, beta=0.7)
    eps = 1e-6
    l_pp, _, _ = set_dpo_loss_and_grad(lp_p + eps, lp_n, ref_p, ref_n, beta=0.7)
    l_pm, _, _ = set_dpo_loss_and_grad(lp_p - eps, lp_n, ref_p, ref_n, beta=0.7)
    l_np, _, _ = set_dpo_loss_and_grad(lp_p, lp_n + eps, ref_p, ref_n, beta=0.7)
    l_nm, _, _ = set_dpo_loss_and_grad(lp_p, lp_n - eps, ref_p, ref_n, beta=0.7)
    assert np.isclose(dp, (l_pp - l_pm) / (2 * eps), atol=1e-6)
    assert np.isclose(dn, (l_np - l_nm) / (2 * eps), atol=1e-6)


def test_plackett_luce_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(2)
    scores = rng.normal(0.0, 1.0, size=12)
    perm = [3, 0, 7, 2]
    _, g_ana = plackett_luce_logprob_and_grad(scores, perm, tau=0.3)
    eps = 1e-6
    g_num = np.zeros_like(scores)
    for i in range(len(scores)):
        s_p, s_m = scores.copy(), scores.copy()
        s_p[i] += eps
        s_m[i] -= eps
        lp_p, _ = plackett_luce_logprob_and_grad(s_p, perm, tau=0.3)
        lp_m, _ = plackett_luce_logprob_and_grad(s_m, perm, tau=0.3)
        g_num[i] = (lp_p - lp_m) / (2 * eps)
    np.testing.assert_allclose(g_ana, g_num, rtol=1e-5, atol=1e-6)


def test_v42_antithetic_involution_exact_unbiasedness_on_finite_space() -> None:
    """Verify exact mathematical unbiasedness of V4.2 involution estimator over ALL 4P2=12 permutations."""
    from itertools import permutations

    scores = np.array([0.8, -0.3, 0.4, -0.1], dtype=np.float64)
    tau = 0.6
    # Arbitrary deterministic reward table over ordered pairs from {0,1,2,3}
    rng = np.random.default_rng(11)
    all_perms = list(permutations(range(4), 2))
    rewards = {p: float(rng.normal(2.0, 1.5)) for p in all_perms}

    # Exact expectation grad E[R(pi)] = sum_pi p(pi) R(pi) grad log p(pi)
    exact_grad = np.zeros_like(scores)
    inv_expected_grad = np.zeros_like(scores)
    for pi in all_perms:
        lp, g = plackett_luce_logprob_and_grad(scores, pi, tau=tau)
        p = float(np.exp(lp))
        exact_grad += p * rewards[pi] * g

        # Deterministic involution T(pi): swap element 0 <-> 1 if exactly one is present
        pi_list = list(pi)
        if (0 in pi_list) != (1 in pi_list):
            pi_sw = tuple(1 if x == 0 else (0 if x == 1 else x) for x in pi_list)
        else:
            pi_sw = pi
        g_inv, _ = v42_antithetic_involution_estimator(scores, pi, pi_sw, rewards[pi], rewards[pi_sw], tau=tau)
        inv_expected_grad += p * g_inv

    np.testing.assert_allclose(inv_expected_grad, exact_grad, rtol=1e-6, atol=1e-7)


def test_sc_vrss_concavity_and_diminishing_returns_submodularity() -> None:
    """Verify strict submodularity & P=196 scale-invariance of SC-VRSS visual patch coverage term."""
    sel = VisualResidualSetSelector()
    kappa = float(np.exp(sel.theta[6]))
    # Test at real X-CLIP P=196 resolution: without P-scaling, 1/196 mass would linearize!
    p = 196
    a_new = np.full(p, 1.0 / p)
    u_small = np.zeros(p)
    u_large = np.full(p, 2.0 / p)
    psal = np.full(p, 1.0 / p)
    gain_small = float((sel.phi_concave((u_small + a_new) * p, kappa) - sel.phi_concave(u_small * p, kappa)) @ psal)
    gain_large = float((sel.phi_concave((u_large + a_new) * p, kappa) - sel.phi_concave(u_large * p, kappa)) @ psal)
    assert gain_small > 2.0 * gain_large > 0.0  # strong active diminishing returns at P=196!


def test_sc_vrss_step_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(5)
    m, p = 14, 8
    sel = VisualResidualSetSelector()
    xclip = rng.normal(0, 1, size=m)
    s1 = rng.normal(0, 1, size=m)
    attn = np.abs(rng.normal(0, 1, size=(m, p)))
    attn /= attn.sum(axis=1, keepdims=True)
    psal = np.ones(p) / p
    E = rng.normal(0, 1, size=(m, 6))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    sim = E @ E.T
    hub = rng.normal(0, 1, size=m)
    den = rng.normal(0, 1, size=m)
    cov = rng.uniform(0.0, 0.5, size=p)
    avail = np.ones(m, dtype=bool)
    avail[0] = False
    marg_u = rng.normal(0.0, 0.5, size=m - 1)

    _, g_ana = sel.step_loss_and_grad(xclip, s1, attn, psal, sim, hub, den, cov, [0], avail, marg_u)
    eps = 1e-6
    g_num = np.zeros_like(sel.theta)
    base_theta = sel.theta.copy()
    for i in range(len(base_theta)):
        sel.theta = base_theta.copy()
        sel.theta[i] += eps
        l_p, _ = sel.step_loss_and_grad(xclip, s1, attn, psal, sim, hub, den, cov, [0], avail, marg_u)
        sel.theta = base_theta.copy()
        sel.theta[i] -= eps
        l_m, _ = sel.step_loss_and_grad(xclip, s1, attn, psal, sim, hub, den, cov, [0], avail, marg_u)
        g_num[i] = (l_p - l_m) / (2 * eps)
    np.testing.assert_allclose(g_ana, g_num, rtol=1e-4, atol=1e-5)


def test_vc_dpp_logprob_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(9)
    m = 10
    dpp = VisualConditionedDPP(dim=8)
    Z = rng.normal(0, 1, size=(m, 6))
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    K = Z @ Z.T
    q = rng.normal(0.0, 0.6, size=m)
    sub = [1, 4, 7]
    _, g_ana = dpp.dpp_logprob_and_grad_q(q, K, sub)
    eps = 1e-6
    g_num = np.zeros_like(q)
    for i in range(m):
        qp, qm = q.copy(), q.copy()
        qp[i] += eps
        qm[i] -= eps
        lp_p, _ = dpp.dpp_logprob_and_grad_q(qp, K, sub)
        lp_m, _ = dpp.dpp_logprob_and_grad_q(qm, K, sub)
        g_num[i] = (lp_p - lp_m) / (2 * eps)
    np.testing.assert_allclose(g_ana, g_num, rtol=1e-5, atol=1e-6)


def test_vv_abg_strict_identity_initialization_and_gradient_check() -> None:
    gate = VisualVerifiedAttentionBiasGate()
    rng = np.random.default_rng(13)
    core_f = rng.normal(0, 1, size=(5, gate.FEAT_DIM))
    mod_f = rng.normal(0, 1, size=(5, gate.FEAT_DIM))
    # Strict identity guarantee at init: bias == 0.0, survival == 1.0 identically!
    b0, g0 = gate.compute_bias_and_survival(core_f)
    np.testing.assert_allclose(b0, 0.0, atol=0.0)
    np.testing.assert_allclose(g0, 1.0, atol=0.0)

    # Now test exact analytical gradients at non-zero alpha
    gate.alpha_gate = 0.8
    gate.w = rng.normal(0, 0.3, size=gate.FEAT_DIM)
    gate.b0 = -0.3
    is_true = np.array([1.0, 1.0, 0.0, 0.0, 1.0])
    is_hub = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    mod_n = np.array([0.05, 0.6, 0.8, 0.5, 0.08])

    _, ga, gw, gb0 = gate.counterfactual_loss_and_grad(core_f, mod_f, is_true, is_hub, mod_n)
    eps = 1e-6
    # Finite diff alpha
    gate.alpha_gate = 0.8 + eps
    lp, _, _, _ = gate.counterfactual_loss_and_grad(core_f, mod_f, is_true, is_hub, mod_n)
    gate.alpha_gate = 0.8 - eps
    lm, _, _, _ = gate.counterfactual_loss_and_grad(core_f, mod_f, is_true, is_hub, mod_n)
    gate.alpha_gate = 0.8
    assert np.isclose(ga, (lp - lm) / (2 * eps), rtol=1e-5, atol=1e-6)

    # Finite diff w
    w_base = gate.w.copy()
    gw_num = np.zeros_like(w_base)
    for i in range(len(w_base)):
        gate.w = w_base.copy()
        gate.w[i] += eps
        lp, _, _, _ = gate.counterfactual_loss_and_grad(core_f, mod_f, is_true, is_hub, mod_n)
        gate.w = w_base.copy()
        gate.w[i] -= eps
        lm, _, _, _ = gate.counterfactual_loss_and_grad(core_f, mod_f, is_true, is_hub, mod_n)
        gw_num[i] = (lp - lm) / (2 * eps)
    gate.w = w_base.copy()
    np.testing.assert_allclose(gw, gw_num, rtol=1e-5, atol=1e-6)

    # Finite diff b0
    gate.b0 = -0.3 + eps
    lp, _, _, _ = gate.counterfactual_loss_and_grad(core_f, mod_f, is_true, is_hub, mod_n)
    gate.b0 = -0.3 - eps
    lm, _, _, _ = gate.counterfactual_loss_and_grad(core_f, mod_f, is_true, is_hub, mod_n)
    assert np.isclose(gb0, (lp - lm) / (2 * eps), rtol=1e-5, atol=1e-6)


def test_v42_ecpl_vjp_matches_finite_difference() -> None:
    cfg = SimulatorConfig(dim=12, n_patches=8, n_train_sources=3, n_val_sources=1, n_test_sources=1, seed=17)
    world = MultiScaleCaptionWorld(cfg)
    q = world.queries["train"][0]
    rng = np.random.default_rng(17)
    embs = rng.normal(0, 1, size=(10, cfg.dim))
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    attn = world.patch_cross_attention(q, embs)
    v42 = V42ECPLRetriever(dim=cfg.dim, rank=3, seed=17)
    v42.U = rng.normal(0, 0.2, size=(cfg.dim, 3))
    grad_s = rng.normal(0, 1, size=10)
    _, gU, gV = v42.score_and_vjp(q, embs, attn, grad_scores=grad_s)

    eps = 1e-6
    U_base, V_base = v42.U.copy(), v42.V.copy()
    gU_num = np.zeros_like(U_base)
    for r in range(U_base.shape[0]):
        for c in range(U_base.shape[1]):
            v42.U = U_base.copy()
            v42.U[r, c] += eps
            sp, _, _ = v42.score_and_vjp(q, embs, attn)
            v42.U = U_base.copy()
            v42.U[r, c] -= eps
            sm, _, _ = v42.score_and_vjp(q, embs, attn)
            gU_num[r, c] = float(np.dot(grad_s, sp - sm)) / (2 * eps)
    v42.U = U_base.copy()
    np.testing.assert_allclose(gU, gU_num, rtol=1e-4, atol=1e-5)

    gV_num = np.zeros_like(V_base)
    for r in range(V_base.shape[0]):
        for c in range(V_base.shape[1]):
            v42.V = V_base.copy()
            v42.V[r, c] += eps
            sp, _, _ = v42.score_and_vjp(q, embs, attn)
            v42.V = V_base.copy()
            v42.V[r, c] -= eps
            sm, _, _ = v42.score_and_vjp(q, embs, attn)
            gV_num[r, c] = float(np.dot(grad_s, sp - sm)) / (2 * eps)
    np.testing.assert_allclose(gV, gV_num, rtol=1e-4, atol=1e-5)


def test_strict_source_isolation_and_nested_chain_invariants() -> None:
    cfg = SimulatorConfig(n_train_sources=10, n_val_sources=5, n_test_sources=5, seed=21)
    world = MultiScaleCaptionWorld(cfg)
    tr_src = {q.source_id for q in world.queries["train"]}
    va_src = {q.source_id for q in world.queries["val"]}
    te_src = {q.source_id for q in world.queries["test"]}
    assert tr_src.isdisjoint(va_src)
    assert tr_src.isdisjoint(te_src)
    assert va_src.isdisjoint(te_src)

    chain = world.build_nested_datastore_chain([("s1", 200), ("s2", 600)], seed_offset=5)
    np.testing.assert_allclose(chain["s1"].embeddings, chain["s2"].embeddings[:200], atol=0.0)
    np.testing.assert_array_equal(chain["s1"].concept_ids, chain["s2"].concept_ids[:200])


def test_a6000_resource_feasibility_and_single_decode_contract() -> None:
    res = estimate_all_methods(n_train_sources=1000, videos_per_source=2, epochs=3)
    for key in ("SC-VRSS (Candidate #1)", "SC-VRSS + VV-ABG (Candidate #2)", "VC-DPP (Candidate #3)"):
        assert res[key]["fits_a6000_48gb_safe_42gb"] is True
        assert res[key]["deploy_beam_decodes_per_video"] == 1.0
        assert res[key]["speedup_vs_v42_train"] > 5.0
        assert res[key]["speedup_vs_v42_deploy"] > 3.0
    assert res["Full-LLM SFT (Eliminated C10)"]["fits_a6000_48gb_safe_42gb"] is False


def test_end_to_end_smoke_all_methods_unique_k_output() -> None:
    cfg = SimulatorConfig(dim=16, n_patches=8, n_train_sources=12, n_val_sources=4, n_test_sources=6, seed=33)
    world = MultiScaleCaptionWorld(cfg)
    chain = world.build_nested_datastore_chain([("small", 300), ("large", 1200)], seed_offset=9)
    tr = world.queries["train"]
    te = world.queries["test"]
    ref = np.vstack([q.q_global for q in tr])
    st = precompute_corpus_scale_stats(chain["large"].embeddings, ref, k_hub=5, k_dens=5, dens_sample_size=200)

    sc = SCVRSSModel(dim=cfg.dim, n_heads=4, seed=33)
    sc.fit(world, tr, chain["large"], st, pool_size=32, k=5, epochs=2)
    dpp = VisualConditionedDPP(dim=cfg.dim, n_heads=4, seed=33)
    dpp.fit(world, tr, chain["large"], st, pool_size=32, k=5, epochs=2)
    replug = REPLUGPointwiseNLLRetriever(dim=cfg.dim, rank=2, seed=33)
    replug.fit(world, tr, chain["large"], st, pool_size=32, epochs=2)
    v42 = V42ECPLRetriever(dim=cfg.dim, rank=2, seed=33)
    v42.fit_expansion_competition(world, tr, chain["small"], chain["large"], pool_size=32, k=5, epochs=2)

    q = te[0]
    for sel in (
        retrieve_orig_topk(q, chain["large"], world, k=5),
        retrieve_lexical_mmr(q, chain["large"], world, k=5),
        retrieve_static_hubness_debiased(q, chain["large"], st, world, k=5),
        replug.retrieve(q, chain["large"], st, world, k=5),
        v42.retrieve(q, chain["large"], world, k=5),
        sc.retrieve(q, chain["large"], st, world, pool_size=32, k=5),
        dpp.retrieve(q, chain["large"], st, world, pool_size=32, k=5),
    ):
        assert len(sel) == 5
        assert len(set(int(x) for x in sel)) == 5


def test_real_u0_compliant_replay_has_zero_test_leakage() -> None:
    repo_root = PROTO_DIR.parents[2]
    res = run_u0_compliant_replay(repo_root=repo_root)
    assert res["compliance_verified"] is True
    assert res["total_records_loaded"] == 7980
    assert res["pool_distribution_audit"]["cross_db"]["n_actions"] == 341
    assert res["pool_distribution_audit"]["in_db"]["zero_rate"] > 0.70
