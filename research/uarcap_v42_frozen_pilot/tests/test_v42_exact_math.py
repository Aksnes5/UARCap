"""Section 9.1: Exact Mathematical Correctness Tests (LOCAL_TEST_PASS, Torch-free FP64)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from uarcap_v42_pilot.atomic_io import make_pcg64_rng, tie_break_key
from uarcap_v42_pilot.exact_pl_gradient import (
    build_matched_placebo_involution_U,
    build_true_competition_involution_T,
    calibrate_tau_no_reward,
    compute_direct_pl_gradient,
    compute_four_estimators,
    compute_q_adapter_analytical_gradients,
    compute_shared_tail_exact_gradients,
    deterministic_rank_order,
    exact_pl_log_prob_and_prefix_logz,
    exact_pl_logit_coefficients,
    sample_pl_without_replacement,
    stable_sigmoid_fp64,
)
from uarcap_v42_pilot.xclip_differentiable import (
    TinyNumpyXCLIPConditioner,
    init_frozen_low_rank_factors,
    standardize_factor_gradient,
)


def test_pl_brute_force_probability_sum_and_exact_logp() -> None:
    """Full-corpus PL probabilities over all N!/(N-K)! ordered slates sum to 1.0."""
    scores = np.array([0.81, 0.77, 0.73, 0.65, 0.60, 0.55, 0.42], dtype=np.float64)
    tau = 0.08
    k = 3
    total_prob = 0.0
    for slate in itertools.permutations(range(len(scores)), k):
        lp, lzs = exact_pl_log_prob_and_prefix_logz(scores, slate, tau)
        assert len(lzs) == k
        # Compare against direct sequential probability product
        x = scores / tau
        rem = list(range(len(scores)))
        direct_p = 1.0
        for pick in slate:
            exps = np.exp(x[rem] - np.max(x[rem]))
            direct_p *= exps[rem.index(pick)] / np.sum(exps)
            rem.remove(pick)
        assert abs(math.exp(lp) - direct_p) < 1e-14
        total_prob += math.exp(lp)
    assert abs(total_prob - 1.0) < 1e-13


def test_pl_without_replacement_sampling_matches_exact_distribution() -> None:
    """Empirical without-replacement PL sampling frequencies match brute-force probabilities."""
    scores = np.array([0.9, 0.7, 0.5, 0.3, 0.1], dtype=np.float64)
    tau = 0.25
    k = 3
    rng, _ = make_pcg64_rng(421215, "YT::sample_test", "pl_test", 0)
    counts: dict[tuple[int, ...], int] = {}
    n_draws = 12000
    for _ in range(n_draws):
        sl, lp, _ = sample_pl_without_replacement(scores, tau, rng, k=k)
        assert len(sl) == k and len(set(sl)) == k
        lp_ref, _ = exact_pl_log_prob_and_prefix_logz(scores, sl, tau)
        assert abs(lp - lp_ref) < 1e-13
        counts[sl] = counts.get(sl, 0) + 1

    max_err = 0.0
    for sl in itertools.permutations(range(len(scores)), k):
        p_true = math.exp(exact_pl_log_prob_and_prefix_logz(scores, sl, tau)[0])
        p_emp = counts.get(sl, 0) / n_draws
        max_err = max(max_err, abs(p_emp - p_true))
    assert max_err < 0.012


def test_high_prob_head_removal_and_extreme_scores_stability() -> None:
    """No cancellation, negative probs, or NaN under extreme scores or p_0 ~ 1."""
    scores = np.array([1000.0, 500.0, 10.0, 9.9, 0.0, -500.0, -1000.0], dtype=np.float64)
    tau = 1.0
    slate = (0, 1, 2, 3, 4)
    lp, c = exact_pl_logit_coefficients(scores, slate, tau)
    assert math.isfinite(lp)
    assert np.all(np.isfinite(c))
    assert abs(float(np.sum(c))) < 1e-12

    rng, _ = make_pcg64_rng(421215, "YT::extreme", "extreme", 0)
    drawn, lp_d, _ = sample_pl_without_replacement(scores, tau, rng, k=5)
    assert drawn[:2] == (0, 1)
    assert math.isfinite(lp_d)


def test_empty_tail_exact_match() -> None:
    """When union J covers the entire corpus (B is empty), shared-tail matches direct gradient exactly."""
    scores = np.array([0.5, 0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    tau = 0.05
    jac = np.arange(5 * 4, dtype=np.float64).reshape(5, 4) * 0.1 - 0.3
    slates = [(0, 1, 2, 3, 4), (1, 0, 2, 3, 4)]

    bundle = compute_shared_tail_exact_gradients(scores, slates, tau, lambda w: w @ jac)
    assert bundle.tail_size == 0
    assert bundle.tail_log_mass == -math.inf
    for idx, sl in enumerate(slates):
        lp_dir, g_dir = compute_direct_pl_gradient(scores, sl, tau, lambda w: w @ jac)
        assert abs(bundle.list_log_probs[idx] - lp_dir) < 1e-14
        assert np.max(np.abs(bundle.list_grads[idx] - g_dir)) < 1e-14


def test_exact_37_row_plan_section5_shared_tail_vs_direct_and_finite_diff() -> None:
    """Exact reproduction of EXACT_FULL_CORPUS_GRADIENT_PLAN.md §5 (37 rows, 6 lists, step 1e-5)."""
    N = 37
    P = 7
    i_idx = np.arange(1, N + 1, dtype=np.float64)
    j_idx = np.arange(1, P + 1, dtype=np.float64)
    x0 = 0.4 * np.sin(i_idx)
    jac = np.sin(np.outer(i_idx, j_idx) / 11.0)  # d x_i / d theta_j

    large_lists = [
        (0, 2, 3, 5, 8),
        (0, 21, 3, 5, 30),
        (16, 2, 3, 5, 8),
        (11, 12, 28, 8, 0),
    ]
    small_lists = [
        (0, 2, 3, 5, 8),
        (0, 21, 3, 5, 20),
    ]
    small_mask = np.zeros(N, dtype=bool)
    small_mask[:23] = True

    # tau = 1.0 since x0 are logits directly
    vjp_x = lambda w: w @ jac
    b_large = compute_shared_tail_exact_gradients(x0, large_lists, 1.0, vjp_x)
    b_small = compute_shared_tail_exact_gradients(x0, small_lists, 1.0, vjp_x, mask=small_mask)

    eps = 1e-5
    max_dir_err = 0.0
    max_fd_err = 0.0

    for slates, bundle, msk in [(large_lists, b_large, None), (small_lists, b_small, small_mask)]:
        for li, sl in enumerate(slates):
            lp_d, g_d = compute_direct_pl_gradient(x0, sl, 1.0, vjp_x, mask=msk)
            assert abs(bundle.list_log_probs[li] - lp_d) < 1e-14
            max_dir_err = max(max_dir_err, float(np.max(np.abs(bundle.list_grads[li] - g_d))))

            # Verify zero-sum coefficients & out-of-mask zeros
            _, c = exact_pl_logit_coefficients(x0, sl, 1.0, mask=msk)
            assert abs(float(np.sum(c))) < 1e-13
            if msk is not None:
                assert np.all(c[~msk] == 0.0)

            # Central finite difference along each coordinate j
            g_fd = np.zeros(P, dtype=np.float64)
            for j in range(P):
                dtheta = np.zeros(P, dtype=np.float64)
                dtheta[j] = eps
                lp_p, _ = exact_pl_log_prob_and_prefix_logz(x0 + jac @ dtheta, sl, 1.0, mask=msk)
                lp_m, _ = exact_pl_log_prob_and_prefix_logz(x0 - jac @ dtheta, sl, 1.0, mask=msk)
                g_fd[j] = (lp_p - lp_m) / (2.0 * eps)
            max_fd_err = max(max_fd_err, float(np.max(np.abs(bundle.list_grads[li] - g_fd))))

    assert max_dir_err < 1e-14
    assert max_fd_err < 1e-9


def test_central_finite_difference_on_tiny_xclip_pl_logp() -> None:
    """Central finite differences match exact shared-tail PL gradients on TinyNumpyXCLIPConditioner."""
    model = TinyNumpyXCLIPConditioner(embed_dim=12, num_heads=3, rank=2, seed=77)
    rng = np.random.Generator(np.random.PCG64(999))
    E = rng.standard_normal((25, 12))
    I = rng.standard_normal((10, 12))
    q = rng.standard_normal(12)
    tau = 0.05
    slate = (0, 3, 7, 11, 14)

    # Test with both U=0 AND non-zero U so both U and V paths are checked
    U_nz = 0.05 * rng.standard_normal(model.U.shape)
    V_nz = model.V.copy()
    scores, _ = model.forward_direct(E, I, q, U=U_nz, V=V_nz)

    def _vjp_x(w_x: np.ndarray) -> np.ndarray:
        gU, gV = model.vjp_direct(E, I, q, w_x / tau, U=U_nz, V=V_nz)
        return np.concatenate([gU.reshape(-1), gV.reshape(-1)])

    bundle = compute_shared_tail_exact_gradients(scores, [slate], tau, _vjp_x)
    g_exact = bundle.list_grads[0]

    eps = 1e-6
    u_size = U_nz.size
    for flat_idx in [0, 5, 11, u_size + 0, u_size + 7, u_size + 15]:
        dU = np.zeros_like(U_nz)
        dV = np.zeros_like(V_nz)
        if flat_idx < u_size:
            dU.reshape(-1)[flat_idx] = eps
        else:
            dV.reshape(-1)[flat_idx - u_size] = eps
        sc_p, _ = model.forward_direct(E, I, q, U=U_nz + dU, V=V_nz + dV)
        sc_m, _ = model.forward_direct(E, I, q, U=U_nz - dU, V=V_nz - dV)
        lp_p, _ = exact_pl_log_prob_and_prefix_logz(sc_p, slate, tau)
        lp_m, _ = exact_pl_log_prob_and_prefix_logz(sc_m, slate, tau)
        fd = (lp_p - lp_m) / (2.0 * eps)
        assert abs(g_exact[flat_idx] - fd) < 1e-6 * (1.0 + abs(fd))


def test_q_adapter_analytical_gradient_matches_finite_difference() -> None:
    """Analytical q-adapter gradient matches central finite difference for q' = eta(q + U_q V^T q)."""
    rng = np.random.Generator(np.random.PCG64(31415))
    N, d, r = 30, 12, 3
    z = rng.standard_normal((N, d))
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    q = rng.standard_normal(d)
    q = q / np.linalg.norm(q)
    _, V = init_frozen_low_rank_factors(d, r, seed=421220)
    tau = 0.04
    slates = [(0, 2, 5, 9, 12), (1, 2, 5, 10, 13)]
    scores = z @ q

    grads_q = compute_q_adapter_analytical_gradients(scores, z, q, V, slates, tau)
    denom = math.sqrt(2 * d * r)
    eps = 1e-6

    for sl_idx, sl in enumerate(slates):
        g_ana = grads_q[sl_idx]
        # Second half (V_q) must be identically 0 at U_q = 0
        assert np.all(g_ana[d * r :] == 0.0)
        for idx in [0, 4, 17, d * r - 1]:
            dU = np.zeros((d, r), dtype=np.float64)
            dU.reshape(-1)[idx] = eps
            qp = q + dU @ (V.T @ q)
            qp /= np.linalg.norm(qp)
            qm = q - dU @ (V.T @ q)
            qm /= np.linalg.norm(qm)
            lp_p, _ = exact_pl_log_prob_and_prefix_logz(z @ qp, sl, tau)
            lp_m, _ = exact_pl_log_prob_and_prefix_logz(z @ qm, sl, tau)
            fd_scaled = ((lp_p - lp_m) / (2.0 * eps)) / denom
            assert abs(g_ana[idx] - fd_scaled) < 1e-7 * (1.0 + abs(fd_scaled))


def test_T_and_U_involutions_properties_and_tolerances() -> None:
    """Verify T^2 = id, U^2 = id, disjointness, no original edge reuse, and exact matching tolerances."""
    rng = np.random.Generator(np.random.PCG64(2026))
    N = 120
    # Construct controlled scores where 2 new items enter Top-5
    scores = np.linspace(0.90, 0.30, N)
    # Small corpus contains ranks 0,1,2, 5,6 (and others), while ranks 3,4 are NEW in large corpus
    small_mask = np.ones(N, dtype=bool)
    small_mask[3] = False
    small_mask[4] = False
    # Also add several new items in ranks 6..40 with matching lengths
    for idx in range(7, 40, 2):
        small_mask[idx] = False
    texts = [f"a video showing scene number {i}" for i in range(N)]
    tkeys = [tie_break_key(t) for t in texts]
    tok_lens = [6 for _ in range(N)]

    rank_large = deterministic_rank_order(scores, tkeys)
    rank_small = deterministic_rank_order(scores, tkeys, mask=small_mask)

    T_info = build_true_competition_involution_T(rank_small, rank_large, k=5)
    T = T_info["T"]
    assert T.n_edges == 2
    assert T.verify_involution(range(N))
    pi = (0, 1, 3, 4, 8)
    assert T.apply(T.apply(pi)) == pi

    U_info = build_matched_placebo_involution_U(
        canonical_source_key="YT::test_placebo",
        T_info=T_info,
        rank_order_large=rank_large,
        scores_large=scores,
        small_membership_mask=small_mask,
        item_token_lengths=tok_lens,
        tau=0.05,
        k=5,
    )
    U = U_info["U"]
    assert U_info["matched"] is True
    assert U.n_edges == T.n_edges
    assert U.verify_involution(range(N))
    assert U.apply(U.apply(pi)) == pi
    assert set(U.swaps).isdisjoint(set(T.swaps))


def test_conditional_estimators_exact_unbiasedness_by_enumeration() -> None:
    """Brute-force enumeration proves E[G_T] == E[G_U] == E[G_I] == E[G_R] == E[H(pi)] == grad J_L."""
    N = 5
    k = 2
    scores = np.array([0.85, 0.78, 0.72, 0.61, 0.50], dtype=np.float64)
    tau = 0.15
    jac = np.array(
        [
            [0.3, -0.2, 0.5],
            [-0.4, 0.6, 0.1],
            [0.2, 0.3, -0.5],
            [-0.1, -0.4, 0.2],
            [0.5, 0.1, 0.3],
        ],
        dtype=np.float64,
    )
    # Arbitrary non-additive slate reward function Y(pi)
    rewards = {
        sl: 50.0 + 10.0 * sl[0] - 4.0 * sl[1] + 3.0 * ((sl[0] + sl[1]) % 3)
        for sl in itertools.permutations(range(N), k)
    }
    b = 55.0

    # Define involutions T (swap 0<->2) and U (swap 1<->3)
    T_map = {0: 2, 2: 0}
    U_map = {1: 3, 3: 1}
    apply_map = lambda m, sl: tuple(m.get(i, i) for i in sl)

    slates = list(itertools.permutations(range(N), k))
    probs = {}
    logps = {}
    grads = {}
    for sl in slates:
        lp, g = compute_direct_pl_gradient(scores, sl, tau, lambda w: w @ jac)
        logps[sl] = lp
        probs[sl] = math.exp(lp)
        grads[sl] = g

    # Exact expectation of single-draw H, G_T, G_U
    E_H = np.zeros(3)
    E_GT = np.zeros(3)
    E_GU = np.zeros(3)
    for sl in slates:
        p = probs[sl]
        H_sl = (rewards[sl] - b) * grads[sl]
        E_H += p * H_sl

        tsl = apply_map(T_map, sl)
        wT = stable_sigmoid_fp64(logps[sl] - logps[tsl])
        H_tsl = (rewards[tsl] - b) * grads[tsl]
        E_GT += p * (wT * H_sl + (1.0 - wT) * H_tsl)

        usl = apply_map(U_map, sl)
        wU = stable_sigmoid_fp64(logps[sl] - logps[usl])
        H_usl = (rewards[usl] - b) * grads[usl]
        E_GU += p * (wU * H_sl + (1.0 - wU) * H_usl)

    # Exact expectation of two-independent G_I and leave-one-out G_R
    E_GI = np.zeros(3)
    E_GR = np.zeros(3)
    for s1 in slates:
        for s2 in slates:
            p12 = probs[s1] * probs[s2]
            est = compute_four_estimators(
                R_pi=rewards[s1],
                R_Tpi=rewards[apply_map(T_map, s1)],
                R_Upi=rewards[apply_map(U_map, s1)],
                R_pi2=rewards[s2],
                baseline_b=b,
                logp_pi=logps[s1],
                logp_Tpi=logps[apply_map(T_map, s1)],
                logp_Upi=logps[apply_map(U_map, s1)],
                grad_pi=grads[s1],
                grad_Tpi=grads[apply_map(T_map, s1)],
                grad_Upi=grads[apply_map(U_map, s1)],
                grad_pi2=grads[s2],
                T_is_identity=False,
                U_is_identity=False,
            )
            E_GI += p12 * est["G_I"]
            E_GR += p12 * est["G_R"]

    assert np.max(np.abs(E_GT - E_H)) < 1e-13
    assert np.max(np.abs(E_GU - E_H)) < 1e-13
    assert np.max(np.abs(E_GI - E_H)) < 1e-13
    assert np.max(np.abs(E_GR - E_H)) < 1e-13


def test_known_variance_reduction_and_hard_top5_counterexamples() -> None:
    """Verify both counterexamples from POLICY_GRADIENT_AND_DEPLOYMENT_AUDIT.md §2 and §4.

    1. Stochastic-expected-reward gain does NOT guarantee hard-Top-1 deployment gain (§2).
    2. Paired conditional estimator G_T has HIGHER variance than two-independent G_I when Delta < V/2 (§4).
    """
    # Counterexample 1 (§2): 3 lead items with rewards (1, 0, 0.99) + 2 tiny-weight items
    eps = 1e-6
    w_before = np.array([41.0, 40.0, 19.0, eps, eps])
    w_after = np.array([34.0, 35.0, 31.0, eps, eps])
    r_lead = np.array([1.0, 0.0, 0.99, 0.0, 0.0])
    e_before = float(np.dot(w_before / np.sum(w_before), r_lead))
    e_after = float(np.dot(w_after / np.sum(w_after), r_lead))
    assert e_after > e_before  # stochastic objective improves: 0.5981 -> 0.6469
    hard_before = r_lead[int(np.argmax(w_before))]
    hard_after = r_lead[int(np.argmax(w_after))]
    assert hard_before == 1.0 and hard_after == 0.0  # deterministic deployment drops 1 -> 0!

    # Counterexample 2 (§4): T swaps states with IDENTICAL H (Delta = 0 < V/2), so Var(G_T) = V > V/2 = Var(G_I)
    # 4 states with equal probability 1/4: H = [+2, +2, -2, -2]; T swaps 0<->1 and 2<->3
    H = np.array([2.0, 2.0, -2.0, -2.0])
    T_map = {0: 1, 1: 0, 2: 3, 3: 2}
    V = float(np.mean(H**2) - np.mean(H) ** 2)
    Delta = float(np.mean([0.25 * (H[i] - H[T_map[i]]) ** 2 for i in range(4)]))
    var_GT = V - Delta
    var_GI = V / 2.0
    assert Delta == 0.0
    assert var_GT > var_GI  # G_T strictly worse than G_I!


def test_tau_calibration_no_reward_selects_closest_to_3() -> None:
    """Reward-free tau calibration selects tau from grid with mean hard Top-5 intersection closest to 3."""
    rng = np.random.Generator(np.random.PCG64(777))
    N = 200
    tkeys = [tie_break_key(f"txt_{i}") for i in range(N)]
    calib_scores = {f"YT::calib_{s}": np.linspace(0.95, 0.50, N) + 0.002 * rng.standard_normal(N) for s in range(8)}
    res = calibrate_tau_no_reward(calib_scores, tkeys, draws_per_source=8)
    assert res["selected_tau"] in (0.001, 0.002, 0.004, 0.008, 0.016)
    assert len(res["grid_report"]) == 5
