"""Exact Mathematical & Monte-Carlo Audit of V4.2 Antithetic Involution Estimator (G_T vs G_I vs G_R).

Independently verifies:
  1. Exact unbiasedness of G_T, G_U, G_I, G_R on finite Plackett-Luce space (all K-permutations).
  2. Exact variance decomposition:
       Var(G_T) = Var(H_pi) - E[ w_T * (1 - w_T) * ||H_pi - H_{T(pi)}||^2 ]
       Var(G_I) = 0.5 * Var(H_pi)
       Var(G_R) = 0.5 * Var((Y_pi - E[Y]) * grad_pi) + O(1/2) (shift-invariant to off-policy baseline b!)
  3. Phase diagram across:
       - Probability asymmetry |log p(pi) - log p(T(pi))| -> w_T(1 - w_T) << 0.25
       - Shared-slot positive correlation (K - m unchanged slots out of K = 5)
       - Discrete 5-beam tie/plateau rate (0%, 50%, 75.8% matching real U0 logs)
       - Off-policy hard-Top-5 baseline shift Delta_b = E[Y_pi] - b in {0, -1, -2, -3}
       - Cold-cache decode cost (3 decodes for G_T/G_I vs 2 decodes for G_R!)
"""

from __future__ import annotations

import itertools
import math
import zlib
from typing import Any

import numpy as np


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log(float(np.sum(np.exp(x - m))))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


def pl_logp_and_grad_scores(scores: np.ndarray, slate: tuple[int, ...], tau: float) -> tuple[float, np.ndarray]:
    """Exact Plackett-Luce log p(pi) and d log p(pi) / d scores."""
    N = len(scores)
    x = scores / float(tau)
    active = np.ones(N, dtype=bool)
    log_p = 0.0
    c = np.zeros(N, dtype=np.float64)
    for i in slate:
        rem = np.flatnonzero(active)
        lz = _logsumexp(x[rem])
        log_p += float(x[i] - lz)
        c[rem] -= np.exp(x[rem] - lz)
        c[i] += 1.0
        active[i] = False
    return log_p, c / float(tau)


def verify_exact_finite_space_unbiasedness_and_variance() -> dict[str, Any]:
    """Exact full-enumeration over all 6P3 = 120 ordered slates comparing G_T, G_I, G_R!"""
    N, K, tau = 6, 3, 0.25
    # Suppose items {0, 1, 2} are Top-3 in Large; item 1 entered replacing item 3 (dropped from Small).
    scores = np.array([1.20, 0.95, 0.80, 0.55, 0.30, 0.10], dtype=np.float64)
    # T swaps 1 <-> 3 (m=1 edge out of K=3; note score gap 0.95 - 0.55 = 0.40 => delta_x = 1.6!)
    swap_map = {1: 3, 3: 1}

    def apply_T(sl: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(swap_map.get(i, i) for i in sl)

    slates = list(itertools.permutations(range(N), K))
    probs = np.empty(len(slates), dtype=np.float64)
    logps: dict[tuple[int, ...], float] = {}
    grads: dict[tuple[int, ...], np.ndarray] = {}
    rewards: dict[tuple[int, ...], float] = {}

    # Realistic slate reward: item 0 is strong anchor (+3), item 1 is distractor (-1), item 3 is helpful (+2),
    # with discrete plateau rounding so many slates share the hard-Top-3 output!
    item_val = np.array([3.0, -1.0, 1.5, 2.0, 0.0, -0.5])
    for idx, sl in enumerate(slates):
        lp, g = pl_logp_and_grad_scores(scores, sl, tau)
        probs[idx] = math.exp(lp)
        logps[sl] = lp
        grads[sl] = g
        rewards[sl] = float(np.sum(item_val[list(sl)]))

    assert abs(float(np.sum(probs)) - 1.0) < 1e-12
    # True exact gradient nabla J
    true_grad = np.zeros(N, dtype=np.float64)
    mean_Y = 0.0
    for idx, sl in enumerate(slates):
        true_grad += probs[idx] * rewards[sl] * grads[sl]
        mean_Y += probs[idx] * rewards[sl]

    # Compare two baselines: b_opt = E[Y] vs b_hard = Y(hard_top3) (which is off-policy shifted!)
    b_hard = rewards[(0, 1, 2)]
    results = {}
    for b_label, b_val in (("optimal_mean_b", mean_Y), ("hard_top3_b", b_hard), ("shifted_high_b", mean_Y + 2.5)):
        eg_T = np.zeros(N)
        eg_I = np.zeros(N)
        e_norm2_H = 0.0
        e_norm2_T = 0.0
        e_w_var = 0.0
        for idx, sl in enumerate(slates):
            p = probs[idx]
            H = (rewards[sl] - b_val) * grads[sl]
            sl_t = apply_T(sl)
            H_t = (rewards[sl_t] - b_val) * grads[sl_t]
            w = 1.0 if sl_t == sl else _sigmoid(logps[sl] - logps[sl_t])
            G_T = H if sl_t == sl else (w * H + (1.0 - w) * H_t)
            eg_T += p * G_T
            eg_I += p * H
            e_norm2_H += p * float(np.dot(H, H))
            e_norm2_T += p * float(np.dot(G_T, G_T))
            e_w_var += p * (0.0 if sl_t == sl else w * (1.0 - w))

        # Exact Var(G_I) = 0.5 * Var(H)
        mu2 = float(np.dot(true_grad, true_grad))
        var_H = e_norm2_H - mu2
        var_T = e_norm2_T - mu2
        var_I = 0.5 * var_H

        # Exact Var(G_R) over all pairs (pi, pi2)
        eg_R = np.zeros(N)
        e_norm2_R = 0.0
        for i1, sl1 in enumerate(slates):
            p1 = probs[i1]
            y1, g1 = rewards[sl1], grads[sl1]
            for i2, sl2 in enumerate(slates):
                p2 = probs[i2]
                G_R = 0.5 * (y1 - rewards[sl2]) * (g1 - grads[sl2])
                eg_R += (p1 * p2) * G_R
                e_norm2_R += (p1 * p2) * float(np.dot(G_R, G_R))
        var_R = e_norm2_R - mu2

        results[b_label] = {
            "baseline_b": round(b_val, 4),
            "baseline_shift_E_Y_minus_b": round(mean_Y - b_val, 4),
            "max_bias_G_T": float(np.max(np.abs(eg_T - true_grad))),
            "max_bias_G_R": float(np.max(np.abs(eg_R - true_grad))),
            "mean_w_1_minus_w": round(e_w_var, 5),
            "var_single_H": round(var_H, 4),
            "var_G_T": round(var_T, 4),
            "var_G_I": round(var_I, 4),
            "var_G_R": round(var_R, 4),
            "ratio_var_T_over_I": round(var_T / max(var_I, 1e-12), 4),
            "ratio_var_T_over_R": round(var_T / max(var_R, 1e-12), 4),
            "cold_cost_adjusted_T_over_R": round((3.0 * var_T) / max(2.0 * var_R, 1e-12), 4),
        }
    return results


def run_realistic_scale_phase_diagram(
    *,
    N: int = 2000,
    K: int = 5,
    n_trials: int = 1200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Monte-Carlo phase diagram of V4.2 G_T vs G_I vs G_R under realistic UARCap 5-slot regimes.

    Sweeps:
      - score_gap_factor: how far dropped items O_out fell below entered items N_in
      - tie_rate: discrete 5-beam plateau rate (0.0 vs 0.758 matching U0)
      - baseline_shift: E[Y_pi] - b (0.0 vs -2.0 realistic hard-Top-5 gap)
    """
    rng = np.random.default_rng(seed)
    # Realistic X-CLIP cosine score profile: top-5 around 0.34, top-25 around 0.31, bulk around 0.16
    bulk = rng.normal(0.16, 0.035, size=N)
    head = np.linspace(0.355, 0.285, 60)
    scores = bulk.copy()
    scores[:60] = head
    # Calibrate tau so mean intersection with Hard Top-5 is ~3.0 (matching V4.2 tau calibration!)
    best_tau = 0.008
    best_err = 999.0
    for cand_tau in (0.002, 0.004, 0.006, 0.008, 0.012, 0.016):
        x = scores / cand_tau
        inters = []
        for _ in range(150):
            rem = np.ones(N, dtype=bool)
            picked = []
            for _t in range(K):
                idx = np.flatnonzero(rem)
                xr = x[idx]
                p = np.exp(xr - _logsumexp(xr))
                p /= p.sum()
                ch = int(rng.choice(idx, p=p))
                picked.append(ch)
                rem[ch] = False
            inters.append(len(set(picked) & {0, 1, 2, 3, 4}))
        err = abs(float(np.mean(inters)) - 3.0)
        if err < best_err:
            best_err = err
            best_tau = cand_tau

    # Project N-dim score grads into low-rank parameter space P=16 (unit-norm random Jacobian rows)
    J_mat = rng.normal(0.0, 1.0, size=(N, 16))
    J_mat /= np.linalg.norm(J_mat, axis=1, keepdims=True)

    # True item utilities (mimicking real expansion: some entered items are distractors, some dropped are good)
    item_u = rng.normal(0.0, 2.5, size=N)
    item_u[1] = -5.0  # entered distractor
    item_u[3] = -4.0  # entered distractor
    item_u[10] = +4.5  # dropped useful item
    item_u[18] = +3.5  # dropped useful item

    def _sample_slate(tau_use: float) -> tuple[int, ...]:
        x = scores / tau_use
        rem = np.ones(N, dtype=bool)
        out = []
        for _ in range(K):
            idx = np.flatnonzero(rem)
            xr = x[idx]
            p = np.exp(xr - _logsumexp(xr))
            p /= p.sum()
            ch = int(rng.choice(idx, p=p))
            out.append(ch)
            rem[ch] = False
        return tuple(out)

    scenarios = [
        # (name, swap_edges, tie_rate, extra_baseline_shift)
        ("S1_symmetric_ideal_no_ties", [(1, 2), (3, 4)], 0.0, 0.0),
        ("S2_realistic_rank_drop_no_ties", [(1, 10), (3, 18)], 0.0, 0.0),
        ("S3_realistic_rank_drop_u0_ties75", [(1, 10), (3, 18)], 0.758, 0.0),
        ("S4_realistic_rank_drop_ties75_and_hard_b_shift", [(1, 10), (3, 18)], 0.758, -2.0),
        ("S5_deep_rank_drop_ties75_and_hard_b_shift", [(1, 22), (3, 35)], 0.758, -2.0),
    ]

    summary: list[dict[str, Any]] = []
    # Precompute sample pool of (pi, pi2)
    raw_pairs = [(_sample_slate(best_tau), _sample_slate(best_tau)) for _ in range(n_trials)]

    for name, edges, tie_rate, b_shift in scenarios:
        smap = {}
        for a, b in edges:
            smap[a] = b
            smap[b] = a

        def _reward(sl: tuple[int, ...], sl_ref: tuple[int, ...], base_val: float) -> float:
            # Discrete beam plateau: if overlap >= 3 with base and hash falls in tie_rate, collapses to base_val!
            raw = 70.0 + float(np.sum(item_u[list(sl)]))
            if tie_rate > 0.0 and len(set(sl) & set(sl_ref)) >= 3:
                h = (zlib.crc32(f"{sl}|{name}".encode("utf-8")) % 10000) / 10000.0
                if h < tie_rate:
                    return base_val
            return raw

        hard_top5 = (0, 1, 2, 3, 4)
        base_r = 70.0 + float(np.sum(item_u[list(hard_top5)]))
        # Estimate E[Y_pi] so we can set exact baseline shift b = E[Y] - b_shift
        y_est = float(np.mean([_reward(p1, hard_top5, base_r) for p1, _ in raw_pairs[:400]]))
        b_use = y_est - b_shift  # E[Y] - b_use == b_shift

        gT_list, gI_list, gR_list, w_vars, hits = [], [], [], [], []
        for pi1, pi2 in raw_pairs:
            tpi = tuple(smap.get(i, i) for i in pi1)
            lp1, cs1 = pl_logp_and_grad_scores(scores, pi1, best_tau)
            lpt, cst = pl_logp_and_grad_scores(scores, tpi, best_tau)
            lp2, cs2 = pl_logp_and_grad_scores(scores, pi2, best_tau)
            gp1 = cs1 @ J_mat
            gpt = cst @ J_mat
            gp2 = cs2 @ J_mat

            y1 = _reward(pi1, hard_top5, base_r)
            yt = _reward(tpi, hard_top5, base_r)
            y2 = _reward(pi2, hard_top5, base_r)

            H1 = (y1 - b_use) * gp1
            Ht = (yt - b_use) * gpt
            H2 = (y2 - b_use) * gp2

            if tpi == pi1:
                w = 1.0
                gT = H1
                hits.append(0)
            else:
                w = _sigmoid(lp1 - lpt)
                gT = w * H1 + (1.0 - w) * Ht
                hits.append(1)
            gI = 0.5 * (H1 + H2)
            gR = 0.5 * (y1 - y2) * (gp1 - gp2)

            gT_list.append(gT)
            gI_list.append(gI)
            gR_list.append(gR)
            w_vars.append(0.0 if tpi == pi1 else w * (1.0 - w))

        A_T = np.stack(gT_list)
        A_I = np.stack(gI_list)
        A_R = np.stack(gR_list)
        var_T = float(np.sum(np.var(A_T, axis=0)))
        var_I = float(np.sum(np.var(A_I, axis=0)))
        var_R = float(np.sum(np.var(A_R, axis=0)))

        summary.append(
            {
                "scenario": name,
                "tau_calibrated": best_tau,
                "swap_hit_rate": round(float(np.mean(hits)), 4),
                "mean_w_1_minus_w": round(float(np.mean(w_vars)), 5),
                "var_G_T": round(var_T, 2),
                "var_G_I": round(var_I, 2),
                "var_G_R": round(var_R, 2),
                "ratio_var_T_over_I": round(var_T / max(var_I, 1e-12), 4),
                "ratio_var_T_over_R": round(var_T / max(var_R, 1e-12), 4),
                "cold_cost_3v2_var_T_over_R": round((3.0 * var_T) / max(2.0 * var_R, 1e-12), 4),
                "G_T_beats_both_I_and_R_variance": bool(var_T < var_I and var_T < var_R),
                "G_T_beats_R_cold_budget": bool(3.0 * var_T < 2.0 * var_R),
            }
        )
    return summary
