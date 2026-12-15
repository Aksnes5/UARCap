"""Stage 3: Exact Full-Corpus Plackett-Luce Gradients, Shared-Tail VJP, T/U Involutions, and q Control.

Strictly implements `EXACT_FULL_CORPUS_GRADIENT_PLAN.md`, `POLICY_GRADIENT_AND_DEPLOYMENT_AUDIT.md`,
and `FROZEN_PILOT_DECISION.json`:
- Full compliant deduplicated corpus denominator (NO Top-256 truncation, NO chunked softmax approximations).
- FP64 stable logsumexp prefix normalization (immune to extreme scores & high-probability head removal).
- Deterministic UTF-8 SHA256 tie-breaking on deduplicated caption text.
- Shared-tail + union-`J` exact VJP over `{pi, T(pi), U(pi), pi_2}` (`|J| <= 20`) without materializing
  million-row parameter Jacobians.
- Exact `T` involution (real 100K->500K Top-5 entered/dropped swaps) and matched placebo `U` involution
  (same-endpoint derangements + 2048 random candidates under frozen eligibility tolerances).
- All 4 unbiased estimators (`G_T`, `G_U`, `G_I`, `G_R`) in standardized `1/sqrt(8192)` coordinates.
- Analytical `q`-adapter control reusing the exact same 4 lists, probabilities, and rewards (0 extra decodes).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .atomic_io import make_pcg64_rng, sha256_json, tie_break_key
from .protocol import (
    PLACEBO_HIGH_RANK_DIFF_MAX,
    PLACEBO_LOW_RANK_RATIO_MAX,
    PLACEBO_LOW_RANK_RATIO_MIN,
    PLACEBO_NUM_RANDOM_CANDIDATES,
    PLACEBO_TOKEN_LEN_DIFF_MAX,
    PLACEBO_TOP_CANDIDATES_PICK,
    SEED_PI,
    SEED_PI2,
    SEED_PLACEBO_CANDIDATES,
    SEED_PLACEBO_PICK,
    SLATE_K,
    TAU_CALIBRATION_DRAWS,
    TAU_GRID,
    TAU_TARGET_HARD_TOP5_INTERSECTION,
    TOP_RERANK_POOL,
)


def logsumexp_fp64(vals: np.ndarray) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return -math.inf
    m = float(np.max(arr))
    if not math.isfinite(m):
        return m
    return float(m + math.log(float(np.sum(np.exp(arr - m)))))


def logaddexp_fp64(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    hi = max(a, b)
    lo = min(a, b)
    return float(hi + math.log1p(math.exp(lo - hi)))


def stable_sigmoid_fp64(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def deterministic_rank_order(
    scores: np.ndarray,
    tie_keys: Sequence[str],
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return row indices sorted by descending FP64 score, breaking ties by ascending UTF-8 SHA256."""
    sc = np.asarray(scores, dtype=np.float64)
    if sc.ndim != 1 or len(tie_keys) != sc.shape[0]:
        raise ValueError("scores and tie_keys length mismatch")
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite score encountered in deterministic_rank_order")
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        active = np.flatnonzero(m)
    else:
        active = np.arange(sc.shape[0], dtype=np.int64)
    ordered = sorted(active.tolist(), key=lambda i: (-float(sc[i]), str(tie_keys[i])))
    return np.asarray(ordered, dtype=np.int64)


# ---------------------------------------------------------------------------
# Exact Full-Corpus Plackett-Luce Probability, Coefficients & Sampling
# ---------------------------------------------------------------------------

def exact_pl_log_prob_and_prefix_logz(
    scores: np.ndarray,
    slate: Sequence[int],
    tau: float,
    *,
    mask: np.ndarray | None = None,
) -> tuple[float, list[float]]:
    """Compute exact full-corpus `log p(pi)` and `[log Z_0, ..., log Z_{K-1}]` in FP64.

    Never truncates denominator and never subtracts large exponentials in float.
    """
    if tau <= 0.0 or not math.isfinite(tau):
        raise ValueError(f"tau must be positive finite, got {tau}")
    sc = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite scores in exact_pl_log_prob_and_prefix_logz")
    N = sc.shape[0]
    active = np.ones(N, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).copy()
    x = sc / float(tau)

    seen: set[int] = set()
    log_p = 0.0
    log_zs: list[float] = []
    for idx in slate:
        i = int(idx)
        if i < 0 or i >= N or not active[i]:
            raise ValueError(f"Invalid or out-of-corpus item {i} in slate {list(slate)}")
        if i in seen:
            raise ValueError(f"Duplicate item {i} in without-replacement slate {list(slate)}")
        lz = logsumexp_fp64(x[active])
        log_zs.append(lz)
        log_p += float(x[i] - lz)
        active[i] = False
        seen.add(i)
    return float(log_p), log_zs


def exact_pl_logit_coefficients(
    scores: np.ndarray,
    slate: Sequence[int],
    tau: float,
    *,
    mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Return `(log p(pi), c_pi)` where `c_{pi, i} = d log p(pi) / d x_i` over the full corpus.

    Satisfies `sum_i c_{pi, i} = 0` (to FP64 machine precision) and `c_{pi, i} = 0` outside `mask`.
    Note: `d log p(pi) / d s_i = c_{pi, i} / tau`.
    """
    sc = np.asarray(scores, dtype=np.float64)
    N = sc.shape[0]
    active = np.ones(N, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).copy()
    x = sc / float(tau)
    log_p, log_zs = exact_pl_log_prob_and_prefix_logz(sc, slate, tau, mask=active)

    c = np.zeros(N, dtype=np.float64)
    rem = active.copy()
    for t, idx in enumerate(slate):
        i = int(idx)
        lz = log_zs[t]
        c[rem] -= np.exp(x[rem] - lz)
        c[i] += 1.0
        rem[i] = False
    return log_p, c


def sample_pl_without_replacement(
    scores: np.ndarray,
    tau: float,
    rng: np.random.Generator,
    *,
    k: int = SLATE_K,
    mask: np.ndarray | None = None,
) -> tuple[tuple[int, ...], float, list[float]]:
    """Exact ordered without-replacement sampling from full-corpus Plackett-Luce in FP64.

    Uses sequential FP64 logsumexp-stabilized categorical draws so extreme scores (e.g.
    `x_0 = 1000, x_1 = 0`) and high-probability head removals never overflow or underflow.
    """
    if tau <= 0.0 or not math.isfinite(tau):
        raise ValueError(f"tau must be positive finite, got {tau}")
    sc = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite scores in sample_pl_without_replacement")
    N = sc.shape[0]
    active = np.ones(N, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).copy()
    n_avail = int(np.sum(active))
    if n_avail < k:
        raise ValueError(f"Corpus has only {n_avail} active rows, need k={k}")
    x = sc / float(tau)

    chosen: list[int] = []
    uniforms: list[float] = []
    log_p = 0.0
    for _ in range(k):
        avail_idx = np.flatnonzero(active)
        x_rem = x[avail_idx]
        lz = logsumexp_fp64(x_rem)
        probs = np.exp(x_rem - lz)
        # Re-normalize tiny FP64 rounding residual strictly within positive probabilities
        probs_sum = float(np.sum(probs))
        probs = probs / probs_sum
        u = float(rng.random())
        uniforms.append(u)
        cdf = np.cumsum(probs)
        pos = int(np.searchsorted(cdf, u, side="right"))
        if pos >= avail_idx.size:
            pos = avail_idx.size - 1
        pick = int(avail_idx[pos])
        chosen.append(pick)
        log_p += float(x[pick] - lz)
        active[pick] = False
    return tuple(chosen), float(log_p), uniforms


def calibrate_tau_no_reward(
    calib_scores_by_source: Mapping[str, np.ndarray],
    tie_keys: Sequence[str],
    *,
    tau_grid: Sequence[float] = TAU_GRID,
    draws_per_source: int = TAU_CALIBRATION_DRAWS,
    target_intersection: float = TAU_TARGET_HARD_TOP5_INTERSECTION,
    k: int = SLATE_K,
) -> dict[str, Any]:
    """Frozen reward-free tau calibration per `FROZEN_PILOT_DECISION.json` `shared.calibration`.

    Draws `16` lists per calibration source for each `tau` in `{0.001, 0.002, 0.004, 0.008, 0.016}`
    with NO caption generation, picks `tau` whose mean hard-Top-5 set intersection is closest to 3
    (tie-breaking toward smaller `tau`).
    """
    src_keys = sorted(calib_scores_by_source.keys())
    hard_top5 = {
        s: set(deterministic_rank_order(calib_scores_by_source[s], tie_keys)[:k].tolist())
        for s in src_keys
    }
    grid_report: list[dict[str, Any]] = []
    for tau in sorted(float(t) for t in tau_grid):
        intersections: list[int] = []
        for s in src_keys:
            sc = calib_scores_by_source[s]
            rng, _ = make_pcg64_rng(SEED_PI, s, f"tau_calib_{tau}", 0)
            for _ in range(draws_per_source):
                slate, _, _ = sample_pl_without_replacement(sc, tau, rng, k=k)
                intersections.append(len(set(slate) & hard_top5[s]))
        mean_inter = float(np.mean(intersections)) if intersections else 0.0
        grid_report.append(
            {
                "tau": tau,
                "mean_hard_top5_intersection": mean_inter,
                "abs_diff_from_target": abs(mean_inter - float(target_intersection)),
                "n_draws": len(intersections),
            }
        )
    best = min(grid_report, key=lambda r: (r["abs_diff_from_target"], r["tau"]))
    return {
        "selected_tau": float(best["tau"]),
        "target_intersection": float(target_intersection),
        "n_calibration_sources": len(src_keys),
        "draws_per_source": int(draws_per_source),
        "grid_report": grid_report,
    }


# ---------------------------------------------------------------------------
# Shared-Tail + Union-J Exact VJP (EXACT_FULL_CORPUS_GRADIENT_PLAN.md §2)
# ---------------------------------------------------------------------------

@dataclass
class SharedTailGradientBundle:
    union_J: list[int]
    tail_size: int
    tail_log_mass: float  # m_B + log(Z_B), or -inf if B is empty
    tail_grad_x: np.ndarray  # g_B (derivative w.r.t. x = s/tau)
    j_grads_x: dict[int, np.ndarray]  # i -> g_i = d x_i / d theta
    list_log_probs: list[float]
    list_grads: list[np.ndarray]  # exact d log p(pi_l) / d theta for each list l


def compute_shared_tail_exact_gradients(
    scores: np.ndarray,
    slates: Sequence[Sequence[int]],
    tau: float,
    vjp_x_fn: Callable[[np.ndarray], np.ndarray],
    *,
    mask: np.ndarray | None = None,
) -> SharedTailGradientBundle:
    """Exact full-corpus `grad log p(pi_l)` for `L` slates using 1 tail VJP + `|J|` single-row VJPs.

    Args:
      scores: Full-corpus FP64 score vector `s` (`[N]`).
      slates: Sequence of `L` ordered without-replacement slates (e.g. `[pi, T_pi, U_pi, pi_2]`).
      tau: Positive temperature; `x_i = s_i / tau`.
      vjp_x_fn: Function taking FP64 row-weight vector `w` (`[N]`) and returning exact
        `sum_i w[i] * d x_i / d theta` (equivalently `vjp_s_fn(w / tau)`).
      mask: Optional boolean corpus membership mask (`[N]`).

    Exact identity (EXACT_FULL_CORPUS_GRADIENT_PLAN.md §2):
      - `J = union_l pi_l` (`|J| <= L*K`), `B = D \\ J`.
      - If `B` non-empty: `log_Z_B_abs = logsumexp(x[B])`, `p_B[i] = exp(x_i - log_Z_B_abs)` for `i in B`,
        `g_B = vjp_x_fn(p_B)`.
      - For each `i in J`: `g_i = vjp_x_fn(e_i)`.
      - For each slate `l` and step `t`:
        `log Z_{l,t} = logsumexp([log_Z_B_abs (if B non-empty)] + [x_i for i in J cap M_{l,t}])`
        `grad log Z_{l,t} = alpha_B * g_B + sum_{i in J cap M_{l,t}} exp(x_i - log Z_{l,t}) * g_i`
      - `grad log p(pi_l) = sum_t (g_{pi_{l,t}} - grad log Z_{l,t})`.
    """
    if tau <= 0.0 or not math.isfinite(tau):
        raise ValueError(f"tau must be positive finite, got {tau}")
    sc = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite scores in compute_shared_tail_exact_gradients")
    N = sc.shape[0]
    active = np.ones(N, dtype=bool) if mask is None else np.asarray(mask, dtype=bool).copy()
    x = sc / float(tau)

    union_set: set[int] = set()
    for sl in slates:
        if len(set(int(i) for i in sl)) != len(sl):
            raise ValueError(f"Duplicate item in slate {list(sl)}")
        for i in sl:
            ii = int(i)
            if ii < 0 or ii >= N or not active[ii]:
                raise ValueError(f"Out-of-corpus item {ii} in slate {list(sl)}")
            union_set.add(ii)
    union_J = sorted(union_set)

    # 1. Single-row gradients for i in J (<= 20 calls for 4 slates of K=5)
    j_grads_x: dict[int, np.ndarray] = {}
    sample_grad: np.ndarray | None = None
    for i in union_J:
        e_i = np.zeros(N, dtype=np.float64)
        e_i[i] = 1.0
        gi = np.asarray(vjp_x_fn(e_i), dtype=np.float64)
        j_grads_x[i] = gi
        if sample_grad is None:
            sample_grad = gi

    # 2. Shared tail B = D \ J (at most ONE full-corpus VJP!)
    tail_mask = active.copy()
    if union_J:
        tail_mask[union_J] = False
    tail_idx = np.flatnonzero(tail_mask)
    tail_size = int(tail_idx.size)

    if tail_size > 0:
        tail_log_mass = logsumexp_fp64(x[tail_idx])
        p_B = np.zeros(N, dtype=np.float64)
        p_B[tail_idx] = np.exp(x[tail_idx] - tail_log_mass)
        tail_grad_x = np.asarray(vjp_x_fn(p_B), dtype=np.float64)
        if sample_grad is None:
            sample_grad = tail_grad_x
    else:
        tail_log_mass = -math.inf
        if sample_grad is None:
            tail_grad_x = np.asarray(vjp_x_fn(np.zeros(N, dtype=np.float64)), dtype=np.float64)
        else:
            tail_grad_x = np.zeros_like(sample_grad, dtype=np.float64)

    # 3. Exact per-list log p(pi_l) and exact grad log p(pi_l)
    list_log_probs: list[float] = []
    list_grads: list[np.ndarray] = []

    for sl in slates:
        rem_J = set(union_J)
        log_p = 0.0
        g_list = np.zeros_like(tail_grad_x, dtype=np.float64)
        for idx in sl:
            i = int(idx)
            # Compute exact log Z_{l, t} from tail_log_mass + remaining J items
            rem_J_sorted = sorted(rem_J)
            terms = [x[j] for j in rem_J_sorted]
            if tail_size > 0:
                terms.append(tail_log_mass)
            lz = logsumexp_fp64(np.asarray(terms, dtype=np.float64))

            log_p += float(x[i] - lz)
            grad_lz = np.zeros_like(tail_grad_x, dtype=np.float64)
            if tail_size > 0:
                alpha_B = math.exp(tail_log_mass - lz)
                grad_lz += alpha_B * tail_grad_x
            for j in rem_J_sorted:
                grad_lz += math.exp(x[j] - lz) * j_grads_x[j]

            g_list += j_grads_x[i] - grad_lz
            rem_J.remove(i)

        list_log_probs.append(float(log_p))
        list_grads.append(g_list)

    return SharedTailGradientBundle(
        union_J=union_J,
        tail_size=tail_size,
        tail_log_mass=float(tail_log_mass),
        tail_grad_x=tail_grad_x,
        j_grads_x=j_grads_x,
        list_log_probs=list_log_probs,
        list_grads=list_grads,
    )


def compute_direct_pl_gradient(
    scores: np.ndarray,
    slate: Sequence[int],
    tau: float,
    vjp_x_fn: Callable[[np.ndarray], np.ndarray],
    *,
    mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Reference direct VJP `sum_i c_{pi, i} * d x_i / d theta` for exact verification."""
    log_p, c = exact_pl_logit_coefficients(scores, slate, tau, mask=mask)
    grad = np.asarray(vjp_x_fn(c), dtype=np.float64)
    return log_p, grad


# ---------------------------------------------------------------------------
# Analytical q-Adapter Control (EXACT_FULL_CORPUS_GRADIENT_PLAN.md §3)
# ---------------------------------------------------------------------------

def compute_q_adapter_analytical_gradients(
    scores: np.ndarray,
    z_matrix: np.ndarray,
    q_unit: np.ndarray,
    V_factor: np.ndarray,
    slates: Sequence[Sequence[int]],
    tau: float,
    *,
    mask: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Exact analytical standardized `q`-adapter gradient at `U_q = 0` reusing the same lists/scores.

    For `q' = eta(q + U_q V^T q)` with `||q|| = 1`:
      `d log p(pi) / d U_q = [(1/tau) (I - q q^T) (sum_i c_{pi, i} z_i)] (V^T q)^T`
      `d log p(pi) / d V_q = 0` at `U_q = 0`.
    Uses shared-tail `z_B = sum_{i in B} p_{B, i} z_i` so it requires ZERO extra decodes
    and only ONE pass over `z_matrix`. Returns standardized flattened `[U_q, V_q] / sqrt(2*d*r)`.
    """
    q_u = np.asarray(q_unit, dtype=np.float64)
    q_u = q_u / np.linalg.norm(q_u)
    V_f = np.asarray(V_factor, dtype=np.float64)
    d, r = V_f.shape
    z_arr = np.asarray(z_matrix, dtype=np.float64)
    vtq = V_f.T @ q_u  # [r]

    def _vjp_x_z(w: np.ndarray) -> np.ndarray:
        return (w @ z_arr) / float(tau)

    bundle = compute_shared_tail_exact_gradients(scores, slates, tau, _vjp_x_z, mask=mask)
    denom = float(2 * d * r) ** 0.5
    out: list[np.ndarray] = []
    for g_z in bundle.list_grads:
        # Tangent projection onto unit sphere at q_u
        tang = g_z - float(np.dot(q_u, g_z)) * q_u  # [d]
        grad_Uq = np.outer(tang, vtq)  # [d, r]
        grad_Vq = np.zeros((d, r), dtype=np.float64)
        flat = np.concatenate([grad_Uq.reshape(-1), grad_Vq.reshape(-1)], axis=0) / denom
        out.append(flat)
    return out


# ---------------------------------------------------------------------------
# True Swap Involution T & Matched Placebo Involution U
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SwapInvolution:
    swaps: tuple[tuple[int, int], ...]  # undirected pairs (a, b) with a != b
    mapping: dict[int, int]
    is_identity: bool
    n_edges: int
    match_type: str  # "true_competition" | "identity_no_competition" | "same_endpoint_derangement" | "replaced_endpoint" | "unmatched_identity"
    canonical_key: str

    def apply(self, slate: Sequence[int]) -> tuple[int, ...]:
        out = tuple(self.mapping.get(int(i), int(i)) for i in slate)
        if len(set(out)) != len(out):
            raise RuntimeError(f"INTEGRITY_HOLD: Involution produced duplicate items: {slate} -> {out}")
        return out

    def verify_involution(self, universe: Sequence[int] | None = None) -> bool:
        keys = set(self.mapping.keys()) | set(self.mapping.values())
        if universe is not None:
            keys |= set(int(u) for u in universe)
        for k in keys:
            if self.mapping.get(self.mapping.get(k, k), self.mapping.get(k, k)) != k:
                return False
        return True


def _make_involution(pairs: Sequence[tuple[int, int]], match_type: str) -> SwapInvolution:
    mapping: dict[int, int] = {}
    norm_pairs: list[tuple[int, int]] = []
    for a, b in pairs:
        ia, ib = int(a), int(b)
        if ia == ib:
            continue
        if ia in mapping or ib in mapping:
            raise ValueError(f"Duplicate endpoint in involution pairs: {pairs}")
        mapping[ia] = ib
        mapping[ib] = ia
        norm_pairs.append((min(ia, ib), max(ia, ib)))
    norm_pairs.sort()
    ck = sha256_json(norm_pairs)
    inv = SwapInvolution(
        swaps=tuple(norm_pairs),
        mapping=mapping,
        is_identity=(len(norm_pairs) == 0),
        n_edges=len(norm_pairs),
        match_type=match_type,
        canonical_key=ck,
    )
    if not inv.verify_involution():
        raise RuntimeError("INTEGRITY_HOLD: constructed non-involution!")
    return inv


def build_true_competition_involution_T(
    rank_order_small: Sequence[int],
    rank_order_large: Sequence[int],
    *,
    k: int = SLATE_K,
) -> dict[str, Any]:
    """Construct exact frozen real competition involution `T` (`T^2 = id`) per `FROZEN_PILOT_DECISION.json`.

    - `H_S = rank_order_small[:k]`, `H_L = rank_order_large[:k]`.
    - `N_in = H_L \\ H_S`, `O_out = H_S \\ H_L`, both sorted by ascending rank in Large corpus `L`.
    - Pair `N_in[j] <-> O_out[j]`. If `m == 0`, `T = id`.
    """
    H_S = [int(i) for i in rank_order_small[:k]]
    H_L = [int(i) for i in rank_order_large[:k]]
    large_rank_map = {int(row_id): r + 1 for r, row_id in enumerate(rank_order_large)}

    set_S = set(H_S)
    set_L = set(H_L)
    N_in = sorted([i for i in H_L if i not in set_S], key=lambda i: large_rank_map[i])
    O_out = sorted([i for i in H_S if i not in set_L], key=lambda i: large_rank_map[i])
    if len(N_in) != len(O_out):
        raise RuntimeError(f"INTEGRITY_HOLD: |N_in|={len(N_in)} != |O_out|={len(O_out)}")

    pairs = [(N_in[j], O_out[j]) for j in range(len(N_in))]
    mtype = "true_competition" if pairs else "identity_no_competition"
    T = _make_involution(pairs, mtype)
    return {
        "T": T,
        "H_S": H_S,
        "H_L": H_L,
        "N_in": N_in,
        "O_out": O_out,
        "m_edges": len(pairs),
    }


def _enumerate_same_endpoint_derangements(
    N_in: Sequence[int],
    O_out: Sequence[int],
) -> list[list[tuple[int, int]]]:
    """Enumerate all derangements pairing `N_in[j]` with `O_out[perm[j]]` reusing NO original edge."""
    m = len(N_in)
    if m < 2:
        return []
    out: list[list[tuple[int, int]]] = []
    for perm in itertools.permutations(range(m)):
        if all(perm[j] != j for j in range(m)):
            out.append([(int(N_in[j]), int(O_out[perm[j]])) for j in range(m)])
    return out


def build_matched_placebo_involution_U(
    *,
    canonical_source_key: str,
    T_info: Mapping[str, Any],
    rank_order_large: Sequence[int],
    scores_large: np.ndarray,
    small_membership_mask: np.ndarray,
    item_token_lengths: Sequence[int],
    tau: float,
    num_random_candidates: int = PLACEBO_NUM_RANDOM_CANDIDATES,
    top_pick_pool: int = PLACEBO_TOP_CANDIDATES_PICK,
    k: int = SLATE_K,
) -> dict[str, Any]:
    """Construct exact pre-sampling matched placebo involution `U` (`U^2 = id`) per `FROZEN_PILOT_DECISION.json`.

    Strictly built BEFORE sampling `pi`. Never re-matches post-hoc!
    Checks:
    - Same number of edges `m`, disjoint endpoints, NO reused original edges of `T`.
    - Exact matching new/old (in-small vs new-in-large) composition on each edge.
    - Aligned by ascending high-rank (Top-5) endpoint rank:
      * high-rank diff <= 1
      * low-rank ratio in [0.5, 2.0]
      * `|abs(score_diff_cand) - abs(score_diff_real)| <= tau`
      * independent token length diff <= 3 for high and low endpoints respectively.
    - Ranked by `(sum_abs_log_low_rank_diff, sum_abs_score_gap_diff, sum_abs_len_diff, table_key)`.
    - Picks uniformly from top-20 eligible tables via PCG64 seed `421219`.
    - If `m == 0` or 0 eligible tables: `U = id` with `unmatched = True`.
    """
    T: SwapInvolution = T_info["T"]
    N_in: list[int] = list(T_info["N_in"])
    O_out: list[int] = list(T_info["O_out"])
    m = len(N_in)
    if m == 0:
        return {
            "U": _make_involution([], "unmatched_identity"),
            "matched": False,
            "match_type": "unmatched_identity",
            "n_eligible_tables": 0,
            "n_derangement_eligible": 0,
            "n_replaced_eligible": 0,
            "seed_candidates": None,
            "seed_pick": None,
        }

    sc = np.asarray(scores_large, dtype=np.float64)
    in_small = np.asarray(small_membership_mask, dtype=bool)
    large_rank_map = {int(row_id): r + 1 for r, row_id in enumerate(rank_order_large)}
    orig_edges = {(min(a, b), max(a, b)) for a, b in T.swaps}

    # Build canonical real edge descriptors sorted by ascending high-rank endpoint
    def _edge_stats(a: int, b: int) -> tuple[int, int, int, int, float, int, int, bool, bool]:
        ra, rb = large_rank_map[a], large_rank_map[b]
        hi, lo = (a, b) if ra < rb else (b, a)
        r_hi, r_lo = large_rank_map[hi], large_rank_map[lo]
        s_gap = abs(float(sc[hi] - sc[lo]))
        len_hi = int(item_token_lengths[hi])
        len_lo = int(item_token_lengths[lo])
        return hi, lo, r_hi, r_lo, s_gap, len_hi, len_lo, bool(in_small[hi]), bool(in_small[lo])

    real_edges_sorted = sorted(
        [_edge_stats(a, b) for a, b in zip(N_in, O_out)],
        key=lambda e: (e[2], e[3]),
    )

    def _evaluate_candidate(pairs: list[tuple[int, int]], is_derang: bool) -> dict[str, Any] | None:
        if len(pairs) != m:
            return None
        used: set[int] = set()
        norm_edges: list[tuple[int, int]] = []
        cand_stats = []
        for a, b in pairs:
            ia, ib = int(a), int(b)
            if ia == ib or ia in used or ib in used:
                return None
            used.add(ia)
            used.add(ib)
            edge = (min(ia, ib), max(ia, ib))
            if edge in orig_edges:
                return None
            norm_edges.append(edge)
            cand_stats.append(_edge_stats(ia, ib))
        cand_stats.sort(key=lambda e: (e[2], e[3]))

        sum_log_low = 0.0
        sum_score_dev = 0.0
        sum_len_dev = 0
        for re_st, ce_st in zip(real_edges_sorted, cand_stats):
            # New/old composition must match (unordered pair of in_small flags, and high/low roles)
            if (ce_st[7], ce_st[8]) != (re_st[7], re_st[8]):
                return None
            if abs(ce_st[2] - re_st[2]) > PLACEBO_HIGH_RANK_DIFF_MAX:
                return None
            ratio = float(ce_st[3]) / float(re_st[3])
            if ratio < PLACEBO_LOW_RANK_RATIO_MIN or ratio > PLACEBO_LOW_RANK_RATIO_MAX:
                return None
            s_dev = abs(ce_st[4] - re_st[4])
            if s_dev > float(tau) + 1e-12:
                return None
            lh_dev = abs(ce_st[5] - re_st[5])
            ll_dev = abs(ce_st[6] - re_st[6])
            if lh_dev > PLACEBO_TOKEN_LEN_DIFF_MAX or ll_dev > PLACEBO_TOKEN_LEN_DIFF_MAX:
                return None
            sum_log_low += abs(math.log(ratio))
            sum_score_dev += s_dev
            sum_len_dev += lh_dev + ll_dev

        norm_edges.sort()
        tkey = sha256_json(norm_edges)
        return {
            "pairs": norm_edges,
            "is_derangement": is_derang,
            "sum_log_low": sum_log_low,
            "sum_score_dev": sum_score_dev,
            "sum_len_dev": sum_len_dev,
            "table_key": tkey,
        }

    eligible_by_key: dict[str, dict[str, Any]] = {}

    # 1. Enumerate all same-endpoint derangements first
    for d_pairs in _enumerate_same_endpoint_derangements(N_in, O_out):
        ev = _evaluate_candidate(d_pairs, is_derang=True)
        if ev is not None:
            eligible_by_key[ev["table_key"]] = ev

    # 2. Sample 2048 random candidate tables from Top-5 and ranks 6..256 using seed 421218
    rng_cand, seed_cand = make_pcg64_rng(SEED_PLACEBO_CANDIDATES, canonical_source_key, "placebo_candidates", 0)
    top5_pool = [int(i) for i in rank_order_large[:k]]
    band_pool = [int(i) for i in rank_order_large[k : min(len(rank_order_large), TOP_RERANK_POOL)]]

    # Pre-split pools by in_small flag for efficient valid endpoint sampling without violating protocol
    top5_new = [i for i in top5_pool if not in_small[i]]
    top5_old = [i for i in top5_pool if in_small[i]]
    band_new = [i for i in band_pool if not in_small[i]]
    band_old = [i for i in band_pool if in_small[i]]

    n_hi_new = sum(1 for e in real_edges_sorted if not e[7])
    n_hi_old = m - n_hi_new
    n_lo_new = sum(1 for e in real_edges_sorted if not e[8])
    n_lo_old = m - n_lo_new

    can_sample = (
        len(top5_new) >= n_hi_new
        and len(top5_old) >= n_hi_old
        and len(band_new) >= n_lo_new
        and len(band_old) >= n_lo_old
    )
    if can_sample:
        for _ in range(int(num_random_candidates)):
            hi_picks: list[int] = []
            if n_hi_new > 0:
                hi_picks.extend(rng_cand.choice(top5_new, size=n_hi_new, replace=False).tolist())
            if n_hi_old > 0:
                hi_picks.extend(rng_cand.choice(top5_old, size=n_hi_old, replace=False).tolist())
            lo_picks: list[int] = []
            if n_lo_new > 0:
                lo_picks.extend(rng_cand.choice(band_new, size=n_lo_new, replace=False).tolist())
            if n_lo_old > 0:
                lo_picks.extend(rng_cand.choice(band_old, size=n_lo_old, replace=False).tolist())
            rng_cand.shuffle(lo_picks)
            pairs = list(zip(hi_picks, lo_picks))
            ev = _evaluate_candidate(pairs, is_derang=False)
            if ev is not None and ev["table_key"] not in eligible_by_key:
                eligible_by_key[ev["table_key"]] = ev

    eligible = sorted(
        eligible_by_key.values(),
        key=lambda e: (e["sum_log_low"], e["sum_score_dev"], e["sum_len_dev"], e["table_key"]),
    )
    if not eligible:
        return {
            "U": _make_involution([], "unmatched_identity"),
            "matched": False,
            "match_type": "unmatched_identity",
            "n_eligible_tables": 0,
            "n_derangement_eligible": 0,
            "n_replaced_eligible": 0,
            "seed_candidates": seed_cand,
            "seed_pick": None,
        }

    top_pool = eligible[: min(len(eligible), int(top_pick_pool))]
    rng_pick, seed_pick = make_pcg64_rng(SEED_PLACEBO_PICK, canonical_source_key, "placebo_pick", 0)
    chosen = top_pool[int(rng_pick.integers(0, len(top_pool)))]
    mtype = "same_endpoint_derangement" if chosen["is_derangement"] else "replaced_endpoint"
    U = _make_involution(chosen["pairs"], mtype)
    return {
        "U": U,
        "matched": True,
        "match_type": mtype,
        "n_eligible_tables": len(eligible),
        "n_derangement_eligible": sum(1 for e in eligible if e["is_derangement"]),
        "n_replaced_eligible": sum(1 for e in eligible if not e["is_derangement"]),
        "chosen_metrics": {
            "sum_log_low": chosen["sum_log_low"],
            "sum_score_dev": chosen["sum_score_dev"],
            "sum_len_dev": chosen["sum_len_dev"],
            "table_key": chosen["table_key"],
        },
        "seed_candidates": seed_cand,
        "seed_pick": seed_pick,
    }


# ---------------------------------------------------------------------------
# Four Unbiased Gradient Estimators & Per-Source Moment Diagnostics
# ---------------------------------------------------------------------------

def compute_four_estimators(
    *,
    R_pi: float,
    R_Tpi: float,
    R_Upi: float,
    R_pi2: float,
    baseline_b: float,
    logp_pi: float,
    logp_Tpi: float,
    logp_Upi: float,
    grad_pi: np.ndarray,
    grad_Tpi: np.ndarray,
    grad_Upi: np.ndarray,
    grad_pi2: np.ndarray,
    T_is_identity: bool,
    U_is_identity: bool,
) -> dict[str, Any]:
    """Compute exact `G_T`, `G_U`, `G_I`, `G_R` and all frozen second-moment / cross-check statistics."""
    g_pi = np.asarray(grad_pi, dtype=np.float64)
    g_Tpi = np.asarray(grad_Tpi, dtype=np.float64)
    g_Upi = np.asarray(grad_Upi, dtype=np.float64)
    g_pi2 = np.asarray(grad_pi2, dtype=np.float64)

    H_pi = (float(R_pi) - float(baseline_b)) * g_pi
    H_Tpi = (float(R_Tpi) - float(baseline_b)) * g_Tpi
    H_Upi = (float(R_Upi) - float(baseline_b)) * g_Upi
    H_pi2 = (float(R_pi2) - float(baseline_b)) * g_pi2

    w_T = 1.0 if T_is_identity else stable_sigmoid_fp64(float(logp_pi) - float(logp_Tpi))
    w_U = 1.0 if U_is_identity else stable_sigmoid_fp64(float(logp_pi) - float(logp_Upi))

    G_T = H_pi if T_is_identity else (w_T * H_pi + (1.0 - w_T) * H_Tpi)
    G_U = H_pi if U_is_identity else (w_U * H_pi + (1.0 - w_U) * H_Upi)
    G_I = 0.5 * (H_pi + H_pi2)
    G_R = 0.5 * (float(R_pi) - float(R_pi2)) * (g_pi - g_pi2)

    norm2_T = float(np.dot(G_T, G_T))
    norm2_U = float(np.dot(G_U, G_U))
    norm2_I = float(np.dot(G_I, G_I))
    norm2_R = float(np.dot(G_R, G_R))
    cross_dot = float(np.dot(H_pi, H_pi2))  # unbiased estimate of ||mu||^2

    # Single-draw variance reduction cross-check against I (POLICY_GRADIENT_AND_DEPLOYMENT_AUDIT §4)
    delta_T_sample = 0.0 if T_is_identity else float(w_T * (1.0 - w_T) * np.dot(H_pi - H_Tpi, H_pi - H_Tpi))
    delta_I_sample = float(0.25 * np.dot(H_pi - H_pi2, H_pi - H_pi2))

    return {
        "G_T": G_T,
        "G_U": G_U,
        "G_I": G_I,
        "G_R": G_R,
        "w_T": float(w_T),
        "w_U": float(w_U),
        "w_T_var": float(w_T * (1.0 - w_T)),
        "w_U_var": float(w_U * (1.0 - w_U)),
        "norm2_T": norm2_T,
        "norm2_U": norm2_U,
        "norm2_I": norm2_I,
        "norm2_R": norm2_R,
        "d_I": norm2_I - norm2_T,
        "d_R": norm2_R - norm2_T,
        "d_U": norm2_U - norm2_T,
        "cross_dot_Hpi_Hpi2": cross_dot,
        "v_T": norm2_T - cross_dot,
        "v_U": norm2_U - cross_dot,
        "v_I": norm2_I - cross_dot,
        "v_R": norm2_R - cross_dot,
        "delta_T_sample": delta_T_sample,
        "delta_I_sample": delta_I_sample,
        "delta_diff_T_minus_I": delta_T_sample - delta_I_sample,
    }
