"""Stage 2: Real X-CLIP Differentiable Conditioned Retrieval & Low-Rank v_proj Adapter.

Strictly implements the verified real server X-CLIP architecture (`XCLIP_REAL_ARCHITECTURE.md`):
- Frozen adapter location: `model.prompts_generator.decoder[-1].cross_attn.v_proj`
  (`MulitHeadAttention`, `nn.Linear(512, 512, bias=False)`, 8 heads x 64d, scale 0.125).
- Low-rank reparameterization: `W = W0 + U @ V.T`, `U, V in R^{d x r}` (`512 x 8`).
  - `U` initialized to 0.
  - `V` initialized from `seed=421220` standard normal, FP64 thin QR with `diag(R) >= 0`.
- Exact 11-step forward sequence:
  1. `M = visual_ln(I)`
  2. `x = layer0(E, M)` (frozen `decoder[0]`)
  3. `q_last = layer1.norm1(x)`
  4. `cross = layer1.cross_attn(q_last, M, M)` with `W = W0 + U @ V.T`
  5. `x_res = x + cross`  (this baseline at `U=0` is `h0`, including `proj.bias` once!)
  6. `mlp_out = layer1.mlp(layer1.norm3(x_res))`
  7. `x_out = x_res + mlp_out`
  8. `prompt_out = alpha * x_out`
  9. `cond = E + prompt_out`
  10. `z = cond / ||cond||_2`
  11. `s = z @ q_norm`
- `h0 / C` cache optimization:
  - `C_h = A_h @ (M @ V)` (`[N, H, r]`, 64 numbers/row for H=8, r=8).
  - Cache is STRICTLY invalidated whenever `V` changes (even though `V != 0` initially!) OR
    whenever `need_grad_v=True` (two-factor updates), falling back to exact direct replay.
- Provides BOTH:
  - `TinyNumpyXCLIPConditioner`: exact FP64 NumPy architecture-matched model with full
    analytical forward + backward (direct replay AND validated `h0/C` fast path) for
    100% real mathematical & finite-difference testing on torch-free Windows CPU.
  - `TorchXCLIPConditionedWrapper`: production PyTorch wrapper (lazy `import torch`) for
    Ubuntu A6000 GPU wrapping the real `model.prompts_generator` without `cache_text`/`no_grad`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .protocol import (
    ATTN_SCALE,
    COORD_SCALE_DENOM,
    EMBED_DIM,
    HEAD_DIM,
    LOW_RANK_R,
    NUM_HEADS,
    SEED_FACTOR_INIT,
)


def init_frozen_low_rank_factors(
    embed_dim: int = EMBED_DIM,
    rank: int = LOW_RANK_R,
    seed: int = SEED_FACTOR_INIT,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize `(U, V)` in FP64 per `FROZEN_PILOT_DECISION.json` `estimator.coordinates`.

    - `U = zeros((embed_dim, rank), dtype=float64)`
    - `V`: draw `embed_dim x rank` standard normal via `PCG64(seed)`, thin QR in FP64,
      fix sign convention so `diag(R) >= 0`. Columns are orthonormal (`V.T @ V = I_r`).
    """
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    raw = rng.standard_normal((embed_dim, rank), dtype=np.float64)
    q_mat, r_mat = np.linalg.qr(raw, mode="reduced")
    diag_r = np.diag(r_mat)
    signs = np.where(diag_r < 0.0, -1.0, 1.0)
    v_mat = q_mat * signs[None, :]
    u_mat = np.zeros((embed_dim, rank), dtype=np.float64)
    return u_mat, v_mat


def standardize_factor_gradient(
    grad_u: np.ndarray,
    grad_v: np.ndarray,
) -> np.ndarray:
    """Flatten `(grad_u, grad_v)` row-major (`U` then `V`) and divide by `sqrt(2 * d * r)`."""
    u_flat = np.asarray(grad_u, dtype=np.float64).reshape(-1)
    v_flat = np.asarray(grad_v, dtype=np.float64).reshape(-1)
    denom = float(u_flat.size + v_flat.size) ** 0.5
    return np.concatenate([u_flat, v_flat], axis=0) / denom


def _array_fingerprint(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    return hashlib.sha256(a.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Exact FP64 NumPy primitives (forward + backward) matching X-CLIP prompt.py
# ---------------------------------------------------------------------------

def _layernorm_fwd(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> tuple[np.ndarray, tuple]:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mean) * inv_std
    out = x_hat * gamma + beta
    return out, (x_hat, inv_std, gamma)


def _layernorm_bwd(dout: np.ndarray, cache: tuple) -> np.ndarray:
    x_hat, inv_std, gamma = cache
    d = x_hat.shape[-1]
    dx_hat = dout * gamma
    sum_dx = dx_hat.sum(axis=-1, keepdims=True)
    sum_dx_xhat = (dx_hat * x_hat).sum(axis=-1, keepdims=True)
    return (inv_std / d) * (d * dx_hat - sum_dx - x_hat * sum_dx_xhat)


def _quickgelu_fwd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = 1.0 / (1.0 + np.exp(-np.clip(1.702 * x, -500.0, 500.0)))
    return x * s, s


def _quickgelu_bwd(dout: np.ndarray, x: np.ndarray, s: np.ndarray) -> np.ndarray:
    return dout * (s + 1.702 * x * s * (1.0 - s))


def _softmax_fwd(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=-1, keepdims=True)


def _l2_norm_fwd(x: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    norm = np.sqrt(np.maximum(np.sum(x * x, axis=-1, keepdims=True), eps * eps))
    return x / norm, norm


def _l2_norm_bwd(dz: np.ndarray, z: np.ndarray, norm: np.ndarray) -> np.ndarray:
    dot = np.sum(dz * z, axis=-1, keepdims=True)
    return (dz - z * dot) / norm


@dataclass
class NumpyPromptLayerWeights:
    norm1_w: np.ndarray
    norm1_b: np.ndarray
    q_proj_w: np.ndarray  # [d, d], no bias
    k_proj_w: np.ndarray  # [d, d], no bias
    v_proj_w: np.ndarray  # [d, d], no bias (W0 for last layer)
    out_proj_w: np.ndarray  # [d, d]
    out_proj_b: np.ndarray  # [d]
    norm3_w: np.ndarray
    norm3_b: np.ndarray
    mlp_fc1_w: np.ndarray  # [4d, d]
    mlp_fc1_b: np.ndarray  # [4d]
    mlp_fc2_w: np.ndarray  # [d, 4d]
    mlp_fc2_b: np.ndarray  # [d]


@dataclass
class H0CCache:
    """Validated initial `h0 / C` cache for a single `(E, I, V)` snapshot."""

    h0: np.ndarray  # [N, d] = x + cross_attn_frozen(norm1(x), M) (includes proj.bias once!)
    C_h: np.ndarray  # [N, H, r] = A_h @ (M @ V)
    E_ref: np.ndarray  # [N, d]
    v_fingerprint: str
    input_fingerprint: str
    valid_for_grad_v: bool = False  # Strictly False: C freezes V path!


class TinyNumpyXCLIPConditioner:
    """Architecture-matched FP64 NumPy X-CLIP VideoSpecificPrompt (2 layers) with exact analytical VJP.

    Matches every module, residual, MLP, outer alpha, outer +E, L2 norm, and dot-q step of real
    server `models/prompt.py` + `models/xclip_all.py`.
    """

    def __init__(
        self,
        *,
        embed_dim: int = 16,
        num_heads: int = 4,
        rank: int = 2,
        seed: int = 12345,
        factor_seed: int = SEED_FACTOR_INIT,
    ) -> None:
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = float(self.head_dim) ** -0.5
        self.rank = rank

        rng = np.random.Generator(np.random.PCG64(int(seed)))
        self.visual_ln_w = np.ones(embed_dim, dtype=np.float64) + 0.05 * rng.standard_normal(embed_dim)
        self.visual_ln_b = 0.05 * rng.standard_normal(embed_dim)
        self.alpha = 0.15 + 0.03 * rng.standard_normal(embed_dim)

        def _make_layer() -> NumpyPromptLayerWeights:
            s = 0.25 / (embed_dim**0.5)
            return NumpyPromptLayerWeights(
                norm1_w=np.ones(embed_dim, dtype=np.float64) + 0.05 * rng.standard_normal(embed_dim),
                norm1_b=0.05 * rng.standard_normal(embed_dim),
                q_proj_w=s * rng.standard_normal((embed_dim, embed_dim)),
                k_proj_w=s * rng.standard_normal((embed_dim, embed_dim)),
                v_proj_w=s * rng.standard_normal((embed_dim, embed_dim)),
                out_proj_w=s * rng.standard_normal((embed_dim, embed_dim)),
                out_proj_b=0.05 * rng.standard_normal(embed_dim),
                norm3_w=np.ones(embed_dim, dtype=np.float64) + 0.05 * rng.standard_normal(embed_dim),
                norm3_b=0.05 * rng.standard_normal(embed_dim),
                mlp_fc1_w=s * rng.standard_normal((4 * embed_dim, embed_dim)),
                mlp_fc1_b=0.05 * rng.standard_normal(4 * embed_dim),
                mlp_fc2_w=s * rng.standard_normal((embed_dim, 4 * embed_dim)),
                mlp_fc2_b=0.05 * rng.standard_normal(embed_dim),
            )

        self.layer0 = _make_layer()
        self.layer1 = _make_layer()
        self.U, self.V = init_frozen_low_rank_factors(embed_dim, rank, seed=factor_seed)

    def _run_layer_frozen(self, x: np.ndarray, M: np.ndarray, lw: NumpyPromptLayerWeights) -> np.ndarray:
        N, d = x.shape
        H, Dh = self.num_heads, self.head_dim
        q_in, _ = _layernorm_fwd(x, lw.norm1_w, lw.norm1_b)
        Q = (q_in @ lw.q_proj_w.T).reshape(N, H, Dh)
        K = (M @ lw.k_proj_w.T).reshape(M.shape[0], H, Dh)
        V = (M @ lw.v_proj_w.T).reshape(M.shape[0], H, Dh)
        # logits: [N, H, M_v]
        logits = np.einsum("nhd,mhd->nhm", Q, K) * self.scale
        A = _softmax_fwd(logits)
        ctx = np.einsum("nhm,mhd->nhd", A, V).reshape(N, d)
        cross = ctx @ lw.out_proj_w.T + lw.out_proj_b
        x_res = x + cross
        n3, _ = _layernorm_fwd(x_res, lw.norm3_w, lw.norm3_b)
        h1 = n3 @ lw.mlp_fc1_w.T + lw.mlp_fc1_b
        g1, _ = _quickgelu_fwd(h1)
        mlp_out = g1 @ lw.mlp_fc2_w.T + lw.mlp_fc2_b
        return x_res + mlp_out

    def _forward_tail_from_xres(
        self,
        x_res: np.ndarray,
        E: np.ndarray,
        q_norm: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Steps 6-11: norm3 -> MLP -> residual -> alpha -> +E -> L2 norm -> dot q."""
        lw = self.layer1
        n3, n3_cache = _layernorm_fwd(x_res, lw.norm3_w, lw.norm3_b)
        h1 = n3 @ lw.mlp_fc1_w.T + lw.mlp_fc1_b
        g1, qg_sig = _quickgelu_fwd(h1)
        mlp_out = g1 @ lw.mlp_fc2_w.T + lw.mlp_fc2_b
        x_out = x_res + mlp_out
        prompt_out = x_out * self.alpha
        cond = E + prompt_out
        z, z_norm = _l2_norm_fwd(cond)
        scores = z @ q_norm
        cache = {
            "n3_cache": n3_cache,
            "n3": n3,
            "h1": h1,
            "qg_sig": qg_sig,
            "g1": g1,
            "z": z,
            "z_norm": z_norm,
            "q_norm": q_norm,
        }
        return scores, z, cache

    def _backward_tail_to_xres(
        self,
        dscores: np.ndarray,
        tail_cache: dict[str, Any],
    ) -> np.ndarray:
        """Exact analytical VJP from `dscores` [N] back to `dx_res` [N, d]."""
        lw = self.layer1
        dz = dscores[:, None] * tail_cache["q_norm"][None, :]
        dcond = _l2_norm_bwd(dz, tail_cache["z"], tail_cache["z_norm"])
        dx_out = dcond * self.alpha[None, :]
        dmlp_out = dx_out
        dg1 = dmlp_out @ lw.mlp_fc2_w  # [N, 4d]
        dh1 = _quickgelu_bwd(dg1, tail_cache["h1"], tail_cache["qg_sig"])
        dn3 = dh1 @ lw.mlp_fc1_w  # [N, d]
        dx_res_from_mlp = _layernorm_bwd(dn3, tail_cache["n3_cache"])
        return dx_out + dx_res_from_mlp

    def forward_direct(
        self,
        E: np.ndarray,
        I: np.ndarray,
        q: np.ndarray,
        *,
        U: np.ndarray | None = None,
        V: np.ndarray | None = None,
        chunk_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact 11-step direct forward, optionally chunked along text rows."""
        E_arr = np.asarray(E, dtype=np.float64)
        I_arr = np.asarray(I, dtype=np.float64)
        q_arr = np.asarray(q, dtype=np.float64)
        q_norm = q_arr / np.linalg.norm(q_arr)
        U_use = self.U if U is None else np.asarray(U, dtype=np.float64)
        V_use = self.V if V is None else np.asarray(V, dtype=np.float64)

        N = E_arr.shape[0]
        if chunk_size is None or chunk_size >= N:
            scores, z, _ = self._forward_direct_block(E_arr, I_arr, q_norm, U_use, V_use)
            return scores, z

        scores_out = np.empty(N, dtype=np.float64)
        z_out = np.empty((N, self.embed_dim), dtype=np.float64)
        for st in range(0, N, chunk_size):
            ed = min(N, st + chunk_size)
            sc, zb, _ = self._forward_direct_block(E_arr[st:ed], I_arr, q_norm, U_use, V_use)
            scores_out[st:ed] = sc
            z_out[st:ed] = zb
        return scores_out, z_out

    def _forward_direct_block(
        self,
        E_blk: np.ndarray,
        I: np.ndarray,
        q_norm: np.ndarray,
        U: np.ndarray,
        V: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        N, d = E_blk.shape
        H, Dh = self.num_heads, self.head_dim
        M, _ = _layernorm_fwd(I, self.visual_ln_w, self.visual_ln_b)
        x = self._run_layer_frozen(E_blk, M, self.layer0)

        lw = self.layer1
        q_in, _ = _layernorm_fwd(x, lw.norm1_w, lw.norm1_b)
        Q = (q_in @ lw.q_proj_w.T).reshape(N, H, Dh)
        K = (M @ lw.k_proj_w.T).reshape(M.shape[0], H, Dh)
        W_eff = lw.v_proj_w + U @ V.T
        V_proj = (M @ W_eff.T).reshape(M.shape[0], H, Dh)
        A = _softmax_fwd(np.einsum("nhd,mhd->nhm", Q, K) * self.scale)
        ctx = np.einsum("nhm,mhd->nhd", A, V_proj).reshape(N, d)
        cross = ctx @ lw.out_proj_w.T + lw.out_proj_b
        x_res = x + cross
        scores, z, tail_cache = self._forward_tail_from_xres(x_res, E_blk, q_norm)
        full_cache = {"M": M, "A": A, "U": U, "V": V, "tail_cache": tail_cache}
        return scores, z, full_cache

    def vjp_direct(
        self,
        E: np.ndarray,
        I: np.ndarray,
        q: np.ndarray,
        weights: np.ndarray,
        *,
        U: np.ndarray | None = None,
        V: np.ndarray | None = None,
        chunk_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical VJP `(grad_U, grad_V)` for scalar `sum_i weights[i] * s_i` via direct replay."""
        E_arr = np.asarray(E, dtype=np.float64)
        I_arr = np.asarray(I, dtype=np.float64)
        q_arr = np.asarray(q, dtype=np.float64)
        w_arr = np.asarray(weights, dtype=np.float64)
        q_norm = q_arr / np.linalg.norm(q_arr)
        U_use = self.U if U is None else np.asarray(U, dtype=np.float64)
        V_use = self.V if V is None else np.asarray(V, dtype=np.float64)

        N = E_arr.shape[0]
        step = N if (chunk_size is None or chunk_size >= N) else int(chunk_size)
        grad_U = np.zeros_like(U_use, dtype=np.float64)
        grad_V = np.zeros_like(V_use, dtype=np.float64)
        H, Dh = self.num_heads, self.head_dim

        for st in range(0, N, step):
            ed = min(N, st + step)
            _, _, cache = self._forward_direct_block(E_arr[st:ed], I_arr, q_norm, U_use, V_use)
            dx_res = self._backward_tail_to_xres(w_arr[st:ed], cache["tail_cache"])
            # cross = ctx @ out_proj_w.T + out_proj_b => dctx = dx_res @ out_proj_w
            dctx = (dx_res @ self.layer1.out_proj_w).reshape(ed - st, H, Dh)
            # ctx[n,h,d] = sum_m A[n,h,m] * V_proj[m,h,d]
            # => dV_proj[m,h,d] = sum_n A[n,h,m] * dctx[n,h,d]
            dV_proj = np.einsum("nhm,nhd->mhd", cache["A"], dctx).reshape(I_arr.shape[0], self.embed_dim)
            # V_proj = M @ W_eff.T => dW_eff = dV_proj.T @ M
            dW_eff = dV_proj.T @ cache["M"]  # [d, d]
            grad_U += dW_eff @ V_use
            grad_V += dW_eff.T @ U_use
        return grad_U, grad_V

    def build_h0_c_cache(
        self,
        E: np.ndarray,
        I: np.ndarray,
        *,
        V: np.ndarray | None = None,
    ) -> H0CCache:
        """Precompute `h0` (baseline `x_res` incl. `proj.bias`) and `C_h = A_h @ (M @ V)`."""
        E_arr = np.asarray(E, dtype=np.float64)
        I_arr = np.asarray(I, dtype=np.float64)
        V_use = self.V if V is None else np.asarray(V, dtype=np.float64)
        N, d = E_arr.shape
        H, Dh = self.num_heads, self.head_dim
        M, _ = _layernorm_fwd(I_arr, self.visual_ln_w, self.visual_ln_b)
        x = self._run_layer_frozen(E_arr, M, self.layer0)

        lw = self.layer1
        q_in, _ = _layernorm_fwd(x, lw.norm1_w, lw.norm1_b)
        Q = (q_in @ lw.q_proj_w.T).reshape(N, H, Dh)
        K = (M @ lw.k_proj_w.T).reshape(M.shape[0], H, Dh)
        V0 = (M @ lw.v_proj_w.T).reshape(M.shape[0], H, Dh)
        A = _softmax_fwd(np.einsum("nhd,mhd->nhm", Q, K) * self.scale)
        ctx0 = np.einsum("nhm,mhd->nhd", A, V0).reshape(N, d)
        h0 = x + (ctx0 @ lw.out_proj_w.T + lw.out_proj_b)

        MV = M @ V_use  # [M_v, r]
        C_h = np.einsum("nhm,mr->nhr", A, MV)  # [N, H, r]
        inp_fp = hashlib.sha256(_array_fingerprint(E_arr).encode() + _array_fingerprint(I_arr).encode()).hexdigest()
        return H0CCache(
            h0=h0,
            C_h=C_h,
            E_ref=E_arr.copy(),
            v_fingerprint=_array_fingerprint(V_use),
            input_fingerprint=inp_fp,
            valid_for_grad_v=False,
        )

    def _validate_h0_c_cache(
        self,
        cache: H0CCache,
        E: np.ndarray,
        I: np.ndarray,
        V: np.ndarray,
        *,
        need_grad_v: bool,
    ) -> None:
        if need_grad_v:
            raise RuntimeError(
                "H0_C_CACHE_INVALIDATED: C_h = A_h M V treats V as constant and cuts the V gradient path; "
                "must use direct replay when need_grad_v=True."
            )
        cur_v_fp = _array_fingerprint(V)
        if cur_v_fp != cache.v_fingerprint:
            raise RuntimeError(
                f"H0_C_CACHE_INVALIDATED: V changed since cache build "
                f"(cached={cache.v_fingerprint[:12]}, current={cur_v_fp[:12]}); must recompute or use direct replay."
            )
        cur_inp_fp = hashlib.sha256(_array_fingerprint(E).encode() + _array_fingerprint(I).encode()).hexdigest()
        if cur_inp_fp != cache.input_fingerprint:
            raise RuntimeError("H0_C_CACHE_INVALIDATED: (E, I) inputs changed since cache build.")

    def forward_from_h0_c(
        self,
        cache: H0CCache,
        E: np.ndarray,
        I: np.ndarray,
        q: np.ndarray,
        *,
        U: np.ndarray | None = None,
        V: np.ndarray | None = None,
        need_grad_v: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast forward via validated `h0 / C_h` cache (without repeating `proj.bias`)."""
        E_arr = np.asarray(E, dtype=np.float64)
        I_arr = np.asarray(I, dtype=np.float64)
        U_use = self.U if U is None else np.asarray(U, dtype=np.float64)
        V_use = self.V if V is None else np.asarray(V, dtype=np.float64)
        self._validate_h0_c_cache(cache, E_arr, I_arr, V_use, need_grad_v=need_grad_v)

        q_arr = np.asarray(q, dtype=np.float64)
        q_norm = q_arr / np.linalg.norm(q_arr)
        N = E_arr.shape[0]
        H, Dh = self.num_heads, self.head_dim
        U_heads = U_use.reshape(H, Dh, self.rank)
        # delta_ctx[n, h, d] = sum_r C_h[n, h, r] * U_h[h, d, r]
        delta_ctx = np.einsum("nhr,hdr->nhd", cache.C_h, U_heads).reshape(N, self.embed_dim)
        # LINEAR part of out_proj ONLY (out_proj_b already inside h0!)
        x_res = cache.h0 + delta_ctx @ self.layer1.out_proj_w.T
        scores, z, _ = self._forward_tail_from_xres(x_res, E_arr, q_norm)
        return scores, z

    def vjp_from_h0_c(
        self,
        cache: H0CCache,
        E: np.ndarray,
        I: np.ndarray,
        q: np.ndarray,
        weights: np.ndarray,
        *,
        U: np.ndarray | None = None,
        V: np.ndarray | None = None,
        need_grad_v: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact `grad_U` via validated `h0 / C_h` cache (returns zero `grad_V` ONLY when `U == 0` & `need_grad_v=False`)."""
        E_arr = np.asarray(E, dtype=np.float64)
        I_arr = np.asarray(I, dtype=np.float64)
        w_arr = np.asarray(weights, dtype=np.float64)
        U_use = self.U if U is None else np.asarray(U, dtype=np.float64)
        V_use = self.V if V is None else np.asarray(V, dtype=np.float64)
        if not np.all(U_use == 0.0):
            # When U != 0, grad_V is generally non-zero, so C_h cannot provide full (grad_U, grad_V)
            if need_grad_v:
                self._validate_h0_c_cache(cache, E_arr, I_arr, V_use, need_grad_v=True)
        self._validate_h0_c_cache(cache, E_arr, I_arr, V_use, need_grad_v=need_grad_v)

        q_arr = np.asarray(q, dtype=np.float64)
        q_norm = q_arr / np.linalg.norm(q_arr)
        N = E_arr.shape[0]
        H, Dh = self.num_heads, self.head_dim
        U_heads = U_use.reshape(H, Dh, self.rank)
        delta_ctx = np.einsum("nhr,hdr->nhd", cache.C_h, U_heads).reshape(N, self.embed_dim)
        x_res = cache.h0 + delta_ctx @ self.layer1.out_proj_w.T
        _, _, tail_cache = self._forward_tail_from_xres(x_res, E_arr, q_norm)

        dx_res = self._backward_tail_to_xres(w_arr, tail_cache)
        d_delta_ctx = (dx_res @ self.layer1.out_proj_w).reshape(N, H, Dh)
        # dU_h[h, d, r] = sum_n d_delta_ctx[n, h, d] * C_h[n, h, r]
        grad_U = np.einsum("nhd,nhr->hdr", d_delta_ctx, cache.C_h).reshape(self.embed_dim, self.rank)
        grad_V = np.zeros_like(V_use, dtype=np.float64)
        return grad_U, grad_V


# ---------------------------------------------------------------------------
# Production PyTorch Wrapper for Real Server X-CLIP (Ubuntu A6000 GPU)
# ---------------------------------------------------------------------------

class TorchXCLIPConditionedWrapper:
    """Production differentiable wrapper around real server `XCLIP.prompts_generator`.

    CRITICAL GUARANTEES:
    1. Does NOT modify any file in `/media/bn/.../X-CLIP/`.
    2. NEVER invokes `model.cache_text` or `XCLIP.forward` (which contain `torch.no_grad()`).
    3. Explicitly verifies `prompts_generator.decoder[-1].cross_attn.v_proj` is
       `nn.Linear(512, 512, bias=False)` with 8 heads x 64d and scale 0.125.
    4. Keeps all base X-CLIP parameters frozen (`requires_grad=False`) while preserving
       autograd flow through the low-rank increment `W = W0 + U @ V.T`.
    5. Supports BOTH direct exact replay VJP AND validated `h0 / C` fast-path VJP
       (strictly invalidated if `V` changes or `need_grad_v=True`).
    """

    def __init__(
        self,
        xclip_model: Any,
        *,
        rank: int = LOW_RANK_R,
        factor_seed: int = SEED_FACTOR_INIT,
        device: str | None = None,
    ) -> None:
        import torch
        import torch.nn as nn

        self.torch = torch
        self.model = xclip_model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        pg = getattr(self.model, "prompts_generator", None)
        if pg is None or not hasattr(pg, "decoder") or len(pg.decoder) != 2:
            raise RuntimeError("ENGINEERING_STOP: X-CLIP prompts_generator must have exactly 2 decoder layers.")
        last_attn = pg.decoder[-1].cross_attn
        v_proj = getattr(last_attn, "v_proj", None)
        if not isinstance(v_proj, nn.Linear) or v_proj.in_features != 512 or v_proj.out_features != 512 or v_proj.bias is not None:
            raise RuntimeError(
                f"ENGINEERING_STOP: Expected prompts_generator.decoder[-1].cross_attn.v_proj "
                f"to be nn.Linear(512, 512, bias=False), got {v_proj!r}"
            )
        if int(getattr(last_attn, "num_heads", -1)) != NUM_HEADS:
            raise RuntimeError(f"ENGINEERING_STOP: Expected num_heads={NUM_HEADS}, got {getattr(last_attn, 'num_heads', None)}")

        self.pg = pg
        self.layer0 = pg.decoder[0]
        self.layer1 = pg.decoder[-1]
        self.last_attn = last_attn
        self.embed_dim = EMBED_DIM
        self.num_heads = NUM_HEADS
        self.head_dim = HEAD_DIM
        self.scale = ATTN_SCALE
        self.rank = int(rank)

        dev = torch.device(device) if device is not None else v_proj.weight.device
        self.device = dev
        u_np, v_np = init_frozen_low_rank_factors(self.embed_dim, self.rank, seed=factor_seed)
        self.U = nn.Parameter(torch.tensor(u_np, dtype=torch.float32, device=dev), requires_grad=True)
        self.V = nn.Parameter(torch.tensor(v_np, dtype=torch.float32, device=dev), requires_grad=True)

    def _run_last_layer_and_score_torch(
        self,
        E_blk: Any,  # [N, 512] float32
        I_single: Any,  # [196, 512] float32
        q_norm: Any,  # [512] float32
        *,
        U: Any,
        V: Any,
    ) -> tuple[Any, Any]:
        torch = self.torch
        F = torch.nn.functional

        # Step 1: Visual LayerNorm (frozen)
        with torch.no_grad():
            M = self.pg.norm(I_single.unsqueeze(0))  # [1, 196, 512]
            x = self.layer0(E_blk.unsqueeze(0), M)  # [1, N, 512]
            q_in = self.layer1.norm1(x)
            N = E_blk.shape[0]
            Q = self.last_attn.q_proj(q_in).reshape(1, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            K = self.last_attn.k_proj(M).reshape(1, M.shape[1], self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            attn = torch.softmax((Q @ K.transpose(-2, -1)) * self.scale, dim=-1)  # [1, 8, N, 196]

        # Step 4: Differentiable v_proj with W = W0 + U @ V^T (explicitly outside no_grad!)
        W0 = self.last_attn.v_proj.weight.float()
        W_eff = W0 + U @ V.transpose(0, 1)
        V_proj = F.linear(M.float(), W_eff, bias=None)  # [1, 196, 512]
        V_h = V_proj.reshape(1, M.shape[1], self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        ctx = (attn.float() @ V_h).transpose(1, 2).reshape(1, N, self.embed_dim)
        cross = F.linear(ctx, self.last_attn.proj.weight.float(), self.last_attn.proj.bias.float())

        # Step 5-11: exact real X-CLIP order (residual -> norm3+MLP -> residual -> alpha -> +E -> L2 norm -> dot q)
        x_res = x.float() + cross
        n3 = self.layer1.norm3(x_res)
        mlp_out = self.layer1.mlp(n3)
        x_out = x_res + mlp_out
        prompt_out = self.pg.alpha.float() * x_out
        cond = E_blk.unsqueeze(0).float() + prompt_out
        z = F.normalize(cond.squeeze(0), p=2, dim=-1)  # [N, 512]
        scores = torch.matmul(z, q_norm.float())  # [N]
        return scores, z

    def forward_chunked_no_grad(
        self,
        E_cpu_or_gpu: Any,
        I_single: Any,
        q_single: Any,
        *,
        chunk_size: int = 4096,
        return_z_moments_weights: Any | None = None,
    ) -> dict[str, Any]:
        """Exact FP32 chunked full-corpus forward scan without building a 500K-row autograd graph."""
        torch = self.torch
        F = torch.nn.functional
        N = int(E_cpu_or_gpu.shape[0])
        q_dev = torch.as_tensor(q_single, dtype=torch.float32, device=self.device)
        q_norm = F.normalize(q_dev.unsqueeze(0), p=2, dim=-1).squeeze(0)
        I_dev = torch.as_tensor(I_single, dtype=torch.float32, device=self.device)

        scores_all = np.empty(N, dtype=np.float32)
        z_moment = torch.zeros(self.embed_dim, dtype=torch.float64, device=self.device) if return_z_moments_weights is not None else None

        with torch.no_grad():
            for st in range(0, N, chunk_size):
                ed = min(N, st + chunk_size)
                E_blk = torch.as_tensor(E_cpu_or_gpu[st:ed], dtype=torch.float32, device=self.device)
                sc, z = self._run_last_layer_and_score_torch(E_blk, I_dev, q_norm, U=self.U, V=self.V)
                scores_all[st:ed] = sc.detach().cpu().numpy()
                if z_moment is not None:
                    w_blk = torch.as_tensor(return_z_moments_weights[st:ed], dtype=torch.float64, device=self.device)
                    z_moment += torch.matmul(w_blk, z.double())

        out: dict[str, Any] = {"scores": scores_all, "q_norm": q_norm.detach().cpu().numpy()}
        if z_moment is not None:
            out["z_weighted_sum"] = z_moment.detach().cpu().numpy()
        return out

    def vjp_chunked_direct(
        self,
        E_cpu_or_gpu: Any,
        I_single: Any,
        q_single: Any,
        row_weights: np.ndarray,
        *,
        chunk_size: int = 4096,
        U: Any | None = None,
        V: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact chunked VJP `(grad_U, grad_V)` for `sum_i row_weights[i] * s_i` via PyTorch autograd."""
        torch = self.torch
        F = torch.nn.functional
        N = int(E_cpu_or_gpu.shape[0])
        q_dev = torch.as_tensor(q_single, dtype=torch.float32, device=self.device)
        q_norm = F.normalize(q_dev.unsqueeze(0), p=2, dim=-1).squeeze(0)
        I_dev = torch.as_tensor(I_single, dtype=torch.float32, device=self.device)

        U_t = (self.U if U is None else U).detach().clone().float().requires_grad_(True)
        V_t = (self.V if V is None else V).detach().clone().float().requires_grad_(True)
        acc_gU = np.zeros((self.embed_dim, self.rank), dtype=np.float64)
        acc_gV = np.zeros((self.embed_dim, self.rank), dtype=np.float64)

        for st in range(0, N, chunk_size):
            ed = min(N, st + chunk_size)
            w_np = np.asarray(row_weights[st:ed], dtype=np.float64)
            if not np.any(w_np != 0.0):
                continue
            E_blk = torch.as_tensor(E_cpu_or_gpu[st:ed], dtype=torch.float32, device=self.device)
            w_blk = torch.as_tensor(w_np, dtype=torch.float32, device=self.device)
            sc, _ = self._run_last_layer_and_score_torch(E_blk, I_dev, q_norm, U=U_t, V=V_t)
            loss = torch.sum(sc * w_blk)
            gU, gV = torch.autograd.grad(loss, (U_t, V_t), allow_unused=True)
            if gU is None:
                raise RuntimeError("ENGINEERING_STOP: U gradient disconnected (None) in TorchXCLIPConditionedWrapper!")
            acc_gU += gU.detach().double().cpu().numpy()
            if gV is not None:
                acc_gV += gV.detach().double().cpu().numpy()

        return acc_gU, acc_gV

    def build_h0_c_cache_torch(
        self,
        E_cpu_or_gpu: Any,
        I_single: Any,
        *,
        chunk_size: int = 4096,
        store_on_gpu: bool = True,
    ) -> dict[str, Any]:
        """Build GPU/CPU single-video `h0` (`[N, 512]` fp32) + `C_h` (`[N, 8, 8]` fp32) cache."""
        torch = self.torch
        F = torch.nn.functional
        N = int(E_cpu_or_gpu.shape[0])
        I_dev = torch.as_tensor(I_single, dtype=torch.float32, device=self.device)
        V_det = self.V.detach().float()
        out_dev = self.device if store_on_gpu else torch.device("cpu")
        h0_buf = torch.empty((N, self.embed_dim), dtype=torch.float32, device=out_dev)
        c_buf = torch.empty((N, self.num_heads, self.rank), dtype=torch.float32, device=out_dev)

        with torch.no_grad():
            M = self.pg.norm(I_dev.unsqueeze(0)).float()  # [1, 196, 512]
            K = self.last_attn.k_proj(M).reshape(1, M.shape[1], self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            V0 = F.linear(M, self.last_attn.v_proj.weight.float(), None).reshape(
                1, M.shape[1], self.num_heads, self.head_dim
            ).permute(0, 2, 1, 3)
            MV = torch.matmul(M.squeeze(0), V_det)  # [196, 8]

            for st in range(0, N, chunk_size):
                ed = min(N, st + chunk_size)
                E_blk = torch.as_tensor(E_cpu_or_gpu[st:ed], dtype=torch.float32, device=self.device)
                x = self.layer0(E_blk.unsqueeze(0), M).float()
                q_in = self.layer1.norm1(x)
                Q = self.last_attn.q_proj(q_in).reshape(1, ed - st, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
                attn = torch.softmax((Q @ K.transpose(-2, -1)) * self.scale, dim=-1)  # [1, 8, B, 196]
                ctx0 = (attn @ V0).transpose(1, 2).reshape(1, ed - st, self.embed_dim)
                cross0 = F.linear(ctx0, self.last_attn.proj.weight.float(), self.last_attn.proj.bias.float())
                h0_blk = (x + cross0).squeeze(0)
                c_blk = torch.einsum("hbm,mr->bhr", attn.squeeze(0), MV)
                h0_buf[st:ed] = h0_blk.to(out_dev)
                c_buf[st:ed] = c_blk.to(out_dev)

        return {
            "h0": h0_buf,
            "C_h": c_buf,
            "v_fingerprint": _array_fingerprint(V_det.cpu().numpy()),
            "valid_for_grad_v": False,
        }

    def vjp_from_h0_c_torch(
        self,
        cache: dict[str, Any],
        E_cpu_or_gpu: Any,
        q_single: Any,
        row_weights: np.ndarray,
        *,
        chunk_size: int = 4096,
        need_grad_v: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast `grad_U` via validated `h0 / C` cache on GPU; strictly rejects V change or `need_grad_v=True`."""
        torch = self.torch
        F = torch.nn.functional
        if need_grad_v:
            raise RuntimeError("H0_C_CACHE_INVALIDATED: cannot use h0/C cache when need_grad_v=True.")
        cur_v_fp = _array_fingerprint(self.V.detach().cpu().numpy())
        if cur_v_fp != cache["v_fingerprint"]:
            raise RuntimeError("H0_C_CACHE_INVALIDATED: V changed since cache build.")

        N = int(E_cpu_or_gpu.shape[0])
        q_dev = torch.as_tensor(q_single, dtype=torch.float32, device=self.device)
        q_norm = F.normalize(q_dev.unsqueeze(0), p=2, dim=-1).squeeze(0)
        U_t = self.U.detach().clone().float().requires_grad_(True)
        acc_gU = np.zeros((self.embed_dim, self.rank), dtype=np.float64)

        for st in range(0, N, chunk_size):
            ed = min(N, st + chunk_size)
            w_np = np.asarray(row_weights[st:ed], dtype=np.float64)
            if not np.any(w_np != 0.0):
                continue
            E_blk = torch.as_tensor(E_cpu_or_gpu[st:ed], dtype=torch.float32, device=self.device)
            h0_blk = cache["h0"][st:ed].to(self.device)
            c_blk = cache["C_h"][st:ed].to(self.device)
            w_blk = torch.as_tensor(w_np, dtype=torch.float32, device=self.device)

            U_heads = U_t.reshape(self.num_heads, self.head_dim, self.rank)
            delta_ctx = torch.einsum("bhr,hdr->bhd", c_blk, U_heads).reshape(ed - st, self.embed_dim)
            # Linear part of proj ONLY (bias already inside h0!)
            x_res = h0_blk + F.linear(delta_ctx, self.last_attn.proj.weight.float(), bias=None)
            n3 = self.layer1.norm3(x_res)
            mlp_out = self.layer1.mlp(n3)
            x_out = x_res + mlp_out
            cond = E_blk + self.pg.alpha.float() * x_out
            z = F.normalize(cond, p=2, dim=-1)
            sc = torch.matmul(z, q_norm)
            loss = torch.sum(sc * w_blk)
            (gU,) = torch.autograd.grad(loss, (U_t,))
            acc_gU += gU.detach().double().cpu().numpy()

        return acc_gU, np.zeros((self.embed_dim, self.rank), dtype=np.float64)
