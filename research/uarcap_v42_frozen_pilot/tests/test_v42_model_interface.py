"""Section 9.2: Architecture-Matched X-CLIP Model Interface & h0/C Cache Verification Tests."""

from __future__ import annotations

import numpy as np
import pytest

from uarcap_v42_pilot.xclip_differentiable import (
    TinyNumpyXCLIPConditioner,
    init_frozen_low_rank_factors,
    standardize_factor_gradient,
)


def test_frozen_low_rank_init_orthonormality_and_determinism() -> None:
    """Seed 421220 thin-QR produces strictly orthonormal V (diag(R) >= 0) and zero U."""
    U1, V1 = init_frozen_low_rank_factors(512, 8, seed=421220)
    U2, V2 = init_frozen_low_rank_factors(512, 8, seed=421220)
    assert U1.shape == (512, 8) and V1.shape == (512, 8)
    assert np.all(U1 == 0.0)
    assert np.array_equal(V1, V2)
    gram = V1.T @ V1
    assert np.max(np.abs(gram - np.eye(8))) < 1e-14
    # Standardized coordinate vector preserves zeros and scales by 1/sqrt(8192)
    flat = standardize_factor_gradient(np.ones((512, 8)), np.zeros((512, 8)))
    assert flat.shape == (8192,)
    assert np.all(flat[4096:] == 0.0)
    assert abs(float(flat[0]) - 1.0 / (8192.0**0.5)) < 1e-15


def test_zero_delta_forward_and_initial_grad_u_nonzero_grad_v_zero() -> None:
    """At U=0, V!=0: forward is strictly identical to frozen W0; grad_U != 0; grad_V == 0."""
    model = TinyNumpyXCLIPConditioner(embed_dim=16, num_heads=4, rank=2, seed=42)
    rng = np.random.Generator(np.random.PCG64(101))
    E = rng.standard_normal((24, 16))
    I = rng.standard_normal((12, 16))
    q = rng.standard_normal(16)
    w = rng.standard_normal(24)

    # Forward with U=0, V=init vs U=0, V=0 must match identically
    sc_init, z_init = model.forward_direct(E, I, q)
    sc_zero, z_zero = model.forward_direct(E, I, q, U=np.zeros_like(model.U), V=np.zeros_like(model.V))
    assert np.max(np.abs(sc_init - sc_zero)) < 1e-15
    assert np.max(np.abs(z_init - z_zero)) < 1e-15

    # Analytical VJP at U=0, V!=0: grad_U must be non-zero, grad_V must be identically zero
    gU, gV = model.vjp_direct(E, I, q, w)
    assert float(np.linalg.norm(gU)) > 1e-5
    assert float(np.max(np.abs(gV))) == 0.0


def test_nonzero_dummy_factors_both_grad_u_and_grad_v_match_finite_diff() -> None:
    """With non-zero dummy U and V, BOTH grad_U and grad_V are non-zero and match central FD."""
    model = TinyNumpyXCLIPConditioner(embed_dim=16, num_heads=4, rank=2, seed=43)
    rng = np.random.Generator(np.random.PCG64(202))
    E = rng.standard_normal((18, 16))
    I = rng.standard_normal((8, 16))
    q = rng.standard_normal(16)
    w = rng.standard_normal(18)

    U_dummy = 0.1 * rng.standard_normal(model.U.shape)
    V_dummy = model.V + 0.05 * rng.standard_normal(model.V.shape)
    gU, gV = model.vjp_direct(E, I, q, w, U=U_dummy, V=V_dummy)

    assert float(np.linalg.norm(gU)) > 1e-4
    assert float(np.linalg.norm(gV)) > 1e-4

    eps = 1e-6
    for i in range(0, U_dummy.size, 5):
        dU = np.zeros_like(U_dummy)
        dU.reshape(-1)[i] = eps
        sp, _ = model.forward_direct(E, I, q, U=U_dummy + dU, V=V_dummy)
        sm, _ = model.forward_direct(E, I, q, U=U_dummy - dU, V=V_dummy)
        fd = float(np.dot(w, sp - sm) / (2.0 * eps))
        assert abs(gU.reshape(-1)[i] - fd) < 1e-7 * (1.0 + abs(fd))

    for i in range(0, V_dummy.size, 5):
        dV = np.zeros_like(V_dummy)
        dV.reshape(-1)[i] = eps
        sp, _ = model.forward_direct(E, I, q, U=U_dummy, V=V_dummy + dV)
        sm, _ = model.forward_direct(E, I, q, U=U_dummy, V=V_dummy - dV)
        fd = float(np.dot(w, sp - sm) / (2.0 * eps))
        assert abs(gV.reshape(-1)[i] - fd) < 1e-7 * (1.0 + abs(fd))


def test_h0_c_cache_matches_direct_replay_and_invalidates_on_v_change_or_grad_v() -> None:
    """h0/C fast path matches direct replay to <1e-12 AND strictly invalidates on V change or need_grad_v."""
    model = TinyNumpyXCLIPConditioner(embed_dim=16, num_heads=4, rank=2, seed=44)
    rng = np.random.Generator(np.random.PCG64(303))
    E = rng.standard_normal((32, 16))
    I = rng.standard_normal((12, 16))
    q = rng.standard_normal(16)
    w = rng.standard_normal(32)

    cache = model.build_h0_c_cache(E, I)
    assert cache.C_h.shape == (32, 4, 2)

    # 1. At U=0: forward and grad_U match direct replay
    sc_dir, z_dir = model.forward_direct(E, I, q)
    sc_hc, z_hc = model.forward_from_h0_c(cache, E, I, q)
    assert np.max(np.abs(sc_dir - sc_hc)) < 1e-13
    assert np.max(np.abs(z_dir - z_hc)) < 1e-13

    gU_dir, gV_dir = model.vjp_direct(E, I, q, w)
    gU_hc, gV_hc = model.vjp_from_h0_c(cache, E, I, q, w, need_grad_v=False)
    assert np.max(np.abs(gU_dir - gU_hc)) < 1e-12
    assert np.max(np.abs(gV_dir - gV_hc)) == 0.0

    # 2. Even with non-zero U (V unchanged, need_grad_v=False), forward & grad_U match direct replay
    U_nz = 0.08 * rng.standard_normal(model.U.shape)
    sc_dir2, _ = model.forward_direct(E, I, q, U=U_nz)
    sc_hc2, _ = model.forward_from_h0_c(cache, E, I, q, U=U_nz, need_grad_v=False)
    assert np.max(np.abs(sc_dir2 - sc_hc2)) < 1e-13
    gU_dir2, _ = model.vjp_direct(E, I, q, w, U=U_nz)
    gU_hc2, _ = model.vjp_from_h0_c(cache, E, I, q, w, U=U_nz, need_grad_v=False)
    assert np.max(np.abs(gU_dir2 - gU_hc2)) < 1e-12

    # 3. Changing V MUST invalidate C_h cache!
    V_modified = model.V + 1e-3 * rng.standard_normal(model.V.shape)
    with pytest.raises(RuntimeError, match="H0_C_CACHE_INVALIDATED"):
        model.forward_from_h0_c(cache, E, I, q, V=V_modified)
    with pytest.raises(RuntimeError, match="H0_C_CACHE_INVALIDATED"):
        model.vjp_from_h0_c(cache, E, I, q, w, V=V_modified)

    # 4. Requesting grad_V (two-factor training) MUST invalidate C_h cache!
    with pytest.raises(RuntimeError, match="H0_C_CACHE_INVALIDATED"):
        model.vjp_from_h0_c(cache, E, I, q, w, U=U_nz, need_grad_v=True)


def test_text_chunk_size_invariance() -> None:
    """Row independence: different chunk sizes yield identical scores and VJP gradients."""
    model = TinyNumpyXCLIPConditioner(embed_dim=16, num_heads=4, rank=2, seed=45)
    rng = np.random.Generator(np.random.PCG64(404))
    E = rng.standard_normal((29, 16))
    I = rng.standard_normal((10, 16))
    q = rng.standard_normal(16)
    w = rng.standard_normal(29)
    U_nz = 0.04 * rng.standard_normal(model.U.shape)

    sc_full, z_full = model.forward_direct(E, I, q, U=U_nz, chunk_size=None)
    gU_full, gV_full = model.vjp_direct(E, I, q, w, U=U_nz, chunk_size=None)

    for cs in (1, 3, 7, 16, 29):
        sc_c, z_c = model.forward_direct(E, I, q, U=U_nz, chunk_size=cs)
        gU_c, gV_c = model.vjp_direct(E, I, q, w, U=U_nz, chunk_size=cs)
        assert np.max(np.abs(sc_full - sc_c)) < 1e-14
        assert np.max(np.abs(z_full - z_c)) < 1e-14
        assert np.max(np.abs(gU_full - gU_c)) < 1e-13
        assert np.max(np.abs(gV_full - gV_c)) < 1e-13
