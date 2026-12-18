"""D08 Independent Numerical Acceptance Oracles Tests (G1-G7 + B2/B3)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from uarcap_v42_pilot.acceptance_oracles import (
    EXPECTED_XCLIP_K600_PARAMS,
    oracle_g1_xclip_identity_and_fp32,
    oracle_g2_chunk_tail_tie_and_mask,
    oracle_g3_shared_tail_vs_independent_direct,
    oracle_g4_low_rank_zero_nonzero_fd_and_cache,
    oracle_g5_q_analytical_vs_fd,
    oracle_g6_generator_b2_b3_contract,
    oracle_g7_memory_and_runtime_ledger,
)
from uarcap_v42_pilot.exact_pl_gradient import exact_pl_logit_coefficients
from uarcap_v42_pilot.generator_interface import FrozenGeneratorConfig


class _WhitespaceTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(str(text).split())))
from uarcap_v42_pilot.xclip_differentiable import TinyNumpyXCLIPConditioner, init_frozen_low_rank_factors


def test_g1_g2_g7_independent_oracles() -> None:
    rng = np.random.default_rng(101)
    s_ref = rng.normal(size=300)
    # G1 exact params pass vs wrong param count / missing key fail
    g1_ok = oracle_g1_xclip_identity_and_fp32(
        n_params=EXPECTED_XCLIP_K600_PARAMS,
        missing_keys=[],
        unexpected_keys=[],
        is_eval_mode=True,
        fp32_scores=s_ref,
        prod_scores=s_ref + 1e-5,
        peak_gib=12.0,
    )
    assert g1_ok["pass"] is True
    g1_bad = oracle_g1_xclip_identity_and_fp32(
        n_params=EXPECTED_XCLIP_K600_PARAMS - 1,
        missing_keys=["k0"],
        unexpected_keys=[],
        is_eval_mode=False,
        fp32_scores=s_ref,
        prod_scores=s_ref,
        peak_gib=12.0,
    )
    assert g1_bad["pass"] is False

    # G2 >= 257 texts with non-aligned tail chunk (259 % 128 == 3!) + tie break + mask
    n_txt = 259
    feats = rng.normal(size=(n_txt, 16))
    q = rng.normal(size=16)
    tids = [f"tid_{i:04d}" for i in range(n_txt)]
    sm = np.arange(n_txt) < 100

    def _single(idxs):
        return feats[list(idxs)] @ q

    def _chunked(idxs, csz):
        out = []
        for s in range(0, len(idxs), csz):
            out.append(feats[list(idxs[s : s + csz])] @ q)
        return np.concatenate(out, axis=0)

    g2_ok = oracle_g2_chunk_tail_tie_and_mask(
        score_single_batch_fn=_single, score_chunked_fn=_chunked, text_ids=tids, small_mask=sm, chunk_size=128
    )
    assert g2_ok["pass"] is True and g2_ok["tail_chunk_size"] == 3

    # G7 memory & runtime caps
    assert oracle_g7_memory_and_runtime_ledger(
        peak_allocated_gib=18.0, peak_reserved_gib=22.0, external_gpu_gib=1.0,
        total_process_peak_gib=25.0, continuous_elapsed_sec=120.0, projected_128_total_sec=5000.0
    )["pass"] is True
    assert oracle_g7_memory_and_runtime_ledger(
        peak_allocated_gib=18.0, peak_reserved_gib=45.0, external_gpu_gib=1.0,
        total_process_peak_gib=43.0, continuous_elapsed_sec=120.0, projected_128_total_sec=5000.0
    )["pass"] is False


def test_g3_g4_g5_independent_fd_and_cache_oracles() -> None:
    d, r, n_txt, m_vis = 8, 2, 16, 4
    rng = np.random.default_rng(2026)
    blk = TinyNumpyXCLIPConditioner(embed_dim=d, num_heads=2, rank=r, seed=17)
    U0, V0 = init_frozen_low_rank_factors(d, r, seed=421220)
    q_raw = rng.normal(size=d)
    q0 = q_raw / max(1e-12, float(np.linalg.norm(q_raw)))
    I_vis = rng.normal(size=(m_vis, d))
    E_mat = rng.normal(size=(n_txt, d))
    tau = 0.25
    slates = [(0, 1, 2, 3, 4), (1, 0, 5, 3, 4)]

    # Build scores & independent central-FD gradient oracle for G3
    sc0, z0 = blk.forward_direct(E_mat, I_vis, q_raw, U=U0, V=V0)
    th0 = np.concatenate([U0.reshape(-1), V0.reshape(-1)])

    def _eval_lp_slate(th_flat: np.ndarray, sl: tuple[int, ...]) -> float:
        U = th_flat[: d * r].reshape(d, r)
        V = th_flat[d * r :].reshape(d, r)
        sc, _ = blk.forward_direct(E_mat, I_vis, q_raw, U=U, V=V)
        lp, _ = exact_pl_logit_coefficients(sc, sl, tau)
        return float(lp)

    def _indep_fd_grad(sl: tuple[int, ...]) -> tuple[float, np.ndarray]:
        lp = _eval_lp_slate(th0, sl)
        g = np.zeros_like(th0)
        eps = 1e-6
        for i in range(th0.size):
            e = np.zeros_like(th0)
            e[i] = eps
            g[i] = (_eval_lp_slate(th0 + e, sl) - _eval_lp_slate(th0 - e, sl)) / (2.0 * eps)
        return lp, g

    def _vjp_s(ws: np.ndarray) -> np.ndarray:
        gU, gV = blk.vjp_direct(E_mat, I_vis, q_raw, ws, U=U0, V=V0)
        return np.concatenate([gU.reshape(-1), gV.reshape(-1)])

    mask = np.arange(n_txt) < 12
    g3 = oracle_g3_shared_tail_vs_independent_direct(
        scores=sc0, slates=slates, tau=tau, shared_tail_vjp_s=_vjp_s, independent_direct_grad_fn=_indep_fd_grad, active_mask=mask
    )
    assert g3["pass"] is True, g3

    # G4: zero U + non-zero U & V 3-direction central FD + bad-cache detection
    U_nz = rng.normal(scale=0.15, size=(d, r))
    th_nz = np.concatenate([U_nz.reshape(-1), V0.reshape(-1)])

    def _direct_grad(th_flat: np.ndarray) -> np.ndarray:
        U = th_flat[: d * r].reshape(d, r)
        V = th_flat[d * r :].reshape(d, r)
        sc, _ = blk.forward_direct(E_mat, I_vis, q_raw, U=U, V=V)
        _, c = exact_pl_logit_coefficients(sc, slates[0], tau)
        gU, gV = blk.vjp_direct(E_mat, I_vis, q_raw, c / tau, U=U, V=V)
        return np.concatenate([gU.reshape(-1), gV.reshape(-1)])

    g4_ok = oracle_g4_low_rank_zero_nonzero_fd_and_cache(
        eval_logp_at_theta=lambda th: _eval_lp_slate(th, slates[0]),
        grad_at_theta_direct=_direct_grad,
        theta_zero_u=th0,
        theta_nonzero_uv=th_nz,
        grad_at_theta_cached=_direct_grad,
    )
    assert g4_ok["pass"] is True and g4_ok["cache_equivalent"] is True

    # Bad cache -> forces fallback_to_direct_required=True!
    g4_bad_cache = oracle_g4_low_rank_zero_nonzero_fd_and_cache(
        eval_logp_at_theta=lambda th: _eval_lp_slate(th, slates[0]),
        grad_at_theta_direct=_direct_grad,
        theta_zero_u=th0,
        theta_nonzero_uv=th_nz,
        grad_at_theta_cached=lambda th: _direct_grad(th) * 0.5,
    )
    assert g4_bad_cache["pass"] is True and g4_bad_cache["cache_equivalent"] is False and g4_bad_cache["fallback_to_direct_required"] is True

    # G5: q analytical vs 3-direction central FD
    g5 = oracle_g5_q_analytical_vs_fd(scores=sc0, z_unit=z0, q_unit=q0, V_factor=V0, slate=slates[0], tau=tau)
    assert g5["pass"] is True, g5


def test_g6_forbids_fake_pass_when_server_b2_b3_references_missing() -> None:
    from uarcap_v42_pilot.atomic_io import sha256_text

    tmpl = "<Video><VideoHere></Video> \nSimilar videos show \n{}.\nThis video shows\n"
    cfg = FrozenGeneratorConfig(
        freeze_status="FROZEN_VERIFIED",
        profile_id="original_production_v3_beam5",
        prompt_template=tmpl,
        prompt_template_sha256=sha256_text(tmpl),
        decoder_engine="evcap_external/search.py:beam_search",
        beam_width=5,
        max_num_frames=16,
        do_sample=False,
        seed=42,
        precision_mode="fp16",
        context_window_tokens=2048,
        decode_reserve_tokens=32,
        visual_tokens=32,
        bos_tokens=1,
        checkpoint_sha256="a" * 64,
        full_model_weights_sha256="b" * 64,
        tokenizer_sha256="c" * 64,
        search_py_sha256="d" * 64,
    )
    tok = _WhitespaceTok()
    caps = ["a man plays guitar", "a dog runs", "a cat sleeps", "a bird flies", "a car drives"]

    # Missing B2/B3 server refs MUST NOT self-sign PASS!
    g6_blocked = oracle_g6_generator_b2_b3_contract(
        generator_config=cfg, tokenizer=tok, sample_captions=caps, require_server_b2_b3_evidence=True
    )
    assert g6_blocked["pass"] is False
    assert g6_blocked["status"] == "BLOCKED_PENDING_SERVER_REFERENCE"
    assert g6_blocked["extra_unbudgeted_decodes"] == 0

    # With matching B2 caption & matching [16, 32, 768] Q-Former online vs cached -> PASS!
    qf = np.ones((16, 32, 768), dtype=np.float32) * 0.5
    g6_pass = oracle_g6_generator_b2_b3_contract(
        generator_config=cfg,
        tokenizer=tok,
        sample_captions=caps,
        qformer_cached_arr=qf,
        qformer_online_arr=qf + 1e-5,
        b2_reference_caption="a man plays a guitar on stage",
        b2_observed_caption="a man plays a guitar on stage",
        require_server_b2_b3_evidence=True,
    )
    assert g6_pass["pass"] is True

    # Wrong Q-Former array (mismatch > 1e-3) -> FAIL!
    g6_bad_qf = oracle_g6_generator_b2_b3_contract(
        generator_config=cfg,
        tokenizer=tok,
        sample_captions=caps,
        qformer_cached_arr=qf,
        qformer_online_arr=qf + 0.25,
        b2_reference_caption="a man plays a guitar on stage",
        b2_observed_caption="a man plays a guitar on stage",
        require_server_b2_b3_evidence=True,
    )
    assert g6_bad_qf["pass"] is False and g6_bad_qf["b3_qformer_cache_vs_online"]["status"] == "FAIL"
