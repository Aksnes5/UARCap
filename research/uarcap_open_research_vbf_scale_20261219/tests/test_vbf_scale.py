"""Comprehensive Mathematical, Real-Llama/Vicuna, Separated-Ledger, and CPU Corpus-Scaling Tests for `VBF-Scale`."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

_PKG_ROOT = Path(__file__).resolve().parents[1]
_RESEARCH_ROOT = _PKG_ROOT.parent
for _p in (
    _PKG_ROOT / "src",
    _PKG_ROOT / "scripts",
    _RESEARCH_ROOT / "uarcap_next_gen_pytorch" / "src",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from uarcap_next_gen.gpu_ledger import (  # noqa: E402
    PersistentGPUBudgetLedger,
    create_gate_authorization_payload,
    load_and_verify_gpu_authorization,
)
from uarcap_next_gen.u_idf_scorer import EVCapPromptBuilder, TrainingCorpusIDF  # noqa: E402

from uarcap_vbf_scale import (  # noqa: E402
    SRNetConfig,
    ScaleRobustSubmodularRetriever,
    UVBF_CACHE_SALT,
    UVBF_CACHE_SCHEMA_VERSION,
    UVBFUtilityScorer,
    VBFDecodeConfig,
    compute_corpus_geometry_stats,
    compute_submodular_set_value,
    compute_vbf_token_discrimination_auroc,
    gram_schmidt_logdet_gains,
    naive_blind_cad_logprobs,
    run_gate_vbf0_probe,
    run_vbf_scale_factorial_shootout,
    select_qb_norm_mmr,
    select_topk_raw,
    temporal_facility_location_gains,
    vbf_beam_search_decode,
    vbf_calibrate_next_token_logprobs,
)
import uarcap_vbf_scale_cli as vbf_cli  # noqa: E402


def _load_real_vicuna_tokenizer():
    tok_dir = os.environ.get("V5_VICUNA_TOKENIZER_DIR", r"D:\Antigravity\vicuna_tokenizer_cache")
    if Path(tok_dir).exists():
        from transformers import LlamaTokenizer

        tok = LlamaTokenizer.from_pretrained(tok_dir, local_files_only=True)
        tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        return tok, True
    raise RuntimeError(f"Real Vicuna tokenizer directory missing at {tok_dir}; set V5_VICUNA_TOKENIZER_DIR.")


def _build_tiny_real_llama(vocab_size: int, *, attn_impl: str = "eager", seed: int = 20261219) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=int(vocab_size),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    cfg._attn_implementation = attn_impl
    model = LlamaForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _overlap_f1_scorer(preds, refs_map):
    out = {}
    for vid, pred in preds.items():
        pw = set(str(pred).lower().split())
        best = 0.0
        for r in refs_map[vid]:
            rw = set(str(r).lower().split())
            if not pw or not rw:
                continue
            inter = len(pw & rw)
            f1 = 2.0 * inter / float(len(pw) + len(rw))
            if f1 > best:
                best = f1
        out[vid] = round(best * 100.0, 6)
    return out


# ---------------------------------------------------------------------------
# 1. Mathematical Proofs for SR-Net (Theorem 1: Exact Submodularity & Schur DPP)
# ---------------------------------------------------------------------------

def test_sr_net_schur_logdet_exact_and_submodularity_theorem():
    torch.manual_seed(42)
    M, D, T_w = 24, 32, 4
    eps = 0.05
    alpha_cov = 0.35
    alpha_dpp = 0.25

    E = F.normalize(torch.randn(M, D, dtype=torch.float64), p=2, dim=-1)
    F_w = F.normalize(torch.randn(T_w, D, dtype=torch.float64), p=2, dim=-1)
    u_mat = torch.clamp(E @ F_w.T, min=0.0)
    w_t = torch.tensor([0.35, 0.25, 0.20, 0.20], dtype=torch.float64)
    base_rel = torch.rand(M, dtype=torch.float64)  # strictly >= 0

    # A. Verify Schur complement identity matches direct slogdet to < 1e-10 in float64!
    for sel in ([], [2], [2, 7], [2, 7, 13, 19]):
        schur_gains = gram_schmidt_logdet_gains(E, sel, eps=eps)
        if sel:
            G_S = E[sel] @ E[sel].T
            _, ld_S = torch.linalg.slogdet(torch.eye(len(sel), dtype=torch.float64) + (1.0 / eps) * G_S)
        else:
            ld_S = torch.tensor(0.0, dtype=torch.float64)
        for i in range(M):
            if i in sel:
                continue
            S_plus = sel + [i]
            G_p = E[S_plus] @ E[S_plus].T
            _, ld_p = torch.linalg.slogdet(torch.eye(len(S_plus), dtype=torch.float64) + (1.0 / eps) * G_p)
            exact_gain = 0.5 * float((ld_p - ld_S).item())
            assert abs(float(schur_gains[i].item()) - exact_gain) < 1e-10

    # B. Verify exact Monotonicity & Diminishing Returns across 50 random (A subset B, x) triples!
    rng = np.random.default_rng(1234)
    for _ in range(50):
        perm = rng.permutation(M).tolist()
        sz_a = int(rng.integers(0, 3))
        sz_b = int(rng.integers(sz_a + 1, 6))
        A = perm[:sz_a]
        B = perm[:sz_b]
        x = perm[sz_b]

        f_A = compute_submodular_set_value(
            base_relevance=base_rel, u_mat=u_mat, window_weights=w_t, pool_embs_unit=E,
            selected_indices=A, alpha_cov=alpha_cov, alpha_dpp=alpha_dpp, dpp_eps=eps,
        )
        f_Ax = compute_submodular_set_value(
            base_relevance=base_rel, u_mat=u_mat, window_weights=w_t, pool_embs_unit=E,
            selected_indices=A + [x], alpha_cov=alpha_cov, alpha_dpp=alpha_dpp, dpp_eps=eps,
        )
        f_B = compute_submodular_set_value(
            base_relevance=base_rel, u_mat=u_mat, window_weights=w_t, pool_embs_unit=E,
            selected_indices=B, alpha_cov=alpha_cov, alpha_dpp=alpha_dpp, dpp_eps=eps,
        )
        f_Bx = compute_submodular_set_value(
            base_relevance=base_rel, u_mat=u_mat, window_weights=w_t, pool_embs_unit=E,
            selected_indices=B + [x], alpha_cov=alpha_cov, alpha_dpp=alpha_dpp, dpp_eps=eps,
        )
        gain_A = f_Ax - f_A
        gain_B = f_Bx - f_B
        assert gain_A >= -1e-12, "Monotonicity violated!"
        assert gain_B >= -1e-12, "Monotonicity violated!"
        assert gain_A >= gain_B - 1e-10, f"Submodularity violated: gain_A={gain_A} < gain_B={gain_B}"

        # Also check step marginal matches exact global difference!
        cov_g = float(temporal_facility_location_gains(u_mat, w_t, B)[x].item())
        dpp_g = float(gram_schmidt_logdet_gains(E, B, eps=eps)[x].item())
        step_total = float(base_rel[x].item()) + alpha_cov * cov_g + alpha_dpp * dpp_g
        assert abs(step_total - gain_B) < 1e-10


def test_sr_net_dpp_beats_pairwise_mmr_on_subspace_redundancy():
    # e1=(1,0,0), e2=(0,1,0), e_mix=(1/sqrt2, 1/sqrt2, 0) lies 100% in span(e1, e2), e_new=(0,0,1) orthogonal!
    s2 = 1.0 / math.sqrt(2.0)
    E = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [s2, s2, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    gains = gram_schmidt_logdet_gains(E, [0, 1], eps=0.05)
    g_mix = float(gains[2].item())
    g_new = float(gains[3].item())
    # Pairwise max cosine for e_mix is only 0.707, leaving ~29% unpenalized; DPP collapses e_mix to ~0.34 vs 1.52!
    assert g_mix < 0.36
    assert g_new > 1.50
    assert (g_new - g_mix) > 1.15


def test_sr_net_zero_init_chunked_parity_and_gradients():
    torch.manual_seed(7)
    sr = ScaleRobustSubmodularRetriever(SRNetConfig(embed_dim=64, rank=8))
    # Exact parameter count check: 2 * 64 * 8 + 7 scalar parameters = 1031
    assert sr.count_trainable_params() == 2 * 64 * 8 + 7

    # Production default param count (embed_dim=512, rank=32): 2*512*32 + 7 = 32,775 (~33K params!)
    sr_prod = ScaleRobustSubmodularRetriever(SRNetConfig(embed_dim=512, rank=32))
    assert sr_prod.count_trainable_params() == 32775

    # Exact zero-init B=0 identity
    q = torch.randn(64)
    assert torch.allclose(sr.adapt_query(q), F.normalize(q, p=2, dim=-1), atol=1e-6)

    # Chunked million-scale retrieval exact parity vs single-chunk scan
    N = 100
    rng = np.random.default_rng(11)
    E = rng.normal(size=(N, 64)).astype(np.float32)
    tw = torch.randn(4, 64)
    act = np.arange(10, 90, dtype=np.int64)
    hz = rng.normal(size=(len(act),)).astype(np.float32)
    dz = rng.normal(size=(len(act),)).astype(np.float32)
    el = np.abs(rng.normal(size=(len(act),))).astype(np.float32)

    s_full = sr.retrieve_chunked_corpus(
        q_global=q, temporal_windows=tw, E_source=E, active_row_indices=act,
        hubness_z_active=hz, density_z_active=dz, excess_len_active=el, k=5, pool_m=24, chunk_size=1000,
    )
    s_chunk = sr.retrieve_chunked_corpus(
        q_global=q, temporal_windows=tw, E_source=E, active_row_indices=act,
        hubness_z_active=hz, density_z_active=dz, excess_len_active=el, k=5, pool_m=24, chunk_size=13,
    )
    assert s_full == s_chunk

    # Live gradient flow to adapter_A, adapter_B, and all calibrated scalars
    pool_embs = torch.as_tensor(E[:10])
    marg_u = torch.tensor([0.8, 0.3, -0.5, 0.1, -0.2, 0.4, 0.0, -0.7, 0.2, 0.6], dtype=torch.float32)
    loss = sr.listwise_distillation_loss(
        q_global=q,
        temporal_windows=tw,
        pool_embs=pool_embs,
        pool_hubness_z=torch.randn(10),
        pool_density_z=torch.randn(10),
        pool_excess_len=torch.rand(10),
        teacher_steps=[([], marg_u, list(range(10))), ([0], marg_u, list(range(1, 10)))],
    )
    loss.backward()
    assert sr.adapter_B.weight.grad is not None and float(sr.adapter_B.weight.grad.abs().sum().item()) > 0.0
    assert sr.raw_alpha_cov.grad is not None and float(sr.raw_alpha_cov.grad.abs().item()) > 0.0
    assert sr.raw_alpha_dpp.grad is not None and float(sr.raw_alpha_dpp.grad.abs().item()) > 0.0
    assert sr.raw_alpha_len.grad is not None and float(sr.raw_alpha_len.grad.abs().item()) > 0.0


# ---------------------------------------------------------------------------
# 2. Mathematical Counterexample Proof: VBF-Decode vs Naive Blind-CAD
# ---------------------------------------------------------------------------

def test_vbf_decode_counterexample_beats_naive_blind_cad_and_protects_eos():
    # Vocab: [0: "camel" (true rare entity), 1: "laboratory" (hallucination), 2: "background" (boilerplate), 3: EOS, 4: "animal" (generic)]
    lp_m0 = F.log_softmax(torch.tensor([-8.0, -7.5, -3.0, -1.5, -2.5]), dim=-1)
    lp_ms = F.log_softmax(torch.tensor([-0.3, -0.4, -1.0, -4.5, -3.0]), dim=-1)
    lp_v0 = F.log_softmax(torch.tensor([-2.5, -10.5, -3.0, -1.5, -1.0]), dim=-1)
    lp_vs = F.log_softmax(torch.tensor([-0.1, -1.0, -1.0, -4.5, -2.5]), dim=-1)

    # Naive Blind-CAD crushes true rare entity "camel"!
    cad_lp = naive_blind_cad_logprobs(lp_vs, lp_v0, lp_ms, lp_m0, beta=1.0)
    assert int(torch.argmax(cad_lp).item()) != 0, "Expected Naive Blind-CAD to destroy high-consensus true rare entity!"
    assert float(cad_lp[0].item()) < float(cad_lp[4].item()) - 3.0

    # VBF-Decode preserves "camel", blocks "laboratory", attenuates boilerplate, and protects EOS!
    cfg = VBFDecodeConfig(tau_v=0.5, kappa_v=1.0, eta_neg=0.8, eos_max_drop=0.0)
    vbf_lp, diag = vbf_calibrate_next_token_logprobs(lp_vs, lp_v0, lp_m0, eos_token_ids=[3], cfg=cfg)

    assert float(diag["g_vis"][0].item()) > 0.98, "True rare entity must get near-1.0 visual gate!"
    assert float(diag["g_vis"][1].item()) < 0.05, "Hallucinated entity must be strongly blocked!"
    assert float(diag["g_vis"][2].item()) < 0.45, "Neutral boilerplate must be attenuated!"
    assert float(diag["delta_tilde"][3].item()) == pytest.approx(0.0, abs=1e-6), "EOS must be protected from verbosity suppression!"
    # "camel" wins cleanly over "laboratory" and "background" under VBF-Decode!
    assert float(vbf_lp[0].item()) > float(vbf_lp[1].item()) + 6.0
    assert float(vbf_lp[0].item()) > float(vbf_lp[2].item()) + 1.0
    # And EOS probability stays MUCH higher than standard uncalibrated (v, S)!
    assert float(vbf_lp[3].item()) > float(lp_vs[3].item()) + 2.0


def test_vbf_token_auroc_exactness_and_ties():
    r_perf = compute_vbf_token_discrimination_auroc([2.0, 3.0, 4.0], [-2.0, -1.0, 0.0], pass_threshold=0.70)
    assert r_perf["auroc"] == pytest.approx(1.0, abs=1e-6) and r_perf["pass"] is True

    r_tie = compute_vbf_token_discrimination_auroc([1.0, 1.0], [1.0, 1.0], pass_threshold=0.70)
    assert r_tie["auroc"] == pytest.approx(0.5, abs=1e-6) and r_tie["pass"] is False

    # Verify against explicit O(n_pos * n_neg) pair counting with ties
    pos = [1.5, 0.5, -0.2, 2.0]
    neg = [0.5, -1.0, 0.0, -0.2, 1.0]
    u = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                u += 1.0
            elif p == n:
                u += 0.5
    exact = u / float(len(pos) * len(neg))
    r_mix = compute_vbf_token_discrimination_auroc(pos, neg, pass_threshold=0.70)
    assert r_mix["auroc"] == pytest.approx(exact, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Real HuggingFace LlamaForCausalLM (eager & sdpa) + Real Vicuna Tokenizer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_real_llama_vicuna_uvbf_scorer_and_vbf_beam_search(tmp_path, attn_impl):
    tok, is_real = _load_real_vicuna_tokenizer()
    assert is_real
    llama = _build_tiny_real_llama(len(tok), attn_impl=attn_impl, seed=101)
    pb = EVCapPromptBuilder(tok, llama.model.embed_tokens)

    refs = {
        "video100": ["a camel walks across the desert sand", "a brown camel walking in desert"],
        "video101": ["a man plays volleyball on a beach", "people playing volleyball outdoors"],
    }
    idf = TrainingCorpusIDF.fit_from_training_references(refs, ["video100", "video101"])
    scorer = UVBFUtilityScorer(
        llama, tok, idf, pb, lambda_intrusion=1.5, lambda_eos=0.5, cache_dir=tmp_path / f"cache_{attn_impl}"
    )

    vis = torch.randn(1, 32, 64) * 0.1
    mean_vis = torch.randn(1, 32, 64) * 0.1

    # U-VBF scoring + cache isolation verification
    r1 = scorer.score_utility("video100", vis, ["a camel walks across sand", "a robotic arm in a laboratory"], refs["video100"])
    assert r1["schema"] == UVBF_CACHE_SCHEMA_VERSION
    assert r1["salt"] == UVBF_CACHE_SALT
    assert r1["cache_hit"] is False
    assert r1["eos_suppression"] >= 0.0
    assert r1["n_watch_tokens"] > 0

    r2 = scorer.score_utility("video100", vis, ["a camel walks across sand", "a robotic arm in a laboratory"], refs["video100"])
    assert r2["cache_hit"] is True
    assert r2["u_vbf"] == r1["u_vbf"]

    # VBF-Decode 3-branch KV-cached 5-beam search + bit-exact passthrough verification!
    p_vs = pb.build(vis, ["a camel walks across sand"]).prompt_embeds
    p_v0 = pb.build(vis, []).prompt_embeds
    p_m0 = pb.build(mean_vis, []).prompt_embeds

    cfg_pass = VBFDecodeConfig(num_beams=3, max_new_tokens=6, disabled_passthrough=True)
    dec_p1 = vbf_beam_search_decode(
        llama, tok, prompt_embeds_vs=p_vs, prompt_embeds_v0=p_v0, prompt_embeds_m0=p_m0, cfg=cfg_pass, record_token_traces=False
    )
    dec_p2 = vbf_beam_search_decode(
        llama, tok, prompt_embeds_vs=p_vs, prompt_embeds_v0=p_v0, prompt_embeds_m0=p_m0, cfg=cfg_pass, record_token_traces=True
    )
    assert dec_p1["raw_token_ids"] == dec_p2["raw_token_ids"]
    assert dec_p1["raw_score"] == pytest.approx(dec_p2["raw_score"], abs=1e-6)
    assert len(dec_p2["token_traces"]) == len(dec_p2["raw_token_ids"])

    cfg_vbf = VBFDecodeConfig(num_beams=3, max_new_tokens=6, disabled_passthrough=False)
    dec_vbf = vbf_beam_search_decode(
        llama, tok, prompt_embeds_vs=p_vs, prompt_embeds_v0=p_v0, prompt_embeds_m0=p_m0, cfg=cfg_vbf, record_token_traces=True
    )
    assert isinstance(dec_vbf["caption"], str)
    assert len(dec_vbf["raw_token_ids"]) >= 1


# ---------------------------------------------------------------------------
# 4. End-to-End Gate VBF-0, 2x2 Factorial, Separated Ledger, Mid-Epoch Resume & CLI
# ---------------------------------------------------------------------------

def test_end_to_end_gate_vbf0_factorial_ledger_and_mid_epoch_resume(tmp_path):
    tok, _ = _load_real_vicuna_tokenizer()
    llama = _build_tiny_real_llama(len(tok), attn_impl="eager", seed=202)
    pb = EVCapPromptBuilder(tok, llama.model.embed_tokens)

    rng = np.random.default_rng(77)
    D = 32
    N_corpus = 24
    E_source = rng.normal(size=(N_corpus, D)).astype(np.float32)
    corpus_caps = [
        f"a person doing activity {i} in the studio with bright lights and detailed background"
        if i >= 10
        else f"a camel walks on sand {i}"
        for i in range(N_corpus)
    ]
    small_rows = np.arange(0, 10, dtype=np.int64)
    large_rows = np.arange(0, N_corpus, dtype=np.int64)

    def _mk_vid(vid: str, src: str):
        return {
            "video_id": vid,
            "source_id": src,
            "q_global": rng.normal(size=(D,)).astype(np.float32),
            "temporal_windows": rng.normal(size=(4, D)).astype(np.float32),
            "visual_embeds": torch.randn(1, 32, 64) * 0.1,
            "references": ["a camel walks on sand", "brown camel in desert"],
            "retrieved_captions": [corpus_caps[0], corpus_caps[12]],
        }

    train_vids = [_mk_vid(f"video{100 + i}", f"src_tr_{i}") for i in range(3)]
    dev_vids = [_mk_vid(f"video{500 + i}", f"src_dv_{i}") for i in range(2)]

    # Guard 1: Sealed test video7010 MUST raise!
    with pytest.raises(RuntimeError, match="SEALED_TEST_VIOLATION"):
        run_gate_vbf0_probe(
            llama_model=llama, tokenizer=tok, prompt_builder=pb, scorer_fn=_overlap_f1_scorer,
            probe_videos=[_mk_vid("video7010", "s_test")], mean_visual_embeds=torch.randn(1, 32, 64) * 0.1,
            output_dir=tmp_path / "sealed_fail", n_boot=50,
        )

    # Guard 2: Train/dev source leakage MUST raise!
    refs_all = {v["video_id"]: v["references"] for v in train_vids + dev_vids}
    idf = TrainingCorpusIDF.fit_from_training_references(refs_all, [v["video_id"] for v in train_vids])
    uvbf = UVBFUtilityScorer(llama, tok, idf, pb, cache_dir=tmp_path / "uvbf_cache")

    with pytest.raises(RuntimeError, match="SOURCE_LEAKAGE_DETECTED"):
        run_vbf_scale_factorial_shootout(
            llama_model=llama, tokenizer=tok, prompt_builder=pb, uvbf_scorer=uvbf, scorer_fn=_overlap_f1_scorer,
            E_source=E_source, corpus_captions=corpus_caps, small_active_rows=small_rows, large_active_rows=large_rows,
            train_videos=train_vids, dev_videos=[{**dev_vids[0], "source_id": "src_tr_0"}],
            output_dir=tmp_path / "leak_fail", sr_cfg=SRNetConfig(embed_dim=D, rank=4),
            vbf_cfg=VBFDecodeConfig(num_beams=2, max_new_tokens=4), n_epochs=1, n_boot=50,
        )

    # Gate VBF-0 probe with ledger (LLM backward == 0, Retriever backward == 0)
    auth_g0 = create_gate_authorization_payload(
        authorized_gate="gate_vbf0_probe",
        max_wall_seconds=3600.0,
        max_beam5_decodes=10,
        max_u_idf_passes=0,
        max_llm_backward_steps=0,
        max_retriever_backward_steps=0,
    )
    ledger_g0 = PersistentGPUBudgetLedger.from_authorization(tmp_path / "ledger_g0.json", auth_g0)
    rep_g0 = run_gate_vbf0_probe(
        llama_model=llama, tokenizer=tok, prompt_builder=pb, scorer_fn=_overlap_f1_scorer,
        probe_videos=dev_vids, mean_visual_embeds=torch.randn(1, 32, 64) * 0.1,
        vbf_cfg=VBFDecodeConfig(num_beams=2, max_new_tokens=4),
        ledger=ledger_g0, output_dir=tmp_path / "g0_out", n_boot=50,
    )
    assert rep_g0["ledger_snapshot"]["counts"]["physical_beam5_decodes"] == 4
    assert rep_g0["ledger_snapshot"]["counts"]["physical_llm_backward_steps"] == 0
    assert rep_g0["ledger_snapshot"]["counts"]["physical_retriever_backward_steps"] == 0

    # Factorial Shootout: deliberate mid-training BUDGET_STOP after epoch 1 -> exact resume!
    shoot_dir = tmp_path / "factorial_out"
    ledger_path = tmp_path / "ledger_fact.json"
    # 3 train videos * 1 epoch = 3 retriever backward steps -> stops cleanly at epoch 2 step 1!
    auth_tight = create_gate_authorization_payload(
        authorized_gate="vbf_scale_factorial_shootout",
        max_wall_seconds=3600.0,
        max_beam5_decodes=500,
        max_u_idf_passes=500,
        max_llm_backward_steps=0,
        max_retriever_backward_steps=3,
    )
    ledger_tight = PersistentGPUBudgetLedger.from_authorization(ledger_path, auth_tight)
    with pytest.raises(RuntimeError, match="physical_retriever_backward_steps"):
        run_vbf_scale_factorial_shootout(
            llama_model=llama, tokenizer=tok, prompt_builder=pb, uvbf_scorer=uvbf, scorer_fn=_overlap_f1_scorer,
            E_source=E_source, corpus_captions=corpus_caps, small_active_rows=small_rows, large_active_rows=large_rows,
            train_videos=train_vids, dev_videos=dev_vids, output_dir=shoot_dir,
            sr_cfg=SRNetConfig(embed_dim=D, rank=4), vbf_cfg=VBFDecodeConfig(num_beams=2, max_new_tokens=4),
            ledger=ledger_tight, k_eval=3, pool_m_eval=10, n_epochs=2, max_teacher_steps_per_video=1,
            n_pool_train=6, n_boot=50,
        )
    # Verify atomic epoch-1 checkpoint exists and frozen LLM backward is STILL 0!
    assert (shoot_dir / "checkpoints" / "sr_net_inprogress.pt").exists()
    persisted = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert persisted["counts"]["physical_llm_backward_steps"] == 0
    assert persisted["counts"]["physical_retriever_backward_steps"] == 3

    # Raise ONLY retriever backward cap in ledger to 6 and resume seamlessly!
    persisted["limits"]["max_retriever_backward_steps"] = 6
    ledger_path.write_text(json.dumps(persisted, indent=2), encoding="utf-8")
    ledger_resumed = PersistentGPUBudgetLedger.from_authorization(ledger_path, auth_tight)
    rep = run_vbf_scale_factorial_shootout(
        llama_model=llama, tokenizer=tok, prompt_builder=pb, uvbf_scorer=uvbf, scorer_fn=_overlap_f1_scorer,
        E_source=E_source, corpus_captions=corpus_caps, small_active_rows=small_rows, large_active_rows=large_rows,
        train_videos=train_vids, dev_videos=dev_vids, output_dir=shoot_dir,
        sr_cfg=SRNetConfig(embed_dim=D, rank=4), vbf_cfg=VBFDecodeConfig(num_beams=2, max_new_tokens=4),
        ledger=ledger_resumed, k_eval=3, pool_m_eval=10, n_epochs=2, max_teacher_steps_per_video=1,
        n_pool_train=6, n_boot=50,
    )
    assert rep["resumed_from_epoch"] == 1
    assert len(rep["loss_history"]) == 2
    assert rep["ledger_snapshot"]["counts"]["physical_llm_backward_steps"] == 0
    assert rep["ledger_snapshot"]["counts"]["physical_retriever_backward_steps"] == 6
    assert rep["ledger_snapshot"]["retriever_backward_by_arm"]["sr_net_u_vbf"] == 6
    assert "corpus_scaling_did_vbf_scale_vs_orig" in rep["paired_comparisons"]

    # CLI verify-protocol + issue-auth smoke test
    vp_out = tmp_path / "vp.json"
    assert vbf_cli.main(["verify-protocol", "--out-json", str(vp_out)]) == 0
    vp_data = json.loads(vp_out.read_text(encoding="utf-8"))
    assert vp_data["status"] == "PROTOCOL_VERIFIED"
    assert vp_data["sr_net_trainable_params"] == 32775

    auth_out = tmp_path / "issued_auth.json"
    assert vbf_cli.main(
        [
            "issue-auth",
            "--gate", "vbf_scale_factorial_shootout",
            "--out-file", str(auth_out),
            "--max-wall-seconds", "18000",
            "--max-beam5-decodes", "2560",
            "--max-u-idf-passes", "16384",
            "--max-llm-backward-steps", "0",
            "--max-retriever-backward-steps", "4096",
        ]
    ) == 0
    ver = load_and_verify_gpu_authorization(auth_out, expected_gate="vbf_scale_factorial_shootout")
    assert ver["limits"]["max_llm_backward_steps"] == 0
    assert ver["limits"]["max_retriever_backward_steps"] == 4096


# ---------------------------------------------------------------------------
# 5. Controlled CPU Corpus-Scaling Stress Benchmark (NOT Real GPU CIDEr!)
# ---------------------------------------------------------------------------

def test_controlled_cpu_corpus_scaling_stress_benchmark(tmp_path):
    """Controlled CPU verification modeling the exact two scaling pathologies found in our 3,660-video audit:
      - Large corpus (`1,500` items) adds BOTH true rare-entity multi-facet captions AND dense verbose hubs!
      - Small corpus (`120` items) is clean & concise, missing ~50% of rare video facets.
    Verifies `SR-Net` turns corpus scaling POSITIVE where original cosine top-5 collapses into redundant hubs!
    """
    rng = np.random.default_rng(20261219)
    torch.manual_seed(20261219)
    D = 32
    n_facets = 16
    facet_basis = rng.normal(size=(n_facets, D)).astype(np.float32)
    facet_basis /= np.linalg.norm(facet_basis, axis=1, keepdims=True)
    hub_dir = rng.normal(size=(D,)).astype(np.float32)
    hub_dir /= np.linalg.norm(hub_dir)

    # Build nested corpus: rows 0..119 = clean small corpus (covers facets 0..7 only, concise 9w)
    # rows 120..1499 = large expansion adding:
    #   - 200 true rare-entity captions covering ALL facets 0..15 (concise 10w)
    #   - 1,180 verbose dense hub distractors aligned with `hub_dir` + weak facet overlap (22w boilerplate!)
    embs = []
    caps = []
    is_hub = []
    cap_facet = []
    for i in range(120):
        f = i % 8
        e = facet_basis[f] + 0.15 * rng.normal(size=(D,)).astype(np.float32)
        embs.append(e / np.linalg.norm(e))
        caps.append(f"short clean caption showing event facet_{f} clearly here now")
        is_hub.append(False)
        cap_facet.append(f)
    for i in range(200):
        f = i % n_facets
        e = facet_basis[f] + 0.12 * rng.normal(size=(D,)).astype(np.float32)
        embs.append(e / np.linalg.norm(e))
        caps.append(f"rare accurate video caption describing target event facet_{f} today")
        is_hub.append(False)
        cap_facet.append(f)
    for i in range(1180):
        f = i % n_facets
        # High cosine to EVERY query that has slight hub component, dense redundant cluster, 22 words verbose!
        e = 0.82 * hub_dir + 0.35 * facet_basis[f] + 0.05 * rng.normal(size=(D,)).astype(np.float32)
        embs.append(e / np.linalg.norm(e))
        caps.append(
            "this is a very long verbose background tutorial studio video clip showing general scene details "
            "with bright camera lighting and text overlay"
        )
        is_hub.append(True)
        cap_facet.append(-1)

    E_source = np.stack(embs, axis=0).astype(np.float32)
    small_rows = np.arange(0, 120, dtype=np.int64)
    large_rows = np.arange(0, len(embs), dtype=np.int64)

    # Generate 40 train + 40 dev multi-facet videos (each has 3 temporal windows covering 3 distinct facets!)
    def _gen_videos(n_v: int):
        vids = []
        for _ in range(n_v):
            fs = rng.choice(n_facets, size=3, replace=False).tolist()
            tw = np.stack([facet_basis[f] + 0.08 * rng.normal(size=(D,)).astype(np.float32) for f in fs], axis=0)
            tw /= np.linalg.norm(tw, axis=1, keepdims=True)
            # Global query slightly contaminated by generic studio/hub direction (realistic X-CLIP hubness!)
            qg = 0.55 * tw.mean(axis=0) + 0.55 * hub_dir
            qg /= np.linalg.norm(qg)
            vids.append({"facets": set(fs), "tw": tw, "q_global": qg.astype(np.float32)})
        return vids

    train_v = _gen_videos(40)
    dev_v = _gen_videos(40)
    q_bank = np.stack([v["q_global"] for v in train_v], axis=0)
    hub_s, dens_s, len_s = compute_corpus_geometry_stats(E_source[small_rows], q_bank, [caps[i] for i in small_rows])
    hub_l, dens_l, len_l = compute_corpus_geometry_stats(E_source[large_rows], q_bank, [caps[i] for i in large_rows])

    # Controlled proxy utility = 2.0 * unique_true_facets_covered - 0.8 * hub_intrusions - 0.1 * excess_len
    def _proxy_utility(rows: list[int], target_facets: set[int]) -> tuple[float, float, float, float]:
        covered = set()
        n_hub = 0
        tot_w = 0
        for r in rows:
            tot_w += len(caps[r].split())
            if is_hub[r]:
                n_hub += 1
            elif cap_facet[r] in target_facets:
                covered.add(cap_facet[r])
        rec = len(covered) / float(len(target_facets))
        hub_rate = n_hub / float(len(rows))
        mean_w = tot_w / float(len(rows))
        util = 2.0 * rec - 1.2 * hub_rate - 0.04 * max(0.0, mean_w - 11.0)
        return util, rec, hub_rate, mean_w

    # Train SR-Net via sequential marginal proxy utility distillation
    sr = ScaleRobustSubmodularRetriever(SRNetConfig(embed_dim=D, rank=8))
    opt = torch.optim.AdamW(sr.parameters(), lr=2e-2, weight_decay=1e-4)
    for _ep in range(6):
        for v in train_v:
            # Build 12-item candidate pool (top-4 raw + top-4 hub-calibrated + 4 true-facet items)
            raw_t = select_topk_raw(v["q_global"], E_source, large_rows, k=4)
            cal_t = select_qb_norm_mmr(v["q_global"], E_source, large_rows, hub_l, k=4, pool_m=48)
            pool = list(dict.fromkeys(raw_t + cal_t + rng.choice(320, size=6, replace=False).tolist()))[:12]
            pref: list[int] = []
            steps = []
            cur_u = 0.0
            for _st in range(2):
                cands = [i for i in range(len(pool)) if i not in pref]
                mu = torch.zeros((len(pool),), dtype=torch.float32)
                best_i, best_u = cands[0], -1e9
                for ci in cands:
                    u_val, _, _, _ = _proxy_utility([pool[p] for p in pref + [ci]], v["facets"])
                    mu[ci] = u_val - cur_u
                    if u_val > best_u:
                        best_u, best_i = u_val, ci
                steps.append((list(pref), mu, cands))
                pref.append(best_i)
                cur_u = best_u

            opt.zero_grad()
            loss = sr.listwise_distillation_loss(
                q_global=torch.as_tensor(v["q_global"]),
                temporal_windows=torch.as_tensor(v["tw"]),
                pool_embs=torch.as_tensor(E_source[pool]),
                pool_hubness_z=torch.as_tensor(hub_l[pool]),
                pool_density_z=torch.as_tensor(dens_l[pool]),
                pool_excess_len=torch.as_tensor(len_l[pool]),
                teacher_steps=steps,
            )
            loss.backward()
            opt.step()

    sr.eval()

    def _eval(method: str, act_rows, hz, dz, el):
        vals = []
        for v in dev_v:
            if method == "orig":
                rows = select_topk_raw(v["q_global"], E_source, act_rows, k=5)
            elif method == "qb_norm_mmr":
                rows = select_qb_norm_mmr(v["q_global"], E_source, act_rows, hz, k=5, pool_m=48)
            else:
                rows = sr.retrieve_chunked_corpus(
                    q_global=torch.as_tensor(v["q_global"]),
                    temporal_windows=torch.as_tensor(v["tw"]),
                    E_source=E_source, active_row_indices=act_rows,
                    hubness_z_active=hz, density_z_active=dz, excess_len_active=el, k=5, pool_m=48,
                )
            vals.append(_proxy_utility(rows, v["facets"]))
        arr = np.asarray(vals)
        return {
            "proxy_utility": round(float(arr[:, 0].mean()), 4),
            "facet_recall": round(float(arr[:, 1].mean()), 4),
            "hub_intrusion_rate": round(float(arr[:, 2].mean()), 4),
            "mean_caption_words": round(float(arr[:, 3].mean()), 2),
        }

    res = {
        "note": "CPU_CONTROLLED_SYNTHETIC_NOT_GPU_CIDER",
        "small": {
            "orig": _eval("orig", small_rows, hub_s, dens_s, len_s),
            "qb_norm_mmr": _eval("qb_norm_mmr", small_rows, hub_s, dens_s, len_s),
            "sr_net": _eval("sr_net", small_rows, hub_s, dens_s, len_s),
        },
        "large": {
            "orig": _eval("orig", large_rows, hub_l, dens_l, len_l),
            "qb_norm_mmr": _eval("qb_norm_mmr", large_rows, hub_l, dens_l, len_l),
            "sr_net": _eval("sr_net", large_rows, hub_l, dens_l, len_l),
        },
    }
    print("\nCONTROLLED_CPU_SCALING_STRESS:", json.dumps(res, indent=2))
    # Original top-5 collapses when corpus scales up due to hubs; SR-Net turns scaling strictly POSITIVE!
    orig_scale_delta = res["large"]["orig"]["proxy_utility"] - res["small"]["orig"]["proxy_utility"]
    sr_scale_delta = res["large"]["sr_net"]["proxy_utility"] - res["small"]["sr_net"]["proxy_utility"]
    assert orig_scale_delta < 0.0, f"Expected orig collapse on noisy large corpus, got {orig_scale_delta}"
    assert sr_scale_delta > 0.35, f"Expected SR-Net strong positive corpus scaling, got {sr_scale_delta}"
    assert res["large"]["sr_net"]["proxy_utility"] > res["large"]["qb_norm_mmr"]["proxy_utility"] + 0.10
    assert res["large"]["sr_net"]["hub_intrusion_rate"] < 0.05
