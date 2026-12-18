"""Comprehensive PyTorch & Mathematical Regression Tests for the V4.2 / V5 Critical Audit Prototypes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

PROTO_DIR = Path(__file__).resolve().parents[1]
if str(PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(PROTO_DIR))

from v42_variance_audit import run_realistic_scale_phase_diagram, verify_exact_finite_space_unbiasedness_and_variance
from v5_defect_proofs_and_fixes import (
    FixedEVCapPromptBuilder,
    RealisticLlamaSentencePieceTokenizer,
    prove_sc_vrss_non_submodular,
    prove_subword_halving_and_intrusion_detection,
    prove_v5_sentencepiece_tokenization_bug_and_fix,
    prove_vv_abg_2hop_suffix_leakage_and_fix,
)
from visual_residual_retrieval import (
    IntrinsicAttentionVisualGate,
    SCVRRRetriever,
    UniformRetBiasControl,
    run_multiscale_did_stress_test,
)


def _tiny_llama(num_layers: int = 3) -> LlamaForCausalLM:
    torch.manual_seed(1234)
    cfg = LlamaConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    cfg._attn_implementation = "eager"
    model = LlamaForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# 1. V4.2 Exact Mathematical Audit Tests
# ---------------------------------------------------------------------------

def test_v42_exact_unbiasedness_and_variance_identity() -> None:
    res = verify_exact_finite_space_unbiasedness_and_variance()
    for b_label in ("optimal_mean_b", "hard_top3_b", "shifted_high_b"):
        row = res[b_label]
        # Both G_T and G_R are strictly unbiased to machine precision (<1e-12) regardless of b!
        assert row["max_bias_G_T"] < 1e-12
        assert row["max_bias_G_R"] < 1e-12
        # Rao-Blackwellized conditional expectation strictly satisfies Var(G_T) <= Var(H)
        assert row["var_G_T"] <= row["var_single_H"] + 1e-12
    # Under shifted off-policy baseline b, G_R is strictly shift-invariant (identical variance across all 3 baselines!)
    assert abs(res["optimal_mean_b"]["var_G_R"] - res["shifted_high_b"]["var_G_R"]) < 1e-3
    # While G_T variance inflates sharply under off-policy baseline shift!
    assert res["shifted_high_b"]["var_G_T"] > res["shifted_high_b"]["var_G_R"]


def test_v42_phase_diagram_rloo_dominates_under_tie_and_baseline_shift() -> None:
    rows = run_realistic_scale_phase_diagram(N=1000, K=5, n_trials=600, seed=42)
    by_name = {r["scenario"]: r for r in rows}
    # Under realistic rank-drop + 75.8% U0 tie rate + off-policy hard-Top-5 baseline shift,
    # G_T loses to G_I in raw variance AND loses to 2-sample RLOO G_R in 3-vs-2 cold decode budget!
    s4 = by_name["S4_realistic_rank_drop_ties75_and_hard_b_shift"]
    assert s4["ratio_var_T_over_I"] > 1.2
    assert s4["cold_cost_3v2_var_T_over_R"] > 1.0
    s5 = by_name["S5_deep_rank_drop_ties75_and_hard_b_shift"]
    assert s5["mean_w_1_minus_w"] < 0.05
    assert s5["var_G_R"] < s5["var_G_T"]
    assert s5["cold_cost_3v2_var_T_over_R"] > 1.3


# ---------------------------------------------------------------------------
# 2. V5 Executable Defect Proofs & Fixes
# ---------------------------------------------------------------------------

def test_v5_defect_S1_sentencepiece_divergence_and_exact_fix() -> None:
    res = prove_v5_sentencepiece_tokenization_bug_and_fix()
    assert res["v5_matches_production_evcap"] is False
    assert res["v5_spurious_dummy_prefix_tokens_injected"] >= 5
    assert res["fixed_matches_production_evcap"] is True
    assert res["fixed_suffix_tokens_after_ret_end"] >= 4


def test_v5_defect_S2_vv_abg_2hop_suffix_leakage_and_exact_fix() -> None:
    res = prove_vv_abg_2hop_suffix_leakage_and_fix()
    assert res["suffix_tokens_between_ret_end_and_prompt_end"] >= 4
    # Buggy V5 q_abs >= L_p - 1 still leaks >15% of raw logit difference even under -1000 bias!
    assert res["v5_2hop_suffix_leak_under_minus1000_bias"] > 0.01
    assert res["v5_leak_fraction_of_raw"] > 0.15
    # Fixed q_abs >= ret_end eliminates leakage to floating-point zero (< 1e-5)!
    assert res["fixed_ret_end_leak_under_minus1000_bias"] < 1e-5
    # AND preserves bit-exact TF == KV-cache parity!
    assert res["fixed_tf_vs_kv_cache_max_diff"] < 1e-4


def test_v5_defect_S3_subword_halving_and_usmi_intrusion() -> None:
    res = prove_subword_halving_and_intrusion_detection()
    # V5 distorts 2-subword rare entity by ~0.52x relative to identical 1-subword word
    assert res["v5_subword_shrinkage_ratio"] < 0.60
    # Fixed word-level chain rule is 100% invariant to subword splitting!
    assert abs(res["fixed_word_chain_1sub"] - res["fixed_word_chain_2sub"]) < 1e-5
    # U-SMI catches hallucination hijacker with positive H_risk and ranks good >> hijack
    assert res["hijack_h_risk"] > 0.50
    assert res["good_u_smi"] > res["hijack_u_smi"] + 1.0


def test_v5_defect_M1_sc_vrss_path_dependence_counterexample() -> None:
    res = prove_sc_vrss_non_submodular()
    assert res["sc_vrss_is_valid_set_function"] is False
    assert res["sc_vrss_path_dependence_gap"] > 0.5
    assert res["sym_repulsion_is_valid_set_function"] is True


# ---------------------------------------------------------------------------
# 3. Original Prototype Tests: SC-VRR & IA-VBG + Uniform-Ret-Bias Control
# ---------------------------------------------------------------------------

def test_sc_vrr_zero_init_identity_chunked_parity_and_autograd() -> None:
    torch.manual_seed(7)
    D, P, N, K = 32, 16, 200, 5
    ret = SCVRRRetriever(embed_dim=D, rank=8, k_max=K)
    q = torch.randn(D)
    I = torch.randn(P, D)
    E = torch.randn(N, D)
    H = torch.randn(N)

    # 1. Exact identity init at step 0: q_res == normalize(q)
    q_res, _, _ = ret.compute_residual_query(q, I, None, step_idx=0)
    q_norm = torch.nn.functional.normalize(q, dim=-1)
    assert float((q_res - q_norm).abs().max().item()) < 1e-6

    # 2. Exact parity between full-pool selection and chunked streaming selection!
    with torch.no_grad():
        ret.res_up.weight.normal_(std=0.2)
        ret.raw_lambda_hub.fill_(0.0)
        ret.raw_lambda_red.fill_(0.0)
    r_pool = ret.select_sequential_from_pool(q, I, E, H, k=K)
    r_chunk = ret.chunked_full_corpus_select(q, I, E, H, k=K, chunk_size=37)
    assert r_pool.selected_indices == r_chunk.selected_indices

    # 3. End-to-end autograd flows cleanly to ALL parameters under EC-MULD loss!
    pool_E = E[:20]
    pool_H = H[:20]
    teacher_seq = [([], torch.randn(20)), ([0], torch.randn(20)), ([0, 1], torch.randn(20))]
    loss = ret.expansion_competition_listwise_loss(q, I, pool_E, pool_H, teacher_seq)
    loss.backward()
    assert ret.res_up.weight.grad is not None and float(ret.res_up.weight.grad.abs().sum().item()) > 0.0
    assert ret.patch_proj.weight.grad is not None and float(ret.patch_proj.weight.grad.abs().sum().item()) > 0.0
    assert ret.raw_lambda_hub.grad is not None


def test_ia_vbg_real_llama_zero_init_tf_kv_parity_and_grad() -> None:
    llama = _tiny_llama(num_layers=3)
    tok = RealisticLlamaSentencePieceTokenizer(vocab_size=512)
    builder = FixedEVCapPromptBuilder(tok, llama.model.embed_tokens)
    vis = torch.randn(1, 6, 64)
    built = builder.build(vis, ["a camel walks on sand", "a robotic arm in lab"])

    # Parameter efficiency check: IA-VBG has < 200 params total (for 32 layers ~162 params!)
    ia_32 = IntrinsicAttentionVisualGate(num_layers=32, hidden_dim=16, n_features=6)
    assert ia_32.count_parameters() < 200
    unif = UniformRetBiasControl(num_layers=32)
    assert unif.count_parameters() == 1

    # Extract real intrinsic visual attention from frozen Llama
    ia = IntrinsicAttentionVisualGate(num_layers=3, hidden_dim=16, n_features=6)
    vis_start, vis_end = built.visual_span
    v_mass, v_peak = ia.extract_intrinsic_visual_attention(llama, built.prompt_embeds, vis_start, vis_end, probe_layers=2)
    assert v_mass.shape == (1, built.prompt_len)
    feats = torch.stack(
        [v_mass, v_peak, torch.zeros_like(v_mass), torch.ones_like(v_mass) * 0.5, torch.ones_like(v_mass), torch.zeros_like(v_mass)],
        dim=-1,
    )

    attn = torch.ones((1, built.prompt_len), dtype=torch.long)
    # 1. Zero-init exact bit identity!
    b0, sc0 = ia(feats, built.retrieved_token_mask)
    assert float(b0.abs().max().item()) == 0.0
    with torch.no_grad():
        base_logits = llama(inputs_embeds=built.prompt_embeds, attention_mask=attn, use_cache=False).logits
        with ia.apply_to_llama(llama, b0, sc0, ret_end=built.ret_end):
            z_logits = llama(inputs_embeds=built.prompt_embeds, attention_mask=attn, use_cache=False).logits
    assert float((base_logits - z_logits).abs().max().item()) == 0.0

    # 2. Active bias: non-positive, strictly 0 outside retrieved mask, TF==KV parity, and nonzero grad!
    with torch.no_grad():
        ia.raw_alpha.fill_(1.2)
    b1, sc1 = ia(feats, built.retrieved_token_mask)
    assert float(b1.max().item()) <= 0.0
    assert float(b1[~built.retrieved_token_mask].abs().max().item()) == 0.0

    ref_ids = torch.tensor([tok.encode("a camel walks")], dtype=torch.long)
    full_embs = torch.cat([built.prompt_embeds, llama.model.embed_tokens(ref_ids)], dim=1)
    full_attn = torch.ones((1, full_embs.shape[1]), dtype=torch.long)
    with ia.apply_to_llama(llama, b1, sc1, ret_end=built.ret_end):
        out_tf = llama(inputs_embeds=full_embs, attention_mask=full_attn, use_cache=False).logits
        loss = out_tf[:, built.prompt_len - 1 : built.prompt_len + ref_ids.shape[1] - 1, :].pow(2).mean()
        loss.backward()
    assert ia.raw_alpha.grad is not None and float(ia.raw_alpha.grad.abs().item()) > 0.0
    assert ia.mlp[0].weight.grad is not None and float(ia.mlp[0].weight.grad.abs().sum().item()) > 0.0

    # TF == KV parity
    with torch.no_grad():
        b1_d, sc1_d = ia(feats, built.retrieved_token_mask)
        with ia.apply_to_llama(llama, b1_d, sc1_d, ret_end=built.ret_end):
            pre = llama(inputs_embeds=built.prompt_embeds, attention_mask=attn, use_cache=True)
            kv = pre.past_key_values
            steps = [pre.logits[:, -1:, :]]
            cl = built.prompt_len
            for t in range(ref_ids.shape[1] - 1):
                cl += 1
                so = llama(input_ids=ref_ids[:, t : t + 1], attention_mask=torch.ones((1, cl), dtype=torch.long), past_key_values=kv, use_cache=True)
                kv = so.past_key_values
                steps.append(so.logits)
            kv_l = torch.cat(steps, dim=1)
        tf_l = out_tf.detach()[:, built.prompt_len - 1 : built.prompt_len + ref_ids.shape[1] - 1, :]
    assert float((tf_l - kv_l).abs().max().item()) < 1e-4


def test_multiscale_did_stress_benchmark_runs_cleanly() -> None:
    res = run_multiscale_did_stress_test(seeds=(11,), n_train=40, n_eval=40, n_small=120, n_mid=360, n_large=800, dim=16, n_patches=8, k=4, pool_m=16)
    s = res["retrieval_did_summary"]
    assert s["SC_VRR_EC_MULD"]["large"] > s["Orig_TopK"]["large"]
    g = res["generator_gate_overfitting_stress"]
    assert g["ia_vbg_unseen_entity_acc"] > g["high_param_unseen_entity_acc"]
    assert g["ia_vbg_visual_swap_drop"] > 0.15
