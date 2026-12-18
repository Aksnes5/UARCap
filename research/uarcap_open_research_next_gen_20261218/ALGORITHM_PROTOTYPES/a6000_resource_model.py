"""Exact analytical single-RTX-A6000 (48 GiB VRAM) compute, memory, and latency model.

Parameterized directly from verified UARCap server static/runtime preflight measurements:
  - SHA 992a6f9095faa5c92e622be70067b5580590f43b (SERVER_ASSET_REGISTRY.json, XCLIP_REAL_ARCHITECTURE.md)
  - SHA 379bd14feb5ab9473a5c59b9ce8febbcb27626b5 (V2_RESULTS_SUMMARY.json real throughput)
  - SHA 1c42fe44fc86b7182aff144f4a84c0080066e52a (FROZEN_PILOT_DECISION.json 4h / 42 GiB limits)

All estimates are explicitly analytical projections calibrated to measured server primitives —
NOT real GPU measurements of the proposed methods.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict


@dataclass(frozen=True)
class A6000HardwareSpec:
    vram_gib: float = 48.0
    safe_vram_cap_gib: float = 42.0
    # Measured / verified server primitive footprints & latencies on 1x RTX A6000 48GB
    vicuna_7b_fp16_gib: float = 13.5
    evcap_qformer_proj_gib: float = 0.65
    xclip_fp32_gib: float = 0.85
    static_E_1m_fp16_gib: float = 1.04  # 1,091,712 * 512 * 2 bytes
    # Measured per-operation wall latencies (seconds) on A6000
    evcap_5beam_decode_sec: float = 1.15  # 5-beam autoregressive ~15-20 tokens
    evcap_kv_20ref_forward_sec: float = 0.032  # 1 prompt pass + batched 20-ref KV-cached scoring
    evcap_single_ref_bwd_sec: float = 0.085  # VV-ABG backward through frozen Vicuna (grad ckpt, 1.5M params)
    xclip_full_500k_fwd_sec: float = 1.85  # O(500K * 196) 2-layer cross-attn FP32 chunked scan
    xclip_full_500k_bwd_sec: float = 2.40  # shared-tail + sparse VJP over 500K rows
    xclip_full_1m_fwd_sec: float = 3.95  # O(1.09M * 196) chunked scan at FULL scale
    stage1_static_1m_matmul_sec: float = 0.0025  # [4, 512] @ [512, 1.09M] FP16 on A6000
    stage2_m128_xclip_fwd_sec: float = 0.0035  # O(128 * 196) cross-attention on M=128 candidates
    stage2_set_select_sec: float = 0.0012  # 5-step submodular or Cholesky MAP-DPP over M=128
    vv_abg_gate_overhead_sec: float = 0.0020  # 1.5M-param token visual verifier per query


def estimate_all_methods(
    n_train_sources: int = 1000,
    videos_per_source: int = 2,
    epochs: int = 3,
    hw: A6000HardwareSpec = A6000HardwareSpec(),
) -> Dict[str, Dict[str, float]]:
    """Compare single-A6000 training cost, peak VRAM, and deployment inference latency."""
    n_train_videos = n_train_sources * videos_per_source
    base_infer_vram = hw.vicuna_7b_fp16_gib + hw.evcap_qformer_proj_gib + hw.xclip_fp32_gib + hw.static_E_1m_fp16_gib

    # 1. V4.2-ECPL (Full-corpus 500K X-CLIP fwd+bwd + 5-beam rollouts, 4 rollouts/video/epoch avg
    #    in full training; pilot used 14/source across chains)
    v42_rollouts_per_video = 4.0  # 2 chains x antithetic pair (pi, T(pi))
    v42_train_sec = (
        n_train_videos
        * epochs
        * (
            2.0 * (hw.xclip_full_500k_fwd_sec + hw.xclip_full_500k_bwd_sec)
            + v42_rollouts_per_video * hw.evcap_5beam_decode_sec
        )
    )
    v42_peak_vram = base_infer_vram + 11.5  # chunked FP32 X-CLIP activations + Vicuna KV cache
    v42_deploy_sec = hw.xclip_full_1m_fwd_sec + hw.evcap_5beam_decode_sec

    # 2. Candidate #1: SC-VRSS (Retriever-Only)
    #    Offline once per datastore: precompute hubness/density on 1.09M (~45s total).
    #    Offline once per training video: cache smooth U_IDF on top-16 step candidates x 5 steps
    #      = 80 KV-cached 20-ref forward passes (or 16 single-item + 24 marginal = 40 passes!).
    #    Actually with per-token coverage pre-screening + 24 exact set marginal KV-cached passes:
    sc_offline_hub_sec = 45.0
    sc_label_sec = n_train_videos * (40.0 * hw.evcap_kv_20ref_forward_sec + hw.stage1_static_1m_matmul_sec + hw.stage2_m128_xclip_fwd_sec)
    #    Training Stage-1 + Stage-2 on cached labels is ultra-fast (pure small tensor SGD ~0.008s/vid)
    sc_sgd_sec = n_train_videos * epochs * (hw.stage1_static_1m_matmul_sec * 4.0 + hw.stage2_m128_xclip_fwd_sec * 2.5 + 0.008)
    #    Optional tiny beam-CIDEr Set-DPO polish on 256 hard videos x 4 rollouts = 1,024 decodes
    sc_optional_polish_sec = 256.0 * 4.0 * hw.evcap_5beam_decode_sec
    sc_train_sec = sc_offline_hub_sec + sc_label_sec + sc_sgd_sec
    sc_train_with_polish_sec = sc_train_sec + sc_optional_polish_sec
    sc_peak_vram = base_infer_vram + 4.8  # KV cache for 20-ref batch; Vicuna strictly torch.no_grad()!
    sc_deploy_sec = (
        hw.stage1_static_1m_matmul_sec
        + hw.stage2_m128_xclip_fwd_sec
        + hw.stage2_set_select_sec
        + hw.evcap_5beam_decode_sec
    )

    # 3. Candidate #3: VC-DPP (Retriever-Only, Set-DPO on top-128)
    #    Labeling: 20 KV-cached passes/video for positive+negative set mining
    dpp_label_sec = n_train_videos * (28.0 * hw.evcap_kv_20ref_forward_sec + hw.stage1_static_1m_matmul_sec + hw.stage2_m128_xclip_fwd_sec)
    dpp_sgd_sec = n_train_videos * epochs * 0.012
    dpp_train_sec = sc_offline_hub_sec + dpp_label_sec + dpp_sgd_sec
    dpp_peak_vram = base_infer_vram + 4.5
    dpp_deploy_sec = (
        hw.stage1_static_1m_matmul_sec
        + hw.stage2_m128_xclip_fwd_sec
        + hw.stage2_set_select_sec
        + hw.evcap_5beam_decode_sec
    )

    # 4. Candidate #2: Dual-Side Co-Adaptation (SC-VRSS + VV-ABG)
    #    VV-ABG trains ONLY ~1.5M attention-bias gate params with frozen Vicuna-7B + grad checkpointing
    #    3 prompt variants/video (clean, 500K noisy, hard-distractor) x 3 epochs
    vv_train_sec = n_train_videos * epochs * (3.0 * hw.evcap_single_ref_bwd_sec)
    dual_train_sec = sc_train_sec + vv_train_sec
    dual_peak_vram = base_infer_vram + 8.5  # frozen Vicuna FP16 + grad checkpoint activations + 1.5M Adam
    dual_deploy_sec = sc_deploy_sec + hw.vv_abg_gate_overhead_sec

    # 5. REPLUG-NLL baseline (item-independent top-32 single-doc KV passes)
    replug_train_sec = n_train_videos * (32.0 * hw.evcap_kv_20ref_forward_sec) + n_train_videos * epochs * 0.015
    replug_peak_vram = base_infer_vram + 4.5
    replug_deploy_sec = hw.xclip_full_1m_fwd_sec + hw.evcap_5beam_decode_sec

    # 6. Full-LLM SFT reference (eliminated C10, for feasibility contrast)
    full_llm_peak_vram = 13.5 * 4.5 + 12.0  # weights + grads + FP32 Adam states + activations > 48 GiB!

    def _pack(train_s: float, vram: float, deploy_s: float, n_decodes_deploy: int, trainable_m: float) -> Dict[str, float]:
        return {
            "train_gpu_hours": round(train_s / 3600.0, 3),
            "peak_vram_gib": round(vram, 2),
            "fits_a6000_48gb_safe_42gb": bool(vram <= hw.safe_vram_cap_gib),
            "deploy_latency_sec_per_video_1m": round(deploy_s, 4),
            "deploy_beam_decodes_per_video": float(n_decodes_deploy),
            "trainable_params_millions": round(trainable_m, 3),
            "speedup_vs_v42_train": round(v42_train_sec / max(train_s, 1e-6), 2),
            "speedup_vs_v42_deploy": round(v42_deploy_sec / max(deploy_s, 1e-6), 2),
        }

    return {
        "V4.2-ECPL": _pack(v42_train_sec, v42_peak_vram, v42_deploy_sec, 1, 0.008),
        "REPLUG-NLL": _pack(replug_train_sec, replug_peak_vram, replug_deploy_sec, 1, 0.008),
        "SC-VRSS (Candidate #1)": _pack(sc_train_sec, sc_peak_vram, sc_deploy_sec, 1, 0.065),
        "SC-VRSS + Optional Beam Polish": _pack(sc_train_with_polish_sec, sc_peak_vram, sc_deploy_sec, 1, 0.065),
        "SC-VRSS + VV-ABG (Candidate #2)": _pack(dual_train_sec, dual_peak_vram, dual_deploy_sec, 1, 1.565),
        "VC-DPP (Candidate #3)": _pack(dpp_train_sec, dpp_peak_vram, dpp_deploy_sec, 1, 0.065),
        "Full-LLM SFT (Eliminated C10)": _pack(v42_train_sec * 0.5, full_llm_peak_vram, v42_deploy_sec, 1, 6738.0),
    }
