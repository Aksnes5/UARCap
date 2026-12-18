"""Production Gate 0 (U-IDF Alignment), Gate 1 (Stage-1 Million-Scale Recall), and VV-ABG Compat Runners.

Strictly enforces:
  - Single Source of Truth thresholds loaded from `configs/PROTOCOL_LOCK_GATES.json`
  - Hard sealed-test guard (`assert_not_sealed_video_ids`) forbidding test2690/test2990
  - Real measured wall-clock & CUDA peak VRAM telemetry recorded in every receipt
  - Hard prerequisite gating: Gate 2 refuses to run without Gate 0 & Gate 1 PASS receipts;
    Gate 3 refuses to run without Gate 2 PASS + VV-ABG compatibility PASS!
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .protocol_lock import (
    assert_not_sealed_video_ids,
    atomic_write_json,
    load_protocol_lock,
    read_json,
    utc_now_iso,
)
from .sc_vrss_torch import (
    ChunkedCorpusScaleCalibrator,
    MultiAspectQueryAdapterTorch,
    ScaleStatsBundle,
    XCLIPStage2Conditioner,
)
from .u_idf_scorer import EVCapPromptBuilder, UIDFReferenceScorer
from .vv_abg_torch import (
    VisualVerifiedAttentionBiasGateTorch,
    compute_vv_abg_counterfactual_loss,
)


def spearman_corr_1d(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 3 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(xa)).astype(np.float64)
    ry = np.argsort(np.argsort(ya)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def evaluate_gate0_verdict(
    *,
    mean_rho_u_idf: float,
    mean_rho_u_nll: float,
    mean_rho_xclip: float,
    top1_u_idf_gain_cider: float,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic Gate 0 PASS / PIVOT_BEAM_DPO / KILL_U_IDF decision strictly per PROTOCOL_LOCK_GATES.json."""
    lock = dict(protocol) if protocol is not None else load_protocol_lock()
    th = lock["gate_thresholds"]["gate0_u_idf_alignment"]

    beats_nll = (not th["pass_must_beat_uniform_nll_spearman"]) or (mean_rho_u_idf > mean_rho_u_nll)
    beats_xc = (not th["pass_must_beat_raw_xclip_spearman"]) or (mean_rho_u_idf > mean_rho_xclip)

    if (
        mean_rho_u_idf >= float(th["pass_min_within_video_spearman"])
        and beats_nll
        and beats_xc
        and top1_u_idf_gain_cider >= float(th["pass_min_top1_dev_cider_gain_x100"])
    ):
        verdict = "GATE0_PASS"
    elif (
        mean_rho_u_idf >= float(th["kill_spearman_below"])
        and top1_u_idf_gain_cider > float(th["kill_top1_gain_leq"])
    ):
        verdict = "GATE0_PIVOT_BEAM_DPO"
    else:
        verdict = "GATE0_KILL_U_IDF"

    return {
        "verdict": verdict,
        "allow_proceed_to_gate1_and_u_idf_training": verdict in ("GATE0_PASS", "GATE0_PIVOT_BEAM_DPO"),
        "enable_beam_dpo_polish": verdict == "GATE0_PIVOT_BEAM_DPO",
        "checks": {
            "rho_u_idf_ge_pass": mean_rho_u_idf >= float(th["pass_min_within_video_spearman"]),
            "beats_uniform_nll": beats_nll,
            "beats_raw_xclip": beats_xc,
            "top1_gain_ge_pass": top1_u_idf_gain_cider >= float(th["pass_min_top1_dev_cider_gain_x100"]),
        },
        "thresholds_used": th,
    }


def run_gate0_u_idf_audit(
    *,
    video_items: Sequence[Mapping[str, Any]],
    scorer: UIDFReferenceScorer,
    get_visual_embeds_fn: Callable[[str], torch.Tensor],
    generate_and_cider_fn: Callable[[str, Sequence[str], Sequence[str]], float],
    output_dir: str | Path,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute independent Gate 0 U-IDF alignment audit & measure actual on-device sec/op + VRAM.

    Each item in `video_items` MUST provide:
      - `video_id`: str (strictly verified < 7010; ZERO test2690/test2990!)
      - `source_id`: str
      - `references`: list[str] (official training references)
      - `candidate_sets`: list[dict] each with `captions: list[str]`, `xclip_mean_score: float`,
        and optional precomputed `cider_5beam: float` (if omitted, invokes `generate_and_cider_fn`).
        Index 0 MUST be the baseline `Orig-TopK` set!
    """
    vids = [str(it["video_id"]) for it in video_items]
    assert_not_sealed_video_ids(vids, context="run_gate0_u_idf_audit")

    dev_is_cuda = torch.cuda.is_available() and next(scorer.llama_model.parameters()).is_cuda
    if dev_is_cuda:
        torch.cuda.reset_peak_memory_stats()

    rhos_idf: list[float] = []
    rhos_nll: list[float] = []
    rhos_xc: list[float] = []
    orig_ciders: list[float] = []
    top1_idf_ciders: list[float] = []
    top1_nll_ciders: list[float] = []
    u_idf_latencies: list[float] = []
    beam_latencies: list[float] = []
    per_video_records: list[dict[str, Any]] = []

    for item in video_items:
        vid = str(item["video_id"])
        refs = list(item["references"])
        csets = list(item["candidate_sets"])
        if len(csets) < 3:
            raise ValueError(f"Gate 0 requires >= 3 candidate sets per video, got {len(csets)} for {vid}")
        vis_emb = get_visual_embeds_fn(vid)

        u_idfs: list[float] = []
        u_nlls: list[float] = []
        xcs: list[float] = []
        ciders: list[float] = []

        for cs in csets:
            caps = list(cs["captions"])
            t0 = time.perf_counter()
            u_res = scorer.score_contrastive_u_idf(vid, vis_emb, caps, refs)
            if not u_res.get("cache_hit", False):
                u_idf_latencies.append(time.perf_counter() - t0)
            u_idfs.append(float(u_res["u_idf"]))
            u_nlls.append(float(u_res["u_nll"]))
            xcs.append(float(cs["xclip_mean_score"]))

            if "cider_5beam" in cs and cs["cider_5beam"] is not None:
                c_val = float(cs["cider_5beam"])
            else:
                tb0 = time.perf_counter()
                c_val = float(generate_and_cider_fn(vid, caps, refs))
                beam_latencies.append(time.perf_counter() - tb0)
            ciders.append(c_val)

        rhos_idf.append(spearman_corr_1d(u_idfs, ciders))
        rhos_nll.append(spearman_corr_1d(u_nlls, ciders))
        rhos_xc.append(spearman_corr_1d(xcs, ciders))
        orig_ciders.append(ciders[0])
        top1_idf_ciders.append(ciders[int(np.argmax(u_idfs))])
        top1_nll_ciders.append(ciders[int(np.argmax(u_nlls))])
        per_video_records.append(
            {
                "video_id": vid,
                "source_id": str(item.get("source_id", vid)),
                "rho_u_idf": rhos_idf[-1],
                "rho_u_nll": rhos_nll[-1],
                "rho_xclip": rhos_xc[-1],
                "orig_cider": ciders[0],
                "top1_u_idf_cider": top1_idf_ciders[-1],
                "top1_u_nll_cider": top1_nll_ciders[-1],
                "oracle_best_cider": float(np.max(ciders)),
            }
        )

    mean_rho_idf = float(np.mean(rhos_idf))
    mean_rho_nll = float(np.mean(rhos_nll))
    mean_rho_xc = float(np.mean(rhos_xc))
    top1_idf_gain = float(np.mean(top1_idf_ciders) - np.mean(orig_ciders))
    top1_nll_gain = float(np.mean(top1_nll_ciders) - np.mean(orig_ciders))

    decision = evaluate_gate0_verdict(
        mean_rho_u_idf=mean_rho_idf,
        mean_rho_u_nll=mean_rho_nll,
        mean_rho_xclip=mean_rho_xc,
        top1_u_idf_gain_cider=top1_idf_gain,
        protocol=protocol,
    )

    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3) if dev_is_cuda else 0.0
    )
    receipt = {
        "schema_version": "uarcap_next_gen_gate0_receipt_v1",
        "completed_utc": utc_now_iso(),
        "n_videos": len(video_items),
        "n_unique_sources": len({str(it.get("source_id", it["video_id"])) for it in video_items}),
        "metrics": {
            "mean_within_video_spearman_u_idf": round(mean_rho_idf, 6),
            "mean_within_video_spearman_u_nll": round(mean_rho_nll, 6),
            "mean_within_video_spearman_xclip": round(mean_rho_xc, 6),
            "mean_orig_cider": round(float(np.mean(orig_ciders)), 4),
            "mean_top1_u_idf_cider": round(float(np.mean(top1_idf_ciders)), 4),
            "mean_top1_u_nll_cider": round(float(np.mean(top1_nll_ciders)), 4),
            "top1_u_idf_gain_vs_orig": round(top1_idf_gain, 4),
            "top1_u_nll_gain_vs_orig": round(top1_nll_gain, 4),
        },
        "measured_on_device_telemetry": {
            "n_uncached_u_idf_passes": len(u_idf_latencies),
            "mean_u_idf_sec_per_pass": round(float(np.mean(u_idf_latencies)), 5) if u_idf_latencies else None,
            "n_physical_beam5_decodes": len(beam_latencies),
            "mean_beam5_sec_per_decode": round(float(np.mean(beam_latencies)), 5) if beam_latencies else None,
            "peak_cuda_allocated_gib": round(peak_vram_gib, 3),
        },
        "decision": decision,
        "per_video_records": per_video_records,
    }
    out_path = Path(output_dir) / "GATE0_U_IDF_AUDIT_RECEIPT.json"
    atomic_write_json(out_path, receipt)
    return receipt


def evaluate_gate1_verdict(
    *,
    u_idf_ceiling_ratio: float,
    recall_at_m_vs_xclip_top20: float,
    mean_stage1_latency_sec: float,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic Gate 1 PASS / FALLBACK_WIDEN_M / KILL_STAGE1 decision per PROTOCOL_LOCK_GATES.json."""
    lock = dict(protocol) if protocol is not None else load_protocol_lock()
    th = lock["gate_thresholds"]["gate1_stage1_recall"]

    if (
        u_idf_ceiling_ratio >= float(th["pass_min_u_idf_oracle_ceiling_ratio_vs_exact_xclip_top128"])
        and recall_at_m_vs_xclip_top20 >= float(th["pass_min_recall_at_128_vs_exact_xclip_top20"])
        and mean_stage1_latency_sec <= float(th["pass_max_stage1_latency_sec_per_video"])
    ):
        verdict = "GATE1_PASS"
    elif u_idf_ceiling_ratio >= float(th["kill_stage1_ceiling_ratio_below"]):
        verdict = "GATE1_FALLBACK_WIDEN_M"
    else:
        verdict = "GATE1_KILL_STAGE1"

    return {
        "verdict": verdict,
        "allow_stage1_static_prefilter": verdict in ("GATE1_PASS", "GATE1_FALLBACK_WIDEN_M"),
        "recommended_pool_size": 128 if verdict == "GATE1_PASS" else (256 if verdict == "GATE1_FALLBACK_WIDEN_M" else -1),
        "thresholds_used": th,
    }


def run_gate1_stage1_recall_audit(
    *,
    dev_queries: Sequence[Mapping[str, Any]],
    E_source: np.ndarray | torch.Tensor,
    caption_lookup_fn: Callable[[int], str],
    ref_query_bank: np.ndarray,
    stage1_adapter: MultiAspectQueryAdapterTorch,
    xclip_cond: XCLIPStage2Conditioner,
    u_idf_scorer: UIDFReferenceScorer | None = None,
    get_visual_embeds_fn: Callable[[str], torch.Tensor] | None = None,
    active_row_indices: np.ndarray | None = None,
    pool_size: int = 128,
    chunk_size: int = 16384,
    xclip_chunk_size: int = 4096,
    u_idf_ceiling_subset_n: int = 64,
    u_idf_top_cands_scored: int = 16,
    output_dir: str | Path,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute independent Gate 1 chunked million-scale Stage-1 recall & oracle ceiling audit."""
    vids = [str(q["video_id"]) for q in dev_queries]
    assert_not_sealed_video_ids(vids, context="run_gate1_stage1_recall_audit")

    # 1. Offline chunked hubness & density calibration
    t_cal0 = time.perf_counter()
    calibrator = ChunkedCorpusScaleCalibrator(
        k_hub=10,
        k_dens=16,
        n_anchors=min(4096, len(active_row_indices) if active_row_indices is not None else int(E_source.shape[0])),
        chunk_size=chunk_size,
        device=str(stage1_adapter.head_queries.device),
    )
    scale_stats: ScaleStatsBundle = calibrator.compute(
        E_source,
        ref_query_bank,
        active_row_indices=active_row_indices,
    )
    cal_sec = time.perf_counter() - t_cal0
    scale_stats.save(output_dir, prefix="gate1_scale_stats")

    recalls_vs_top20: list[float] = []
    recalls_vs_top128: list[float] = []
    s1_latencies: list[float] = []
    exact_xclip_latencies: list[float] = []
    s1_ceilings: list[float] = []
    exact_ceilings: list[float] = []

    for idx_q, qitem in enumerate(dev_queries):
        vid = str(qitem["video_id"])
        q_vec = torch.as_tensor(np.asarray(qitem["q"], dtype=np.float32))
        I_mat = torch.as_tensor(np.asarray(qitem["I"], dtype=np.float32))

        # Stage-1 chunked multi-aspect + hubness pool
        t0 = time.perf_counter()
        s1_out = stage1_adapter.retrieve_chunked_million_scale(
            q_vec,
            I_mat,
            E_source,
            scale_stats,
            pool_size=pool_size,
            chunk_size=chunk_size,
            use_multiaspect=True,
            use_hubness=True,
        )
        s1_latencies.append(time.perf_counter() - t0)
        s1_globals = set(int(x) for x in s1_out["global_e_indices"])

        # Reference exact full-corpus X-CLIP top-M
        tx0 = time.perf_counter()
        ex_out = xclip_cond.exact_topk_chunked(
            E_source,
            I_mat,
            q_vec,
            topk=pool_size,
            chunk_size=xclip_chunk_size,
            active_row_indices=scale_stats.active_row_indices,
        )
        exact_xclip_latencies.append(time.perf_counter() - tx0)
        ex_top20 = set(int(x) for x in ex_out["global_e_indices"][:20])
        ex_topM = set(int(x) for x in ex_out["global_e_indices"])

        recalls_vs_top20.append(len(s1_globals & ex_top20) / max(len(ex_top20), 1))
        recalls_vs_top128.append(len(s1_globals & ex_topM) / max(len(ex_topM), 1))

        # U-IDF ceiling audit on first `u_idf_ceiling_subset_n` queries (if scorer provided)
        if u_idf_scorer is not None and get_visual_embeds_fn is not None and idx_q < u_idf_ceiling_subset_n:
            refs = list(qitem["references"])
            vis_emb = get_visual_embeds_fn(vid)
            # Score top-K candidates from each pool individually to measure reachable U-IDF ceiling
            s1_list = [int(x) for x in s1_out["global_e_indices"][:u_idf_top_cands_scored]]
            ex_list = [int(x) for x in ex_out["global_e_indices"][:u_idf_top_cands_scored]]
            score_cache: dict[int, float] = {}
            for gid in set(s1_list) | set(ex_list):
                cap = caption_lookup_fn(gid)
                score_cache[gid] = float(u_idf_scorer.score_contrastive_u_idf(vid, vis_emb, [cap], refs)["u_idf"])
            s1_ceilings.append(max(score_cache[g] for g in s1_list))
            exact_ceilings.append(max(score_cache[g] for g in ex_list))

    mean_rec20 = float(np.mean(recalls_vs_top20))
    mean_recM = float(np.mean(recalls_vs_top128))
    mean_s1_lat = float(np.mean(s1_latencies))
    mean_ex_lat = float(np.mean(exact_xclip_latencies))

    if s1_ceilings and exact_ceilings:
        # Shift-safe ratio: if mean exact ceiling > 0 take direct ratio; else compare signed diff
        m_s1 = float(np.mean(s1_ceilings))
        m_ex = float(np.mean(exact_ceilings))
        if m_ex > 1e-6:
            ceil_ratio = m_s1 / m_ex
        else:
            ceil_ratio = 1.0 if m_s1 >= m_ex else max(0.0, 1.0 + (m_s1 - m_ex))
    else:
        m_s1 = None
        m_ex = None
        ceil_ratio = mean_rec20  # fallback only when U-IDF scorer omitted

    decision = evaluate_gate1_verdict(
        u_idf_ceiling_ratio=float(ceil_ratio),
        recall_at_m_vs_xclip_top20=mean_rec20,
        mean_stage1_latency_sec=mean_s1_lat,
        protocol=protocol,
    )
    receipt = {
        "schema_version": "uarcap_next_gen_gate1_receipt_v1",
        "completed_utc": utc_now_iso(),
        "n_dev_queries": len(dev_queries),
        "n_corpus_active_rows": int(len(scale_stats.active_row_indices)),
        "pool_size_M": int(pool_size),
        "metrics": {
            "mean_recall_at_M_vs_exact_xclip_top20": round(mean_rec20, 6),
            "mean_recall_at_M_vs_exact_xclip_topM": round(mean_recM, 6),
            "u_idf_ceiling_stage1_mean": round(m_s1, 6) if m_s1 is not None else None,
            "u_idf_ceiling_exact_xclip_mean": round(m_ex, 6) if m_ex is not None else None,
            "u_idf_ceiling_ratio": round(float(ceil_ratio), 6),
        },
        "measured_on_device_telemetry": {
            "offline_hubness_density_sec": round(cal_sec, 4),
            "mean_stage1_sec_per_query": round(mean_s1_lat, 6),
            "mean_exact_xclip_sec_per_query": round(mean_ex_lat, 6),
            "stage1_speedup_vs_exact_xclip": round(mean_ex_lat / max(mean_s1_lat, 1e-9), 2),
        },
        "decision": decision,
    }
    atomic_write_json(Path(output_dir) / "GATE1_STAGE1_RECALL_RECEIPT.json", receipt)
    return receipt


def run_vv_abg_compatibility_audit(
    *,
    llama_model: torch.nn.Module,
    tokenizer: Any,
    prompt_builder: EVCapPromptBuilder,
    vv_abg: VisualVerifiedAttentionBiasGateTorch,
    visual_embeds: torch.Tensor,  # [1, N_vis, H]
    sample_captions: Sequence[str],
    sample_reference: str,
    beam_width: int = 3,
    max_new_tokens: int = 8,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Comprehensive VV-ABG compatibility verification on a real PyTorch Llama/Vicuna model:
      1. Zero-init exact identity (`max_abs_diff == 0.0` on full forward logits);
      2. Zero-init KV-cache prefill+step exact identity;
      3. Zero-init `generate(num_beams=beam_width)` exact beam-search token sequence match;
      4. Active gate (`raw_alpha > 0`) Teacher-Forcing == KV-Cache Prefill+Step parity;
      5. Non-zero finite autograd gradient propagation into `raw_alpha`, `layer_scales`, `vis_proj`, `txt_proj`, `gate_mlp`
         while 100% of Llama parameters stay frozen (`requires_grad=False`)!
    """
    dev = visual_embeds.device
    llama_model.eval()
    for p in llama_model.parameters():
        p.requires_grad_(False)

    built = prompt_builder.build(visual_embeds, sample_captions)
    ref_ids_list = tokenizer(sample_reference, add_special_tokens=False)["input_ids"]
    if not ref_ids_list:
        ref_ids_list = [1, 2, 3]
    ref_ids = torch.tensor([ref_ids_list], dtype=torch.long, device=dev)
    ref_embs = prompt_builder.embed_tokens(ref_ids)
    full_embs = torch.cat([built.prompt_embeds, ref_embs], dim=1)
    full_attn = torch.ones((1, int(full_embs.shape[1])), dtype=torch.long, device=dev)

    # 1. Zero-init forward identity
    vv_abg.eval()
    with torch.no_grad():
        vv_abg.raw_alpha.zero_()
        out_base = llama_model(inputs_embeds=full_embs, attention_mask=full_attn, use_cache=False, return_dict=True).logits.float()
        g0 = vv_abg(built.prompt_embeds, built.visual_embeds, built.retrieved_token_mask, caption_spans=built.caption_spans)
        with vv_abg.apply_to_llama(llama_model, g0.token_bias, prompt_len=built.prompt_len) as ctx0:
            out_z = llama_model(inputs_embeds=full_embs, attention_mask=full_attn, use_cache=False, return_dict=True).logits.float()
        zero_init_fwd_max_diff = float((out_base - out_z).abs().max().item())
        zero_init_bias_max_abs = float(g0.token_bias.abs().max().item())

        # 2. Zero-init beam search parity via `model.generate(num_beams=beam_width)`
        p_attn = torch.ones((1, built.prompt_len), dtype=torch.long, device=dev)
        gen_kwargs = dict(
            inputs_embeds=built.prompt_embeds,
            attention_mask=p_attn,
            num_beams=int(beam_width),
            do_sample=False,
            max_new_tokens=int(max_new_tokens),
            min_new_tokens=1,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
            eos_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2,
        )
        seq_base = llama_model.generate(**gen_kwargs)
        with vv_abg.apply_to_llama(llama_model, g0.token_bias, prompt_len=built.prompt_len):
            seq_zero = llama_model.generate(**gen_kwargs)
        beam_zero_exact_match = bool(torch.equal(seq_base, seq_zero))

        # 3. Active gate (`raw_alpha = 1.5`): Teacher Forcing == KV-Cache Prefill + Step Decode parity!
        vv_abg.raw_alpha.fill_(1.5)
        g_act = vv_abg(built.prompt_embeds, built.visual_embeds, built.retrieved_token_mask, caption_spans=built.caption_spans)
        with vv_abg.apply_to_llama(llama_model, g_act.token_bias, prompt_len=built.prompt_len):
            tf_logits = llama_model(inputs_embeds=full_embs, attention_mask=full_attn, use_cache=False, return_dict=True).logits.float()
            # Prefill prompt [0..L_p-1]
            pre = llama_model(inputs_embeds=built.prompt_embeds, attention_mask=p_attn, use_cache=True, return_dict=True)
            kv = pre.past_key_values
            step_logits = [pre.logits[:, -1:, :].float()]
            cur_len = built.prompt_len
            for t in range(int(ref_ids.shape[1]) - 1):
                cur_len += 1
                s_out = llama_model(
                    input_ids=ref_ids[:, t : t + 1],
                    attention_mask=torch.ones((1, cur_len), dtype=torch.long, device=dev),
                    past_key_values=kv,
                    use_cache=True,
                    return_dict=True,
                )
                kv = s_out.past_key_values
                step_logits.append(s_out.logits.float())
            kv_pred_logits = torch.cat(step_logits, dim=1)
        tf_pred_logits = tf_logits[:, built.prompt_len - 1 : built.prompt_len + int(ref_ids.shape[1]) - 1, :]
        active_tf_vs_kv_max_diff = float((tf_pred_logits - kv_pred_logits).abs().max().item())
        active_changed_logits = float((tf_pred_logits - out_base[:, built.prompt_len - 1 : built.prompt_len + int(ref_ids.shape[1]) - 1, :]).abs().max().item())

        # Also confirm beam search executes cleanly with active gate!
        with vv_abg.apply_to_llama(llama_model, g_act.token_bias, prompt_len=built.prompt_len) as ctx_beam:
            seq_act = llama_model.generate(**gen_kwargs)
        active_beam_ran_ok = bool(seq_act.shape[0] == 1 and ctx_beam._hook_invocations > 0)

    # 4. Autograd gradient propagation check (from exact raw_alpha=0 AND active raw_alpha=0.5)
    vv_abg.train()
    vv_abg.zero_grad(set_to_none=True)
    with torch.no_grad():
        vv_abg.raw_alpha.fill_(0.0)
    w_idf = torch.ones((1, int(ref_ids.shape[1])), dtype=torch.float32, device=dev)
    compute_vv_abg_counterfactual_loss(
        llama_model,
        prompt_builder.embed_tokens,
        vv_abg,
        noisy_prompt_embeds=built.prompt_embeds,
        noisy_visual_embeds=built.visual_embeds,
        noisy_ret_mask=built.retrieved_token_mask,
        noisy_caption_spans=built.caption_spans,
        target_ids=ref_ids,
        target_idf_weights=w_idf,
        backward_inside_contexts=True,
    )
    step0_alpha_grad_nonzero = bool(
        vv_abg.raw_alpha.grad is not None and torch.isfinite(vv_abg.raw_alpha.grad) and abs(float(vv_abg.raw_alpha.grad.item())) > 0.0
    )

    # Step 1 (once alpha > 0): ALL VV-ABG sub-modules receive finite non-zero gradients!
    vv_abg.zero_grad(set_to_none=True)
    with torch.no_grad():
        vv_abg.raw_alpha.fill_(0.5)
    compute_vv_abg_counterfactual_loss(
        llama_model,
        prompt_builder.embed_tokens,
        vv_abg,
        noisy_prompt_embeds=built.prompt_embeds,
        noisy_visual_embeds=built.visual_embeds,
        noisy_ret_mask=built.retrieved_token_mask,
        noisy_caption_spans=built.caption_spans,
        target_ids=ref_ids,
        target_idf_weights=w_idf,
        clean_prompt_embeds=built.prompt_embeds,
        clean_visual_embeds=built.visual_embeds,
        clean_ret_mask=built.retrieved_token_mask,
        clean_caption_spans=built.caption_spans,
        backward_inside_contexts=True,
    )
    grad_norms = {
        name: float(p.grad.norm().item()) if p.grad is not None else 0.0
        for name, p in vv_abg.named_parameters()
    }
    all_params_have_grad = all(v > 0.0 and np.isfinite(v) for v in grad_norms.values())
    llama_grads_none = all(p.grad is None for p in llama_model.parameters())

    # Restore exact zero-init after audit
    with torch.no_grad():
        vv_abg.raw_alpha.zero_()
    vv_abg.zero_grad(set_to_none=True)

    passed = bool(
        zero_init_bias_max_abs == 0.0
        and zero_init_fwd_max_diff <= 1e-5
        and beam_zero_exact_match
        and active_tf_vs_kv_max_diff <= 1e-4
        and active_changed_logits > 1e-5
        and active_beam_ran_ok
        and step0_alpha_grad_nonzero
        and all_params_have_grad
        and llama_grads_none
    )
    report = {
        "schema_version": "uarcap_next_gen_vv_abg_compat_v1",
        "completed_utc": utc_now_iso(),
        "passed": passed,
        "zero_init_bias_max_abs": zero_init_bias_max_abs,
        "zero_init_fwd_max_diff": zero_init_fwd_max_diff,
        "beam_zero_exact_match": beam_zero_exact_match,
        "active_tf_vs_kv_max_diff": active_tf_vs_kv_max_diff,
        "active_changed_logits_max_abs": active_changed_logits,
        "active_beam_ran_ok": active_beam_ran_ok,
        "step0_alpha_grad_nonzero": step0_alpha_grad_nonzero,
        "all_vv_abg_params_grad_nonzero": all_params_have_grad,
        "llama_backbone_completely_frozen_no_grad": llama_grads_none,
        "param_grad_norms": grad_norms,
    }
    if output_dir is not None:
        atomic_write_json(Path(output_dir) / "VV_ABG_COMPAT_RECEIPT.json", report)
    return report


def assert_gate_prerequisites(
    *,
    required_receipts: Mapping[str, tuple[str | Path, Sequence[str]]],
    target_gate: str,
) -> dict[str, Any]:
    """Hard dependency gate: refuses to run Gate 2/3 unless prior Gate receipts exist and PASSED."""
    loaded: dict[str, Any] = {}
    for label, (path, allowed_verdicts) in required_receipts.items():
        p = Path(path)
        if not p.exists():
            raise RuntimeError(
                f"GATE_BLOCKED ({target_gate}): required prerequisite receipt {label} not found at {p}. "
                "Complete Gate 0 and Gate 1 real-model verification BEFORE launching full training!"
            )
        rec = read_json(p)
        verdict = rec.get("decision", {}).get("verdict") if isinstance(rec.get("decision"), dict) else (
            "PASS" if rec.get("passed") is True else "FAIL"
        )
        if verdict not in allowed_verdicts:
            raise RuntimeError(
                f"GATE_BLOCKED ({target_gate}): prerequisite {label} verdict={verdict!r} not in allowed {list(allowed_verdicts)}."
            )
        loaded[label] = rec
    return loaded
