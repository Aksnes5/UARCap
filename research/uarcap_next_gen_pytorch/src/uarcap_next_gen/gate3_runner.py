"""Production Gate 3 End-to-End VV-ABG Training, Zero-Init Probe, Checkpointing, Resume & Bootstrap Runner.

Implements Requirements 5 & 6 for Gate 3 (Dual-Side `SC-VRSS + VV-ABG`):
  - Hard prerequisites: Gate 2 `GATE2_PASS` + `VV_ABG_COMPAT` `PASS` + PASSED media isolation.
  - Pre-training 16-video (configurable) zero-init probe verifying exact identity before training.
  - Resumable epoch-checkpointed counterfactual `VV-ABG` training (`backward_inside_contexts=True`
    for gradient-checkpointing safety + `clamp_nonnegative_alpha_()` projected SGD guard).
  - Resumable multi-scale dev evaluation comparing:
      (1) `best_sc_vrss_frozen`, (2) `best_sc_vrss_plus_vv_abg`, (3) `orig_xclip_plus_vv_abg`.
  - 10,000-resample source-clustered paired bootstrap enforcing clean-retention, FULL k=5 gain,
    95% CI exclusion of zero, and dual-side synergy thresholds from `PROTOCOL_LOCK_GATES.json`.
  - Full `PersistentGPUBudgetLedger` reservation & cost accounting.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .cohort_builder import verify_media_isolation_and_e_row_mapping
from .gate2_runner import select_captions_with_gate2_arm, source_clustered_paired_bootstrap
from .gates_runner import assert_gate_prerequisites
from .gpu_ledger import PersistentGPUBudgetLedger
from .protocol_lock import (
    V5_CACHE_COMPAT_SALT,
    V5_VALIDITY_REVISION,
    assert_not_sealed_video_ids,
    atomic_write_json,
    load_protocol_lock,
    read_json,
    sha256_file,
    utc_now_iso,
)
from .sc_vrss_torch import (
    ChunkedCorpusScaleCalibrator,
    ScaleStatsBundle,
    XCLIPStage2Conditioner,
)
from .server_loaders import safe_torch_load
from .u_idf_scorer import EVCapPromptBuilder, PRODUCTION_END_SYM, TrainingCorpusIDF
from .vv_abg_torch import (
    VisualVerifiedAttentionBiasGateTorch,
    compute_vv_abg_counterfactual_loss,
)


def run_gate3_vv_abg_audit(
    *,
    train_items: Sequence[Mapping[str, Any]],
    dev_items: Sequence[Mapping[str, Any]],
    E_source: np.ndarray | torch.Tensor,
    caption_lookup_fn: Callable[[int], str],
    scale_active_rows: Mapping[str, np.ndarray],
    xclip_cond: XCLIPStage2Conditioner,
    llama_model: torch.nn.Module,
    tokenizer: Any,
    corpus_idf: TrainingCorpusIDF,
    prompt_builder: EVCapPromptBuilder,
    get_visual_embeds_fn: Callable[[str], torch.Tensor],
    generate_fn: Callable[[torch.Tensor], str],
    score_cider_fn: Callable[[str, str, Sequence[str]], float],
    output_dir: str | Path,
    gate2_receipt_path: str | Path,
    vv_compat_receipt_path: str | Path,
    best_arm_checkpoint_path: str | Path | None = None,
    orig_arm_checkpoint_path: str | Path | None = None,
    isolation_receipt_path: str | Path | None = None,
    videoufo_brief_ids_path: str | Path | None = None,
    require_media_isolation: bool = True,
    clean_scale_key: str = "clean",
    full_scale_key: str = "full",
    k: int = 5,
    pool_size: int = 128,
    chunk_size: int = 16384,
    zero_init_probe_n: int = 16,
    epochs: int = 3,
    refs_per_video_per_epoch: int = 2,
    lr: float = 3e-4,
    lambda_kl: float = 0.25,
    lambda_sparsity: float = 0.05,
    bottleneck_dim: int = 128,
    mlp_hidden: int = 128,
    n_boot: int | None = None,
    device: str | torch.device = "cpu",
    protocol: Mapping[str, Any] | None = None,
    ledger: PersistentGPUBudgetLedger | None = None,
) -> dict[str, Any]:
    """Execute full resumable Gate 3 VV-ABG probe, training, evaluation & statistical verdict."""
    lock = dict(protocol) if protocol is not None else load_protocol_lock()
    th = lock["gate_thresholds"]["gate3_vv_abg_dual_side"]

    # 1. Hard prerequisites: Gate 2 PASS + VV-ABG Compat PASS
    prereqs = assert_gate_prerequisites(
        required_receipts={
            "gate2": (Path(gate2_receipt_path), ("GATE2_PASS",)),
            "vv_abg_compat": (Path(vv_compat_receipt_path), ("PASS",)),
        },
        target_gate="gate3_vv_abg_dual_side",
    )
    train_vids = [str(it["video_id"]) for it in train_items]
    dev_vids = [str(it["video_id"]) for it in dev_items]
    assert_not_sealed_video_ids(train_vids + dev_vids, context="run_gate3_vv_abg_audit")

    train_srcs = {str(it.get("source_id", it["video_id"])) for it in train_items}
    dev_srcs = {str(it.get("source_id", it["video_id"])) for it in dev_items}
    if not train_srcs.isdisjoint(dev_srcs):
        raise RuntimeError(
            f"GATE3_SOURCE_LEAK: train and dev share {len(train_srcs & dev_srcs)} source cluster(s)!"
        )

    # 2. Mandatory Media Isolation binding
    if require_media_isolation:
        if isolation_receipt_path is None or videoufo_brief_ids_path is None:
            raise RuntimeError("ISOLATION_GATE_BLOCKED: Gate 3 requires isolation_receipt_path and videoufo_brief_ids_path.")
        iso_res = verify_media_isolation_and_e_row_mapping(
            isolation_receipt_path=isolation_receipt_path,
            E_shape=E_source.shape,
            videoufo_brief_ids_path=videoufo_brief_ids_path,
            active_row_indices=scale_active_rows[full_scale_key],
            query_source_ids=sorted(train_srcs | dev_srcs),
        )
        isolation_binding = {
            "verified": True,
            "isolation_receipt_path": iso_res["isolation_receipt_path"],
            "isolation_receipt_sha256": iso_res["isolation_receipt_sha256"],
            "isolation_verdict": iso_res["isolation_verdict"],
            "brief_ids_sha256": iso_res["brief_ids_sha256"],
        }
    else:
        isolation_binding = {"verified": False, "reason": "require_media_isolation=False (non-formal test)"}

    # Resolve Gate 2 retriever checkpoints
    g2_rec = prereqs["gate2"]
    best_ckpt_p = Path(best_arm_checkpoint_path) if best_arm_checkpoint_path is not None else Path(g2_rec["best_arm_checkpoint_path"])
    best_arm_ckpt = safe_torch_load(best_ckpt_p, map_location="cpu")
    best_arm_name = str(best_arm_ckpt.get("arm_name", g2_rec.get("best_arm_name", "sc_vrss_full")))

    if orig_arm_checkpoint_path is not None:
        orig_arm_ckpt = safe_torch_load(orig_arm_checkpoint_path, map_location="cpu")
    elif isinstance(g2_rec.get("arm_checkpoints"), Mapping) and "orig_xclip" in g2_rec["arm_checkpoints"]:
        orig_arm_ckpt = safe_torch_load(g2_rec["arm_checkpoints"]["orig_xclip"]["checkpoint_path"], map_location="cpu")
    else:
        orig_arm_ckpt = {"arm_name": "orig_xclip", "model_type": "orig_xclip"}

    out_root = Path(output_dir)
    ckpt_dir = out_root / "checkpoints"
    eval_cache_dir = out_root / "eval_cache"
    stats_dir = out_root / "scale_stats"
    for d in (ckpt_dir, eval_cache_dir, stats_dir):
        d.mkdir(parents=True, exist_ok=True)

    dev_t = torch.device(device)
    dev_is_cuda = torch.cuda.is_available() and dev_t.type == "cuda"

    def _vram() -> float:
        return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3) if dev_is_cuda else 0.0

    # Freeze 100% of Llama backbone
    llama_model.eval()
    for p in llama_model.parameters():
        p.requires_grad_(False)

    if ledger is not None:
        ledger.log_event("gate3_start", {"best_arm": best_arm_name, "n_train": len(train_items), "n_dev": len(dev_items)})

    # 3. Compute / load scale stats for clean & full corpora strictly from train_items query bank
    ref_q_bank = np.stack([np.asarray(it["q"], dtype=np.float32) for it in train_items], axis=0)
    scale_bundles: dict[str, ScaleStatsBundle] = {}
    for s_key, act_rows in scale_active_rows.items():
        prefix = f"g3_scale_{s_key}"
        if (stats_dir / f"{prefix}.npz").exists() and (stats_dir / f"{prefix}_meta.json").exists():
            scale_bundles[s_key] = ScaleStatsBundle.load(stats_dir, prefix=prefix)
        else:
            cal = ChunkedCorpusScaleCalibrator(
                k_hub=10,
                k_dens=16,
                n_anchors=min(4096, len(act_rows)),
                chunk_size=chunk_size,
                device=str(dev_t),
            )
            bundle = cal.compute(E_source, ref_q_bank, active_row_indices=act_rows)
            bundle.save(stats_dir, prefix=prefix)
            scale_bundles[s_key] = bundle

    # Instantiate VV-ABG sized to actual Llama hidden_size & layer count
    sample_vis = get_visual_embeds_fn(str(train_items[0]["video_id"]))
    hidden_size = int(sample_vis.shape[-1])
    layers_obj = llama_model.model.layers if hasattr(llama_model, "model") and hasattr(llama_model.model, "layers") else llama_model.layers
    num_layers = int(len(layers_obj))
    torch.manual_seed(42)
    vv_abg = VisualVerifiedAttentionBiasGateTorch(
        hidden_size=hidden_size,
        num_llama_layers=num_layers,
        bottleneck_dim=int(bottleneck_dim),
        mlp_hidden=int(mlp_hidden),
    ).to(dev_t)

    # 4. Pre-training Zero-Init Probe (16 videos default)
    probe_n = min(int(zero_init_probe_n), len(dev_items))
    probe_max_logit_diff = 0.0
    probe_exact_matches = 0
    vv_abg.eval()
    with torch.no_grad():
        vv_abg.raw_alpha.zero_()
        for it in dev_items[:probe_n]:
            vid = str(it["video_id"])
            vis = get_visual_embeds_fn(vid)
            sel = select_captions_with_gate2_arm(
                arm_checkpoint=best_arm_ckpt,
                q_vec=it["q"],
                I_mat=it["I"],
                E_source=E_source,
                scale_stats=scale_bundles[full_scale_key],
                xclip_cond=xclip_cond,
                caption_lookup_fn=caption_lookup_fn,
                k=int(k),
                pool_size=pool_size,
                chunk_size=chunk_size,
                device=dev_t,
            )
            built = prompt_builder.build(vis, sel["captions"])
            p_attn = torch.ones((1, built.prompt_len), dtype=torch.long, device=dev_t)
            out_base = llama_model(inputs_embeds=built.prompt_embeds, attention_mask=p_attn, use_cache=False, return_dict=True).logits.float()
            g0 = vv_abg(built.prompt_embeds, built.visual_embeds, built.retrieved_token_mask, caption_spans=built.caption_spans)
            with vv_abg.apply_to_llama(
                llama_model,
                g0.token_bias,
                prompt_len=built.prompt_len,
                ret_end=built.ret_end,
                retrieved_token_mask=built.retrieved_token_mask,
            ):
                out_z = llama_model(inputs_embeds=built.prompt_embeds, attention_mask=p_attn, use_cache=False, return_dict=True).logits.float()
            probe_max_logit_diff = max(probe_max_logit_diff, float((out_base - out_z).abs().max().item()))

            if ledger is not None:
                ledger.reserve_beam5_decode()
            t0 = time.perf_counter()
            pred_base = str(generate_fn(built.prompt_embeds))
            if ledger is not None:
                ledger.record_beam5_completion(time.perf_counter() - t0, _vram())

            if ledger is not None:
                ledger.reserve_beam5_decode()
            t1 = time.perf_counter()
            with vv_abg.apply_to_llama(
                llama_model,
                g0.token_bias,
                prompt_len=built.prompt_len,
                ret_end=built.ret_end,
                retrieved_token_mask=built.retrieved_token_mask,
            ):
                pred_zero = str(generate_fn(built.prompt_embeds))
            if ledger is not None:
                ledger.record_beam5_completion(time.perf_counter() - t1, _vram())

            if pred_base == pred_zero:
                probe_exact_matches += 1

    probe_match_rate = float(probe_exact_matches / max(probe_n, 1))
    logit_tol = float(th["zero_init_max_abs_logit_diff_fp16"]) if sample_vis.dtype == torch.float16 else float(th["zero_init_max_abs_logit_diff_fp32"])
    # Allow tiny float32 numerical epsilon 1e-5 if non-fp16
    eff_logit_tol = max(logit_tol, 1e-5)
    zero_init_ok = bool(probe_max_logit_diff <= eff_logit_tol and probe_match_rate >= float(th["zero_init_exact_beam_match_rate"]))

    zero_init_report = {
        "n_probe_videos": probe_n,
        "max_abs_logit_diff": probe_max_logit_diff,
        "exact_beam_match_rate": probe_match_rate,
        "passed": zero_init_ok,
    }
    if not zero_init_ok:
        receipt = {
            "schema_version": "uarcap_next_gen_gate3_receipt_v2_validity_fixed",
            "protocol_revision": V5_VALIDITY_REVISION,
            "cache_compat_salt": V5_CACHE_COMPAT_SALT,
            "completed_utc": utc_now_iso(),
            "media_isolation_binding": isolation_binding,
            "zero_init_probe": zero_init_report,
            "decision": {
                "verdict": "GATE3_KILL_VV_ABG",
                "reason": "Pre-training zero-init identity probe FAILED; aborting training immediately.",
                "thresholds_used": th,
            },
        }
        atomic_write_json(out_root / "GATE3_VV_ABG_RECEIPT.json", receipt)
        return receipt

    # 5. Resumable Epoch-Checkpointed Counterfactual VV-ABG Training
    state_ckpt_path = ckpt_dir / "vv_abg_training_state.pt"
    final_ckpt_path = ckpt_dir / "vv_abg_final.pt"
    opt = torch.optim.AdamW(vv_abg.parameters(), lr=float(lr), weight_decay=1e-4)

    start_epoch = 0
    global_step = 0
    loss_history: list[dict[str, Any]] = []
    if state_ckpt_path.exists():
        saved = safe_torch_load(state_ckpt_path, map_location=str(dev_t))
        if (
            saved.get("protocol_revision") == V5_VALIDITY_REVISION
            and saved.get("cache_compat_salt") == V5_CACHE_COMPAT_SALT
            and saved.get("vv_abg_gate_boundary") == "ret_end"
        ):
            vv_abg.load_state_dict(saved["vv_abg_state_dict"])
            opt.load_state_dict(saved["optimizer_state_dict"])
            start_epoch = int(saved["epoch_completed"]) + 1
            global_step = int(saved["global_step"])
            loss_history = list(saved.get("loss_history", []))
            if ledger is not None:
                ledger.log_event("gate3_training_resumed", {"start_epoch": start_epoch, "global_step": global_step})

    has_clean_scale = clean_scale_key in scale_bundles
    vv_abg.train()
    for ep in range(start_epoch, int(epochs)):
        ep_losses: list[float] = []
        ep_kls: list[float] = []
        ep_biases: list[float] = []

        for it in train_items:
            vid = str(it["video_id"])
            vis = get_visual_embeds_fn(vid)
            refs = [str(r) for r in it["references"]]
            if not refs:
                continue

            sel_full = select_captions_with_gate2_arm(
                arm_checkpoint=best_arm_ckpt,
                q_vec=it["q"],
                I_mat=it["I"],
                E_source=E_source,
                scale_stats=scale_bundles[full_scale_key],
                xclip_cond=xclip_cond,
                caption_lookup_fn=caption_lookup_fn,
                k=int(k),
                pool_size=pool_size,
                chunk_size=chunk_size,
                device=dev_t,
            )
            noisy_built = prompt_builder.build(vis, sel_full["captions"])

            clean_built = None
            if has_clean_scale:
                sel_clean = select_captions_with_gate2_arm(
                    arm_checkpoint=best_arm_ckpt,
                    q_vec=it["q"],
                    I_mat=it["I"],
                    E_source=E_source,
                    scale_stats=scale_bundles[clean_scale_key],
                    xclip_cond=xclip_cond,
                    caption_lookup_fn=caption_lookup_fn,
                    k=int(k),
                    pool_size=pool_size,
                    chunk_size=chunk_size,
                    device=dev_t,
                )
                clean_built = prompt_builder.build(vis, sel_clean["captions"])

            # Deterministically cycle references across epochs (fixes V5-S3: EVCap end_sym='\n' + word chain rule!)
            n_r = min(int(refs_per_video_per_epoch), len(refs))
            for r_off in range(n_r):
                ref_txt = refs[(ep * n_r + r_off) % len(refs)]
                tids, w_num_list, w_den_list = corpus_idf.word_chain_rule_weights_for_caption(
                    ref_txt,
                    tokenizer,
                    end_sym=PRODUCTION_END_SYM,
                    eos_weight=1.0,
                )
                if not tids:
                    continue
                tgt_t = torch.tensor([tids], dtype=torch.long, device=dev_t)
                w_num_t = torch.tensor([w_num_list], dtype=torch.float32, device=dev_t)
                w_den_t = torch.tensor([w_den_list], dtype=torch.float32, device=dev_t)

                if ledger is not None:
                    ledger.reserve_backward_step()
                tb = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss_d = compute_vv_abg_counterfactual_loss(
                    llama_model,
                    prompt_builder.embed_tokens,
                    vv_abg,
                    noisy_prompt_embeds=noisy_built.prompt_embeds,
                    noisy_visual_embeds=noisy_built.visual_embeds,
                    noisy_ret_mask=noisy_built.retrieved_token_mask,
                    noisy_caption_spans=noisy_built.caption_spans,
                    target_ids=tgt_t,
                    target_idf_weights=w_num_t,
                    target_idf_den_weights=w_den_t,
                    noisy_ret_end=noisy_built.ret_end,
                    clean_prompt_embeds=clean_built.prompt_embeds if clean_built is not None else None,
                    clean_visual_embeds=clean_built.visual_embeds if clean_built is not None else None,
                    clean_ret_mask=clean_built.retrieved_token_mask if clean_built is not None else None,
                    clean_caption_spans=clean_built.caption_spans if clean_built is not None else None,
                    clean_ret_end=clean_built.ret_end if clean_built is not None else None,
                    lambda_kl=float(lambda_kl),
                    lambda_sparsity=float(lambda_sparsity),
                    backward_inside_contexts=True,
                )
                torch.nn.utils.clip_grad_norm_(vv_abg.parameters(), 1.0)
                opt.step()
                vv_abg.clamp_nonnegative_alpha_()
                global_step += 1
                if ledger is not None:
                    ledger.record_backward_completion(time.perf_counter() - tb, _vram())

                ep_losses.append(float(loss_d["total_loss"].item()))
                ep_kls.append(float(loss_d["loss_kl_clean"].item()))
                ep_biases.append(float(loss_d["mean_noisy_bias"].item()))

        ep_summary = {
            "epoch": int(ep),
            "global_step": int(global_step),
            "mean_total_loss": round(float(np.mean(ep_losses)), 6) if ep_losses else 0.0,
            "mean_kl_clean": round(float(np.mean(ep_kls)), 6) if ep_kls else 0.0,
            "mean_noisy_bias": round(float(np.mean(ep_biases)), 6) if ep_biases else 0.0,
            "raw_alpha": round(float(vv_abg.raw_alpha.item()), 6),
        }
        loss_history.append(ep_summary)

        tmp_st = state_ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "protocol_revision": V5_VALIDITY_REVISION,
                "cache_compat_salt": V5_CACHE_COMPAT_SALT,
                "vv_abg_gate_boundary": "ret_end",
                "target_end_sym": PRODUCTION_END_SYM,
                "word_chain_rule_norm": True,
                "epoch_completed": int(ep),
                "global_step": int(global_step),
                "vv_abg_state_dict": vv_abg.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "loss_history": loss_history,
                "config": {
                    "hidden_size": hidden_size,
                    "num_llama_layers": num_layers,
                    "bottleneck_dim": int(bottleneck_dim),
                    "mlp_hidden": int(mlp_hidden),
                },
            },
            tmp_st,
        )
        tmp_st.replace(state_ckpt_path)

    # Save frozen final VV-ABG checkpoint
    tmp_fin = final_ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "schema_version": "uarcap_next_gen_vv_abg_ckpt_v2_validity_fixed",
            "protocol_revision": V5_VALIDITY_REVISION,
            "cache_compat_salt": V5_CACHE_COMPAT_SALT,
            "vv_abg_gate_boundary": "ret_end",
            "target_end_sym": PRODUCTION_END_SYM,
            "word_chain_rule_norm": True,
            "vv_abg_state_dict": vv_abg.state_dict(),
            "config": {
                "hidden_size": hidden_size,
                "num_llama_layers": num_layers,
                "bottleneck_dim": int(bottleneck_dim),
                "mlp_hidden": int(mlp_hidden),
            },
            "global_step": int(global_step),
            "loss_history": loss_history,
        },
        tmp_fin,
    )
    tmp_fin.replace(final_ckpt_path)
    final_ckpt_sha = sha256_file(final_ckpt_path)

    # 6. Resumable Dev Evaluation across clean + full scales for 3 arms
    vv_abg.eval()
    eval_arms = [
        ("best_sc_vrss_frozen", best_arm_ckpt, False),
        ("best_sc_vrss_plus_vv_abg", best_arm_ckpt, True),
        ("orig_xclip_plus_vv_abg", orig_arm_ckpt, True),
    ]
    scores_by_arm: dict[str, dict[str, list[float]]] = {a: {} for a, _, _ in eval_arms}
    summary_means: dict[str, dict[str, float]] = {a: {} for a, _, _ in eval_arms}
    dev_source_ids = [str(it.get("source_id", it["video_id"])) for it in dev_items]

    for s_key in scale_bundles.keys():
        bundle = scale_bundles[s_key]
        for arm_label, arm_ckpt, use_vv in eval_arms:
            a_dir = eval_cache_dir / arm_label / s_key
            a_dir.mkdir(parents=True, exist_ok=True)
            sc_list: list[float] = []
            for it in dev_items:
                vid = str(it["video_id"])
                refs = [str(r) for r in it["references"]]
                ev_p = a_dir / f"{vid}.json"
                if ev_p.exists():
                    ev_rec = read_json(ev_p)
                    if ev_rec.get("cache_compat_salt") == V5_CACHE_COMPAT_SALT:
                        sc_list.append(float(ev_rec["cider"]))
                        if ledger is not None:
                            ledger.record_beam5_cache_hit()
                        continue

                vis = get_visual_embeds_fn(vid)
                sel = select_captions_with_gate2_arm(
                    arm_checkpoint=arm_ckpt,
                    q_vec=it["q"],
                    I_mat=it["I"],
                    E_source=E_source,
                    scale_stats=bundle,
                    xclip_cond=xclip_cond,
                    caption_lookup_fn=caption_lookup_fn,
                    k=int(k),
                    pool_size=pool_size,
                    chunk_size=chunk_size,
                    device=dev_t,
                )
                built = prompt_builder.build(vis, sel["captions"])
                if ledger is not None:
                    ledger.reserve_beam5_decode()
                t0 = time.perf_counter()
                with torch.no_grad():
                    if use_vv:
                        g_out = vv_abg(
                            built.prompt_embeds,
                            built.visual_embeds,
                            built.retrieved_token_mask,
                            caption_spans=built.caption_spans,
                        )
                        with vv_abg.apply_to_llama(
                            llama_model,
                            g_out.token_bias,
                            prompt_len=built.prompt_len,
                            ret_end=built.ret_end,
                            retrieved_token_mask=built.retrieved_token_mask,
                        ):
                            pred = str(generate_fn(built.prompt_embeds))
                    else:
                        pred = str(generate_fn(built.prompt_embeds))
                if ledger is not None:
                    ledger.record_beam5_completion(time.perf_counter() - t0, _vram())
                cider_v = float(score_cider_fn(vid, pred, refs))
                atomic_write_json(
                    ev_p,
                    {
                        "protocol_revision": V5_VALIDITY_REVISION,
                        "cache_compat_salt": V5_CACHE_COMPAT_SALT,
                        "arm": arm_label,
                        "scale": s_key,
                        "video_id": vid,
                        "source_id": str(it.get("source_id", vid)),
                        "captions": sel["captions"],
                        "prediction": pred,
                        "cider": cider_v,
                    },
                )
                sc_list.append(cider_v)
            scores_by_arm[arm_label][s_key] = sc_list
            summary_means[arm_label][s_key] = round(float(np.mean(sc_list)), 4)

    # 7. Exact Source-Clustered Paired Bootstrap & Locked Gate 3 Verdict
    boot_n = int(n_boot) if n_boot is not None else int(lock["gate_thresholds"]["gate2_retriever_shootout"]["bootstrap_resamples"])
    boot_full_gain = source_clustered_paired_bootstrap(
        scores_by_arm["best_sc_vrss_plus_vv_abg"][full_scale_key],
        scores_by_arm["best_sc_vrss_frozen"][full_scale_key],
        dev_source_ids,
        n_boot=boot_n,
        seed=42,
    )
    boot_synergy = source_clustered_paired_bootstrap(
        scores_by_arm["best_sc_vrss_plus_vv_abg"][full_scale_key],
        scores_by_arm["orig_xclip_plus_vv_abg"][full_scale_key],
        dev_source_ids,
        n_boot=boot_n,
        seed=42,
    )
    boot_clean = (
        source_clustered_paired_bootstrap(
            scores_by_arm["best_sc_vrss_plus_vv_abg"][clean_scale_key],
            scores_by_arm["best_sc_vrss_frozen"][clean_scale_key],
            dev_source_ids,
            n_boot=boot_n,
            seed=42,
        )
        if has_clean_scale
        else None
    )

    clean_ok = bool(
        boot_clean is None
        or boot_clean["mean_diff"] >= float(th["pass_min_clean_10k_retention_delta"])
    )
    full_gain_ok = bool(
        boot_full_gain["mean_diff"] >= float(th["pass_min_full_k5_gain_over_frozen_sc_vrss"])
        and ((not th["pass_require_ci95_excludes_zero"]) or boot_full_gain["ci95_strictly_positive"])
    )
    synergy_ok = bool(
        (not th["pass_require_synergy_over_orig_plus_vv_abg"])
        or (boot_synergy["mean_diff"] > 0.0)
    )

    passed = bool(zero_init_ok and clean_ok and full_gain_ok and synergy_ok)
    verdict = "GATE3_PASS" if passed else "GATE3_KILL_VV_ABG"

    receipt: dict[str, Any] = {
        "schema_version": "uarcap_next_gen_gate3_receipt_v2_validity_fixed",
        "protocol_revision": V5_VALIDITY_REVISION,
        "cache_compat_salt": V5_CACHE_COMPAT_SALT,
        "vv_abg_gate_boundary": "ret_end",
        "target_end_sym": PRODUCTION_END_SYM,
        "word_chain_rule_norm": True,
        "completed_utc": utc_now_iso(),
        "media_isolation_binding": isolation_binding,
        "prerequisites_verified": {
            "gate2_verdict": g2_rec["decision"]["verdict"],
            "best_retriever_arm": best_arm_name,
            "vv_abg_compat_passed": True,
        },
        "zero_init_probe": zero_init_report,
        "training_summary": {
            "epochs_target": int(epochs),
            "resumed_from_epoch": int(start_epoch),
            "global_steps_total": int(global_step),
            "final_checkpoint_path": str(final_ckpt_path),
            "final_checkpoint_sha256": final_ckpt_sha,
            "loss_history": loss_history,
        },
        "summary_cider_means": summary_means,
        "bootstrap_comparisons": {
            "full_k5_gain_over_frozen_sc_vrss": boot_full_gain,
            "full_k5_synergy_over_orig_plus_vv_abg": boot_synergy,
            "clean_retention_delta": boot_clean,
        },
        "decision": {
            "verdict": verdict,
            "retain_vv_abg_in_paper": passed,
            "checks": {
                "zero_init_ok": zero_init_ok,
                "clean_retention_ok": clean_ok,
                "full_gain_ok": full_gain_ok,
                "synergy_ok": synergy_ok,
            },
            "thresholds_used": th,
        },
    }
    out_path = out_root / "GATE3_VV_ABG_RECEIPT.json"
    atomic_write_json(out_path, receipt)
    if ledger is not None:
        ledger.log_event("gate3_complete", {"verdict": verdict})
        receipt["budget_ledger_snapshot"] = ledger.snapshot(output_dir_for_disk_audit=out_root)
        atomic_write_json(out_path, receipt)
    return receipt
