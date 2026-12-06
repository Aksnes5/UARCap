"""Server Evaluation Adapter, Split Re-Scorer, and Sharded Checkpoint Safety Gate (Sections 5 & 14).

Responsibilities:
1. Wraps original server `eval_textonly_original.py` contract (`train_evcap_top7_bs1_prompt.pt`,
   `prompt_evcap_msrvtt_detail_smallcap.txt`, bs=1, beam=5, 16 frames, seed=42, external visual OFF).
2. Explicitly logs `load_state_dict(strict=False)` missing_keys & unexpected_keys and records whether
   `model.eval()` was called (preserving `config_id='textonly_orig_v2_faithful'` by default, with
   separate `config_id='textonly_evalmode_audit'` for parity audits).
3. Implements safe sharded JSONL checkpointing with RNG state persistence (`random`, `numpy`, `torch`,
   `torch.cuda`) ONLY if the 30-video server Shard-Invariance Gate has verified 30/30 exact caption
   identity; otherwise locks to atomic task-level checkpointing so scientific reproducibility is never
   compromised.
4. Supports exact split-aware evaluation (`test2990`, `dev300`, `test2690`) directly from any completed
   2,990-video `generated_captions.json` WITHOUT repeating GPU inference.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .asset_reuse import load_frozen_splits, validate_prediction_file
from .atomic_io import append_jsonl_fsync, atomic_write_json, load_json, sha256_file, utc_now_iso
from .constants import INFERENCE_CONFIG_ID_EVALMODE_AUDIT, INFERENCE_CONFIG_ID_FAITHFUL, REPO_ROOT


def filter_predictions_by_split(
    predictions_2990: Sequence[Mapping[str, Any]],
    allowed_ids: set[str],
) -> list[dict[str, Any]]:
    """Deterministically slice a 2,990-video prediction list to dev300 or test2690 without GPU re-run."""
    out = [dict(row) for row in predictions_2990 if str(row["image_name"]) in allowed_ids]
    found_ids = {str(r["image_name"]) for r in out}
    if found_ids != allowed_ids:
        raise RuntimeError(
            f"Split filter incomplete: expected {len(allowed_ids)} IDs, matched {len(found_ids)}"
        )
    return out


def compute_split_metrics_files(
    pred_2990_path: str | Path,
    out_dir: str | Path,
    cocoeval_python: str | Path,
    cocoeval_script: str | Path,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Produce test2990, dev300, and test2690 METRICS JSONs via official cocoeval.py without GPU re-run."""
    splits = load_frozen_splits(repo_root)
    rows = load_json(pred_2990_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for split_name, id_set in [
        ("test2990", splits["test2990_set"]),
        ("dev300", splits["dev300_set"]),
        ("test2690", splits["test2690_set"]),
    ]:
        split_pred_path = out / f"generated_captions_{split_name}.json"
        split_metrics_path = out / f"METRICS_{split_name}.json"
        if split_name == "test2990":
            src_file = Path(pred_2990_path)
        else:
            sliced = filter_predictions_by_split(rows, id_set)
            atomic_write_json(split_pred_path, sliced, indent=2, sort_keys=False)
            src_file = split_pred_path
        cmd = [str(cocoeval_python), str(cocoeval_script), "--result_file_path", str(src_file), "--eval_file", str(split_metrics_path)]
        subprocess.run(cmd, check=True)
        summary[split_name] = load_json(split_metrics_path)

    atomic_write_json(out / "METRICS_ALL_SPLITS.json", summary)
    return summary


def merge_and_verify_shards(
    shard_jsonl_path: str | Path,
    expected_ids: set[str],
    out_final_json: str | Path,
) -> dict[str, Any]:
    """Promote complete shard JSONL into final atomic generated_captions.json ONLY if all IDs verified.

    Partial shards are NEVER promoted to completed output.
    """
    p = Path(shard_jsonl_path)
    if not p.exists():
        return {"promoted": False, "reason": "SHARD_FILE_MISSING", "n_valid_records": 0}

    records_by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    corrupt_lines = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            corrupt_lines += 1
            continue
        if not isinstance(rec, dict) or "image_name" not in rec or "prediction" not in rec:
            corrupt_lines += 1
            continue
        img = str(rec["image_name"])
        if not str(rec["prediction"]).strip():
            corrupt_lines += 1
            continue
        if img not in records_by_id:
            ordered_ids.append(img)
        records_by_id[img] = {
            "split": rec.get("split", "valid"),
            "image_name": img,
            "captions": rec.get("captions", []),
            "prediction": rec["prediction"],
        }

    found_ids = set(records_by_id.keys())
    if found_ids != expected_ids:
        return {
            "promoted": False,
            "reason": f"INCOMPLETE_SHARDS:found={len(found_ids)}:expected={len(expected_ids)}:missing={len(expected_ids - found_ids)}",
            "n_valid_records": len(found_ids),
            "corrupt_lines": corrupt_lines,
        }

    final_rows = [records_by_id[img] for img in ordered_ids if img in expected_ids]
    atomic_write_json(out_final_json, final_rows, indent=4, sort_keys=False)
    val = validate_prediction_file(out_final_json, expected_ids=expected_ids)
    if not val["valid"]:
        Path(out_final_json).unlink(missing_ok=True)
        return {"promoted": False, "reason": f"FINAL_VALIDATION_FAILED:{val['reasons']}", "n_valid_records": len(found_ids)}
    return {
        "promoted": True,
        "output_path": str(out_final_json),
        "prediction_sha256": val["sha256"],
        "n_valid_records": len(final_rows),
        "corrupt_lines_ignored": corrupt_lines,
    }


def run_server_textonly_inference(
    deploy_dir: str | Path,
    ckpt_path: str | Path,
    ext_path: str | Path,
    prompt_path: str | Path,
    test_yaml: str | Path,
    out_dir: str | Path,
    topn: int,
    task_id: str,
    config_id: str = INFERENCE_CONFIG_ID_FAITHFUL,
    call_model_eval: bool = False,
    device: str = "cuda:0",
    beam_width: int = 5,
    max_num_frames: int = 16,
    random_seed: int = 42,
    enable_sharded_resume: bool = False,
    shard_flush_every: int = 25,
    subset_query_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Server GPU inference entrypoint faithfully matching eval_textonly_original.py with full receipts.

    NOTE: Requires Ubuntu server with PyTorch/CUDA and deploy_dir containing EVCap model modules.
    """
    import torch
    from einops import rearrange

    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shard_path = out / "predictions_shards.jsonl"
    rng_state_path = out / "shard_rng_state.pt"
    final_pred_path = out / "generated_captions.json"
    receipt_path = out / "RUN_RECEIPT.json"

    # Strict deterministic seeding identical to eval_textonly_original.py
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if not torch.cuda.is_available():
        raise RuntimeError("REAL_GPU_REQUIRED: torch.cuda.is_available() is False!")

    prev_cwd = os.getcwd()
    sys.path.insert(0, str(deploy_dir))
    os.chdir(str(deploy_dir))
    try:
        from dataset.msrvtt.vl_dataloader import make_data_loader  # type: ignore
        from models.evcap_fix_video_llama_xclip_msrvtt_no_txtQFormer_smallcap_quality import EVCap  # type: ignore
        from search import beam_search  # type: ignore

        model = EVCap(
            ext_path=str(ext_path),
            vit_model="eva_clip_g",
            q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
            img_size=224,
            drop_path_rate=0,
            use_grad_checkpoint=False,
            vit_precision="fp16",
            freeze_vit=True,
            freeze_qformer=True,
            num_query_token=32,
            num_query_token_txt=8,
            topn=topn,
            llama_model="vicuna-7b-v1.3",
            prompt_path=str(prompt_path),
            prompt_template="###Human: {} ###Assistant: ",
            max_txt_len=128,
            end_sym="\n",
            low_resource=False,
            device_8bit=0,
            bs=1,
            frames=max_num_frames,
            retriever=True,
            num_video_query_token=32,
            freeze_video_qformer=True,
        )

        state_dict = torch.load(str(ckpt_path), map_location=device)["model"]
        new_sd = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] if k.startswith("module.") else k
            new_sd[name] = v
        incompatible = model.load_state_dict(new_sd, strict=False)
        missing_keys = list(incompatible.missing_keys)
        unexpected_keys = list(incompatible.unexpected_keys)

        model.to(device)
        if call_model_eval:
            model.eval()
        actual_training_flag = bool(model.training)

        # Resume existing verified shard records ONLY if sharded resume was gate-approved
        completed_ids: set[str] = set()
        if enable_sharded_resume and shard_path.exists():
            for line in shard_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("image_name") and str(rec.get("prediction", "")).strip():
                        completed_ids.add(str(rec["image_name"]))
                except json.JSONDecodeError:
                    continue
            if rng_state_path.exists():
                saved_rng = torch.load(str(rng_state_path), map_location="cpu")
                random.setstate(saved_rng["py_random"])
                np.random.set_state(saved_rng["np_random"])
                torch.set_rng_state(saved_rng["torch_cpu"])
                torch.cuda.set_rng_state(saved_rng["torch_cuda"])
        elif shard_path.exists():
            shard_path.unlink()

        args_ns = argparse.Namespace(
            device=device,
            bs=1,
            epochs=1,
            num_workers=1,
            max_num_frames=max_num_frames,
            img_res=224,
            on_memory=False,
            img_feature_dim=512,
            debug_speed=False,
            load_video_feature=True,
        )
        test_dataloader, _ = make_data_loader(args_ns, str(test_yaml), None, is_distributed=False, is_train=False)
        tokenizer = model.llama_tokenizer
        predicts: list[dict[str, Any]] = []
        seen_prev = None
        processed_new = 0

        with torch.no_grad():
            for idx, item in enumerate(test_dataloader):
                image_id = item["image_id"]
                captions = item["text_input"]
                if len(captions[0]) == 1:
                    captions = [cap[0] for cap in captions]
                if len(image_id) == 1:
                    image_id = image_id[0]
                if idx == 0:
                    seen_prev = image_id
                elif image_id == seen_prev:
                    continue
                else:
                    seen_prev = image_id

                if subset_query_ids is not None and image_id not in subset_query_ids:
                    continue
                if enable_sharded_resume and image_id in completed_ids:
                    continue

                image = item["image"].to(device)
                with torch.cuda.amp.autocast(enabled=True):
                    image = rearrange(image, "b f c h w -> (b f) c h w")
                    qform_all_proj, atts_qform_all_proj = model.encode_img(image, [image_id])
                    prompt_embeds, _ = model.prompt_wrap(qform_all_proj, atts_qform_all_proj, model.prompt_list, [image_id])
                    tokenizer.padding_side = "right"
                    batch_size = qform_all_proj.shape[0]
                    bos = torch.ones([batch_size, 1], device=image.device, dtype=torch.long) * tokenizer.bos_token_id
                    bos_embeds = model.llama_model.model.embed_tokens(bos)
                    embeddings = torch.cat([bos_embeds, prompt_embeds], dim=1)
                    sentence = beam_search(
                        embeddings=embeddings,
                        tokenizer=tokenizer,
                        beam_width=beam_width,
                        model=model.llama_model,
                    )[0]

                rec = {
                    "split": "valid",
                    "image_name": image_id,
                    "captions": captions,
                    "prediction": sentence,
                }
                if enable_sharded_resume:
                    append_jsonl_fsync(shard_path, rec)
                    completed_ids.add(image_id)
                    processed_new += 1
                    if processed_new % shard_flush_every == 0:
                        torch.save(
                            {
                                "py_random": random.getstate(),
                                "np_random": np.random.get_state(),
                                "torch_cpu": torch.get_rng_state(),
                                "torch_cuda": torch.cuda.get_rng_state(),
                                "n_completed": len(completed_ids),
                            },
                            str(rng_state_path),
                        )
                else:
                    predicts.append(rec)
                    processed_new += 1

                if processed_new % 100 == 0:
                    print(f"[{task_id}] processed={processed_new} elapsed={time.time() - t0:.1f}s", flush=True)
    finally:
        os.chdir(prev_cwd)

    if enable_sharded_resume:
        expected_ids = subset_query_ids if subset_query_ids is not None else load_frozen_splits(REPO_ROOT)["test2990_set"]
        promo = merge_and_verify_shards(shard_path, expected_ids=expected_ids, out_final_json=final_pred_path)
        if not promo["promoted"]:
            raise RuntimeError(f"Shard promotion failed for {task_id}: {promo}")
        pred_sha = promo["prediction_sha256"]
        n_rows = promo["n_valid_records"]
    else:
        atomic_write_json(final_pred_path, predicts, indent=4, sort_keys=False)
        pred_sha = sha256_file(final_pred_path)
        n_rows = len(predicts)

    receipt = {
        "schema": "uarcap_120h.eval_run_receipt.v1",
        "task_id": task_id,
        "generated_utc": utc_now_iso(),
        "elapsed_sec": round(time.time() - t0, 2),
        "inference_config_id": config_id,
        "call_model_eval_requested": call_model_eval,
        "actual_model_training_flag": actual_training_flag,
        "gpu_name": torch.cuda.get_device_name(0),
        "checkpoint_path": str(ckpt_path),
        "ext_path": str(ext_path),
        "ext_sha256": sha256_file(ext_path) if Path(ext_path).exists() else None,
        "prompt_path": str(prompt_path),
        "prompt_sha256": sha256_file(prompt_path) if Path(prompt_path).exists() else None,
        "topn": topn,
        "beam_width": beam_width,
        "max_num_frames": max_num_frames,
        "random_seed": random_seed,
        "sharded_resume_used": enable_sharded_resume,
        "n_predictions": n_rows,
        "prediction_path": str(final_pred_path),
        "prediction_sha256": pred_sha,
        "missing_keys_count": len(missing_keys),
        "unexpected_keys_count": len(unexpected_keys),
        "missing_keys_sample": missing_keys[:25],
        "unexpected_keys_sample": unexpected_keys[:25],
    }
    atomic_write_json(receipt_path, receipt)
    return receipt
