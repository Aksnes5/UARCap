"""Frozen EVCap Track A inference adapter (reuses Package 2 / G1 verified launcher contract).

Handles:
  - Isolated `eval_out` + symlinked `train_out/<ckpt_name>` routing required by frozen `eval_evcap`.
  - Strict `--visual_topn 1 --text_topn 7` for A7_SWAP_COH & A7_SWAP_DISP (and `--text_topn 1` / `7` for replay).
  - Subset execution for `replay16` and `smoke8` via `itertools.islice` hook without editing frozen `eval_evcap`.
  - Offline environment variables matching `bn_v06_full_ab` and `Package 2`.
"""
from __future__ import annotations

import itertools
import os
import runpy
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, resolve_git_sha, sha256_file, utcnow


def prepare_eval_train_routing(task_out_dir: Path, canonical_checkpoint: Path) -> tuple[Path, Path, Path]:
    task_out_dir = Path(task_out_dir).resolve()
    eval_dir = task_out_dir / "eval_out"
    if str(eval_dir).count("eval") != 1:
        raise ValueError(
            f"TRACK_A_ROUTING_ERROR: eval_dir must contain 'eval' exactly once; got {eval_dir}"
        )
    train_dir = Path(str(eval_dir).replace("eval", "train"))
    eval_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    ckpt_name = Path(canonical_checkpoint).name
    ckpt_link = train_dir / ckpt_name
    src_ckpt = Path(canonical_checkpoint).resolve()
    if ckpt_link.is_symlink() or ckpt_link.exists():
        if ckpt_link.resolve() != src_ckpt:
            ckpt_link.unlink()
    if not ckpt_link.exists():
        try:
            ckpt_link.symlink_to(src_ckpt)
        except OSError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                shutil.copy2(src_ckpt, ckpt_link)
            else:
                raise
    return eval_dir, train_dir, ckpt_link


def build_evcap_eval_argv(
    *,
    eval_script: Path | str,
    eval_out_dir: Path | str,
    text_topn: int,
    visual_topn: int,
    ckpt_name: str,
    test_yaml: str,
    ext_path: str,
    sim_scores_path: str,
    video_feature_dir: str,
    prompt_path: str,
    llm_model: str,
    device: str = "cuda:0",
) -> list[str]:
    return [
        str(eval_script),
        "--device", str(device),
        "--out_path", str(eval_out_dir),
        "--name_of_ckpt", str(ckpt_name),
        "--test_yaml", str(test_yaml),
        "--ext_path", str(ext_path),
        "--sim_scores_path", str(sim_scores_path),
        "--video_feature_dir", str(video_feature_dir),
        "--prompt_path", str(prompt_path),
        "--llm_model", str(llm_model),
        "--topn", str(max(text_topn, visual_topn)),
        "--text_topn", str(text_topn),
        "--visual_topn", str(visual_topn),
        "--bs", "1",
        "--beam_width", "5",
        "--random_seed", "42",
        "--deterministic", "True",
        "--use_fusion", "True",
        "--retriever", "True",
        "--load_video_feature", "True",
        "--vit_precision", "fp16",
    ]


def launch_evcap_task(
    *,
    task_id: str,
    task_out_dir: Path,
    evcap_work_dir: Path,
    eval_script: Path,
    canonical_checkpoint: Path,
    text_topn: int,
    visual_topn: int,
    test_yaml: str,
    ext_path: str,
    sim_scores_path: str,
    video_feature_dir: str,
    prompt_path: str,
    llm_model: str,
    torch_home: str,
    hf_cache: str,
    device: str = "cuda:0",
    sample_limit: int = 0,
) -> dict[str, Any]:
    """Run frozen `eval_evcap` in-process (BN Linux GPU server only) and write atomic run_receipt.json."""
    started = utcnow()
    t0 = time.time()
    eval_dir, _train_dir, _ckpt_link = prepare_eval_train_routing(task_out_dir, canonical_checkpoint)

    os.environ["TORCH_HOME"] = str(torch_home)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache)
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"

    argv = build_evcap_eval_argv(
        eval_script=eval_script,
        eval_out_dir=eval_dir,
        text_topn=text_topn,
        visual_topn=visual_topn,
        ckpt_name=canonical_checkpoint.name,
        test_yaml=test_yaml,
        ext_path=ext_path,
        sim_scores_path=sim_scores_path,
        video_feature_dir=video_feature_dir,
        prompt_path=prompt_path,
        llm_model=llm_model,
        device=device,
    )

    orig_cwd = os.getcwd()
    orig_argv = list(sys.argv)
    os.chdir(str(evcap_work_dir))
    if str(evcap_work_dir) not in sys.path:
        sys.path.insert(0, str(evcap_work_dir))

    try:
        if sample_limit > 0:
            import importlib

            vld = importlib.import_module("dataset.msrvtt.vl_dataloader")
            orig_make = vld.make_data_loader

            def _limited_loader(*args: Any, **kwargs: Any) -> Any:
                loader = orig_make(*args, **kwargs)
                return list(itertools.islice(loader, sample_limit))

            vld.make_data_loader = _limited_loader
        sys.argv = argv
        runpy.run_path(str(eval_script), run_name="__main__")
    finally:
        sys.argv = orig_argv
        os.chdir(orig_cwd)

    gen_files = sorted(eval_dir.glob("*generated_captions.json"))
    if not gen_files:
        raise FileNotFoundError(f"Expected generated_captions.json in {eval_dir}")
    pred_file = gen_files[0]
    canonical_copy = task_out_dir / "generated_captions.json"
    shutil.copy2(pred_file, canonical_copy)

    receipt = {
        "schema": "uarcap_direction_d.track_a_receipt.v1",
        "task_id": task_id,
        "status": "COMPLETED",
        "backend": "EVCAP_VIDEOLLAMA_GPU_REAL",
        "started_utc": started,
        "finished_utc": utcnow(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "text_topn": text_topn,
        "visual_topn": visual_topn,
        "sample_limit": sample_limit,
        "ext_path": str(ext_path),
        "ext_path_sha256": sha256_file(ext_path) if Path(ext_path).exists() else None,
        "sim_scores_path": str(sim_scores_path),
        "prediction_path": str(canonical_copy),
        "prediction_sha256": sha256_file(canonical_copy),
        "git_commit_sha": resolve_git_sha(),
    }
    atomic_write_json(task_out_dir / "run_receipt.json", receipt)
    return receipt
