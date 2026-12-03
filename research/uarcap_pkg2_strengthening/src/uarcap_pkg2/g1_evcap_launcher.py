"""Isolated production launcher for frozen EVCap G1-2x2 evaluator on BN Linux server.

Handles the exact quirks of frozen `eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py`
without modifying the historical script:
  1. `eval_evcap` resolves its checkpoint via `args.out_path.replace('eval', 'train') / ckpt_name`.
     This launcher creates an isolated `eval_out` directory (verifying `eval` appears exactly once)
     and symlinks `train_out / ckpt_name` to the verified canonical checkpoint.
  2. `eval_evcap` has no `--max_samples` flag. For smoke runs (`--smoke-limit > 0`), this launcher
     reuses the exact `deploy_guard.py` `itertools.islice` hook on
     `dataset.msrvtt.vl_dataloader.make_data_loader` before `runpy.run_path(...)`.
  3. Sets offline cache environment variables (`TORCH_HOME`, `HUGGINGFACE_HUB_CACHE`,
     `TRANSFORMERS_OFFLINE=1`, `HF_HUB_OFFLINE=1`) matching `bn_v06_full_ab`.
  4. Persists `run_receipt.json` with exact resolved 40-char Git SHA, prediction SHA-256, and row count.
"""
from __future__ import annotations

import argparse
import importlib
import itertools
import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json, resolve_git_sha, sha256_file, utcnow


def prepare_eval_train_routing(
    *,
    task_out_dir: Path,
    canonical_checkpoint: Path,
) -> tuple[Path, Path, Path]:
    """Prepare isolated `eval_out` and symlinked `train_out/<ckpt_name>` routing."""
    task_out_dir = Path(task_out_dir).resolve()
    eval_dir = task_out_dir / "eval_out"
    if str(eval_dir).count("eval") != 1:
        raise ValueError(
            f"G1_ROUTING_ERROR: eval_dir must contain 'eval' exactly once so out_path.replace('eval','train') "
            f"is unambiguous; got {eval_dir}"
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
    eval_script: Path,
    eval_out_dir: Path,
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
    """Build exact argv matching `bn_v06_full_ab` (all `str_to_bool` flags receive explicit True/False)."""
    return [
        str(eval_script),
        "--device",
        device,
        "--out_path",
        str(eval_out_dir),
        "--num_query_token_txt",
        "8",
        "--topn",
        "7",
        "--text_topn",
        str(int(text_topn)),
        "--visual_topn",
        str(int(visual_topn)),
        "--name_of_datasets",
        "msrvtt",
        "--beam_width",
        "5",
        "--random_seed",
        "42",
        "--ckpt_name",
        ckpt_name,
        "--test_yaml",
        test_yaml,
        "--bs",
        "1",
        "--epochs",
        "1",
        "--num_workers",
        "1",
        "--max_num_frames",
        "16",
        "--img_res",
        "224",
        "--retriever",
        "True",
        "--num_video_query_token",
        "32",
        "--freeze_video_qformer",
        "True",
        "--freeze_qformer",
        "True",
        "--ext_path",
        ext_path,
        "--sim_scores_path",
        sim_scores_path,
        "--video_feature_dir",
        video_feature_dir,
        "--use_fusion",
        "True",
        "--deterministic",
        "True",
        "--external_features",
        "False",
        "--no_retrieval",
        "False",
        "--prompt_path",
        prompt_path,
        "--freeze_qformer_txt",
        "True",
        "--freeze_vit",
        "True",
        "--freeze_llm",
        "True",
        "--load_video_feature",
        "True",
        "--share_query_tokens",
        "True",
        "--vit_precision",
        "fp16",
        "--llm_model",
        llm_model,
    ]


def run_g1_evcap_task(
    *,
    evcap_work_dir: Path,
    eval_script: Path,
    canonical_checkpoint: Path,
    task_out_dir: Path,
    arm_name: str,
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
    smoke_limit: int = 0,
    source_git_sha: str | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    eval_dir, train_dir, ckpt_link = prepare_eval_train_routing(
        task_out_dir=task_out_dir,
        canonical_checkpoint=canonical_checkpoint,
    )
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

    os.environ["TORCH_HOME"] = torch_home
    os.environ["HUGGINGFACE_HUB_CACHE"] = hf_cache
    os.environ["TRANSFORMERS_CACHE"] = hf_cache
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_TF"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    old_cwd = os.getcwd()
    old_argv = list(sys.argv)
    t0 = time.time()
    os.chdir(evcap_work_dir)
    if str(evcap_work_dir) not in sys.path:
        sys.path.insert(0, str(evcap_work_dir))

    try:
        if smoke_limit > 0:
            loader = importlib.import_module("dataset.msrvtt.vl_dataloader")
            orig_make = loader.make_data_loader

            def _bounded_make(*args: Any, **kwargs: Any):
                it, sel = orig_make(*args, **kwargs)
                return itertools.islice(it, int(smoke_limit)), sel

            loader.make_data_loader = _bounded_make

        sys.argv = argv
        runpy.run_path(str(eval_script), run_name="__main__")
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)

    cands = sorted(eval_dir.glob("*generated_captions.json"))
    if len(cands) != 1:
        raise RuntimeError(f"Expected 1 *generated_captions.json in {eval_dir}, found {len(cands)}")
    pred_path = cands[0]
    recs = json.loads(pred_path.read_text(encoding="utf-8"))
    expected_rows = smoke_limit if smoke_limit > 0 else 2990
    if len(recs) != expected_rows:
        raise RuntimeError(f"G1 row count mismatch for {arm_name}: got {len(recs)}, expected {expected_rows}")

    # Expose a canonical top-level symlink inside task_out_dir for uniform discovery
    top_link = Path(task_out_dir) / "generated_captions.json"
    if top_link.is_symlink() or top_link.exists():
        top_link.unlink()
    try:
        top_link.symlink_to(pred_path.resolve())
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            shutil.copy2(pred_path.resolve(), top_link)
        else:
            raise

    git_sha = source_git_sha or resolve_git_sha(Path(__file__).resolve().parents[2])
    receipt = {
        "schema": "uarcap_pkg2.g1_task_receipt.v1",
        "task_kind": "G1_2X2",
        "arm": arm_name,
        "text_topn": text_topn,
        "visual_topn": visual_topn,
        "smoke_limit": smoke_limit,
        "backend_mode": "EVCAP_VIDEOLLAMA_GPU_REAL",
        "is_synthetic_mock": False,
        "source_git_sha": git_sha,
        "eval_dir": str(eval_dir),
        "train_ckpt_link": str(ckpt_link),
        "prediction_file": str(pred_path),
        "prediction_sha256": sha256_file(pred_path),
        "n_rows_written": len(recs),
        "elapsed_sec": round(time.time() - t0, 2),
        "generated_utc": utcnow(),
    }
    atomic_write_json(Path(task_out_dir) / "run_receipt.json", receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated BN launcher for frozen EVCap G1-2x2 evaluator")
    ap.add_argument("--evcap-work-dir", type=Path, required=True)
    ap.add_argument("--eval-script", type=Path, required=True)
    ap.add_argument("--canonical-checkpoint", type=Path, required=True)
    ap.add_argument("--task-out-dir", type=Path, required=True)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--text-topn", type=int, required=True)
    ap.add_argument("--visual-topn", type=int, required=True)
    ap.add_argument("--test-yaml", required=True)
    ap.add_argument("--ext-path", required=True)
    ap.add_argument("--sim-scores-path", required=True)
    ap.add_argument("--video-feature-dir", required=True)
    ap.add_argument("--prompt-path", required=True)
    ap.add_argument("--llm-model", required=True)
    ap.add_argument("--torch-home", required=True)
    ap.add_argument("--hf-cache", required=True)
    ap.add_argument("--smoke-limit", type=int, default=0)
    ap.add_argument("--source-git-sha", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    rec = run_g1_evcap_task(
        evcap_work_dir=args.evcap_work_dir,
        eval_script=args.eval_script,
        canonical_checkpoint=args.canonical_checkpoint,
        task_out_dir=args.task_out_dir,
        arm_name=args.arm_name,
        text_topn=args.text_topn,
        visual_topn=args.visual_topn,
        test_yaml=args.test_yaml,
        ext_path=args.ext_path,
        sim_scores_path=args.sim_scores_path,
        video_feature_dir=args.video_feature_dir,
        prompt_path=args.prompt_path,
        llm_model=args.llm_model,
        torch_home=args.torch_home,
        hf_cache=args.hf_cache,
        smoke_limit=args.smoke_limit,
        source_git_sha=args.source_git_sha,
        device=args.device,
    )
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
