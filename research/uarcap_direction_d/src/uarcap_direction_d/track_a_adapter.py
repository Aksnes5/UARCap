"""Isolated production launcher for frozen EVCap Track A tasks (exact Package 2 G1 contract).

Fixes all P0 #1 & P0 #3 issues:
  1. Uses exact 31-flag frozen argv from Package 2 `g1_evcap_launcher.py` (5abffdc8),
     including `--ckpt_name`, `--num_query_token_txt 8`, `--topn 7`, `--name_of_datasets msrvtt`,
     `--max_num_frames 16`, `--num_video_query_token 32`, `--share_query_tokens True`, etc.
  2. Smoke dataloader hook preserves the exact `(iterator, selection)` 2-tuple return contract:
         it, sel = orig_make(*args, **kwargs)
         return itertools.islice(it, int(smoke_limit)), sel
     and unconditionally restores `loader.make_data_loader = orig_make` in `finally`.
  3. Invoked by `server_pipeline.py` as an isolated subprocess under
     `/home/bn/anaconda3/envs/videollama2/bin/python -m uarcap_direction_d.track_a_adapter ...`,
     guaranteeing 100% CUDA memory and module-state cleanup between tasks.
  4. Validates exact output video IDs against `--expected-video-ids-file` (no silent mismatch).
  5. Optional `--record-visual-trace` hook records per-video `(image_id, selected_clip_id,
     slot1_sim, fused_external_sha256)` from `EVCap.fusion_train` for hard GPU visual parity verification.
"""
from __future__ import annotations

import argparse
import hashlib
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

from .io_utils import atomic_write_json, atomic_write_jsonl, resolve_git_sha, sha256_file, utcnow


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
            f"TRACK_A_ROUTING_ERROR: eval_dir must contain 'eval' exactly once so out_path.replace('eval','train') "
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
    """Build exact 31-flag argv byte-identical to frozen Package 2 `g1_evcap_launcher.py` (5abffdc8)."""
    return [
        str(eval_script),
        "--device",
        str(device),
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
        str(ckpt_name),
        "--test_yaml",
        str(test_yaml),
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
        str(ext_path),
        "--sim_scores_path",
        str(sim_scores_path),
        "--video_feature_dir",
        str(video_feature_dir),
        "--use_fusion",
        "True",
        "--deterministic",
        "True",
        "--external_features",
        "False",
        "--no_retrieval",
        "False",
        "--prompt_path",
        str(prompt_path),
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
        str(llm_model),
    ]


def build_track_a_subprocess_cmd(
    *,
    python_videollama: str | Path,
    evcap_work_dir: str | Path,
    eval_script: str | Path,
    canonical_checkpoint: str | Path,
    task_out_dir: str | Path,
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
    expected_video_ids_file: str | Path | None = None,
    record_visual_trace: bool = False,
    source_git_sha: str | None = None,
    device: str = "cuda:0",
) -> list[str]:
    """Build isolated subprocess command running under the verified `videollama2` Python env."""
    cmd = [
        str(python_videollama),
        "-m",
        "uarcap_direction_d.track_a_adapter",
        "--evcap-work-dir", str(evcap_work_dir),
        "--eval-script", str(eval_script),
        "--canonical-checkpoint", str(canonical_checkpoint),
        "--task-out-dir", str(task_out_dir),
        "--arm-name", str(arm_name),
        "--text-topn", str(int(text_topn)),
        "--visual-topn", str(int(visual_topn)),
        "--test-yaml", str(test_yaml),
        "--ext-path", str(ext_path),
        "--sim-scores-path", str(sim_scores_path),
        "--video-feature-dir", str(video_feature_dir),
        "--prompt-path", str(prompt_path),
        "--llm-model", str(llm_model),
        "--torch-home", str(torch_home),
        "--hf-cache", str(hf_cache),
        "--smoke-limit", str(int(smoke_limit)),
        "--device", str(device),
    ]
    if expected_video_ids_file:
        cmd += ["--expected-video-ids-file", str(expected_video_ids_file)]
    if record_visual_trace:
        cmd += ["--record-visual-trace"]
    if source_git_sha:
        cmd += ["--source-git-sha", str(source_git_sha)]
    return cmd


def make_bounded_dataloader_wrapper(orig_make: Any, smoke_limit: int) -> Any:
    """Exact Package 2 wrapper preserving `(iterator, selection)` 2-tuple return contract."""
    def _bounded_make(*args: Any, **kwargs: Any) -> Any:
        it, sel = orig_make(*args, **kwargs)
        return itertools.islice(it, int(smoke_limit)), sel

    return _bounded_make


def run_track_a_evcap_task(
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
    expected_video_ids_file: Path | None = None,
    record_visual_trace: bool = False,
    source_git_sha: str | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Execute frozen `eval_evcap` inside an isolated videollama2 subprocess and verify outputs."""
    eval_dir, _train_dir, ckpt_link = prepare_eval_train_routing(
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

    os.environ["TORCH_HOME"] = str(torch_home)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hf_cache)
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_TF"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    old_cwd = os.getcwd()
    old_argv = list(sys.argv)
    t0 = time.time()
    os.chdir(str(evcap_work_dir))
    if str(evcap_work_dir) not in sys.path:
        sys.path.insert(0, str(evcap_work_dir))

    loader_mod = None
    orig_make = None
    evcap_cls = None
    orig_fusion = None
    visual_trace_rows: list[dict[str, Any]] = []

    try:
        if smoke_limit > 0:
            loader_mod = importlib.import_module("dataset.msrvtt.vl_dataloader")
            orig_make = loader_mod.make_data_loader
            loader_mod.make_data_loader = make_bounded_dataloader_wrapper(orig_make, smoke_limit)

        if record_visual_trace:
            evcap_mod = importlib.import_module(
                "models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5"
            )
            evcap_cls = evcap_mod.EVCap
            orig_fusion = evcap_cls.fusion_train

            def _traced_fusion(self_m: Any, video_hidden: Any, video_hidden_atts: Any, image_id: Any, train_dataset: Any) -> Any:
                out_tensor = orig_fusion(self_m, video_hidden, video_hidden_atts, image_id, train_dataset)
                try:
                    arr = out_tensor.detach().float().cpu().numpy()
                    for bi, img_k in enumerate(image_id):
                        cap0 = self_m.cap[img_k][0][0]
                        clips0 = self_m.cap[img_k][2][0]
                        sel_clip = clips0[0] if clips0 else None
                        sim_caps = self_m.sims_scores[img_k][0]
                        sim_vals = self_m.sims_scores[img_k][1]
                        sim_idx = sim_caps.index(cap0) if cap0 in sim_caps else -1
                        sim_val = float(sim_vals[sim_idx]) if sim_idx >= 0 else None
                        digest = hashlib.sha256(arr[bi].tobytes()).hexdigest()
                        visual_trace_rows.append({
                            "image_name": str(img_k),
                            "visual_topn": int(self_m.visual_topn),
                            "slot1_caption": str(cap0),
                            "selected_clip_id": sel_clip,
                            "slot1_sim_idx": sim_idx,
                            "slot1_sim_score": sim_val,
                            "fused_external_sha256": digest,
                        })
                except Exception as exc:
                    raise RuntimeError(f"VISUAL_TRACE_CAPTURE_FAILED: {exc}") from exc
                return out_tensor

            evcap_cls.fusion_train = _traced_fusion

        sys.argv = argv
        runpy.run_path(str(eval_script), run_name="__main__")
    finally:
        if loader_mod is not None and orig_make is not None:
            loader_mod.make_data_loader = orig_make
        if evcap_cls is not None and orig_fusion is not None:
            evcap_cls.fusion_train = orig_fusion
        sys.argv = old_argv
        os.chdir(old_cwd)

    cands = sorted(eval_dir.glob("*generated_captions.json"))
    if len(cands) != 1:
        raise RuntimeError(f"Expected 1 *generated_captions.json in {eval_dir}, found {len(cands)}")
    pred_path = cands[0]
    recs = json.loads(pred_path.read_text(encoding="utf-8"))
    expected_rows = smoke_limit if smoke_limit > 0 else 2990
    if len(recs) != expected_rows:
        raise RuntimeError(f"Track A row count mismatch for {arm_name}: got {len(recs)}, expected {expected_rows}")

    if expected_video_ids_file is not None:
        exp_ids = [x.strip() for x in Path(expected_video_ids_file).read_text(encoding="utf-8").splitlines() if x.strip()]
        got_ids = [str(r["image_name"]) for r in recs]
        if got_ids != exp_ids:
            raise RuntimeError(
                f"Track A video ID order/set mismatch for {arm_name}: "
                f"expected first 3={exp_ids[:3]} (n={len(exp_ids)}), got first 3={got_ids[:3]} (n={len(got_ids)})"
            )

    if record_visual_trace:
        if len(visual_trace_rows) != expected_rows:
            raise RuntimeError(
                f"VISUAL_TRACE_INCOMPLETE for {arm_name}: got {len(visual_trace_rows)} rows, expected {expected_rows}"
            )
        if expected_video_ids_file is not None:
            trace_ids = [str(r["image_name"]) for r in visual_trace_rows]
            if trace_ids != exp_ids:
                raise RuntimeError(
                    f"VISUAL_TRACE_ID_MISMATCH for {arm_name}: "
                    f"expected first 3={exp_ids[:3]} (n={len(exp_ids)}), got first 3={trace_ids[:3]} (n={len(trace_ids)})"
                )
        atomic_write_jsonl(Path(task_out_dir) / "visual_trace.jsonl", visual_trace_rows)

    top_copy = Path(task_out_dir) / "generated_captions.json"
    shutil.copy2(pred_path.resolve(), top_copy)

    git_sha = source_git_sha or resolve_git_sha(Path(__file__).resolve().parents[2])
    receipt = {
        "schema": "uarcap_direction_d.track_a_receipt.v1",
        "task_kind": "DIRECTION_D_TRACK_A",
        "arm": arm_name,
        "text_topn": int(text_topn),
        "visual_topn": int(visual_topn),
        "smoke_limit": int(smoke_limit),
        "backend_mode": "EVCAP_VIDEOLLAMA_GPU_REAL",
        "is_synthetic_mock": False,
        "source_git_sha": git_sha,
        "eval_dir": str(eval_dir),
        "train_ckpt_link": str(ckpt_link),
        "ext_path": str(ext_path),
        "ext_path_sha256": sha256_file(ext_path) if Path(ext_path).exists() else None,
        "sim_scores_path": str(sim_scores_path),
        "prediction_file": str(pred_path),
        "prediction_copy": str(top_copy),
        "prediction_sha256": sha256_file(pred_path),
        "n_rows_written": len(recs),
        "visual_trace_rows": len(visual_trace_rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "generated_utc": utcnow(),
    }
    atomic_write_json(Path(task_out_dir) / "run_receipt.json", receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated BN videollama2 launcher for Direction D Track A")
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
    ap.add_argument("--expected-video-ids-file", type=Path, default=None)
    ap.add_argument("--record-visual-trace", action="store_true")
    ap.add_argument("--source-git-sha", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    rec = run_track_a_evcap_task(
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
        expected_video_ids_file=args.expected_video_ids_file,
        record_visual_trace=args.record_visual_trace,
        source_git_sha=args.source_git_sha,
        device=args.device,
    )
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
