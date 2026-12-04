"""Isolated Extension Track A EVCap Launcher with Atomic Per-Sample Progress Receipt (Solves P0-2).

Why this module exists:
  Verified directly from frozen `eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py`
  (LF SHA-256 `89e12494809150638ab3d88bbdb1a05e1b4ea618c38bf23a5c18b417b9a1ee0c`, lines 49-97):
  EVCap accumulates all 2,990 predictions in memory (`predicts.append(predict)`) and writes
  `*_generated_captions.json` ONLY ONCE at the very end of the ~2.28-hour run.

Design invariants:
  1. NEVER modifies `eval_evcap_fix_video_llama_xclip_msrvtt_fusion_gate_prompt5.py`, model weights,
     random seed, retrieval inputs, or original `research/uarcap_direction_d/track_a_adapter.py`.
  2. Attaches a purely read-only observer wrapper around `EVCap.prompt_wrap` (capturing current
     `image_id`) and `search.beam_search` (capturing completion of each generated caption without
     altering any tensor or return value), atomically updating:
       `<task_out_dir>/track_a_inference_progress.json`
     through explicit phases:
       `MODEL_LOADING` -> `INFERENCING` (1..N samples) -> `WRITING_FINAL_JSON` -> `COMPLETED`.
  3. Unconditionally restores all wrapped attributes in `finally:`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

from uarcap_direction_d.io_utils import atomic_write_json, atomic_write_jsonl, resolve_git_sha, sha256_file, utcnow
from uarcap_direction_d.track_a_adapter import (
    build_evcap_eval_argv,
    make_bounded_dataloader_wrapper,
    prepare_eval_train_routing,
)

PROGRESS_FILENAME = "track_a_inference_progress.json"


class TrackAProgressWriter:
    """Atomic per-sample verified inference progress receipt writer for non-streaming EVCap."""

    def __init__(
        self,
        *,
        progress_path: Path,
        arm_name: str,
        expected_samples: int,
        source_git_sha: str,
        ext_path_sha256: str | None,
    ) -> None:
        self.progress_path = Path(progress_path)
        self.arm_name = str(arm_name)
        self.expected_samples = int(expected_samples)
        self.source_git_sha = str(source_git_sha)
        self.ext_path_sha256 = ext_path_sha256
        self.started_utc = utcnow()
        self.completed_samples = 0
        self.seen_image_ids: set[str] = set()
        self.current_image_id: str | None = None
        self.last_image_id: str | None = None
        self.last_prediction_sha256: str | None = None
        self.last_sample_utc: str | None = None
        self.phase = "MODEL_LOADING"
        self.pid = os.getpid()

    def _flush(self) -> None:
        payload = {
            "schema": "uarcap_direction_d_extension.track_a_progress.v1",
            "arm_name": self.arm_name,
            "phase": self.phase,
            "pid": self.pid,
            "source_git_sha": self.source_git_sha,
            "ext_path_sha256": self.ext_path_sha256,
            "completed_samples": self.completed_samples,
            "expected_samples": self.expected_samples,
            "last_image_id": self.last_image_id,
            "last_prediction_sha256": self.last_prediction_sha256,
            "started_utc": self.started_utc,
            "last_sample_utc": self.last_sample_utc,
            "updated_utc": utcnow(),
            "is_synthetic_mock": False,
        }
        atomic_write_json(self.progress_path, payload)

    def mark_model_loading(self) -> None:
        self.phase = "MODEL_LOADING"
        self._flush()

    def note_current_image_id(self, image_id: str) -> None:
        self.current_image_id = str(image_id)

    def record_sample_completed(self, prediction_text: str, image_id: str | None = None) -> None:
        img = str(image_id or self.current_image_id or f"sample_{self.completed_samples + 1}")
        if img not in self.seen_image_ids:
            self.seen_image_ids.add(img)
            self.completed_samples = len(self.seen_image_ids)
        self.last_image_id = img
        self.last_prediction_sha256 = hashlib.sha256(str(prediction_text or "").encode("utf-8")).hexdigest()
        self.last_sample_utc = utcnow()
        if self.expected_samples > 0 and self.completed_samples >= self.expected_samples:
            self.phase = "WRITING_FINAL_JSON"
        else:
            self.phase = "INFERENCING"
        self._flush()

    def mark_writing_final_json(self) -> None:
        self.phase = "WRITING_FINAL_JSON"
        self._flush()

    def mark_completed(self) -> None:
        self.phase = "COMPLETED"
        self._flush()


def build_ext_track_a_subprocess_cmd(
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
    """Build isolated subprocess argv invoking `uarcap_direction_d_extension.track_a_ext_adapter`."""
    cmd = [
        str(python_videollama),
        "-m",
        "uarcap_direction_d_extension.track_a_ext_adapter",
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


def run_ext_track_a_evcap_task(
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
    """Execute frozen `eval_evcap` under videollama2 Python while emitting atomic per-sample progress receipts."""
    task_out_dir = Path(task_out_dir).resolve()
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

    git_sha = source_git_sha or resolve_git_sha(Path(__file__).resolve().parents[2])
    ext_sha = sha256_file(ext_path) if Path(ext_path).exists() else None
    sim_scores_sha = sha256_file(sim_scores_path) if Path(sim_scores_path).exists() else None
    expected_rows = smoke_limit if smoke_limit > 0 else 2990

    progress_writer = TrackAProgressWriter(
        progress_path=task_out_dir / PROGRESS_FILENAME,
        arm_name=arm_name,
        expected_samples=expected_rows,
        source_git_sha=git_sha,
        ext_path_sha256=ext_sha,
    )
    progress_writer.mark_model_loading()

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
    orig_prompt_wrap = None
    search_mod = None
    orig_beam_search = None
    visual_trace_rows: list[dict[str, Any]] = []

    try:
        if smoke_limit > 0:
            loader_mod = importlib.import_module("dataset.msrvtt.vl_dataloader")
            orig_make = loader_mod.make_data_loader
            loader_mod.make_data_loader = make_bounded_dataloader_wrapper(orig_make, smoke_limit)

        evcap_mod = importlib.import_module(
            "models.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5"
        )
        evcap_cls = evcap_mod.EVCap

        # Pure read-only observer on prompt_wrap to record active image_id (zero tensor/output changes!)
        orig_prompt_wrap = evcap_cls.prompt_wrap

        def _observed_prompt_wrap(self_m: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                # Signature: prompt_wrap(self, img_embeds, atts_img, prompt_list, image_id, video_proj)
                img_id_arg = kwargs.get("image_id") if "image_id" in kwargs else (args[3] if len(args) >= 4 else None)
                if isinstance(img_id_arg, (list, tuple)) and img_id_arg:
                    progress_writer.note_current_image_id(str(img_id_arg[0]))
                elif img_id_arg is not None:
                    progress_writer.note_current_image_id(str(img_id_arg))
            except Exception:
                pass
            return orig_prompt_wrap(self_m, *args, **kwargs)

        evcap_cls.prompt_wrap = _observed_prompt_wrap

        # Pure read-only observer on search.beam_search to record each completed generated caption atomically!
        search_mod = importlib.import_module("search")
        orig_beam_search = search_mod.beam_search

        def _observed_beam_search(*args: Any, **kwargs: Any) -> Any:
            out = orig_beam_search(*args, **kwargs)
            try:
                sent = out[0] if isinstance(out, (list, tuple)) and out else str(out)
                progress_writer.record_sample_completed(str(sent))
            except Exception:
                pass
            return out

        search_mod.beam_search = _observed_beam_search

        if record_visual_trace:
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
        if evcap_cls is not None and orig_prompt_wrap is not None:
            evcap_cls.prompt_wrap = orig_prompt_wrap
        if search_mod is not None and orig_beam_search is not None:
            search_mod.beam_search = orig_beam_search
        sys.argv = old_argv
        os.chdir(old_cwd)

    progress_writer.mark_writing_final_json()
    cands = sorted(eval_dir.glob("*generated_captions.json"))
    if len(cands) != 1:
        raise RuntimeError(f"Expected 1 *generated_captions.json in {eval_dir}, found {len(cands)}")
    pred_path = cands[0]
    recs = json.loads(pred_path.read_text(encoding="utf-8"))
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
        atomic_write_jsonl(task_out_dir / "visual_trace.jsonl", visual_trace_rows)

    top_copy = task_out_dir / "generated_captions.json"
    shutil.copy2(pred_path.resolve(), top_copy)

    receipt = {
        "schema": "uarcap_direction_d_extension.track_a_receipt.v1",
        "task_kind": "DIRECTION_D_EXT_TRACK_A",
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
        "ext_path_sha256": ext_sha,
        "sim_scores_path": str(sim_scores_path),
        "sim_scores_path_sha256": sim_scores_sha,
        "prediction_file": str(pred_path),
        "prediction_copy": str(top_copy),
        "prediction_sha256": sha256_file(pred_path),
        "progress_file": str(task_out_dir / PROGRESS_FILENAME),
        "n_rows_written": len(recs),
        "visual_trace_rows": len(visual_trace_rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "generated_utc": utcnow(),
    }
    atomic_write_json(task_out_dir / "run_receipt.json", receipt)
    progress_writer.mark_completed()
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated BN videollama2 launcher for Extension Track A with per-sample progress")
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

    rec = run_ext_track_a_evcap_task(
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
