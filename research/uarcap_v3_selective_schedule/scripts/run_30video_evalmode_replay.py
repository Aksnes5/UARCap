#!/usr/bin/env python3
"""Isolated 30-Video Minimal Inference-Mode Reproducibility Replay (Section 4.5).

Consumes the frozen 30-video ID list from `DEV_FORMAL_INPUT_OUTPUT_ALIGNMENT.json` and runs
three strictly isolated inference modes x 2 repeats each under the shared GPU lock:
  - Mode A (`A_faithful`): original faithful mode (`model_eval_called=False`), repeat 1 & 2
  - Mode B (`B_video_qformer_eval_only`): `model.video_Qformer.eval()` only, repeat 1 & 2
  - Mode C (`C_full_model_eval`): full `model.eval()` candidate mode, repeat 1 & 2

Safety invariants:
- Strictly writes to isolated `<runtime_root>/runs_audit_30video_evalmode/` (REFUSES to write
  inside formal `<runtime_root>/runs/`).
- Acquires `/home/bn/videoufo_research/gpu.lock` unconditionally for real GPU runs.
- NEVER mixes candidate eval-mode predictions into formal frozen V3.0 experiment results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from uarcap_qfes.atomic_io import atomic_write_json, load_json, sha256_file, utc_now_iso
from uarcap_qfes.server_runner import acquire_shared_gpu_lock_unconditional

DEFAULT_ALIGNMENT_JSON = (
    Path(__file__).resolve().parents[2]
    / "uarcap_v3_offline_development"
    / "DEV_FORMAL_INPUT_OUTPUT_ALIGNMENT.json"
)

REPLAY_MODES: tuple[str, ...] = (
    "A_faithful",
    "B_video_qformer_eval_only",
    "C_full_model_eval",
)


def load_frozen_30_video_ids(alignment_json: str | Path = DEFAULT_ALIGNMENT_JSON) -> list[str]:
    doc = load_json(alignment_json)
    ids = list((doc.get("minimal_a6000_replay_probe_protocol") or {}).get("frozen_30_video_ids", []))
    if len(ids) != 30 or len(set(ids)) != 30:
        raise ValueError(f"Expected 30 unique frozen_30_video_ids in {alignment_json}, got {len(ids)}")
    return [str(x) for x in ids]


def assert_isolated_output_dir(out_dir: Path, runtime_root: Path) -> None:
    formal_runs = (runtime_root / "runs").resolve()
    resolved_out = out_dir.resolve()
    if resolved_out == formal_runs or formal_runs in resolved_out.parents:
        raise ValueError(
            f"REFUSED: 30-video audit output dir {resolved_out} must NEVER reside inside formal {formal_runs}!"
        )


def inspect_submodule_training_flags(model: Any) -> dict[str, Any]:
    submodules = ("visual_encoder", "ln_vision", "Qformer", "video_Qformer", "llama_model", "llama_proj")
    flags: dict[str, Any] = {"root_model_training": bool(getattr(model, "training", False))}
    for name in submodules:
        sub = getattr(model, name, None)
        flags[name] = None if sub is None else bool(getattr(sub, "training", False))
    return flags


def apply_replay_mode(model: Any, mode: str) -> dict[str, Any]:
    """Configure model submodule training flags deterministically for Mode A / B / C and assert no cross-mode contamination."""
    if mode not in REPLAY_MODES:
        raise ValueError(f"Unknown replay mode: {mode}")
    if mode == "A_faithful":
        # Preserve fresh faithful state immediately after load_textonly_evcap_faithful(..., eval_mode=False)
        flags = inspect_submodule_training_flags(model)
        if flags.get("root_model_training") is False:
            raise RuntimeError("MODE_CONTAMINATION: Mode A_faithful received a model already switched to eval()!")
    elif mode == "B_video_qformer_eval_only":
        vq = getattr(model, "video_Qformer", None)
        if vq is not None and hasattr(vq, "eval"):
            vq.eval()
        flags = inspect_submodule_training_flags(model)
        if flags.get("video_Qformer") is True:
            raise RuntimeError("MODE_B_ERROR: video_Qformer remained in training mode after .eval()!")
    elif mode == "C_full_model_eval":
        if hasattr(model, "eval"):
            model.eval()
        flags = inspect_submodule_training_flags(model)
        if flags.get("root_model_training") is True:
            raise RuntimeError("MODE_C_ERROR: root model remained in training mode after .eval()!")
    return flags


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def compare_prediction_maps(
    preds_a: Mapping[str, str],
    preds_b: Mapping[str, str],
    ordered_ids: Sequence[str],
    scores_a: Mapping[str, float] | None = None,
    scores_b: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    n = len(ordered_ids)
    exact = 0
    changed_ids: list[str] = []
    deltas: list[float] = []
    for vid in ordered_ids:
        ca = str(preds_a.get(vid, "")).strip()
        cb = str(preds_b.get(vid, "")).strip()
        if ca == cb:
            exact += 1
        else:
            changed_ids.append(vid)
        if scores_a is not None and scores_b is not None and vid in scores_a and vid in scores_b:
            deltas.append(float(scores_b[vid]) - float(scores_a[vid]))
    mean_delta = round(float(np.mean(deltas)), 6) if deltas else None
    max_abs_delta = round(float(np.max(np.abs(deltas))), 6) if deltas else None
    return {
        "n_videos": n,
        "exact_match_count": exact,
        "exact_match_rate": round(exact / n, 6) if n else 0.0,
        "changed_count": len(changed_ids),
        "changed_video_ids_sample": changed_ids[:10],
        "mean_cider_x100_delta_b_minus_a": mean_delta,
        "max_abs_cider_x100_delta": max_abs_delta,
    }


def run_30video_replay_suite(
    *,
    runtime_root: Path,
    out_dir: Path,
    video_ids: Sequence[str],
    arm_runner_fn: Callable[[str, int, Sequence[str]], dict[str, Any]],
    seed: int = 42,
    repeats: int = 2,
    ext_path: Path | None = None,
    gpu_lock_path: Path | None = None,
    use_gpu_lock: bool = True,
) -> dict[str, Any]:
    """Execute Mode A/B/C x `repeats` cleanly and compute repeat & cross-mode reproducibility metrics."""
    assert_isolated_output_dir(out_dir, runtime_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: dict[str, dict[str, Any]] = {}
    t_suite_0 = time.monotonic()

    def _exec_all() -> None:
        for mode in REPLAY_MODES:
            for rep in range(1, repeats + 1):
                run_key = f"{mode}__rep{rep}"
                _seed_everything(seed)
                t0 = time.monotonic()
                res = arm_runner_fn(mode, rep, video_ids)
                elapsed_s = round(time.monotonic() - t0, 3)
                preds = {str(k): str(v) for k, v in res["predictions"].items()}
                scores = {str(k): float(v) for k, v in (res.get("per_sample_cider_x100") or {}).items()}
                mean_cider = (
                    round(float(np.mean([scores[v] for v in video_ids if v in scores])), 6)
                    if scores
                    else res.get("mean_cider_x100")
                )
                pred_file = out_dir / f"{run_key}_predictions.json"
                atomic_write_json(pred_file, preds, indent=2, sort_keys=True)
                runs[run_key] = {
                    "mode": mode,
                    "repeat": rep,
                    "seed": seed,
                    "elapsed_sec": elapsed_s,
                    "training_flags": res.get("training_flags", {}),
                    "mean_cider_x100": mean_cider,
                    "per_sample_cider_x100": scores,
                    "predictions": preds,
                    "predictions_file": str(pred_file),
                    "predictions_sha256": sha256_file(pred_file),
                    "gpu_peak_mem_mb": res.get("gpu_peak_mem_mb"),
                }

    if use_gpu_lock and gpu_lock_path is not None:
        with acquire_shared_gpu_lock_unconditional(gpu_lock_path, runtime_root, "standalone__30video_evalmode_replay"):
            _exec_all()
    else:
        _exec_all()

    within_mode_repeatability: dict[str, Any] = {}
    for mode in REPLAY_MODES:
        r1 = runs[f"{mode}__rep1"]
        r2 = runs[f"{mode}__rep2"]
        within_mode_repeatability[mode] = compare_prediction_maps(
            r1["predictions"],
            r2["predictions"],
            video_ids,
            scores_a=r1["per_sample_cider_x100"] or None,
            scores_b=r2["per_sample_cider_x100"] or None,
        )

    cross_mode_shifts: dict[str, Any] = {}
    for ma, mb in (
        ("A_faithful", "B_video_qformer_eval_only"),
        ("A_faithful", "C_full_model_eval"),
        ("B_video_qformer_eval_only", "C_full_model_eval"),
    ):
        ra = runs[f"{ma}__rep1"]
        rb = runs[f"{mb}__rep1"]
        cross_mode_shifts[f"{mb}_vs_{ma}"] = compare_prediction_maps(
            ra["predictions"],
            rb["predictions"],
            video_ids,
            scores_a=ra["per_sample_cider_x100"] or None,
            scores_b=rb["per_sample_cider_x100"] or None,
        )

    # Honest diagnosis of unresolved nondeterminism
    unresolved: list[str] = []
    if within_mode_repeatability["C_full_model_eval"]["exact_match_rate"] < 1.0:
        unresolved.append("NON_DETERMINISM_PERSISTS_UNDER_FULL_MODEL_EVAL_CHECK_CUDA_KERNELS_OR_DECODER")
    if (
        within_mode_repeatability["A_faithful"]["exact_match_rate"] < 1.0
        and within_mode_repeatability["B_video_qformer_eval_only"]["exact_match_rate"] < 1.0
    ):
        unresolved.append("VIDEO_QFORMER_EVAL_ALONE_DID_NOT_ELIMINATE_REPEAT_VARIANCE")

    compact_runs = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("predictions", "per_sample_cider_x100")}
        for k, v in runs.items()
    }
    report = {
        "schema": "uarcap_v3.30video_evalmode_replay_report.v1",
        "generated_utc": utc_now_iso(),
        "isolated_audit_only": True,
        "mixed_into_formal_results": False,
        "seed": seed,
        "repeats_per_mode": repeats,
        "n_videos": len(video_ids),
        "video_ids_sha256": hashlib.sha256("\n".join(video_ids).encode("utf-8")).hexdigest(),
        "ext_path": str(ext_path) if ext_path else None,
        "ext_sha256": sha256_file(ext_path) if (ext_path and ext_path.is_file()) else None,
        "total_elapsed_sec": round(time.monotonic() - t_suite_0, 3),
        "runs": compact_runs,
        "within_mode_repeatability": within_mode_repeatability,
        "cross_mode_shifts": cross_mode_shifts,
        "unresolved_nondeterminism_flags": unresolved,
    }
    atomic_write_json(out_dir / "REPLAY_30VIDEO_EVALMODE_REPORT.json", report)
    return report


def _build_server_arm_runner(
    *,
    server_paths: Mapping[str, Any],
    ext_path: Path,
    k: int,
    device: str,
) -> Callable[[str, int, Sequence[str]], dict[str, Any]]:
    import sys
    import torch  # type: ignore
    from einops import rearrange  # type: ignore

    from uarcap_qfes.eval_adapter import (
        build_official_pycocoevalcap_scorer,
        load_textonly_evcap_faithful,
        make_evcap_loader_args,
        resolve_local_vicuna_model_dir,
        run_evcap_original_inference_loop,
    )
    from uarcap_qfes.server_runner import _load_msrvtt_gt_refs

    assets = server_paths["original_assets"]
    deploy_dir = Path(server_paths["legacy_baseline_deploy"])
    llama_dir, _ = resolve_local_vicuna_model_dir(server_paths, deploy_dir=deploy_dir, require_exists=True)
    refs = _load_msrvtt_gt_refs(assets["msrvtt_test_videodatainfo"])
    scorer = build_official_pycocoevalcap_scorer(Path(assets["cocoeval_script"]).resolve().parent)

    def _run_arm(mode: str, rep: int, video_ids: Sequence[str]) -> dict[str, Any]:
        """Freshly instantiate model per arm & repeat (zero cross-mode state contamination!) using REAL EVCap beam_search contract."""
        del rep
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model, _load_audit = load_textonly_evcap_faithful(
            deploy_dir=deploy_dir,
            ckpt_path=assets["textonly_checkpoint"],
            ext_path=ext_path,
            prompt_path=assets["prompt_original"],
            k=k,
            device=device,
            eval_mode=(mode == "C_full_model_eval"),
            llama_model_dir=llama_dir,
        )
        tflags = apply_replay_mode(model, mode)

        if str(deploy_dir) not in sys.path:
            sys.path.insert(0, str(deploy_dir))
        prev_cwd = os.getcwd()
        os.chdir(str(deploy_dir))
        preds: dict[str, str] = {}
        try:
            from dataset.msrvtt.vl_dataloader import make_data_loader  # type: ignore
            from search import beam_search  # type: ignore

            loader_args = make_evcap_loader_args(device=device, bs=1, max_num_frames=16, num_workers=1)
            test_dataloader, _ = make_data_loader(
                loader_args, str(assets["test_yaml_16frames"]), None, is_distributed=False, is_train=False
            )
            with torch.no_grad():
                rows = run_evcap_original_inference_loop(
                    dataloader=test_dataloader,
                    model=model,
                    tokenizer=model.llama_tokenizer,
                    beam_search_fn=beam_search,
                    rearrange_fn=rearrange,
                    device=device,
                    beam_width=5,
                    mode="textonly",
                    expected_ids=set(video_ids),
                )
            preds = {str(r["image_name"]): str(r.get("caption", r.get("prediction", ""))).strip() for r in rows}
        finally:
            os.chdir(prev_cwd)

        score_res = scorer(preds, refs, list(video_ids))
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else None
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "predictions": preds,
            "training_flags": tflags,
            "mean_cider_x100": score_res.get("CIDEr_x100"),
            "per_sample_cider_x100": score_res.get("per_sample_cider", {}),
            "gpu_peak_mem_mb": peak_mb,
        }

    return _run_arm


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated 30-video 3-mode x 2-repeat inference reproducibility replay.")
    ap.add_argument("--runtime-root", type=Path, required=True)
    ap.add_argument("--server-paths", type=Path, required=True)
    ap.add_argument("--alignment-json", type=Path, default=DEFAULT_ALIGNMENT_JSON)
    ap.add_argument("--ext-path", type=Path, default=None, help="Defaults to <runtime-root>/assets/qfes/videoufo_full__f5_qfes_joint__k7.json")
    ap.add_argument("--out-dir", type=Path, default=None, help="Defaults to <runtime-root>/runs_audit_30video_evalmode")
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--execute-gpu", action="store_true", help="Actually execute GPU replay (default is read-only dry-run)")
    args = ap.parse_args(argv)

    video_ids = load_frozen_30_video_ids(args.alignment_json)
    sp = load_json(args.server_paths)
    ext_path = args.ext_path or (args.runtime_root / "assets" / "qfes" / "videoufo_full__f5_qfes_joint__k7.json")
    out_dir = args.out_dir or (args.runtime_root / "runs_audit_30video_evalmode")
    assert_isolated_output_dir(out_dir, args.runtime_root)

    if not args.execute_gpu:
        dry = {
            "schema": "uarcap_v3.30video_evalmode_replay_dryrun.v1",
            "generated_utc": utc_now_iso(),
            "mode": "DRY_RUN_READ_ONLY",
            "n_videos": len(video_ids),
            "video_ids_sample": video_ids[:5],
            "ext_path": str(ext_path),
            "ext_exists": ext_path.is_file(),
            "out_dir": str(out_dir),
            "gpu_lock_file": sp.get("gpu_lock_file"),
            "modes": list(REPLAY_MODES),
            "repeats_per_mode": 2,
            "isolated_from_formal_runs": True,
        }
        print(json.dumps(dry, indent=2, ensure_ascii=False))
        return 0

    if not ext_path.is_file():
        raise FileNotFoundError(f"Required frozen evidence pack missing: {ext_path}")

    arm_fn = _build_server_arm_runner(server_paths=sp, ext_path=ext_path, k=args.k, device=args.device)
    report = run_30video_replay_suite(
        runtime_root=args.runtime_root,
        out_dir=out_dir,
        video_ids=video_ids,
        arm_runner_fn=arm_fn,
        seed=args.seed,
        repeats=2,
        ext_path=ext_path,
        gpu_lock_path=Path(sp.get("gpu_lock_file", "/home/bn/videoufo_research/gpu.lock")),
        use_gpu_lock=True,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
