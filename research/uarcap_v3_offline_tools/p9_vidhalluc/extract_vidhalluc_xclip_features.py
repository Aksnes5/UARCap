"""Server GPU X-CLIP Feature Extractor for VidHalluc shared600 (598 unique clips).

Matches the exact frozen X-CLIP ViT-B/16 (`k600_16_16.pth`) 16-frame uniform sampling and
normalization contract used for MSR-VTT (`msrvtt_test_video_xclip_faithful_v2_*`) and MSVD,
producing:
  - `vidhalluc_shared600_xclip_video_fp16.npy`   shape [N, 512], float16, L2-normalized video embeddings
  - `vidhalluc_shared600_xclip_imgfeat_fp16.npy` shape [N, 16, 512], float16, frame features for prompt_generator
  - `vidhalluc_shared600_xclip_ids.txt`          N lines matching exact row order

Default mode supports `--dry-run` for CPU contract validation on Windows laptop without GPU/videos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

EXPECTED_NUM_FRAMES = 16
EXPECTED_EMBED_DIM = 512
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def uniform_frame_indices(total_frames: int, num_frames: int = EXPECTED_NUM_FRAMES) -> list[int]:
    """Deterministic 16-frame uniform sampling indices matching frozen X-CLIP preprocessing."""
    if total_frames <= 0:
        raise ValueError(f"Video has non-positive frame count: {total_frames}")
    if total_frames == 1:
        return [0] * num_frames
    return [int(round(x)) for x in np.linspace(0, total_frames - 1, num_frames)]


def verify_xclip_feature_bundle(
    video_emb_path: str | Path,
    imgfeat_path: str | Path,
    ids_path: str | Path,
    expected_clip_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify shapes, dtypes, finite values, L2 norms, and exact ID alignment of extracted features."""
    v_p, i_p, id_p = Path(video_emb_path), Path(imgfeat_path), Path(ids_path)
    reasons: list[str] = []
    for p in (v_p, i_p, id_p):
        if not p.exists():
            reasons.append(f"MISSING:{p}")
    if reasons:
        return {"valid": False, "reasons": reasons}

    ids = [ln.strip() for ln in id_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    v = np.load(v_p)
    img = np.load(i_p)

    if v.ndim != 2 or v.shape[0] != len(ids) or v.shape[1] != EXPECTED_EMBED_DIM:
        reasons.append(f"VIDEO_EMB_SHAPE_INVALID:{v.shape},n_ids={len(ids)}")
    if img.ndim != 3 or img.shape[0] != len(ids) or img.shape[1] != EXPECTED_NUM_FRAMES or img.shape[2] != EXPECTED_EMBED_DIM:
        reasons.append(f"IMGFEAT_SHAPE_INVALID:{img.shape},n_ids={len(ids)}")
    if v.dtype != np.float16:
        reasons.append(f"VIDEO_EMB_DTYPE_NOT_FP16:{v.dtype}")
    if img.dtype != np.float16:
        reasons.append(f"IMGFEAT_DTYPE_NOT_FP16:{img.dtype}")
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(img)):
        reasons.append("NON_FINITE_VALUES_DETECTED")
    if len(set(ids)) != len(ids):
        reasons.append("DUPLICATE_CLIP_IDS")
    if expected_clip_ids is not None:
        exp_list = [str(c).strip() for c in expected_clip_ids if str(c).strip()]
        exp_set = set(exp_list)
        missing = exp_set - set(ids)
        extra = set(ids) - exp_set
        if missing:
            reasons.append(f"MISSING_EXPECTED_CLIPS:{len(missing)}")
        if extra:
            reasons.append(f"EXTRA_CLIPS:{len(extra)}")
        # Fixes G09 (P1): enforce EXACT row order alignment (`ids == exp_list`), rejecting reversed IDs!
        if not missing and not extra and ids != exp_list:
            reasons.append("CLIP_ID_ORDER_MISMATCH")

    norms = np.linalg.norm(v.astype(np.float32), axis=1) if v.ndim == 2 and v.shape[0] > 0 else np.array([])
    min_v_norm = float(np.min(norms)) if norms.size else 0.0
    max_v_norm = float(np.max(norms)) if norms.size else 0.0
    if norms.size > 0 and min_v_norm < 1e-4:
        reasons.append(f"ZERO_OR_DEGENERATE_VIDEO_EMB_NORM:{min_v_norm:.6f}")

    # Fixes G09 (P1): reject zero-norm frame vectors inside imgfeat `[N, 16, 512]`!
    min_img_frame_norm = 0.0
    n_zero_img_frames = 0
    if img.ndim == 3 and img.shape[0] > 0:
        f_norms = np.linalg.norm(img.astype(np.float32), axis=2)
        min_img_frame_norm = float(np.min(f_norms))
        n_zero_img_frames = int(np.sum(f_norms < 1e-4))
        if n_zero_img_frames > 0:
            reasons.append(f"ZERO_IMGFEAT_FRAME_VECTORS:{n_zero_img_frames}")

    row_order_sha = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    return {
        "valid": len(reasons) == 0,
        "n_clips": len(ids),
        "video_emb_shape": list(v.shape),
        "imgfeat_shape": list(img.shape),
        "video_emb_dtype": str(v.dtype),
        "imgfeat_dtype": str(img.dtype),
        "min_l2_norm": min_v_norm,
        "max_l2_norm": max_v_norm,
        "min_imgfeat_frame_l2_norm": min_img_frame_norm,
        "n_zero_imgfeat_frames": n_zero_img_frames,
        "video_emb_sha256": hashlib.sha256(v_p.read_bytes()).hexdigest(),
        "imgfeat_sha256": hashlib.sha256(i_p.read_bytes()).hexdigest(),
        "ids_sha256": hashlib.sha256(id_p.read_bytes()).hexdigest(),
        "ordered_ids_sha256": row_order_sha,
        "reasons": reasons,
    }


def plan_extraction_dry_run(
    clip_ids_path: str | Path,
    video_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """CPU dry-run preflight checking clip list and video availability without loading torch/GPU."""
    clips = [ln.strip() for ln in Path(clip_ids_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    vdir = Path(video_dir)
    present = [c for c in clips if (vdir / f"{c}.mp4").is_file()] if vdir.exists() else []
    missing = [c for c in clips if c not in set(present)]
    return {
        "mode": "DRY_RUN_NO_GPU",
        "n_clips_requested": len(clips),
        "video_dir": str(vdir),
        "video_dir_exists": vdir.exists(),
        "n_videos_found": len(present),
        "n_videos_missing": len(missing),
        "missing_examples": missing[:10],
        "planned_outputs": {
            "video_emb": str(Path(out_dir) / "vidhalluc_shared600_xclip_video_fp16.npy"),
            "imgfeat": str(Path(out_dir) / "vidhalluc_shared600_xclip_imgfeat_fp16.npy"),
            "ids": str(Path(out_dir) / "vidhalluc_shared600_xclip_ids.txt"),
        },
        "expected_shapes": {
            "video_emb": [len(clips), EXPECTED_EMBED_DIM],
            "imgfeat": [len(clips), EXPECTED_NUM_FRAMES, EXPECTED_EMBED_DIM],
        },
        "gpu_required_for_execution": True,
    }


def extract_features_server_gpu(
    clip_ids_path: str | Path,
    video_dir: str | Path,
    xclip_repo_dir: str | Path,
    xclip_ckpt: str | Path,
    out_dir: str | Path,
    device: str = "cuda:0",
    batch_size: int = 8,
) -> dict[str, Any]:
    """Run real GPU X-CLIP feature extraction on Ubuntu server (requires torch, decord/cv2, CUDA)."""
    import cv2  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    clips = [ln.strip() for ln in Path(clip_ids_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    vdir = Path(video_dir)
    missing = [c for c in clips if not (vdir / f"{c}.mp4").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} VidHalluc ACH mp4 videos, e.g. {missing[:5]}")

    class _NullLog:
        def info(self, msg: Any) -> None:
            pass

    prev = os.getcwd()
    sys.path.insert(0, str(xclip_repo_dir))
    os.chdir(str(xclip_repo_dir))
    try:
        from models import xclip_all as xclip  # type: ignore

        sd = torch.load(str(xclip_ckpt), map_location="cpu")["model"]
        model = xclip.build_model(
            sd, T=EXPECTED_NUM_FRAMES, droppath=0.0, use_checkpoint=False, logger=_NullLog(),
            prompts_alpha=0.1, prompts_layers=2, use_cache=True, mit_layers=1, text_batch_size=0,
        ).to(device).eval()
    finally:
        os.chdir(prev)

    def _load_video_tensor(mp4_path: Path) -> np.ndarray:
        cap = cv2.VideoCapture(str(mp4_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()
            idxs = uniform_frame_indices(len(frames), EXPECTED_NUM_FRAMES)
            chosen = [frames[i] for i in idxs]
        else:
            idxs = uniform_frame_indices(total, EXPECTED_NUM_FRAMES)
            chosen = []
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, fr = cap.read()
                if not ok and chosen:
                    fr = chosen[-1]
                chosen.append(fr)
            cap.release()
        arrs = []
        for fr in chosen:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
            normed = (resized - CLIP_MEAN) / CLIP_STD
            arrs.append(np.transpose(normed, (2, 0, 1)))
        return np.stack(arrs, axis=0)  # [16, 3, 224, 224]

    all_v: list[np.ndarray] = []
    all_img: list[np.ndarray] = []
    for st in range(0, len(clips), batch_size):
        chunk = clips[st : st + batch_size]
        batch_np = np.stack([_load_video_tensor(vdir / f"{c}.mp4") for c in chunk], axis=0)
        b_t = torch.from_numpy(batch_np).to(device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            b, t, c, h, w = b_t.shape
            img_feat = model.encode_image(b_t.view(b * t, c, h, w)).view(b, t, -1)
            vid_feat = model.mit(img_feat)
            vid_feat = F.normalize(vid_feat.float(), dim=-1)
        all_v.append(vid_feat.cpu().numpy().astype(np.float16))
        all_img.append(img_feat.float().cpu().numpy().astype(np.float16))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    v_path = out / "vidhalluc_shared600_xclip_video_fp16.npy"
    i_path = out / "vidhalluc_shared600_xclip_imgfeat_fp16.npy"
    id_path = out / "vidhalluc_shared600_xclip_ids.txt"

    np.save(v_path, np.concatenate(all_v, axis=0))
    np.save(i_path, np.concatenate(all_img, axis=0))
    id_path.write_text("\n".join(clips) + "\n", encoding="utf-8")
    return verify_xclip_feature_bundle(v_path, i_path, id_path, expected_clip_ids=clips)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract X-CLIP features for VidHalluc shared600 clips.")
    ap.add_argument("--clip-ids", required=True)
    ap.add_argument("--video-dir", default="/home/bn/uarcap_q2_runtime/data/vidhalluc/videos/ACH")
    ap.add_argument("--xclip-repo-dir", default="/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP")
    ap.add_argument("--xclip-ckpt", default="/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP/modelpth/k600_16_16.pth")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", default=False)
    args = ap.parse_args(argv)

    if args.dry_run:
        res = plan_extraction_dry_run(args.clip_ids, args.video_dir, args.out_dir)
    else:
        res = extract_features_server_gpu(
            args.clip_ids, args.video_dir, args.xclip_repo_dir, args.xclip_ckpt,
            args.out_dir, device=args.device, batch_size=args.batch_size,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
