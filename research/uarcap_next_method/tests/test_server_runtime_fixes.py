"""Targeted tests for on-site server runtime fixes (2026-12-14).

Covers:
1. Production-matching 16-frame TSV decoding (aspect-preserving center crop + ImageNet norm).
2. TSV byte-offset index matching full relative paths to bare video ids (video0).
"""
import base64
import io

import numpy as np
import pytest
from PIL import Image

from uarcap_next.common.asset_builders import (
    build_tsv_byte_offset_index,
    decode_16frame_tsv_row_to_tensor,
)


def _b64_jpeg(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(buf, format="JPEG", quality=100)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_decode_16frame_tsv_center_crop_and_imagenet_norm():
    torch = pytest.importorskip("torch")
    # 299x224 frame: left/right 37-38 px stripes should be cropped away, center kept.
    arr = np.zeros((224, 299, 3), dtype=np.uint8)
    arr[:, :38, :] = 255
    arr[:, 38:261, :] = 128
    arr[:, 261:, :] = 255
    b = _b64_jpeg(arr)
    row = "\t".join(["datasets/MSRVTT-v2/videos/video0.mp4", '{"width":299,"height":224}'] + [b] * 16)
    t = decode_16frame_tsv_row_to_tensor(row)
    assert tuple(t.shape) == (16, 3, 224, 224)
    # Center pixel should be the 128 region (not white), normalized with ImageNet stats.
    center = t[0, :, 112, 112].numpy()
    expected = (128.0 / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    assert np.allclose(center, expected, atol=0.08)
    # Corner should not retain the cropped white stripe.
    assert float(t[0, :, 0, 0].mean()) < 0.5


def test_tsv_offset_index_matches_full_path_to_bare_video_id(tmp_path):
    p = tmp_path / "mini.tsv"
    p.write_text(
        "datasets/MSRVTT-v2/videos/video0.mp4\tmeta\tx\n"
        "datasets/MSRVTT-v2/videos/video1.mp4\tmeta\ty\n",
        encoding="utf-8",
    )
    idx = build_tsv_byte_offset_index(p, {"video1"})
    assert "video1" in idx
    with p.open("rb") as fh:
        fh.seek(idx["video1"])
        line = fh.readline().decode("utf-8")
    assert line.startswith("datasets/MSRVTT-v2/videos/video1.mp4")
