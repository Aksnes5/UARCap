"""Isolated candidate video-frame TSV reader fixing S01 silent single-image fallback.

DO NOT auto-deploy into frozen production runs without separate scientific/protocol approval.
Preserves:
- Complete 16+ pre-extracted frames -> normal multi-frame video branch
- Explicit single-image dataset mode (`input_modality="image"`) -> preserved unchanged
- Online video decoding (`row[0] == row[-1]`) -> validated explicit video branch
- Composite TSV (`is_composite=True`) -> strict suffix/key validation

Fixes S01:
- Under `input_modality="video"`, rows with fewer than `decoder_num_frames` pre-extracted frames
  (0, 1, 8, 15 frames) NEVER silently fall through to `get_image(row[-1])` + 16x duplication.
- Default `short_video_policy="error"` raises `VideoFrameContractError` with full row/video diagnostics.
- Optional explicitly approved `short_video_policy="uniform_resample"` uniformly resamples across
  available valid frames (only when >= 2 valid frames exist, NEVER duplicating a single last frame).
- Empty frame fields, corrupt base64, invalid images, duplicate IDs, and out-of-order IDs raise
  explicit `VideoFrameDecodeError` / `VideoManifestContractError` instead of silent zero-frame fallback.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image


class VideoFrameContractError(ValueError):
    """Raised when a video TSV row violates the expected multi-frame contract."""

    def __init__(
        self,
        message: str,
        *,
        video_id: str,
        row_index: int,
        expected_frames: int,
        actual_frames: int,
        reason: str,
    ) -> None:
        super().__init__(message)
        self.video_id = video_id
        self.row_index = row_index
        self.expected_frames = expected_frames
        self.actual_frames = actual_frames
        self.reason = reason


class VideoFrameDecodeError(ValueError):
    """Raised when a frame field is empty, corrupt base64, or undecodable."""

    def __init__(self, message: str, *, video_id: str, frame_index: int, reason: str) -> None:
        super().__init__(message)
        self.video_id = video_id
        self.frame_index = frame_index
        self.reason = reason


class VideoManifestContractError(ValueError):
    """Raised on duplicate IDs, missing IDs, or out-of-order key mismatches."""


def decode_base64_bgr(bytestring: str | bytes) -> np.ndarray:
    """Strict base64 + PIL image decode returning HxWx3 BGR uint8 array."""
    if not bytestring:
        raise ValueError("empty_base64_field")
    raw = base64.b64decode(bytestring, validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise ValueError(f"invalid_image_shape:{rgb.shape}")
    return rgb[:, :, ::-1].copy()


@dataclass
class CandidateReaderConfig:
    decoder_num_frames: int = 16
    img_res: int = 224
    input_modality: str = "video"  # "video" | "image"
    short_video_policy: str = "error"  # "error" | "uniform_resample"
    is_composite: bool = False
    is_train: bool = False
    strict_manifest_order: bool = True
    emit_audit_fields: bool = True


class CandidateVisionLanguageTSVReader:
    """Drop-in candidate replacement for the visual loading path of VisionLanguageTSVDataset."""

    def __init__(
        self,
        *,
        visual_tsv: Sequence[Sequence[str]],
        cap_tsv: Sequence[Sequence[str]],
        image_keys: Sequence[str],
        config: CandidateReaderConfig,
        raw_video_process: Callable[[list[Image.Image]], Any] | None = None,
        online_decoder: Callable[[str, Any, Any], np.ndarray | None] | None = None,
        img_decoder: Callable[[str | bytes], np.ndarray] = decode_base64_bgr,
    ) -> None:
        if config.input_modality not in ("video", "image"):
            raise ValueError(f"Unsupported input_modality: {config.input_modality}")
        if config.short_video_policy not in ("error", "uniform_resample"):
            raise ValueError(f"Unsupported short_video_policy: {config.short_video_policy}")
        if config.decoder_num_frames <= 0:
            raise ValueError("decoder_num_frames must be positive")

        self.visual_tsv = visual_tsv
        self.cap_tsv = cap_tsv
        self.image_keys = list(image_keys)
        self.config = config
        self.decoder_num_frames = config.decoder_num_frames
        self.img_res = config.img_res
        self.is_composite = config.is_composite
        self.is_train = config.is_train
        self.raw_video_process = raw_video_process or self._default_stack_transform
        self.online_decoder = online_decoder
        self.img_decoder = img_decoder
        self.anomaly_log: list[dict[str, Any]] = []

        self._validate_index_integrity()

    def _validate_index_integrity(self) -> None:
        if len(self.image_keys) != len(set(self.image_keys)):
            seen: set[str] = set()
            dups = [k for k in self.image_keys if (k in seen or seen.add(k))]
            raise VideoManifestContractError(f"Duplicate video/image keys in manifest: {dups[:5]}")
        if len(self.visual_tsv) != len(self.image_keys):
            raise VideoManifestContractError(
                f"visual_tsv row count ({len(self.visual_tsv)}) != image_keys count ({len(self.image_keys)})"
            )
        if len(self.cap_tsv) != len(self.image_keys):
            raise VideoManifestContractError(
                f"cap_tsv row count ({len(self.cap_tsv)}) != image_keys count ({len(self.image_keys)})"
            )
        if self.config.strict_manifest_order:
            for idx, key in enumerate(self.image_keys):
                vkey = self.visual_tsv[idx][0] if self.visual_tsv[idx] else ""
                ckey = self.cap_tsv[idx][0] if self.cap_tsv[idx] else ""
                if self.is_composite:
                    if not key.endswith(vkey) or not key.endswith(ckey):
                        raise VideoManifestContractError(
                            f"Composite key mismatch at row {idx}: manifest={key!r}, visual={vkey!r}, cap={ckey!r}"
                        )
                else:
                    if vkey != key or ckey != key:
                        raise VideoManifestContractError(
                            f"Out-of-order / mismatched key at row {idx}: manifest={key!r}, visual={vkey!r}, cap={ckey!r}"
                        )

    @staticmethod
    def _default_stack_transform(images: list[Image.Image]) -> np.ndarray:
        arr = np.array([np.asarray(im) for im in images], dtype=np.uint8)  # (T, H, W, C)
        return np.transpose(arr, (3, 0, 1, 2))  # (C, T, H, W)

    @staticmethod
    def _sampling_indices(start: int, end: int, n: int) -> list[int]:
        if n == 1:
            return [int(round((start + end) / 2.0))]
        if n < 1:
            raise ValueError("n must be >= 1")
        if start == end:
            return [start] * n
        step = (end - start) / float(n - 1)
        return [int(round(start + x * step)) for x in range(n)]

    def get_row_from_tsv(self, tsv: Sequence[Sequence[str]], img_idx: int) -> Sequence[str]:
        row = tsv[img_idx]
        expected = self.image_keys[img_idx]
        if self.is_composite:
            if not expected.endswith(row[0]):
                raise VideoManifestContractError(
                    f"Composite row key mismatch at {img_idx}: expected suffix {row[0]!r} in {expected!r}"
                )
        else:
            if row[0] != expected:
                raise VideoManifestContractError(
                    f"Row key mismatch at {img_idx}: got {row[0]!r}, expected {expected!r}"
                )
        return row

    def get_image(self, bytestring: str | bytes, *, video_id: str, frame_index: int = 0) -> np.ndarray:
        try:
            bgr = self.img_decoder(bytestring)
        except Exception as exc:
            raise VideoFrameDecodeError(
                f"Failed to decode frame {frame_index} for {video_id}: {exc}",
                video_id=video_id,
                frame_index=frame_index,
                reason=str(exc),
            ) from exc
        rgb = bgr[:, :, ::-1]
        return np.transpose(rgb[np.newaxis, ...], (0, 3, 1, 2))

    def get_frames_from_tsv(self, binary_frms: Sequence[str], *, video_id: str, row_index: int) -> np.ndarray:
        actual = len(binary_frms)
        expected = self.decoder_num_frames
        if actual < expected:
            if self.config.short_video_policy == "error":
                rec = {
                    "video_id": video_id,
                    "row_index": row_index,
                    "expected_frames": expected,
                    "actual_frames": actual,
                    "reason": "short_video_row_rejected",
                }
                self.anomaly_log.append(rec)
                raise VideoFrameContractError(
                    f"Video {video_id} (row {row_index}) has {actual} frames < required {expected}; "
                    f"refusing silent single-image fallback.",
                    video_id=video_id,
                    row_index=row_index,
                    expected_frames=expected,
                    actual_frames=actual,
                    reason="short_video_row_rejected",
                )
            # Explicitly approved uniform_resample policy still refuses 0 or 1 frame
            # (never duplicates a single frame to fake a 16-frame video!)
            if actual < 2:
                rec = {
                    "video_id": video_id,
                    "row_index": row_index,
                    "expected_frames": expected,
                    "actual_frames": actual,
                    "reason": "insufficient_frames_even_for_uniform_resample",
                }
                self.anomaly_log.append(rec)
                raise VideoFrameContractError(
                    f"Video {video_id} (row {row_index}) has only {actual} frame(s); "
                    f"uniform_resample requires >= 2 distinct frame columns.",
                    video_id=video_id,
                    row_index=row_index,
                    expected_frames=expected,
                    actual_frames=actual,
                    reason="insufficient_frames_even_for_uniform_resample",
                )

        indices = self._sampling_indices(0, actual - 1, expected)
        frames: list[np.ndarray] = []
        for idx_pos in indices:
            field = binary_frms[idx_pos]
            if not field:
                raise VideoFrameDecodeError(
                    f"Empty frame field at column index {idx_pos} for video {video_id}",
                    video_id=video_id,
                    frame_index=idx_pos,
                    reason="empty_frame_field",
                )
            frames.append(self.get_image(field, video_id=video_id, frame_index=idx_pos))
        return np.vstack(frames)

    def get_visual_data(self, idx: int, start: Any = None, end: Any = None) -> tuple[np.ndarray, bool, dict[str, Any]]:
        row = self.get_row_from_tsv(self.visual_tsv, idx)
        video_id = self.image_keys[idx]

        # Real single-image dataset mode explicitly preserved
        if self.config.input_modality == "image":
            if len(row) < 2 or not row[-1]:
                raise VideoFrameDecodeError(
                    f"Invalid image row for {video_id}",
                    video_id=video_id,
                    frame_index=0,
                    reason="broken_image_row",
                )
            img = self.get_image(row[-1], video_id=video_id, frame_index=0)
            return img, False, {"visual_route": "explicit_image_mode", "actual_frames": 1}

        # Explicit video modality
        if len(row) < 2:
            raise VideoFrameContractError(
                f"Broken video TSV row (<2 columns) for {video_id}",
                video_id=video_id,
                row_index=idx,
                expected_frames=self.decoder_num_frames,
                actual_frames=0,
                reason="broken_row",
            )

        # Online video path decoding branch
        if row[0] == row[-1]:
            if self.online_decoder is None:
                raise VideoFrameContractError(
                    f"Online video decode requested for {video_id} but no online_decoder is configured",
                    video_id=video_id,
                    row_index=idx,
                    expected_frames=self.decoder_num_frames,
                    actual_frames=0,
                    reason="online_decoder_unavailable",
                )
            decoded = self.online_decoder(row[-1], start, end)
            if decoded is None or decoded.shape[0] != self.decoder_num_frames:
                got = 0 if decoded is None else int(decoded.shape[0])
                raise VideoFrameContractError(
                    f"Online video decode failed or wrong frame count for {video_id}: got {got}, expected {self.decoder_num_frames}",
                    video_id=video_id,
                    row_index=idx,
                    expected_frames=self.decoder_num_frames,
                    actual_frames=got,
                    reason="online_decode_failed",
                )
            return decoded, True, {"visual_route": "online_video_decode", "actual_frames": int(decoded.shape[0])}

        # Pre-extracted video frames branch — NEVER silently fall back to single-image!
        binary_frms = row[2:]
        frames = self.get_frames_from_tsv(binary_frms, video_id=video_id, row_index=idx)
        route = (
            "preextracted_video_exact_or_subsampled"
            if len(binary_frms) >= self.decoder_num_frames
            else f"preextracted_video_{self.config.short_video_policy}"
        )
        return frames, True, {"visual_route": route, "actual_frames": len(binary_frms)}

    def apply_augmentations(self, frames: np.ndarray, *, is_video: bool, video_id: str) -> np.ndarray:
        if frames is None:
            raise VideoFrameContractError(
                f"Received None frames for {video_id}; refusing silent all-zero fake frames.",
                video_id=video_id,
                row_index=-1,
                expected_frames=self.decoder_num_frames,
                actual_frames=0,
                reason="none_frames",
            )
        arr = frames.astype(np.uint8)
        arr = np.transpose(arr, (0, 2, 3, 1))  # (T, H, W, C)
        num_frames = arr.shape[0]

        if is_video and num_frames != self.decoder_num_frames:
            raise VideoFrameContractError(
                f"Video sample {video_id} produced {num_frames} frames != expected {self.decoder_num_frames}",
                video_id=video_id,
                row_index=-1,
                expected_frames=self.decoder_num_frames,
                actual_frames=num_frames,
                reason="video_frame_count_mismatch",
            )

        frame_list: list[Image.Image] = []
        for i in range(self.decoder_num_frames):
            if (not is_video) and num_frames == 1:
                # Only allowed in explicit image modality
                frame_list.append(Image.fromarray(arr[0]))
            else:
                frame_list.append(Image.fromarray(arr[i]))

        processed = self.raw_video_process(frame_list)
        if hasattr(processed, "permute"):
            return processed.permute(1, 0, 2, 3)
        return np.transpose(processed, (1, 0, 2, 3))

    def __len__(self) -> int:
        return len(self.image_keys)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        video_id = self.image_keys[idx]
        cap_row = self.get_row_from_tsv(self.cap_tsv, idx)
        cap_data = json.loads(cap_row[1])
        captions = [c["caption"] for c in cap_data] if not self.is_train else cap_data[0]["caption"]
        raw_frames, is_video, route_meta = self.get_visual_data(idx, 0, 0)
        preproc = self.apply_augmentations(raw_frames, is_video=is_video, video_id=video_id)
        item: dict[str, Any] = {
            "image": preproc,
            "text_input": captions,
            "image_id": video_id,
        }
        if self.config.emit_audit_fields:
            item["visual_route"] = route_meta["visual_route"]
            item["actual_frame_count"] = route_meta["actual_frames"]
            item["expected_frame_count"] = self.decoder_num_frames
            item["is_video"] = is_video
        return item
