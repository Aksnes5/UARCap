"""Frozen Track B inference adapter (reuses verified v3_clean runners on BN server)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .protocol import TRACK_B_MODEL_IDS


def build_track_b_command(
    *,
    model_key: str,
    bn_paths: dict[str, Any],
    manifest_path: Path | str,
    conditions: list[str] | tuple[str, ...],
    out_dir: Path | str,
    resolved_git_sha: str,
) -> list[str]:
    """Build exact subprocess argv matching frozen Package 2 E-Real runners."""
    cond_str = ",".join(conditions)
    if model_key == "videollama":
        return [
            str(bn_paths["python_videollama"]),
            str(bn_paths["v3_videollama_script"]),
            "--manifest", str(manifest_path),
            "--ach-mcq", str(bn_paths["vidhalluc_ach_mcq_json"]),
            "--conditions", cond_str,
            "--num-frames", "16",
            "--out-dir", str(out_dir),
            "--source-git-sha", str(resolved_git_sha),
        ]

    if model_key == "mistral":
        return [
            str(bn_paths["python_modern"]),
            str(bn_paths["v3_mistral_script"]),
            "--manifest", str(manifest_path),
            "--ach-mcq", str(bn_paths["vidhalluc_ach_mcq_json"]),
            "--conditions", cond_str,
            "--num-frames", "16",
            "--max-model-len", "32768",
            "--out-dir", str(out_dir),
            "--model-path", str(bn_paths["model_paths"]["mistral"]),
            "--model-id", TRACK_B_MODEL_IDS["mistral"],
            "--source-git-sha", str(resolved_git_sha),
        ]

    if model_key == "qwen35_9b":
        return [
            str(bn_paths["python_modern"]),
            str(bn_paths["v3_qwen_script"]),
            "--manifest", str(manifest_path),
            "--ach-mcq", str(bn_paths["vidhalluc_ach_mcq_json"]),
            "--conditions", cond_str,
            "--num-frames", "16",
            "--max-model-len", "32768",
            "--out-dir", str(out_dir),
            "--model-path", str(bn_paths["model_paths"]["qwen35_9b"]),
            "--model-id", TRACK_B_MODEL_IDS["qwen35_9b"],
            "--quantization", "",
            "--source-git-sha", str(resolved_git_sha),
        ]

    raise ValueError(f"Unsupported Track B model_key for Direction D: {model_key}")
