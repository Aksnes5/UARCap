"""Frozen protocol constants and model registries for Direction D Extension (E1 & E2)."""
from __future__ import annotations

from typing import Any

EXTENSION_DECISION_UTC = "2026-12-04T13:46:22+00:00"
EXTENSION_SEED = 20261204

E1_MODELS: tuple[str, ...] = ("qwen35_27b", "qwen38")
ALL_FIVE_TRACK_B_MODELS: tuple[str, ...] = (
    "videollama",
    "mistral",
    "qwen35_9b",
    "qwen35_27b",
    "qwen38",
)

EXT_TRACK_B_MODEL_IDS: dict[str, str] = {
    "videollama": "videollama_evcap_frozen_v08",
    "mistral": "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
    "qwen35_27b": "Qwen/Qwen3.5-27B-FP8",
    "qwen38": "Qwen/Qwen3.8-27B-FP8",
}

EXT_EXPECTED_REAL_BACKEND_MODES: dict[str, str] = {
    "videollama": "EVCAP_VIDEOLLAMA_GPU_REAL",
    "mistral": "MISTRAL_VLLM_GPU_REAL",
    "qwen35_9b": "VLLM_GPU_REAL",
    "qwen35_27b": "VLLM_GPU_REAL",
    "qwen38": "VLLM_GPU_REAL",
}

EXT_MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "videollama": 2048,
    "mistral": 32768,
    "qwen35_9b": 32768,
    "qwen35_27b": 32768,
    "qwen38": 32768,
}

EXT_MODEL_VISUAL_EMBED_TOKENS_EST: dict[str, int] = {
    "videollama": 64,
    "mistral": 4096,
    "qwen35_9b": 4096,
    "qwen35_27b": 4096,
    "qwen38": 4096,
}

TRACK_B_HISTORICAL_CONDITIONS: tuple[str, ...] = (
    "S1_NEU",
    "S1_NEG",
    "R6_NEU_TOP1",
    "R6_NEG_TOP1",
    "R6_NEU_TOP7",
    "R6_NEG_TOP7",
)

TRACK_B_SWAP_CONDITIONS: tuple[str, ...] = (
    "SWAP_COH_NEU_TOP1",
    "SWAP_COH_NEG_TOP1",
    "SWAP_COH_NEU_TOP7",
    "SWAP_COH_NEG_TOP7",
    "SWAP_DISP_NEU_TOP1",
    "SWAP_DISP_NEG_TOP1",
    "SWAP_DISP_NEU_TOP7",
    "SWAP_DISP_NEG_TOP7",
)

TRACK_B_REAL_DISP_CONDITIONS: tuple[str, ...] = (
    "REAL_DISP_NEU_TOP1",
    "REAL_DISP_NEG_TOP1",
    "REAL_DISP_NEU_TOP7",
    "REAL_DISP_NEG_TOP7",
)

TRACK_B_EQUIV_MARGIN_PP = 2.0
TRACK_A_EQUIV_MARGIN_CIDER = 1.5
TOKEN_PREFLIGHT_MAX_P95_DIFF = 10
TOKEN_STRICT_TOLERANCE = 5

E1_FORMAL_TASKS: tuple[str, ...] = (
    "e1_track_b_qwen35_27b",
    "e1_track_b_qwen38",
)


def build_e1_protocol_section() -> dict[str, Any]:
    return {
        "task_id": "E1_TWO_27B_COMPLETION",
        "decision_utc": EXTENSION_DECISION_UTC,
        "models": list(E1_MODELS),
        "model_ids": {m: EXT_TRACK_B_MODEL_IDS[m] for m in E1_MODELS},
        "reused_manifest": "research/uarcap_direction_d/manifests/EREAL_DIRECTION_D_600_MANIFEST.jsonl (unmodified)",
        "reused_historical_conditions": list(TRACK_B_HISTORICAL_CONDITIONS),
        "new_gpu_conditions": list(TRACK_B_SWAP_CONDITIONS),
        "new_gpu_rows_per_model": 4800,
        "new_gpu_rows_total": 9600,
        "statistical_hierarchy": {
            "original_3model_primary_families_preserved": True,
            "extension_2model_families": {
                "E1_B1_alignment_holm2": ["J1_qwen35_27b", "J1_qwen38"],
                "E1_B2_org_and_expansion_holm4": [
                    "J2_qwen35_27b", "J2_qwen38",
                    "J3_qwen35_27b", "J3_qwen38",
                ],
                "E1_B3_arm_level_holm4": [
                    "Delta_NEU_REAL_vs_COH_qwen35_27b", "Delta_NEU_REAL_vs_COH_qwen38",
                    "Delta_NEG_REAL_vs_COH_qwen35_27b", "Delta_NEG_REAL_vs_COH_qwen38",
                ],
            },
            "unified_5model_sensitivity_families": {
                "sensitivity_only_never_overrides_primary": True,
                "S5_B1_alignment_holm5": [f"J1_{m}" for m in ALL_FIVE_TRACK_B_MODELS],
                "S5_B2_org_and_expansion_holm10": (
                    [f"J2_{m}" for m in ALL_FIVE_TRACK_B_MODELS]
                    + [f"J3_{m}" for m in ALL_FIVE_TRACK_B_MODELS]
                ),
            },
            "exact_additive_identity": "J1 + J2 + J3 == H2_EREAL",
            "practical_equivalence_margin_pp": TRACK_B_EQUIV_MARGIN_PP,
        },
        "tokenizer_mismatch_policy": (
            "NEVER modify the frozen 3-model manifest if a 27B tokenizer exceeds p95<=10; "
            "block preflight with exact per-item mismatch diagnostics and propose an independent solution."
        ),
    }
