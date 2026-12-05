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

# Explicit per-task execution provenance bindings (NEVER accept arbitrary 40-hex SHAs).
ORIGINAL_D_FROZEN_GIT_SHA = "42e2b63103fc62fc94ae2effe2f5556eb184768e"
ORIGINAL_D_RESULTS_COMMIT = "a47c25180d8bbe3d9d3626752c20a6b8d9761b8f"
COMPLETED_E2_REAL_EXECUTION_GIT_SHA = "8c6f07ca43800b9e529663da1953d3c7b86e12c1"
COMPLETED_E2_PARTIAL_DELIVERY_COMMIT = "f467acee7442a4554a2f177653d81d4de0978bfe"
COMPLETED_E2_PARTIAL_DELIVERY_BRANCH = "bn/uarcap-direction-d-extension-formal-results-20261205"

# Exact SHA-256 digests of the 14,990 completed & validated E2 formal predictions and receipts
# frozen in f467acee7442a4554a2f177653d81d4de0978bfe (SHA256SUMS.txt).
COMPLETED_E2_VERIFIED_SHA256: dict[str, str] = {
    "formal/track_a_real_disp/eval_out/eval_evcap_top7_bs1_load_video_feature_sim_score_cross_fusion_gate_not_share_linear_prompt5_review_generated_captions.json": "dc088fa081a49bfd45db3f7c357de766248e9d85af75242976957fcc841391d4",
    "formal/track_a_real_disp/run_receipt.json": "91bdd3a62f20d8f230162580d5722ed4d487f6f2dbafbe8b553dab0583f75c5d",
    "formal/track_b_real_disp_mistral/predictions.jsonl": "acb11f405ce797a75fc70cc9a301fd63d72f03994971fa87f0a1fc14926fc12b",
    "formal/track_b_real_disp_mistral/run_receipt.json": "7cf7a84e8db2cecf905709c1b2e41829545167a709edfec8aaad6c67eb9ea024",
    "formal/track_b_real_disp_qwen35_27b/predictions.jsonl": "4d6c21727feb3e21717585b77b36fdc9ddd3b6fc9edd6c819a51d70ba2e64a81",
    "formal/track_b_real_disp_qwen35_27b/run_receipt.json": "b4c60fe738a3034f7bca0c1de3aa24ad60d905ee61d097e09ca83d519cb42dee",
    "formal/track_b_real_disp_qwen35_9b/predictions.jsonl": "43060f4af5cae233b80594238e21ff0180427f18916f5f09ccca9fbb139b2ab2",
    "formal/track_b_real_disp_qwen35_9b/run_receipt.json": "88d22be20563e4de990bd673f43f32bfe1a0b05a508617ee4e98c49f6564b957",
    "formal/track_b_real_disp_qwen38/predictions.jsonl": "244b471ea318908b0f958a651d270a08cf9c23f76b0a379b16eb419fc5be2b83",
    "formal/track_b_real_disp_qwen38/run_receipt.json": "2535b49967b52c7204052c7ebbf0bc08a9907cc75398c10501b432795e2a9b86",
    "formal/track_b_real_disp_videollama/predictions.jsonl": "5a73cc25e0a5174223e4f5e5890a1f0bf884b428e0d89341b2ed4fee00cc0f53",
    "formal/track_b_real_disp_videollama/run_receipt.json": "05e5c6f3b474831eae772e36fb792977faca8af5be1f188f10d488fc2f7eaf50",
    "gates/E2_TRACK_A_VISUAL_PARITY_RECEIPT.json": "51a3f99053e3093e6a478045ed6542756719ab3880cadfcb10f0ca3589cc5bdf",
    "gates/track_a_t7v1_smoke8/visual_trace.jsonl": "d377050f1bd45b15d6cfecef5caee077c80ed88bb9412fadc07a5bf6a8ed119b",
    "gates/track_a_real_disp_smoke8/visual_trace.jsonl": "d377050f1bd45b15d6cfecef5caee077c80ed88bb9412fadc07a5bf6a8ed119b",
}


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
