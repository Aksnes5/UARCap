"""Frozen scientific protocol constants, condition sets, and interpretation rules for Direction D."""
from __future__ import annotations

from typing import Any

PROTOCOL_ID = "UARCAP_DIRECTION_D_CONTROLLED_EXCHANGE_V1"
BASE_PAPER_COMMIT = "f520d4e5f7ed30d5d07d1f6028bf51e442509cf5"
PKG2_RESULTS_COMMIT = "4037461fcad554574f040461f40577ec9a5b38b3"
PKG2_CODE_COMMIT = "5abffdc85b48ced8c19c66408a5b3f8b20ccfc5a"
ROUTE_F_ARCHIVE_COMMIT = "6004b8846e27dd465d7aae092cf34afac7d5315c"

EXCHANGE_SEED = 20261204

# Track A frozen arms (all at visual_topn=1)
TRACK_A_HISTORICAL_ARMS: tuple[str, ...] = ("A1", "A7_REAL")
TRACK_A_NEW_ARMS: tuple[str, ...] = ("A7_SWAP_COH", "A7_SWAP_DISP")
TRACK_A_ALL_ARMS: tuple[str, ...] = TRACK_A_HISTORICAL_ARMS + TRACK_A_NEW_ARMS

# Track B frozen representative models (mechanistic scope; 27B ceiling models intentionally excluded)
TRACK_B_MODELS: tuple[str, ...] = ("videollama", "mistral", "qwen35_9b")
TRACK_B_MODEL_IDS: dict[str, str] = {
    "videollama": "videollama_evcap_frozen_v08",
    "mistral": "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
}

TRACK_B_HISTORICAL_CONDITIONS: tuple[str, ...] = (
    "S1_NEU",
    "S1_NEG",
    "R6_NEU_TOP1",
    "R6_NEG_TOP1",
    "R6_NEU_TOP7",
    "R6_NEG_TOP7",
)

TRACK_B_NEW_COH_CONDITIONS: tuple[str, ...] = (
    "SWAP_COH_NEU_TOP1",
    "SWAP_COH_NEG_TOP1",
    "SWAP_COH_NEU_TOP7",
    "SWAP_COH_NEG_TOP7",
)

TRACK_B_NEW_DISP_CONDITIONS: tuple[str, ...] = (
    "SWAP_DISP_NEU_TOP1",
    "SWAP_DISP_NEG_TOP1",
    "SWAP_DISP_NEU_TOP7",
    "SWAP_DISP_NEG_TOP7",
)

TRACK_B_NEW_CONDITIONS: tuple[str, ...] = TRACK_B_NEW_COH_CONDITIONS + TRACK_B_NEW_DISP_CONDITIONS
TRACK_B_ALL_CONDITIONS: tuple[str, ...] = TRACK_B_HISTORICAL_CONDITIONS + TRACK_B_NEW_CONDITIONS

# Pre-registered practical equivalence margins (matching frozen G1 & E-Real)
TRACK_A_EQUIV_MARGIN_CIDER = 1.50
TRACK_B_EQUIV_MARGIN_PP = 2.00

# Pre-registered block-exchange sizes (strictly source-isolated exchange blocks)
TRACK_B_EXCHANGE_BLOCK_SIZE = 20   # 600 / 20 = 30 disjoint exchange blocks (max share = 3.33%)
TRACK_A_HELDOUT_BLOCK_SIZE = 20    # 2,690 -> 134 blocks of size 20 + 1 block of size 10 (or 133x20 + 1x30 -> even!)
TRACK_A_DEV300_BLOCK_SIZE = 20     # 300 / 20 = 15 disjoint dev300-only blocks (zero leakage into test2690)

# Token-matching preflight thresholds
TOKEN_STRICT_TOLERANCE = 5
TOKEN_PREFLIGHT_MAX_P95_DIFF = 10

# Prohibited over-claiming phrases (enforced in automated reports & interpretation output)
SCIENTIFIC_BOUNDARY_DISCLOSURES: list[str] = [
    "Controlled behavioral intervention on external retrieved text; NOT a direct causal ablation of internal model attention mechanisms.",
    "C1/J1 (REAL - SWAP-COH) measures the incremental behavioral effect of query-aligned retrieval relative to matched whole-packet exchanged backgrounds; it does not prove a pure semantic mechanism.",
    "C2/J2 (SWAP-COH - SWAP-DISP) measures the behavioral difference between coherent whole-packet and slot-dispersed exchanged backgrounds; residual content properties may vary alongside lexical coherence.",
    "C3/J3 (SWAP-DISP - single-evidence baseline) measures the dispersed-exchange background expansion effect; it is NOT a pure token-length effect.",
    "Additive algebraic identities (C1 + C2 + C3 = A7_REAL - A1; J1 + J2 + J3 = H2_EREAL) do NOT imply three statistically or mechanistically independent causal factors.",
    "Track B evaluates three representative models selected from prior E-Real regimes (Video-LLaMA-7B, Mistral-24B, Qwen3.5-9B), excluding ceiling-compressed 27B models; findings are a mechanistic diagnostic on frozen cohorts, not a universal law across all VLMs.",
    "Cross-task directional differences between Track A (captioning CIDEr) and Track B (action-conflict MCQ accuracy) reflect behavior across different tasks, datasets, interfaces, and metrics, not task type alone.",
    "CIDEr is a reference-overlap caption metric, NOT factual correctness; lexical adoption metrics are auxiliary behavioral proxies, NOT semantic error or attention ground truth.",
]


def build_frozen_protocol_dict() -> dict[str, Any]:
    """Return the complete pre-registered DIRECTION_D_FROZEN_PROTOCOL.json payload."""
    return {
        "schema": "uarcap_direction_d.frozen_protocol.v1",
        "protocol_id": PROTOCOL_ID,
        "parent_commits": {
            "v3_0_2_fallback_paper": BASE_PAPER_COMMIT,
            "pkg2_formal_results": PKG2_RESULTS_COMMIT,
            "pkg2_frozen_code": PKG2_CODE_COMMIT,
            "route_f_archive": ROUTE_F_ARCHIVE_COMMIT,
        },
        "inference_target_definition": {
            "primary_estimand_target": (
                "Conditional behavioral contrast on the frozen evaluation cohorts "
                "(MSR-VTT test2690; VidHalluc ACH shared600) under the pre-registered "
                "block-stratified, source-isolated exchange rule (seed=20261204), "
                "with block-level cluster-robust inference capturing all intra-block donor-recipient dependence."
            ),
            "randomization_vs_cluster_note": (
                "Because both SWAP-COH (2-cycle involution) and SWAP-DISP (6-slot dispersed involution) "
                "operate strictly within disjoint source-isolated exchange blocks (B=30 blocks of 20 in Track B; "
                "B=134 blocks in Track A), block-level cluster sandwich SEs and block-level bootstrap CIs "
                "reflect exact zero cross-block donor dependence; they are cluster-robust estimators, "
                "not claimed as exact Fisher randomization tests over the full universe of unseen donor corpora."
            ),
        },
        "exchange_design": {
            "seed": EXCHANGE_SEED,
            "multi_seed_policy": (
                "Single pre-registered primary frozen exchange mapping (seed=20261204) for GPU inference. "
                "No post-hoc seed selection after inspecting model outputs."
            ),
            "track_a_dev300_policy": (
                "eval_evcap runs unmodified over test2990_16frames.yaml (2,990 videos per new arm = 5,980 generated rows) "
                "for 100% execution parity with frozen G1 T1V1/T7V1. Held-out test2690 (2,690 videos) and dev300 (300 videos) "
                "are partitioned into strictly disjoint exchange pools (zero cross-pool donation). Formal scoring uses strictly "
                "the 2,690 held-out test2690 videos (excluding dev300_queries.txt)."
            ),
            "track_a_block_size": TRACK_A_HELDOUT_BLOCK_SIZE,
            "track_b_block_size": TRACK_B_EXCHANGE_BLOCK_SIZE,
            "token_strict_sensitivity_tolerance": TOKEN_STRICT_TOLERANCE,
            "token_preflight_max_p95_diff": TOKEN_PREFLIGHT_MAX_P95_DIFF,
        },
        "track_a": {
            "model": "Video-LLaMA/EVCap-7B (frozen checkpoint a8b5af79...8002)",
            "dataset": "MSR-VTT test2690 (n=2,690 held-out from test2990; 2,004 YouTube source clusters)",
            "fixed_visual_budget": "V1 (visual_topn=1, slot-1 visual tensor identical across all 4 arms)",
            "reused_historical_arms": list(TRACK_A_HISTORICAL_ARMS),
            "new_gpu_arms": list(TRACK_A_NEW_ARMS),
            "primary_family_holm3": [
                {"id": "C1", "formula": "A7_REAL - A7_SWAP_COH", "interpretation_scope": "Query-aligned vs matched coherent whole-packet exchange"},
                {"id": "C2", "formula": "A7_SWAP_COH - A7_SWAP_DISP", "interpretation_scope": "Coherent whole-packet vs slot-dispersed exchange"},
                {"id": "C3", "formula": "A7_SWAP_DISP - A1", "interpretation_scope": "Dispersed-exchange background expansion vs single-caption baseline"},
            ],
            "exact_additive_identity": "C1 + C2 + C3 == A7_REAL - A1 (checked per-video and overall)",
            "practical_equivalence_margin_cider": TRACK_A_EQUIV_MARGIN_CIDER,
            "auxiliary_diagnostics": [
                "Paired CIDEr win/loss/tie counts and string change rates",
                "Chance-baseline-corrected lexical adoption diagnostic (slot-1-excluded tail-6 novel words, phrase overlap, length/coverage-matched null baseline)",
                "Strict token-length sensitivity subset (|delta_tok| <= 5 on Vicuna tokenizer)",
            ],
        },
        "track_b": {
            "models": list(TRACK_B_MODELS),
            "model_ids": TRACK_B_MODEL_IDS,
            "excluded_models": ["qwen35_27b", "qwen38"],
            "exclusion_rationale": "Ceiling-compressed baselines (94-95%) with |H2| <= 0.42 pp and only 7-8 single-cue victims; low mechanistic leverage.",
            "dataset": "VidHalluc ACH shared600 (n=600 items, 554 query sources)",
            "reused_historical_conditions": list(TRACK_B_HISTORICAL_CONDITIONS),
            "new_gpu_conditions": list(TRACK_B_NEW_CONDITIONS),
            "new_gpu_rows_total": 3 * len(TRACK_B_NEW_CONDITIONS) * 600,
            "position_aggregation": "Frozen equal-weighted average of TOP1 and TOP7 insertion slots (position-specific TOP1 vs TOP7 also reported)",
            "primary_families": {
                "B1_alignment_holm3": [
                    f"J1_{m} = D_REAL_{m} - D_COH_{m}" for m in TRACK_B_MODELS
                ],
                "B2_organization_and_expansion_holm6": [
                    f"J2_{m} = D_COH_{m} - D_DISP_{m}" for m in TRACK_B_MODELS
                ] + [
                    f"J3_{m} = D_DISP_{m} - D_SINGLE_{m}" for m in TRACK_B_MODELS
                ],
                "B3_arm_level_co_primary_holm6": [
                    f"Delta_NEU_REAL_vs_COH_{m}" for m in TRACK_B_MODELS
                ] + [
                    f"Delta_NEG_REAL_vs_COH_{m}" for m in TRACK_B_MODELS
                ],
            },
            "exact_additive_identity": "J1 + J2 + J3 == H2_EREAL (checked per-item and overall)",
            "mandatory_decompositions_per_contrast": [
                "NEU accuracy difference",
                "NEG accuracy difference",
                "Designated distractor adoption rate difference",
                "Non-designated other-wrong option rate difference",
                "Per-item repair vs harm counts",
                "v3.0.2 four-stratum (S1_NEU, S1_NEG) baseline-state weighted contributions",
            ],
            "practical_equivalence_margin_pp": TRACK_B_EQUIV_MARGIN_PP,
        },
        "interpretation_matrix_pre_registered": {
            "case_1_real_beats_coh": "Query-aligned background exhibits incremental behavioral value under matched exchange; NOT proof of a pure internal semantic mechanism.",
            "case_2_coh_worse_than_disp": "Coherent whole-packet background induces stronger interference than dispersed exchange; residual content properties varying with swap mode must still be considered.",
            "case_3_disp_still_buffers_qa": "Query-specific retrieval is not strictly necessary for conflict buffering; does NOT directly prove pure attention dilution.",
            "case_4_equivalent": "Report bounded practical equivalence ONLY if 95% CI lies strictly within pre-registered margin (±1.50 CIDEr / ±2.00 pp).",
            "case_5_wide_ci": "Report INCONCLUSIVE directly without over-interpreting point estimates.",
            "case_6_control_arm_degradation": "If positive net buffering is driven by NEU control-arm decline, decompose explicitly and forbid calling it overall improvement.",
            "case_7_cross_task_divergence": "Discuss as cross-task behavioral difference without claiming task type is the sole cause (datasets, interfaces, and metrics differ).",
        },
        "historical_reuse_gate": {
            "track_a_replay_smoke_n": 16,
            "track_b_replay_smoke_n": 20,
            "track_a_exact_match_threshold": 0.9375,
            "track_b_exact_answer_match_threshold": 0.95,
            "on_failure": "HARD_STOP_BLOCK_FORMAL_QUEUE_AND_EMIT_BLOCKER_RECEIPT",
        },
        "scientific_boundary_disclosures": SCIENTIFIC_BOUNDARY_DISCLOSURES,
    }
