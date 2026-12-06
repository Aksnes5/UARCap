"""Canonical constants, 9 DAG states, 5 priority tiers, and frozen baseline anchors (V3.0)."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parents[1]
CONFIGS_DIR = PACKAGE_ROOT / "configs"

PROTOCOL_VERSION = "3.0.0-frozen-20261206"
INFERENCE_CONFIG_ID_FAITHFUL = "textonly_orig_v2_faithful"
INFERENCE_CONFIG_ID_EVALMODE_AUDIT = "textonly_evalmode_audit"
INFERENCE_CONFIG_ID_FUSION_DECOUPLED = "fusion_prompt5_decoupled_v3"
INFERENCE_CONFIG_ID_MSVD_DECOUPLED = "msvd_top3_fusion_decoupled_v3"

DATABASES_ALL = (
    "msrvtt_orig",
    "videoufo_10k",
    "videoufo_50k",
    "videoufo_100k",
    "videoufo_250k",
    "videoufo_500k",
    "videoufo_full",
)
VIDEOUFO_SCALES_ALL = ("10k", "50k", "100k", "250k", "500k", "full")
VIDEOUFO_SMALL_SCALES = ("10k", "50k", "100k", "250k", "500k")
RANKINGS_ALL = ("original", "d", "cf")
BUDGETS_ALL = (1, 3, 5, 7)

P2_METHODS = (
    "f1_whole_budget",
    "f2a_random_span_seedA",
    "f2b_random_span_seedB",
    "f3_consensus_only",
    "f4_visual_only",
    "f5_qfes_joint",
)

P5_POLICIES = (
    "hist_simgap_fair",
    "a1_query_relevance_adaptive",
    "a2_marginal_info_gain_adaptive",
    "a3_joint_qfes_adaptive",
    "fixed_mean_token_matched_ctrl",
)

# All 9 mandatory DAG states (§21)
STATE_PENDING = "PENDING"
STATE_READY = "READY"
STATE_RUNNING = "RUNNING"
STATE_COMPLETE_VERIFIED = "COMPLETE_VERIFIED"
STATE_SKIPPED_VALIDATED = "SKIPPED_VALIDATED"
STATE_SCIENTIFIC_FAIL = "SCIENTIFIC_FAIL"
STATE_FAILED = "FAILED"
STATE_BLOCKED_BY_DEPENDENCY = "BLOCKED_BY_DEPENDENCY"
STATE_BLOCKED_BY_ASSET = "BLOCKED_BY_ASSET"

TERMINAL_SUCCESS_STATES = frozenset({STATE_COMPLETE_VERIFIED, STATE_SKIPPED_VALIDATED})
TERMINAL_NON_RUNNABLE_STATES = frozenset(
    {STATE_SCIENTIFIC_FAIL, STATE_FAILED, STATE_BLOCKED_BY_DEPENDENCY, STATE_BLOCKED_BY_ASSET}
)
ALL_TASK_STATES = frozenset(
    {
        STATE_PENDING,
        STATE_READY,
        STATE_RUNNING,
        STATE_COMPLETE_VERIFIED,
        STATE_SKIPPED_VALIDATED,
        STATE_SCIENTIFIC_FAIL,
        STATE_FAILED,
        STATE_BLOCKED_BY_DEPENDENCY,
        STATE_BLOCKED_BY_ASSET,
    }
)

# Historical baseline results frozen in research/original_paper_faithful_baseline
REUSED_BASELINE_TASK_MAP = {
    ("msrvtt_orig", "original", 1): {
        "result_dir": "research/original_paper_faithful_baseline/results/textonly_baseline_top1",
        "metrics_key": "baseline_k1",
        "expected_cider_100": 69.250,
    },
    ("msrvtt_orig", "original", 3): {
        "result_dir": "research/original_paper_faithful_baseline/results/textonly_baseline_top3",
        "metrics_key": "baseline_k3",
        "expected_cider_100": 70.098,
    },
    ("msrvtt_orig", "original", 5): {
        "result_dir": "research/original_paper_faithful_baseline/results/textonly_baseline_top5",
        "metrics_key": "baseline_k5",
        "expected_cider_100": 70.863,
    },
    ("msrvtt_orig", "original", 7): {
        "result_dir": "research/original_paper_faithful_baseline/results/textonly_probe",
        "metrics_key": "probe_k7",
        "expected_cider_100": 70.792,
    },
    ("videoufo_full", "original", 1): {
        "result_dir": "research/original_paper_faithful_baseline/results/textonly_full_top1",
        "metrics_key": "full_k1",
        "expected_cider_100": 68.410,
    },
    ("videoufo_full", "original", 3): {
        "result_dir": "research/original_paper_faithful_baseline/results/textonly_full_top3",
        "metrics_key": "full_k3",
        "expected_cider_100": 69.605,
    },
    ("videoufo_full", "original", 5): {
        "result_dir": "research/original_paper_faithful_baseline/results/textonly_full_top5",
        "metrics_key": "full_k5",
        "expected_cider_100": 69.729,
    },
    ("videoufo_full", "original", 7): {
        "result_dir": "research/original_paper_faithful_baseline/results/textonly_full_top7",
        "metrics_key": "full_k7",
        "expected_cider_100": 68.517,
    },
}

HISTORICAL_PAPER_REF_CIDER_K7 = 70.75
HARNESS_BASELINE_CIDER_K7 = 70.792
PROHIBITED_FUSION_MODEL_CIDER = 72.20
