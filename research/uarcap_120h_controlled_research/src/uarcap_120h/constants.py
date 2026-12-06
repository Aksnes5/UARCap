"""Canonical constants, identifiers, and frozen split contracts for UARCap 120h research."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parents[1]
CONFIGS_DIR = PACKAGE_ROOT / "configs"

PROTOCOL_VERSION = "1.0.0-frozen-20261206"
INFERENCE_CONFIG_ID_FAITHFUL = "textonly_orig_v2_faithful"
INFERENCE_CONFIG_ID_EVALMODE_AUDIT = "textonly_evalmode_audit"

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
VIDEOUFO_SCALE_TO_DB = {s: f"videoufo_{s}" for s in VIDEOUFO_SCALES_ALL}
DB_TO_VIDEOUFO_SCALE = {f"videoufo_{s}": s for s in VIDEOUFO_SCALES_ALL}

RANKINGS_ALL = ("original", "d", "cf")
BUDGETS_ALL = (1, 3, 5, 7)

P2_DATABASES = ("msrvtt_orig", "videoufo_full")
P2_BUDGETS = (5, 7)
P2_METHODS = (
    "f1_whole_budget",
    "f2_random_span",
    "f3_consensus_span",
    "f4_visual_span",
    "f5_joint_span",
)

P3_SCALES = ("10k", "100k", "500k")
P3_RANKINGS = ("original", "d")
P3_BUDGETS = (3, 7)

# Strict DAG states required by Section 13
STATE_PENDING = "PENDING"
STATE_READY = "READY"
STATE_RUNNING = "RUNNING"
STATE_COMPLETE_VERIFIED = "COMPLETE_VERIFIED"
STATE_SKIPPED_VALIDATED = "SKIPPED_VALIDATED"
STATE_FAILED = "FAILED"
STATE_BLOCKED_BY_DEPENDENCY = "BLOCKED_BY_DEPENDENCY"

TERMINAL_SUCCESS_STATES = frozenset({STATE_COMPLETE_VERIFIED, STATE_SKIPPED_VALIDATED})
TERMINAL_FAILURE_STATES = frozenset({STATE_FAILED, STATE_BLOCKED_BY_DEPENDENCY})
ALL_TASK_STATES = frozenset(
    {
        STATE_PENDING,
        STATE_READY,
        STATE_RUNNING,
        STATE_COMPLETE_VERIFIED,
        STATE_SKIPPED_VALIDATED,
        STATE_FAILED,
        STATE_BLOCKED_BY_DEPENDENCY,
    }
)

# Historical baseline results already frozen in research/original_paper_faithful_baseline
REUSED_BASELINE_TASK_MAP = {
    ("msrvtt_orig", "original", 1): {
        "result_dir": "research/original_paper_faithful_baseline/results/textonly_baseline_top1",
        "metrics_key": "baseline_k1",
        "expected_cider_100": 69.25,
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
        "expected_cider_100": 68.41,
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
