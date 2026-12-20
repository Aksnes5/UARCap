"""Read-only binding to the authoritative `FROZEN_PILOT_DECISION.json`.

Never modifies any frozen constant, seed, threshold, hard limit, or decision rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .atomic_io import read_json, sha256_file

FROZEN_LOCK_COMMIT = "1c42fe44fc86b7182aff144f4a84c0080066e52a"
FROZEN_DECISION_SHA256 = "0b76d93474c496a8263a8b3c9d88267d81bf8464eafff45ee60a64d9ec3d3363"
ISOLATION_ADDENDUM_COMMIT = "9d583c91f669c0e80c4b7883c630a4bcbd4dbc35"
ISOLATION_ADDENDUM_SHA256 = "8986a607492c679c2502494be9691d11ace627786f77acd6b808aca08ca44539"
ISOLATION_ADDENDUM_V2_SHA256 = "692abb3f6d4cf22ad3fe59c7a030bc75b70a5d8565814610ec6360262f6f4fae"
ISOLATION_ADDENDUM_V2_1_SHA256 = "e875eb38346d4757506e7d02f1c15612eaff8ab5bd67004bdd438c5d07e8ea24"
S4_ACCEL_ADDENDUM_V2_1_GPU_SHA256 = "b406e2544d3c2239979ebd3d28cf28861dcc405c350778bc9918c5a2ee781dbd"
V1_S3A_FAILURE_EVIDENCE_COMMIT = "5459118f7f00e172747bff07bc81d3b9919e7e35"
V2_S3A_FAILURE_EVIDENCE_COMMIT = "9cedfaf14d9c9c157e7cd93e4c24790970e1100b"
DEVELOPMENT_PLAN_COMMIT = "e16437fd0b5e13973f3bf56c18e94ae85bcd0038"
BASE_V42_COMMIT = "8824a066e0a41d27fa6ae301a2e6f57988d6a761"
SERVER_CPU_PREP_COMMIT = "db8c33ceca63a92b70da3f96d2db1eeb07320d01"
SERVER_VERIFIED_GEN_FREEZE_SHA256 = "9faaf6c8e089e193a592ab1f4627e72b6746537bb9a7146f25b5771922144524"
SERVER_PREFLIGHT_COMMIT = "992a6f9095faa5c92e622be70067b5580590f43b"
DEBATE_V42_COMMIT = "df85ec97e14c0c727078c8443f176a2a7c6a871b"
REUSABLE_V2_COMMIT = "721cd5ac943dd047f5c77bf642afdedcb7b64fe5"
REUSABLE_V3_QFES_COMMIT = "4a3b38878ce9bd789ecc6e548d101844fec15f96"

# Frozen constants extracted verbatim from FROZEN_PILOT_DECISION.json
N_PILOT_SOURCES = 128
N_CALIBRATION_SOURCES = 8
SLATE_K = 5
TOP_RERANK_POOL = 256

ALLOC_BASE_AND_FULL = 4
ALLOC_PAIRED_AND_INDEPENDENT = 4
ALLOC_CAP_LOCAL = 4
ALLOC_EXACT_LOCAL = 2
ALLOC_TOTAL_PER_SOURCE = 14
MAX_LOGICAL_GENERATIONS = 1792
MAX_PHYSICAL_GENERATION_ATTEMPTS = 1792
MAX_ELAPSED_SECONDS = 14400
MAX_ALLOCATED_GIB = 42.0

# Exact seeds from FROZEN_PILOT_DECISION.json
SEED_PI = 421215
SEED_PI2 = 421216
SEED_BOOTSTRAP = 421217
SEED_PLACEBO_CANDIDATES = 421218
SEED_PLACEBO_PICK = 421219
SEED_FACTOR_INIT = 421220

TAU_GRID = (0.001, 0.002, 0.004, 0.008, 0.016)
TAU_CALIBRATION_DRAWS = 16
TAU_TARGET_HARD_TOP5_INTERSECTION = 3.0

# Low-rank frozen geometry
EMBED_DIM = 512
LOW_RANK_R = 8
NUM_HEADS = 8
HEAD_DIM = 64
ATTN_SCALE = 0.125
VISUAL_TOKENS_M = 196
TOTAL_LOW_RANK_PARAMS = 2 * EMBED_DIM * LOW_RANK_R  # 8192
COORD_SCALE_DENOM = float(TOTAL_LOW_RANK_PARAMS) ** 0.5  # sqrt(8192)

# Probe rotation angle: 2 * asin(0.1 / 2)
PROBE_STEP_CHORD = 0.1

# Matched placebo tolerances
PLACEBO_NUM_RANDOM_CANDIDATES = 2048
PLACEBO_TOP_CANDIDATES_PICK = 20
PLACEBO_HIGH_RANK_DIFF_MAX = 1
PLACEBO_LOW_RANK_RATIO_MIN = 0.5
PLACEBO_LOW_RANK_RATIO_MAX = 2.0
PLACEBO_TOKEN_LEN_DIFF_MAX = 3

# Decision thresholds (resource admission gates; NOT confirmatory hypothesis tests)
BOOTSTRAP_RESAMPLES = 10000
SIMULTANEOUS_ALPHA = 0.05
SIMULTANEOUS_NUM_CONTRASTS = 3
SIMULTANEOUS_LOWER_Q = SIMULTANEOUS_ALPHA / SIMULTANEOUS_NUM_CONTRASTS  # 0.05 / 3
SIMULTANEOUS_UPPER_Q = 1.0 - SIMULTANEOUS_LOWER_Q  # 1 - 0.05 / 3
MIN_COMPARABLE_SOURCES = 32
MIN_PRIOR_MATCH_RATIO = 0.80
MAX_SECOND_MOMENT_RATIO = 0.90  # E||G_T||^2 <= 0.90 * min_m E||G_m||^2
COND_WEIGHT_MIN = 0.1
COND_WEIGHT_MAX = 0.9
MIN_OPPORTUNITY_SOURCES = 32
MIN_OPPORTUNITY_FULL_GAIN = 0.5
DROP_TOP_K_SOURCES = 5

# Nested chain targets
CHAIN_PREFIX_SEED = "42-A"
COHORT_PREFIX_SEED = "V4"
CHAIN_LEVELS = (100000, 500000)

# Local depth bands (1-based inclusive ranks in 500K original ranking)
SHALLOW_BANDS = ("6-20", "21-64")
DEEP_BANDS = ("65-128", "129-256")
DEPTH_BAND_RANGES: dict[str, tuple[int, int]] = {
    "6-20": (6, 20),
    "21-64": (21, 64),
    "65-128": (65, 128),
    "129-256": (129, 256),
}
DEPTH_COMBINATIONS: tuple[tuple[str, str], ...] = (
    ("6-20", "65-128"),
    ("6-20", "129-256"),
    ("21-64", "65-128"),
    ("21-64", "129-256"),
)

# Exact 5-way verdicts
VERDICT_INTEGRITY_HOLD = "INTEGRITY_HOLD"
VERDICT_ENGINEERING_STOP = "ENGINEERING_STOP"
VERDICT_UNIDENTIFIED = "UNIDENTIFIED"
VERDICT_SCIENTIFIC_STOP = "SCIENTIFIC_STOP"
VERDICT_PILOT_PASS = "PILOT_PASS"
ALL_VERDICTS = (
    VERDICT_INTEGRITY_HOLD,
    VERDICT_ENGINEERING_STOP,
    VERDICT_UNIDENTIFIED,
    VERDICT_SCIENTIFIC_STOP,
    VERDICT_PILOT_PASS,
)


def default_frozen_decision_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "frozen_pilot_decision_copy_readonly.json"


def default_server_paths_config() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "server_asset_paths_from_handoff.json"


def default_generator_freeze_candidate_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "generator_freeze_candidate.json"


def default_server_verified_generator_freeze_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "generator_config_freeze_server_verified.json"


def default_isolation_addendum_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "source_isolation_protocol_addendum_readonly.json"


def default_isolation_addendum_v2_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "source_isolation_protocol_addendum_v2_pdqx.json"


def default_isolation_addendum_v2_1_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "source_isolation_protocol_addendum_v2_1_pdqx.json"


def default_s4_accel_addendum_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "s4_exact_backend_acceleration_addendum_v2_1_gpu.json"


def load_isolation_addendum(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else default_isolation_addendum_path()
    if not p.exists():
        raise FileNotFoundError(f"Frozen isolation addendum not found: {p}")
    actual_sha = sha256_file(p)
    if actual_sha != ISOLATION_ADDENDUM_SHA256:
        raise RuntimeError(
            f"INTEGRITY_HOLD: SOURCE_ISOLATION_PROTOCOL_ADDENDUM.json SHA256 mismatch: "
            f"expected {ISOLATION_ADDENDUM_SHA256}, got {actual_sha}"
        )
    return read_json(p)


def load_isolation_addendum_v2(path: str | Path | None = None) -> dict[str, Any]:
    """Load and raw-byte verify the pre-frozen Protocol Addendum v2 (`v2_pdqx`)."""
    p = Path(path) if path is not None else default_isolation_addendum_v2_path()
    if not p.exists():
        raise FileNotFoundError(f"Frozen isolation addendum v2 (PDQ-X v2) not found: {p}")
    actual_sha = sha256_file(p)
    if actual_sha != ISOLATION_ADDENDUM_V2_SHA256:
        raise RuntimeError(
            f"INTEGRITY_HOLD: source_isolation_protocol_addendum_v2_pdqx.json SHA256 mismatch: "
            f"expected {ISOLATION_ADDENDUM_V2_SHA256}, got {actual_sha}"
        )
    return read_json(p)


def load_isolation_addendum_v2_1(path: str | Path | None = None) -> dict[str, Any]:
    """Load and raw-byte verify the pre-frozen Protocol Addendum v2.1 (`v2_1_pdqx`)."""
    p = Path(path) if path is not None else default_isolation_addendum_v2_1_path()
    if not p.exists():
        raise FileNotFoundError(f"Frozen isolation addendum v2.1 (PDQ-X v2.1) not found: {p}")
    actual_sha = sha256_file(p)
    if actual_sha != ISOLATION_ADDENDUM_V2_1_SHA256:
        raise RuntimeError(
            f"INTEGRITY_HOLD: source_isolation_protocol_addendum_v2_1_pdqx.json SHA256 mismatch: "
            f"expected {ISOLATION_ADDENDUM_V2_1_SHA256}, got {actual_sha}"
        )
    return read_json(p)


def load_s4_accel_addendum(path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """Load and raw-byte verify the independent S4 exact backend acceleration addendum."""
    p = Path(path) if path is not None else default_s4_accel_addendum_path()
    if not p.exists():
        raise FileNotFoundError(f"S4 exact acceleration addendum not found: {p}")
    actual_sha = sha256_file(p)
    if actual_sha != S4_ACCEL_ADDENDUM_V2_1_GPU_SHA256:
        raise RuntimeError(
            f"INTEGRITY_HOLD: s4_exact_backend_acceleration_addendum_v2_1_gpu.json SHA256 mismatch: "
            f"expected {S4_ACCEL_ADDENDUM_V2_1_GPU_SHA256}, got {actual_sha}"
        )
    payload = read_json(p)
    if bool(payload.get("execution_authorized", True)) is not False:
        raise RuntimeError("INTEGRITY_HOLD: s4_accel_addendum execution_authorized must remain false")
    if bool(payload.get("gpu_isolation_accel_authorized", True)) is not False:
        raise RuntimeError("INTEGRITY_HOLD: s4_accel_addendum gpu_isolation_accel_authorized must remain false")
    return payload, actual_sha


@dataclass(frozen=True)
class FrozenProtocolBinding:
    decision_path: Path
    decision_sha256: str
    decision_payload: dict[str, Any]
    lock_commit: str = FROZEN_LOCK_COMMIT
    preflight_commit: str = SERVER_PREFLIGHT_COMMIT

    def assert_valid(self) -> None:
        if self.decision_sha256 != FROZEN_DECISION_SHA256:
            raise RuntimeError(
                f"INTEGRITY_HOLD: FROZEN_PILOT_DECISION.json SHA256 mismatch: "
                f"expected {FROZEN_DECISION_SHA256}, got {self.decision_sha256}"
            )
        hl = self.decision_payload.get("hard_limits", {})
        if int(hl.get("independent_sources", -1)) != N_PILOT_SOURCES:
            raise RuntimeError("INTEGRITY_HOLD: independent_sources mismatch in frozen decision")
        if int(hl.get("max_logical_generations", -1)) != MAX_LOGICAL_GENERATIONS:
            raise RuntimeError("INTEGRITY_HOLD: max_logical_generations mismatch in frozen decision")
        if int(hl.get("max_physical_generation_attempts", -1)) != MAX_PHYSICAL_GENERATION_ATTEMPTS:
            raise RuntimeError("INTEGRITY_HOLD: max_physical_generation_attempts mismatch")
        if int(hl.get("max_elapsed_seconds", -1)) != MAX_ELAPSED_SECONDS:
            raise RuntimeError("INTEGRITY_HOLD: max_elapsed_seconds mismatch")
        if float(hl.get("max_allocated_gib", -1)) != MAX_ALLOCATED_GIB:
            raise RuntimeError("INTEGRITY_HOLD: max_allocated_gib mismatch")
        if int(self.decision_payload.get("human_labels", -1)) != 0:
            raise RuntimeError("INTEGRITY_HOLD: human_labels must be 0")
        if int(self.decision_payload.get("human_adjudication", -1)) != 0:
            raise RuntimeError("INTEGRITY_HOLD: human_adjudication must be 0")


def load_frozen_protocol(decision_path: str | Path | None = None) -> FrozenProtocolBinding:
    path = Path(decision_path) if decision_path is not None else default_frozen_decision_path()
    if not path.exists():
        raise FileNotFoundError(f"Frozen protocol file not found: {path}")
    actual_sha = sha256_file(path)
    payload = read_json(path)
    binding = FrozenProtocolBinding(
        decision_path=path,
        decision_sha256=actual_sha,
        decision_payload=payload,
    )
    binding.assert_valid()
    return binding


def verify_frozen_protocols_raw_bytes(
    *,
    decision_path: str | Path | None = None,
    addendum_path: str | Path | None = None,
    addendum_v2_path: str | Path | None = None,
    addendum_v2_1_path: str | Path | None = None,
    require_v2: bool = False,
    require_v2_1: bool = False,
) -> dict[str, Any]:
    """Verify exact raw-byte SHA256 of readonly frozen protocol files (v1 + optional/required v2 & v2_1)."""
    binding = load_frozen_protocol(decision_path)
    addendum = load_isolation_addendum(addendum_path)
    ap = Path(addendum_path) if addendum_path is not None else default_isolation_addendum_path()
    if bool(addendum.get("cpu_campaign_authorized", True)) is not False:
        raise RuntimeError("INTEGRITY_HOLD: addendum cpu_campaign_authorized must remain false")
    if bool(addendum.get("execution_authorized", True)) is not False:
        raise RuntimeError("INTEGRITY_HOLD: addendum execution_authorized must remain false")

    v2_sha: str | None = None
    v2_path_str: str | None = None
    ap_v2 = Path(addendum_v2_path) if addendum_v2_path is not None else default_isolation_addendum_v2_path()
    if require_v2 or addendum_v2_path is not None or ap_v2.exists():
        addendum_v2 = load_isolation_addendum_v2(ap_v2)
        if bool(addendum_v2.get("cpu_campaign_authorized", True)) is not False:
            raise RuntimeError("INTEGRITY_HOLD: addendum v2 cpu_campaign_authorized must remain false")
        if bool(addendum_v2.get("execution_authorized", True)) is not False:
            raise RuntimeError("INTEGRITY_HOLD: addendum v2 execution_authorized must remain false")
        v2_sha = sha256_file(ap_v2)
        v2_path_str = str(ap_v2)

    v2_1_sha: str | None = None
    v2_1_path_str: str | None = None
    ap_v2_1 = Path(addendum_v2_1_path) if addendum_v2_1_path is not None else default_isolation_addendum_v2_1_path()
    if require_v2_1 or addendum_v2_1_path is not None or ap_v2_1.exists():
        addendum_v2_1 = load_isolation_addendum_v2_1(ap_v2_1)
        if bool(addendum_v2_1.get("cpu_campaign_authorized", True)) is not False:
            raise RuntimeError("INTEGRITY_HOLD: addendum v2.1 cpu_campaign_authorized must remain false")
        if bool(addendum_v2_1.get("execution_authorized", True)) is not False:
            raise RuntimeError("INTEGRITY_HOLD: addendum v2.1 execution_authorized must remain false")
        v2_1_sha = sha256_file(ap_v2_1)
        v2_1_path_str = str(ap_v2_1)

    return {
        "decision_path": str(binding.decision_path),
        "decision_sha256": binding.decision_sha256,
        "addendum_path": str(ap),
        "addendum_sha256": sha256_file(ap),
        "addendum_v2_path": v2_path_str,
        "addendum_v2_sha256": v2_sha,
        "addendum_v2_1_path": v2_1_path_str,
        "addendum_v2_1_sha256": v2_1_sha,
        "cpu_campaign_authorized": False,
        "execution_authorized": False,
        "current_status": str(addendum.get("current_status", "DATA_ISOLATION_BLOCKED")),
        "verified": True,
    }


def verify_release_manifest(package_root: str | Path | None = None) -> dict[str, Any]:
    """Verify raw bytes of every file listed in `SHA256SUMS.txt` plus environment & frozen locks (D01)."""
    import platform
    import sys

    root = Path(package_root) if package_root is not None else Path(__file__).resolve().parents[2]
    v2_candidate = root / "configs" / "source_isolation_protocol_addendum_v2_pdqx.json"
    v2_1_candidate = root / "configs" / "source_isolation_protocol_addendum_v2_1_pdqx.json"
    proto_ok = verify_frozen_protocols_raw_bytes(
        decision_path=root / "configs" / "frozen_pilot_decision_copy_readonly.json",
        addendum_path=root / "configs" / "source_isolation_protocol_addendum_readonly.json",
        addendum_v2_path=v2_candidate if v2_candidate.exists() else None,
        addendum_v2_1_path=v2_1_candidate if v2_1_candidate.exists() else None,
        require_v2=v2_candidate.exists(),
        require_v2_1=v2_1_candidate.exists(),
    )
    sums_path = root / "SHA256SUMS.txt"
    if not sums_path.exists():
        raise FileNotFoundError(f"INTEGRITY_HOLD: SHA256SUMS.txt missing in {root}")

    mismatches: list[str] = []
    missing_files: list[str] = []
    checked = 0
    for raw_ln in sums_path.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = ln.split("  ", 1)
        if len(parts) != 2:
            mismatches.append(f"MALFORMED_LINE:{ln}")
            continue
        exp_sha, rel = parts[0].strip(), parts[1].strip()
        fp = root / rel
        if not fp.exists():
            missing_files.append(rel)
            continue
        act_sha = sha256_file(fp)
        if act_sha != exp_sha:
            mismatches.append(f"{rel}:expected={exp_sha}:actual={act_sha}")
        checked += 1

    if missing_files or mismatches:
        raise RuntimeError(
            f"INTEGRITY_HOLD: RELEASE_MANIFEST_MISMATCH: missing={missing_files[:5]}, mismatches={mismatches[:5]}"
        )

    deps: dict[str, str | None] = {}
    for mod_name in ("numpy", "scipy", "PIL", "av", "torch", "transformers", "pdqhash", "pycocoevalcap"):
        try:
            m = __import__(mod_name)
            deps[mod_name] = str(getattr(m, "__version__", "installed"))
        except Exception:
            deps[mod_name] = None

    return {
        "schema_version": "uarcap_v42_release_manifest_v1",
        "base_commit": BASE_V42_COMMIT,
        "development_plan_commit": DEVELOPMENT_PLAN_COMMIT,
        "frozen_lock_commit": FROZEN_LOCK_COMMIT,
        "isolation_addendum_commit": ISOLATION_ADDENDUM_COMMIT,
        "platform": sys.platform,
        "platform_detail": platform.platform(),
        "python_version": sys.version.split()[0],
        "dependencies": deps,
        "frozen_protocols": proto_ok,
        "sha256sums_path": str(sums_path.resolve()),
        "sha256sums_sha256": sha256_file(sums_path),
        "files_verified": checked,
        "release_verified": True,
    }
