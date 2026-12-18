"""Stage 5 & Stage 6: Complete 128-Source Frozen Pilot Runner, Frozen Statistics, 5-Way Decision, and Resource Guards.

Strictly implements `FROZEN_PILOT_DECISION.json`:
- Fixed 128 independent sources x 14 logical slots = max 1792 logical slots & max 1792 physical decode attempts.
- Hard resource caps: 14,400s continuous wall-clock (starting at pilot acceptance/calibration/cold start),
  42 GiB peak VRAM, 1792 physical attempts (including failed attempts), first-8-sources early projection stop.
- Time-sliced execution: Retrieval & exact gradient phase releases retrieval model BEFORE generation phase.
- 4 logical slot groups:
  1. `base_and_full` (4): 100K orig, 500K orig (`b`), 500K centered-`q` Top-256 rerank, 500K blind directional `q` probe (`2*asin(0.1/2)`).
  2. `paired_and_independent` (4): `pi`, `T(pi)`, `U(pi)`, `pi_2` + exact shared-tail gradients (`P` and analytical `q` control).
  3. `cap_local` (4): 2 paired tasks across assigned (shallow, deep) bands under common cap `B`.
  4. `exact_local` (2): 1 paired task across complementary (shallow, deep) bands with exact length `== baseline <= B`.
- Exact frozen statistics on fixed denominator `N = 128` + 10,000 paired cluster bootstrap resamples (`PCG64(421217)`).
- Exact 5-way decision classifier: `INTEGRITY_HOLD`, `ENGINEERING_STOP`, `UNIDENTIFIED`, `SCIENTIFIC_STOP`, `PILOT_PASS`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, make_pcg64_rng, sha256_json, sha256_text, utc_now_iso
from .exact_pl_gradient import (
    build_matched_placebo_involution_U,
    build_true_competition_involution_T,
    compute_four_estimators,
    compute_q_adapter_analytical_gradients,
    compute_shared_tail_exact_gradients,
    deterministic_rank_order,
    sample_pl_without_replacement,
)
from .generator_interface import (
    DualIdentityPromptRecord,
    FeasiblePromptBaseline,
    FrozenGeneratorConfig,
    V42_CACHE_SCHEMA_VERSION,
    V42GenerationCache,
    build_feasible_original_prompt,
    count_exact_model_input_tokens,
    count_independent_caption_tokens,
    resolve_prompt_with_cap_and_fallback,
)
from .protocol import (
    ALLOC_TOTAL_PER_SOURCE,
    BOOTSTRAP_RESAMPLES,
    COND_WEIGHT_MAX,
    COND_WEIGHT_MIN,
    DEPTH_BAND_RANGES,
    DEPTH_COMBINATIONS,
    DROP_TOP_K_SOURCES,
    MAX_ALLOCATED_GIB,
    MAX_ELAPSED_SECONDS,
    MAX_LOGICAL_GENERATIONS,
    MAX_PHYSICAL_GENERATION_ATTEMPTS,
    MAX_SECOND_MOMENT_RATIO,
    MIN_COMPARABLE_SOURCES,
    MIN_OPPORTUNITY_FULL_GAIN,
    MIN_OPPORTUNITY_SOURCES,
    MIN_PRIOR_MATCH_RATIO,
    N_PILOT_SOURCES,
    PROBE_STEP_CHORD,
    SEED_BOOTSTRAP,
    SEED_PI,
    SEED_PI2,
    SIMULTANEOUS_LOWER_Q,
    SIMULTANEOUS_UPPER_Q,
    SLATE_K,
    TOP_RERANK_POOL,
    VERDICT_ENGINEERING_STOP,
    VERDICT_INTEGRITY_HOLD,
    VERDICT_PILOT_PASS,
    VERDICT_SCIENTIFIC_STOP,
    VERDICT_UNIDENTIFIED,
)


class ResourceLimitExceededError(RuntimeError):
    """Raised immediately whenever any frozen hard cap is breached -> ENGINEERING_STOP."""


class IntegrityViolationError(RuntimeError):
    """Raised immediately whenever any scientific integrity rule is violated -> INTEGRITY_HOLD."""


# ---------------------------------------------------------------------------
# Hard Resource Guard (Stage 6)
# ---------------------------------------------------------------------------

@dataclass
class PilotResourceGuard:
    max_sources: int = N_PILOT_SOURCES
    max_logical_generations: int = MAX_LOGICAL_GENERATIONS
    max_physical_attempts: int = MAX_PHYSICAL_GENERATION_ATTEMPTS
    max_elapsed_seconds: float = float(MAX_ELAPSED_SECONDS)
    max_allocated_gib: float = float(MAX_ALLOCATED_GIB)
    clock_fn: Callable[[], float] = time.monotonic
    budget_ledger: Any | None = None

    start_time: float = field(init=False)
    logical_generations: int = 0
    physical_attempts: int = 0
    cache_hits: int = 0
    failed_attempts: int = 0
    peak_allocated_gib: float = 0.0
    first8_projected_seconds: float | None = None
    first8_gate_checked: bool = False
    batches_executed: int = 0

    def __post_init__(self) -> None:
        self.start_time = float(self.clock_fn())
        if self.budget_ledger is not None:
            self.logical_generations = int(self.budget_ledger.logical_generations)
            self.physical_attempts = int(self.budget_ledger.physical_attempts)
            self.cache_hits = int(self.budget_ledger.cache_hits)
            self.failed_attempts = int(self.budget_ledger.failed_attempts)
            self.peak_allocated_gib = float(self.budget_ledger.peak_allocated_gib)

    def elapsed_seconds(self) -> float:
        if self.budget_ledger is not None:
            return float(self.budget_ledger.elapsed_seconds())
        return max(0.0, float(self.clock_fn()) - self.start_time)

    def check_time_and_vram(self, current_gib: float = 0.0, *, context: str = "") -> None:
        self.peak_allocated_gib = max(self.peak_allocated_gib, float(current_gib))
        if self.budget_ledger is not None:
            self.peak_allocated_gib = float(self.budget_ledger.update_peak_gib(self.peak_allocated_gib))
        elapsed = self.elapsed_seconds()
        if elapsed > self.max_elapsed_seconds:
            raise ResourceLimitExceededError(
                f"ENGINEERING_STOP: elapsed wall-clock {elapsed:.2f}s exceeded cap {self.max_elapsed_seconds:.0f}s ({context})"
            )
        if self.peak_allocated_gib > self.max_allocated_gib:
            raise ResourceLimitExceededError(
                f"ENGINEERING_STOP: peak VRAM {self.peak_allocated_gib:.3f} GiB exceeded cap {self.max_allocated_gib:.1f} GiB ({context})"
            )

    def record_logical_slot(self) -> None:
        if self.budget_ledger is not None:
            self.logical_generations = int(self.budget_ledger.increment_logical())
        else:
            self.logical_generations += 1
        if self.logical_generations > self.max_logical_generations:
            raise ResourceLimitExceededError(
                f"ENGINEERING_STOP: logical generation slots {self.logical_generations} exceeded cap {self.max_logical_generations}"
            )

    def reserve_physical_attempt(self) -> None:
        """Register physical attempt BEFORE launching decode so cap is NEVER breached."""
        if self.budget_ledger is not None:
            try:
                self.physical_attempts = int(self.budget_ledger.reserve_physical_attempt())
            except RuntimeError as exc:
                raise ResourceLimitExceededError(str(exc)) from exc
            return
        if (self.physical_attempts + 1) > self.max_physical_attempts:
            raise ResourceLimitExceededError(
                f"ENGINEERING_STOP: physical generation attempts would exceed cap {self.max_physical_attempts}"
            )
        self.physical_attempts += 1

    def mark_last_physical_attempt_failed(self) -> None:
        """Record failure on an already-reserved physical attempt (no double-counting!)."""
        if self.budget_ledger is not None:
            self.failed_attempts = int(self.budget_ledger.mark_failed_attempt())
        else:
            self.failed_attempts += 1

    def record_physical_attempt(self, *, failed: bool = False) -> None:
        """Backwards-compatible helper combining reserve + optional failed mark."""
        self.reserve_physical_attempt()
        if failed:
            self.mark_last_physical_attempt_failed()

    def record_cache_hit(self) -> None:
        if self.budget_ledger is not None:
            self.cache_hits = int(self.budget_ledger.increment_cache_hit())
        else:
            self.cache_hits += 1

    def check_first8_projection(
        self,
        *,
        completed_sources: int,
        total_sources: int,
        first8_elapsed_seconds: float,
        pending_oneshot_seconds: float = 0.0,
    ) -> float:
        """Exact `FROZEN_PILOT_DECISION.json` `cost.stopping` first-8-sources projection gate."""
        if completed_sources <= 0:
            raise ValueError("completed_sources must be positive")
        self.first8_gate_checked = True
        elapsed_total = self.elapsed_seconds()
        avg_per_source = float(first8_elapsed_seconds) / float(completed_sources)
        remaining = max(0, int(total_sources) - int(completed_sources))
        projected = elapsed_total + remaining * avg_per_source + float(pending_oneshot_seconds)
        self.first8_projected_seconds = projected
        if projected > self.max_elapsed_seconds:
            raise ResourceLimitExceededError(
                f"ENGINEERING_STOP: first-{completed_sources} projection {projected:.1f}s > {self.max_elapsed_seconds:.0f}s cap "
                f"(elapsed={elapsed_total:.1f}s, avg={avg_per_source:.2f}s/src, remaining={remaining})"
            )
        if self.peak_allocated_gib > self.max_allocated_gib:
            raise ResourceLimitExceededError(
                f"ENGINEERING_STOP: first-{completed_sources} peak VRAM {self.peak_allocated_gib:.3f} GiB > {self.max_allocated_gib:.1f} GiB"
            )
        return projected

    def to_dict(self) -> dict[str, Any]:
        return {
            "elapsed_seconds": round(self.elapsed_seconds(), 4),
            "max_elapsed_seconds": self.max_elapsed_seconds,
            "logical_generations": self.logical_generations,
            "max_logical_generations": self.max_logical_generations,
            "physical_attempts": self.physical_attempts,
            "max_physical_attempts": self.max_physical_attempts,
            "cache_hits": self.cache_hits,
            "failed_attempts": self.failed_attempts,
            "peak_allocated_gib": round(self.peak_allocated_gib, 4),
            "max_allocated_gib": self.max_allocated_gib,
            "first8_gate_checked": self.first8_gate_checked,
            "first8_projected_seconds": (
                round(self.first8_projected_seconds, 2) if self.first8_projected_seconds is not None else None
            ),
            "batches_executed": self.batches_executed,
            "continuous_budget_ledger_attached": self.budget_ledger is not None,
        }


# ---------------------------------------------------------------------------
# Deterministic Protocol Helpers (Depth Bands, Local Pairing, q-Probe, Split-Half)
# ---------------------------------------------------------------------------

def assign_source_depth_bands(source_keys: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Assign each source to one of 4 `(cap_shallow, cap_deep)` pairs + complementary `(exact_shallow, exact_deep)` pair.

    Per `FROZEN_PILOT_DECISION.json` `local.cap.design` & `local.exact.design`:
    Sort sources by ascending `SHA256('42depth|' + source_key)` and split evenly into 4 quartiles.
    """
    ordered = sorted(source_keys, key=lambda s: (sha256_text(f"42depth|{s}"), s))
    n = len(ordered)
    out: dict[str, dict[str, Any]] = {}
    for idx, s in enumerate(ordered):
        grp = min(3, (4 * idx) // max(1, n))
        cap_sh, cap_dp = DEPTH_COMBINATIONS[grp]
        exact_sh = "21-64" if cap_sh == "6-20" else "6-20"
        exact_dp = "129-256" if cap_dp == "65-128" else "65-128"
        out[s] = {
            "depth_group_index": grp,
            "cap_shallow_band": cap_sh,
            "cap_deep_band": cap_dp,
            "exact_shallow_band": exact_sh,
            "exact_deep_band": exact_dp,
        }
    return out


def split_reference_halves(video_id: str, references: Sequence[str]) -> tuple[list[str], list[str]]:
    """Deterministic reference split-half per `FROZEN_PILOT_DECISION.json` `shared.scoring`:
    sort by `SHA256(video_id + '|' + orig_index)` and divide equally into two halves.
    """
    indexed = [(sha256_text(f"{video_id}|{idx}"), idx, str(ref)) for idx, ref in enumerate(references)]
    indexed.sort(key=lambda x: (x[0], x[1]))
    mid = len(indexed) // 2
    half_a = [x[2] for x in indexed[:mid]]
    half_b = [x[2] for x in indexed[mid:]]
    return half_a, half_b


def compute_blind_tangent_q_rotation(q_unit: np.ndarray, z_target_unit: np.ndarray, chord: float = PROBE_STEP_CHORD) -> tuple[np.ndarray, bool]:
    """Rotate unit vector `q` toward `z_target` along its unit tangent by `theta = 2 * asin(chord / 2)`.

    Returns `(q_rot, degenerate)`. If `z_target` is parallel to `q`, returns `(q_unit, True)`.
    """
    q = np.asarray(q_unit, dtype=np.float64)
    q = q / np.linalg.norm(q)
    z = np.asarray(z_target_unit, dtype=np.float64)
    z = z / np.linalg.norm(z)
    proj = z - float(np.dot(q, z)) * q
    p_norm = float(np.linalg.norm(proj))
    if p_norm < 1e-12:
        return q.copy(), True
    t_hat = proj / p_norm
    theta = 2.0 * math.asin(float(chord) / 2.0)
    q_rot = math.cos(theta) * q + math.sin(theta) * t_hat
    q_rot = q_rot / np.linalg.norm(q_rot)
    return q_rot, False


def select_local_paired_candidates(
    *,
    video_id: str,
    task_tag: str,
    baseline: FeasiblePromptBaseline,
    rank_order_large: Sequence[int],
    large_texts: Sequence[str],
    large_text_ids: Sequence[str],
    small_text_id_set: set[str],
    shallow_band: str,
    deep_band: str,
    budget_B: int,
    tokenizer: Any,
    prompt_template: str,
    already_used_text_ids: set[str],
    exact_equal_length: bool = False,
) -> dict[str, Any]:
    """Select one paired `(shallow_cand, deep_cand)` in the SAME slot per `FROZEN_PILOT_DECISION.json` `local.slots`.

    - Only considers NEW texts in 500K not present in 100K (`tid not in small_text_id_set`).
    - Excludes baseline texts and previously drawn texts in the same regime.
    - Orders the 5 slots by ascending `SHA256(f"{slot_prefix}|{video_id}|{task_tag}")` and picks the
      FIRST slot where BOTH shallow and deep bands have at least one legal candidate.
    - Picks uniformly via deterministic hash from remaining legal candidates in that slot.
    - If either side is empty, returns `paired=False` (NEITHER side is generated!).
    """
    if not baseline.has_five_sentence_baseline or len(baseline.captions) != SLATE_K:
        return {"paired": False, "reason": "no_five_sentence_baseline"}

    sh_lo, sh_hi = DEPTH_BAND_RANGES[shallow_band]
    dp_lo, dp_hi = DEPTH_BAND_RANGES[deep_band]
    base_tid_set = set(baseline.text_ids)
    excluded = base_tid_set | set(already_used_text_ids)
    base_len = int(baseline.token_count.total_model_input_tokens)

    def _band_rows(lo_1b: int, hi_1b: int) -> list[int]:
        out: list[int] = []
        for r1 in range(lo_1b, min(hi_1b, len(rank_order_large)) + 1):
            row_idx = int(rank_order_large[r1 - 1])
            tid = str(large_text_ids[row_idx])
            if tid in small_text_id_set or tid in excluded:
                continue
            out.append(row_idx)
        return out

    sh_pool = _band_rows(sh_lo, sh_hi)
    dp_pool = _band_rows(dp_lo, dp_hi)

    slot_prefix = "42exact" if exact_equal_length else "42slot"
    slot_order = sorted(range(SLATE_K), key=lambda s: sha256_text(f"{slot_prefix}|{video_id}|{task_tag}|slot{s}"))

    def _legal_for_slot(pool: list[int], slot_idx: int) -> list[tuple[int, int]]:
        legal: list[tuple[int, int]] = []
        for row_idx in pool:
            trial = list(baseline.captions)
            trial[slot_idx] = str(large_texts[row_idx])
            cnt = count_exact_model_input_tokens(trial, tokenizer, prompt_template=prompt_template)
            if exact_equal_length:
                if cnt.total_model_input_tokens == base_len and cnt.total_model_input_tokens <= int(budget_B):
                    legal.append((row_idx, cnt.total_model_input_tokens))
            else:
                if cnt.total_model_input_tokens <= int(budget_B):
                    legal.append((row_idx, cnt.total_model_input_tokens))
        return legal

    for slot_idx in slot_order:
        sh_legal = _legal_for_slot(sh_pool, slot_idx)
        dp_legal = _legal_for_slot(dp_pool, slot_idx)
        if sh_legal and dp_legal:
            sh_pick = min(
                sh_legal,
                key=lambda x: sha256_text(f"{slot_prefix}_pick|{video_id}|{task_tag}|shallow|{large_text_ids[x[0]]}"),
            )
            dp_pick = min(
                dp_legal,
                key=lambda x: sha256_text(f"{slot_prefix}_pick|{video_id}|{task_tag}|deep|{large_text_ids[x[0]]}"),
            )
            return {
                "paired": True,
                "slot_index": slot_idx,
                "shallow_row": sh_pick[0],
                "shallow_text_id": str(large_text_ids[sh_pick[0]]),
                "shallow_tokens": sh_pick[1],
                "shallow_n_legal": len(sh_legal),
                "shallow_sample_prob": 1.0 / float(len(sh_legal)),
                "deep_row": dp_pick[0],
                "deep_text_id": str(large_text_ids[dp_pick[0]]),
                "deep_tokens": dp_pick[1],
                "deep_n_legal": len(dp_legal),
                "deep_sample_prob": 1.0 / float(len(dp_legal)),
            }

    return {
        "paired": False,
        "reason": "no_slot_with_both_sides_legal",
        "shallow_pool_size": len(sh_pool),
        "deep_pool_size": len(dp_pool),
    }


# ---------------------------------------------------------------------------
# Frozen Statistics Engine & Exact 5-Way Decision Classifier
# ---------------------------------------------------------------------------

def _paired_cluster_bootstrap_quantiles(
    matrix_n_by_k: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED_BOOTSTRAP,
    lower_q: float = SIMULTANEOUS_LOWER_Q,
    upper_q: float = SIMULTANEOUS_UPPER_Q,
) -> dict[str, Any]:
    """Paired cluster bootstrap on fixed `N` sources using identical resample indices across columns."""
    arr = np.asarray(matrix_n_by_k, dtype=np.float64)
    n, k = arr.shape
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    means = np.empty((n_resamples, k), dtype=np.float64)
    # Chunked bootstrap to keep peak RAM small even for 10,000 resamples
    chunk = 1000
    for st in range(0, n_resamples, chunk):
        b = min(chunk, n_resamples - st)
        idx = rng.integers(0, n, size=(b, n))
        means[st : st + b] = arr[idx].mean(axis=1)

    return {
        "point_mean": arr.mean(axis=0).tolist(),
        "sim_lower": np.quantile(means, lower_q, axis=0).tolist(),
        "sim_upper": np.quantile(means, upper_q, axis=0).tolist(),
        "ci95_low": np.quantile(means, 0.025, axis=0).tolist(),
        "ci95_high": np.quantile(means, 0.975, axis=0).tolist(),
    }


def _drop_top_k_positive_mean(values: np.ndarray, k: int = DROP_TOP_K_SOURCES) -> float:
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n <= k:
        return 0.0
    pos_sorted_idx = np.argsort(-arr)
    drop_idx = [int(i) for i in pos_sorted_idx[:k] if arr[i] > 0.0]
    keep = np.ones(n, dtype=bool)
    keep[drop_idx] = False
    return float(np.mean(arr[keep]))


def evaluate_pilot_decision(
    source_records: Sequence[Mapping[str, Any]],
    *,
    integrity_errors: Sequence[str] = (),
    engineering_errors: Sequence[str] = (),
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    min_comparable_sources: int = MIN_COMPARABLE_SOURCES,
    min_opportunity_sources: int = MIN_OPPORTUNITY_SOURCES,
    expected_n_sources: int = N_PILOT_SOURCES,
) -> dict[str, Any]:
    """Exact frozen statistics & 5-way decision rule per `FROZEN_PILOT_DECISION.json`.

    Strict precedence:
      1. `INTEGRITY_HOLD` (any leakage, hash mismatch, missing log, bad sampling/prob, wrong denominator)
      2. `ENGINEERING_STOP` (missing assets, grad failure, VRAM/time/decode cap exceeded)
      3. `UNIDENTIFIED` (insufficient support/coverage, unidentifiable cost/v, intervals crossing zero)
      4. `SCIENTIFIC_STOP` (identifiable negative simultaneous upper bound <= 0, or failed threshold/cost/opportunity)
      5. `PILOT_PASS` (only allows requesting separate authorization for limited training; never auto-executes)
    """
    reasons: list[str] = []
    if integrity_errors:
        return {
            "verdict": VERDICT_INTEGRITY_HOLD,
            "reasons": list(integrity_errors),
            "n_sources": len(source_records),
            "statistics": None,
        }
    if engineering_errors:
        return {
            "verdict": VERDICT_ENGINEERING_STOP,
            "reasons": list(engineering_errors),
            "n_sources": len(source_records),
            "statistics": None,
        }
    if len(source_records) != int(expected_n_sources):
        return {
            "verdict": VERDICT_INTEGRITY_HOLD,
            "reasons": [f"Fixed denominator violation: got {len(source_records)} sources, expected {expected_n_sources}"],
            "n_sources": len(source_records),
            "statistics": None,
        }

    # Check required per-source statistics fields (missing log -> INTEGRITY_HOLD)
    required_keys = (
        "norm2_T", "norm2_I", "norm2_R", "norm2_U",
        "d_I", "d_R", "d_U",
        "v_T", "v_I", "v_R", "v_U",
        "delta_diff_T_minus_I",
        "T_non_identity", "prior_matched", "covered",
        "arm_cost_gpu_cold", "arm_cost_wall_cold",
        "arm_cost_gpu_prestored_b", "arm_cost_wall_prestored_b",
        "opportunity_comparable", "probe_gain_over_orig", "probe_gain_over_simple",
        "probe_gain_over_orig_half_a", "probe_gain_over_orig_half_b",
        "probe_gain_over_simple_half_a", "probe_gain_over_simple_half_b",
    )
    for idx, rec in enumerate(source_records):
        missing = [k for k in required_keys if k not in rec]
        if missing:
            return {
                "verdict": VERDICT_INTEGRITY_HOLD,
                "reasons": [f"Missing required statistical log fields on source index {idx}: {missing}"],
                "n_sources": len(source_records),
                "statistics": None,
            }

    N = len(source_records)
    d_mat = np.array([[float(r["d_I"]), float(r["d_R"]), float(r["d_U"])] for r in source_records], dtype=np.float64)
    if not np.all(np.isfinite(d_mat)):
        return {
            "verdict": VERDICT_INTEGRITY_HOLD,
            "reasons": ["Non-finite d_m values detected in source records."],
            "n_sources": N,
            "statistics": None,
        }

    boot = _paired_cluster_bootstrap_quantiles(d_mat, n_resamples=n_bootstrap, seed=SEED_BOOTSTRAP)
    mean_d_I, mean_d_R, mean_d_U = boot["point_mean"]
    low_d_I, low_d_R, low_d_U = boot["sim_lower"]
    up_d_I, up_d_R, up_d_U = boot["sim_upper"]

    drop5_I = _drop_top_k_positive_mean(d_mat[:, 0])
    drop5_R = _drop_top_k_positive_mean(d_mat[:, 1])
    drop5_U = _drop_top_k_positive_mean(d_mat[:, 2])

    mean_norm2_T = float(np.mean([float(r["norm2_T"]) for r in source_records]))
    mean_norm2_I = float(np.mean([float(r["norm2_I"]) for r in source_records]))
    mean_norm2_R = float(np.mean([float(r["norm2_R"]) for r in source_records]))
    mean_norm2_U = float(np.mean([float(r["norm2_U"]) for r in source_records]))
    best_ctrl_norm2 = min(mean_norm2_I, mean_norm2_R, mean_norm2_U)
    second_moment_ratio = (mean_norm2_T / best_ctrl_norm2) if best_ctrl_norm2 > 0.0 else math.inf

    # Support gate: separate identifiability (coverage + prior match ratio) from positive direction on prior-matched subset
    n_non_id_T = sum(1 for r in source_records if bool(r["T_non_identity"]))
    n_prior_matched = sum(1 for r in source_records if bool(r["T_non_identity"]) and bool(r["prior_matched"]))
    n_covered = sum(1 for r in source_records if bool(r["covered"]))
    prior_match_ratio = (float(n_prior_matched) / float(n_non_id_T)) if n_non_id_T > 0 else 0.0
    prior_matched_recs = [r for r in source_records if bool(r["T_non_identity"]) and bool(r["prior_matched"])]
    prior_matched_all_pos = (
        len(prior_matched_recs) > 0
        and float(np.mean([float(r["d_I"]) for r in prior_matched_recs])) > 0.0
        and float(np.mean([float(r["d_R"]) for r in prior_matched_recs])) > 0.0
        and float(np.mean([float(r["d_U"]) for r in prior_matched_recs])) > 0.0
    )
    support_identifiable = (
        n_covered >= int(min_comparable_sources)
        and n_non_id_T > 0
        and prior_match_ratio >= MIN_PRIOR_MATCH_RATIO
    )
    support_pass = support_identifiable and prior_matched_all_pos

    # Mechanism gate
    mechanism_pass = (
        low_d_I > 0.0
        and low_d_R > 0.0
        and low_d_U > 0.0
        and best_ctrl_norm2 > 0.0
        and mean_norm2_T <= MAX_SECOND_MOMENT_RATIO * best_ctrl_norm2
        and drop5_I > 0.0
        and drop5_R > 0.0
        and drop5_U > 0.0
    )
    any_simultaneous_upper_nonpos = (up_d_I <= 0.0) or (up_d_R <= 0.0) or (up_d_U <= 0.0)

    # Time / cost-adjusted variance gate
    arms = ("T", "I", "R", "U")
    mean_v = {a: float(np.mean([float(r[f"v_{a}"]) for r in source_records])) for a in arms}
    all_v_positive = all(math.isfinite(mean_v[a]) and mean_v[a] > 0.0 for a in arms)

    mean_gpu_cold = {a: float(np.mean([float(r["arm_cost_gpu_cold"][a]) for r in source_records])) for a in arms}
    mean_wall_cold = {a: float(np.mean([float(r["arm_cost_wall_cold"][a]) for r in source_records])) for a in arms}
    mean_gpu_pre = {a: float(np.mean([float(r["arm_cost_gpu_prestored_b"][a]) for r in source_records])) for a in arms}
    mean_wall_pre = {a: float(np.mean([float(r["arm_cost_wall_prestored_b"][a]) for r in source_records])) for a in arms}

    costs_identifiable = all(
        math.isfinite(mean_gpu_cold[a]) and mean_gpu_cold[a] > 0.0
        and math.isfinite(mean_wall_cold[a]) and mean_wall_cold[a] > 0.0
        and math.isfinite(mean_gpu_pre[a]) and mean_gpu_pre[a] > 0.0
        and math.isfinite(mean_wall_pre[a]) and mean_wall_pre[a] > 0.0
        for a in arms
    )

    prod_gpu_cold = {a: mean_v[a] * mean_gpu_cold[a] for a in arms}
    prod_wall_cold = {a: mean_v[a] * mean_wall_cold[a] for a in arms}
    prod_gpu_pre = {a: mean_v[a] * mean_gpu_pre[a] for a in arms}
    prod_wall_pre = {a: mean_v[a] * mean_wall_pre[a] for a in arms}

    cold_gpu_wins = all(prod_gpu_cold["T"] < prod_gpu_cold[m] for m in ("I", "R", "U"))
    cold_wall_wins = all(prod_wall_cold["T"] < prod_wall_cold[m] for m in ("I", "R", "U"))
    pre_gpu_no_reversal = all(prod_gpu_pre["T"] < prod_gpu_pre[m] for m in ("I", "R", "U"))
    pre_wall_no_reversal = all(prod_wall_pre["T"] < prod_wall_pre[m] for m in ("I", "R", "U"))
    time_pass = all_v_positive and costs_identifiable and cold_gpu_wins and cold_wall_wins and pre_gpu_no_reversal and pre_wall_no_reversal

    # Opportunity gate (q directional probe on 128 denominator)
    n_opp = sum(1 for r in source_records if bool(r["opportunity_comparable"]))
    mean_probe_orig = float(np.mean([float(r["probe_gain_over_orig"]) for r in source_records]))
    mean_probe_simple = float(np.mean([float(r["probe_gain_over_simple"]) for r in source_records]))
    mean_probe_orig_ha = float(np.mean([float(r["probe_gain_over_orig_half_a"]) for r in source_records]))
    mean_probe_orig_hb = float(np.mean([float(r["probe_gain_over_orig_half_b"]) for r in source_records]))
    mean_probe_simple_ha = float(np.mean([float(r["probe_gain_over_simple_half_a"]) for r in source_records]))
    mean_probe_simple_hb = float(np.mean([float(r["probe_gain_over_simple_half_b"]) for r in source_records]))

    opportunity_pass = (
        n_opp >= int(min_opportunity_sources)
        and mean_probe_orig >= MIN_OPPORTUNITY_FULL_GAIN
        and mean_probe_simple > 0.0
        and mean_probe_orig_ha > 0.0
        and mean_probe_orig_hb > 0.0
        and mean_probe_simple_ha > 0.0
        and mean_probe_simple_hb > 0.0
    )

    # Exact 5-way decision classification
    if support_pass and mechanism_pass and time_pass and opportunity_pass:
        verdict = VERDICT_PILOT_PASS
        reasons.append("All support, mechanism, time/cost, and opportunity gates satisfied (still requires separate approval for limited training).")
    elif not support_identifiable or not all_v_positive or not costs_identifiable or n_opp < int(min_opportunity_sources):
        verdict = VERDICT_UNIDENTIFIED
        if not support_identifiable:
            reasons.append(f"Support identifiability unmet: covered={n_covered}/{min_comparable_sources}, prior_match_ratio={prior_match_ratio:.3f}")
        if not all_v_positive:
            reasons.append(f"Non-positive average v_m: {mean_v}")
        if not costs_identifiable:
            reasons.append("Arm timing/cost ledgers not identifiable.")
        if n_opp < int(min_opportunity_sources):
            reasons.append(f"Opportunity comparable sources {n_opp} < {min_opportunity_sources}")
    elif any_simultaneous_upper_nonpos:
        verdict = VERDICT_SCIENTIFIC_STOP
        reasons.append(f"Simultaneous upper bound <= 0 for at least one contrast: sim_upper={[up_d_I, up_d_R, up_d_U]}")
    elif (low_d_I <= 0.0 and up_d_I > 0.0) or (low_d_R <= 0.0 and up_d_R > 0.0) or (low_d_U <= 0.0 and up_d_U > 0.0):
        verdict = VERDICT_UNIDENTIFIED
        reasons.append(f"Simultaneous confidence interval crosses zero: sim_lower={[low_d_I, low_d_R, low_d_U]}, sim_upper={[up_d_I, up_d_R, up_d_U]}")
    else:
        verdict = VERDICT_SCIENTIFIC_STOP
        if not support_pass:
            reasons.append("Prior-matched subset direction check failed.")
        if not mechanism_pass:
            reasons.append(f"Mechanism investment threshold unmet (ratio={second_moment_ratio:.4f}, drop5={[drop5_I, drop5_R, drop5_U]})")
        if not time_pass:
            reasons.append("Cost-adjusted variance*time gate unmet (resource screening stop; not a mathematical refutation of P).")
        if not opportunity_pass:
            reasons.append(f"q-probe opportunity gate unmet (mean_probe_orig={mean_probe_orig:.4f}, mean_probe_simple={mean_probe_simple:.4f}).")

    stats = {
        "n_sources_fixed_denominator": N,
        "mean_norm2": {"T": mean_norm2_T, "I": mean_norm2_I, "R": mean_norm2_R, "U": mean_norm2_U},
        "best_control_norm2": best_ctrl_norm2,
        "second_moment_ratio_T_over_best_ctrl": second_moment_ratio,
        "d_contrasts": {
            "names": ["d_I", "d_R", "d_U"],
            "point_mean": boot["point_mean"],
            "sim_lower_0p05_div_3": boot["sim_lower"],
            "sim_upper_1_minus_0p05_div_3": boot["sim_upper"],
            "ci95_low": boot["ci95_low"],
            "ci95_high": boot["ci95_high"],
            "drop_top5_positive_mean": [drop5_I, drop5_R, drop5_U],
        },
        "single_draw_identity_crosscheck_mean_delta_T_minus_I": float(
            np.mean([float(r["delta_diff_T_minus_I"]) for r in source_records])
        ),
        "support": {
            "n_non_identity_T": n_non_id_T,
            "n_prior_matched": n_prior_matched,
            "prior_match_ratio": prior_match_ratio,
            "n_covered": n_covered,
            "prior_matched_all_pos": prior_matched_all_pos,
            "passed": support_pass,
        },
        "mechanism_passed": mechanism_pass,
        "time_cost": {
            "mean_v": mean_v,
            "all_v_positive": all_v_positive,
            "mean_gpu_cold": mean_gpu_cold,
            "mean_wall_cold": mean_wall_cold,
            "prod_gpu_cold": prod_gpu_cold,
            "prod_wall_cold": prod_wall_cold,
            "prod_gpu_prestored_b": prod_gpu_pre,
            "prod_wall_prestored_b": prod_wall_pre,
            "passed": time_pass,
        },
        "opportunity": {
            "n_comparable_sources": n_opp,
            "mean_probe_gain_over_orig": mean_probe_orig,
            "mean_probe_gain_over_simple": mean_probe_simple,
            "half_a_orig": mean_probe_orig_ha,
            "half_b_orig": mean_probe_orig_hb,
            "half_a_simple": mean_probe_simple_ha,
            "half_b_simple": mean_probe_simple_hb,
            "passed": opportunity_pass,
        },
    }
    return {
        "verdict": verdict,
        "reasons": reasons,
        "n_sources": N,
        "statistics": stats,
    }


# ---------------------------------------------------------------------------
# Time-Sliced Frozen Pilot Orchestrator
# ---------------------------------------------------------------------------

def run_frozen_pilot_execution(
    *,
    sources: Sequence[Mapping[str, Any]],
    large_corpus_texts: Sequence[str],
    large_corpus_text_ids: Sequence[str],
    small_membership_mask: np.ndarray,
    tau: float,
    budget_B: int,
    q_center_mean_unit: np.ndarray,
    V_factor: np.ndarray,
    generator_config: FrozenGeneratorConfig,
    tokenizer: Any,
    retrieval_backend: Any,  # provides score_and_z(source, q_override=None) & vjp_s(source, weights)
    generation_backend: Any,  # provides generate(video_id, eff_record) -> (caption, gpu_sec, wall_sec, peak_gib)
    scorer_fn: Callable[[str, str, Sequence[str]], float],  # (video_id, pred_caption, refs) -> CIDEr x 100
    cache_dir: str | Path,
    output_dir: str | Path,
    resource_guard: PilotResourceGuard | None = None,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    min_comparable_sources: int = MIN_COMPARABLE_SOURCES,
    min_opportunity_sources: int = MIN_OPPORTUNITY_SOURCES,
    first8_gate_count: int = 8,
    batch_size: int = 32,
    strict_production_128: bool = False,
    execution_mode: str = "production_gpu",
) -> dict[str, Any]:
    """Execute the complete frozen pilot with Stage-A First-8 End-to-End Gate + Stage-B Batched Time-Slicing.

    Enforces ALL frozen gates:
    - Generator config must be `FROZEN_VERIFIED`.
    - When `strict_production_128=True`: strictly requires `len(sources) == 128` (no shrinking denominator!).
    - Stage A runs COMPLETE end-to-end retrieval + full-corpus gradients + release + generation + scoring
      ONLY on the first `first8_gate_count` (8) sources, and runs `check_first8_projection` BEFORE
      touching sources 9..128!
    - Stage B processes remaining sources in time-sliced batches (`batch_size=32`) to avoid per-video
      large-model reload thrashing while keeping retrieval & generation strictly time-sliced.
    - Physical decode attempts are reserved BEFORE calling `generation_backend.generate(...)` so 1792
      can never be exceeded and failed attempts are counted once.
    """
    generator_config.assert_frozen_for_pilot()
    if strict_production_128 and len(sources) != N_PILOT_SOURCES:
        raise IntegrityViolationError(
            f"INTEGRITY_HOLD: production frozen pilot requires exactly {N_PILOT_SOURCES} independent sources, got {len(sources)}"
        )
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache = V42GenerationCache(cache_dir)
    guard = resource_guard or PilotResourceGuard(
        max_sources=len(sources),
        max_logical_generations=len(sources) * ALLOC_TOTAL_PER_SOURCE,
        max_physical_attempts=len(sources) * ALLOC_TOTAL_PER_SOURCE,
    )

    n_sources = len(sources)
    small_mask = np.asarray(small_membership_mask, dtype=bool)
    small_tid_set = {str(large_corpus_text_ids[i]) for i in np.flatnonzero(small_mask)}
    tie_keys = [str(tid) for tid in large_corpus_text_ids]
    item_tok_lens = [count_independent_caption_tokens(t, tokenizer) for t in large_corpus_texts]

    depth_assign = assign_source_depth_bands([str(s["canonical_source_key"]) for s in sources])
    decode_cfg = generator_config.decode_cfg_dict()

    source_summaries: list[dict[str, Any]] = []
    integrity_errors: list[str] = []
    engineering_errors: list[str] = []

    # Build time-sliced execution schedule:
    # Batch 0 = Stage A (first `first8_gate_count` sources end-to-end -> projection gate!)
    # Batch 1..K = Stage B (remaining sources in chunks of `batch_size`)
    stage_a_n = min(int(first8_gate_count), n_sources)
    batches: list[tuple[bool, int, Sequence[Mapping[str, Any]]]] = []
    if stage_a_n > 0:
        batches.append((True, 0, sources[:stage_a_n]))
    bs = max(1, int(batch_size))
    for offset in range(stage_a_n, n_sources, bs):
        batches.append((False, offset, sources[offset : min(n_sources, offset + bs)]))

    try:
        for is_stage_a, start_offset, batch_sources in batches:
            batch_t0 = guard.elapsed_seconds()
            guard.batches_executed += 1
            phase1_plans: list[dict[str, Any]] = []

            # -----------------------------------------------------------------
            # BATCH PHASE 1: Retrieval, T/U Involutions & Exact Full-Corpus VJP
            # -----------------------------------------------------------------
            for local_i, src in enumerate(batch_sources):
                s_idx = start_offset + local_i
                guard.check_time_and_vram(context=f"phase1_source_{s_idx}")
                skey = str(src["canonical_source_key"])
                vid = str(src["video_id"])
                frame_sha = str(src["frame_features_sha256"])

                t_scan0 = time.perf_counter()
                scores_large, z_large, q_unit, scan_gpu_sec, scan_peak_gib = retrieval_backend.score_and_z(src)
                scan_wall_sec = time.perf_counter() - t_scan0
                guard.check_time_and_vram(scan_peak_gib, context=f"scan_{vid}")

                if not np.all(np.isfinite(scores_large)):
                    raise RuntimeError(f"ENGINEERING_STOP: non-finite retrieval scores for {vid}")

                rank_large = deterministic_rank_order(scores_large, tie_keys)
                rank_small = deterministic_rank_order(scores_large, tie_keys, mask=small_mask)

                top256_small = [{"text": large_corpus_texts[i], "text_id": large_corpus_text_ids[i]} for i in rank_small[:TOP_RERANK_POOL]]
                top256_large = [{"text": large_corpus_texts[i], "text_id": large_corpus_text_ids[i]} for i in rank_large[:TOP_RERANK_POOL]]
                fb_small = build_feasible_original_prompt(top256_small, budget_B, tokenizer, prompt_template=generator_config.prompt_template)
                fb_large = build_feasible_original_prompt(top256_large, budget_B, tokenizer, prompt_template=generator_config.prompt_template)

                # Group 1.3: Simple Top-256 rerank with centered q
                q_centered = q_unit - np.asarray(q_center_mean_unit, dtype=np.float64)
                qc_norm = float(np.linalg.norm(q_centered))
                q_centered = (q_centered / qc_norm) if qc_norm > 1e-12 else q_unit
                top256_idx = rank_large[:TOP_RERANK_POOL]
                simple_scores = np.asarray(z_large[top256_idx], dtype=np.float64) @ q_centered
                simple_order = sorted(range(len(top256_idx)), key=lambda j: (-float(simple_scores[j]), tie_keys[int(top256_idx[j])]))
                simple_top5 = [int(top256_idx[j]) for j in simple_order[:SLATE_K]]

                # Group 3 & 4: Pre-sampling local paired candidates (cap_local x2, exact_local x1)
                da = depth_assign[skey]
                used_cap_tids: set[str] = set()
                cap_pairs: list[dict[str, Any]] = []
                for task_i in range(2):
                    p = select_local_paired_candidates(
                        video_id=vid,
                        task_tag=f"cap_{task_i}",
                        baseline=fb_large,
                        rank_order_large=rank_large,
                        large_texts=large_corpus_texts,
                        large_text_ids=large_corpus_text_ids,
                        small_text_id_set=small_tid_set,
                        shallow_band=da["cap_shallow_band"],
                        deep_band=da["cap_deep_band"],
                        budget_B=budget_B,
                        tokenizer=tokenizer,
                        prompt_template=generator_config.prompt_template,
                        already_used_text_ids=used_cap_tids,
                        exact_equal_length=False,
                    )
                    if p["paired"]:
                        used_cap_tids.add(p["shallow_text_id"])
                        used_cap_tids.add(p["deep_text_id"])
                    cap_pairs.append(p)

                exact_pair = select_local_paired_candidates(
                    video_id=vid,
                    task_tag="exact_0",
                    baseline=fb_large,
                    rank_order_large=rank_large,
                    large_texts=large_corpus_texts,
                    large_text_ids=large_corpus_text_ids,
                    small_text_id_set=small_tid_set,
                    shallow_band=da["exact_shallow_band"],
                    deep_band=da["exact_deep_band"],
                    budget_B=budget_B,
                    tokenizer=tokenizer,
                    prompt_template=generator_config.prompt_template,
                    already_used_text_ids=set(),
                    exact_equal_length=True,
                )

                # Group 1.4: Blind directional q-probe
                first_deep_row = next((p["deep_row"] for p in cap_pairs if p["paired"]), None)
                probe_meta: dict[str, Any] = {"has_target": False, "degenerate": True}
                if first_deep_row is not None:
                    q_rot, deg = compute_blind_tangent_q_rotation(q_unit, z_large[first_deep_row], chord=PROBE_STEP_CHORD)
                    if not deg:
                        probe_scores, _, _, _, probe_gib = retrieval_backend.score_and_z(src, q_override=q_rot)
                        guard.check_time_and_vram(probe_gib, context=f"probe_{vid}")
                        probe_rank = deterministic_rank_order(probe_scores, tie_keys)
                        probe_top5 = [int(i) for i in probe_rank[:SLATE_K]]
                        orig_top5 = [int(i) for i in rank_large[:SLATE_K]]
                        probe_meta = {
                            "has_target": True,
                            "degenerate": False,
                            "target_row": int(first_deep_row),
                            "entered_top64": int(first_deep_row) in set(probe_rank[:64].tolist()),
                            "entered_top5": int(first_deep_row) in set(probe_top5),
                            "dropped_orig_count": len(set(orig_top5) - set(probe_top5)),
                            "order_changed": probe_top5 != orig_top5,
                        }
                    else:
                        probe_top5 = [int(i) for i in rank_large[:SLATE_K]]
                else:
                    probe_top5 = [int(i) for i in rank_large[:SLATE_K]]

                # Group 2: Freeze T and U strictly BEFORE sampling pi and pi2 (timed separately for D09!)
                t_T0 = time.perf_counter()
                T_info = build_true_competition_involution_T(rank_small, rank_large, k=SLATE_K)
                T_tbl_wall_sec = time.perf_counter() - t_T0

                t_U0 = time.perf_counter()
                U_info = build_matched_placebo_involution_U(
                    canonical_source_key=skey,
                    T_info=T_info,
                    rank_order_large=rank_large,
                    scores_large=scores_large,
                    small_membership_mask=small_mask,
                    item_token_lengths=item_tok_lens,
                    tau=tau,
                    k=SLATE_K,
                )
                U_tbl_wall_sec = time.perf_counter() - t_U0
                tbl_wall_sec = T_tbl_wall_sec + U_tbl_wall_sec

                t_samp0 = time.perf_counter()
                rng_pi, seed_pi = make_pcg64_rng(SEED_PI, skey, "pl_pi", 0)
                rng_pi2, seed_pi2 = make_pcg64_rng(SEED_PI2, skey, "pl_pi2", 0)
                pi_slate, _, _ = sample_pl_without_replacement(scores_large, tau, rng_pi, k=SLATE_K)
                pi2_slate, _, _ = sample_pl_without_replacement(scores_large, tau, rng_pi2, k=SLATE_K)
                T_pi_slate = T_info["T"].apply(pi_slate)
                U_pi_slate = U_info["U"].apply(pi_slate)
                sampling_wall_sec = time.perf_counter() - t_samp0

                t_grad0 = time.perf_counter()
                shared_tail_vjp_sec = 0.0
                per_row_vjp_sec: dict[int, float] = {}

                def _vjp_x(w_x: np.ndarray) -> np.ndarray:
                    nonlocal shared_tail_vjp_sec
                    nz = np.flatnonzero(w_x)
                    tv0 = time.perf_counter()
                    out_g = retrieval_backend.vjp_s(src, w_x / float(tau))
                    dt = time.perf_counter() - tv0
                    if nz.size == 1:
                        per_row_vjp_sec[int(nz[0])] = per_row_vjp_sec.get(int(nz[0]), 0.0) + dt
                    else:
                        shared_tail_vjp_sec += dt
                    return out_g

                slates_4 = [pi_slate, T_pi_slate, U_pi_slate, pi2_slate]
                grad_bundle = compute_shared_tail_exact_gradients(scores_large, slates_4, tau, _vjp_x)
                grad_wall_sec = time.perf_counter() - t_grad0
                # Ensure every row in slates_4 has an entry (e.g. if empty/zero weight)
                for sl in slates_4:
                    for r_idx in sl:
                        per_row_vjp_sec.setdefault(int(r_idx), 0.0)

                q_ctrl_grads = compute_q_adapter_analytical_gradients(
                    scores_large, z_large, q_unit, V_factor, slates_4, tau
                )

                def _make_dual(corpus_id: str, rows: Sequence[int], fb: FeasiblePromptBaseline) -> DualIdentityPromptRecord:
                    return resolve_prompt_with_cap_and_fallback(
                        video_id=vid,
                        corpus_id=corpus_id,
                        raw_ordered_text_ids=[large_corpus_text_ids[i] for i in rows],
                        raw_ordered_captions=[large_corpus_texts[i] for i in rows],
                        budget_B=budget_B,
                        fixed_fallback=fb,
                        tokenizer=tokenizer,
                        frame_features_sha256=frame_sha,
                        full_model_weights_sha256=generator_config.full_model_weights_sha256,
                        precision_mode=generator_config.precision_mode,
                        decode_cfg=decode_cfg,
                        prompt_template=generator_config.prompt_template,
                    )

                slot_records: dict[str, DualIdentityPromptRecord | None] = {
                    "full_100k_orig": _make_dual("100K", [int(i) for i in rank_small[:SLATE_K]], fb_small),
                    "full_500k_orig": _make_dual("500K", [int(i) for i in rank_large[:SLATE_K]], fb_large),
                    "full_500k_simple_rerank": _make_dual("500K", simple_top5, fb_large),
                    "full_500k_q_probe": _make_dual("500K", probe_top5, fb_large),
                    "est_pi": _make_dual("500K", pi_slate, fb_large),
                    "est_Tpi": _make_dual("500K", T_pi_slate, fb_large),
                    "est_Upi": _make_dual("500K", U_pi_slate, fb_large),
                    "est_pi2": _make_dual("500K", pi2_slate, fb_large),
                }

                def _make_local_dual(slot_idx: int, cand_row: int) -> DualIdentityPromptRecord:
                    tids = list(fb_large.text_ids)
                    caps = list(fb_large.captions)
                    tids[slot_idx] = str(large_corpus_text_ids[cand_row])
                    caps[slot_idx] = str(large_corpus_texts[cand_row])
                    return resolve_prompt_with_cap_and_fallback(
                        video_id=vid,
                        corpus_id="500K_local",
                        raw_ordered_text_ids=tids,
                        raw_ordered_captions=caps,
                        budget_B=budget_B,
                        fixed_fallback=fb_large,
                        tokenizer=tokenizer,
                        frame_features_sha256=frame_sha,
                        full_model_weights_sha256=generator_config.full_model_weights_sha256,
                        precision_mode=generator_config.precision_mode,
                        decode_cfg=decode_cfg,
                        prompt_template=generator_config.prompt_template,
                    )

                for ti, cp in enumerate(cap_pairs):
                    if cp["paired"]:
                        slot_records[f"cap_local_{ti}_shallow"] = _make_local_dual(cp["slot_index"], cp["shallow_row"])
                        slot_records[f"cap_local_{ti}_deep"] = _make_local_dual(cp["slot_index"], cp["deep_row"])
                    else:
                        slot_records[f"cap_local_{ti}_shallow"] = None
                        slot_records[f"cap_local_{ti}_deep"] = None

                if exact_pair["paired"]:
                    slot_records["exact_local_0_shallow"] = _make_local_dual(exact_pair["slot_index"], exact_pair["shallow_row"])
                    slot_records["exact_local_0_deep"] = _make_local_dual(exact_pair["slot_index"], exact_pair["deep_row"])
                else:
                    slot_records["exact_local_0_shallow"] = None
                    slot_records["exact_local_0_deep"] = None

                phase1_plans.append(
                    {
                        "source": src,
                        "T_info": T_info,
                        "U_info": U_info,
                        "pi_slate": pi_slate,
                        "T_pi_slate": T_pi_slate,
                        "U_pi_slate": U_pi_slate,
                        "pi2_slate": pi2_slate,
                        "seed_pi": seed_pi,
                        "seed_pi2": seed_pi2,
                        "T_tbl_wall_sec": T_tbl_wall_sec,
                        "U_tbl_wall_sec": U_tbl_wall_sec,
                        "sampling_wall_sec": sampling_wall_sec,
                        "shared_tail_vjp_sec": shared_tail_vjp_sec,
                        "per_row_vjp_sec": per_row_vjp_sec,
                        "seed_pi": seed_pi,
                        "seed_pi2": seed_pi2,
                        "grad_bundle": grad_bundle,
                        "q_ctrl_grads": q_ctrl_grads,
                        "slot_records": slot_records,
                        "cap_pairs": cap_pairs,
                        "exact_pair": exact_pair,
                        "probe_meta": probe_meta,
                        "scan_gpu_sec": float(scan_gpu_sec),
                        "scan_wall_sec": float(scan_wall_sec),
                        "tbl_wall_sec": float(tbl_wall_sec),
                        "grad_wall_sec": float(grad_wall_sec),
                    }
                )

            # Time-slicing release: unload retrieval model BEFORE loading EVCap generator!
            if hasattr(retrieval_backend, "release"):
                retrieval_backend.release()

            # -----------------------------------------------------------------
            # BATCH PHASE 2: Generation, Deterministic V4.2 Caching & Scoring
            # -----------------------------------------------------------------
            for plan in phase1_plans:
                src = plan["source"]
                vid = str(src["video_id"])
                refs_all = list(src["references"])
                half_a, half_b = split_reference_halves(vid, refs_all)

                slot_outputs: dict[str, dict[str, Any]] = {}
                for slot_name, dual in plan["slot_records"].items():
                    if dual is None:
                        continue
                    guard.record_logical_slot()
                    guard.check_time_and_vram(context=f"gen_{vid}_{slot_name}")
                    eff_key = dual.effective_input_identity_key
                    cached = cache.get(eff_key)
                    if cached is not None:
                        guard.record_cache_hit()
                        cap_txt = str(cached["caption"])
                        first_gpu_sec = float(cached["first_decode_gpu_sec"])
                        first_wall_sec = float(cached["first_decode_wall_sec"])
                        was_hit = True
                    else:
                        # Reserve physical attempt BEFORE invoking decode (prevents breaching 1792!)
                        guard.reserve_physical_attempt()
                        try:
                            cap_txt, dec_gpu_sec, dec_wall_sec, dec_gib = generation_backend.generate(vid, dual)
                            guard.check_time_and_vram(dec_gib, context=f"gen_done_{vid}_{slot_name}")
                        except Exception as exc:
                            guard.mark_last_physical_attempt_failed()
                            raise ResourceLimitExceededError(
                                f"ENGINEERING_STOP: physical decode failed for {vid}/{slot_name}: {exc}"
                            ) from exc

                        first_gpu_sec = float(dec_gpu_sec)
                        first_wall_sec = float(dec_wall_sec)
                        was_hit = False
                        cache.put(
                            eff_key,
                            {
                                "cache_schema_version": V42_CACHE_SCHEMA_VERSION,
                                "effective_input_identity_key": eff_key,
                                "caption": cap_txt,
                                "first_decode_gpu_sec": first_gpu_sec,
                                "first_decode_wall_sec": first_wall_sec,
                                "identity": {
                                    "cache_schema_version": V42_CACHE_SCHEMA_VERSION,
                                    "video_id": vid,
                                    "frame_features_sha256": str(src["frame_features_sha256"]),
                                    "full_model_weights_sha256": generator_config.full_model_weights_sha256,
                                    "prompt_template_sha256": dual.effective_token_count.template_sha256,
                                    "tokenizer_sha256": str(getattr(tokenizer, "tokenizer_sha256", "unknown")),
                                    "effective_prompt_sha256": dual.effective_token_count.rendered_prompt_sha256,
                                    "precision_mode": generator_config.precision_mode,
                                    "decode_cfg": decode_cfg,
                                },
                            },
                        )

                    score_all = float(scorer_fn(vid, cap_txt, refs_all))
                    score_ha = float(scorer_fn(vid, cap_txt, half_a)) if half_a else score_all
                    score_hb = float(scorer_fn(vid, cap_txt, half_b)) if half_b else score_all
                    slot_outputs[slot_name] = {
                        "caption": cap_txt,
                        "score_all": score_all,
                        "score_half_a": score_ha,
                        "score_half_b": score_hb,
                        "cache_hit": was_hit,
                        "first_decode_gpu_sec": first_gpu_sec,
                        "first_decode_wall_sec": first_wall_sec,
                        "raw_list_identity_key": dual.raw_list_identity_key,
                        "effective_input_identity_key": eff_key,
                        "effective_tokens": dual.effective_token_count.total_model_input_tokens,
                        "over_budget": dual.over_budget,
                        "used_cap_fallback": dual.used_cap_fallback,
                    }

                b_score = slot_outputs["full_500k_orig"]["score_all"]
                gb = plan["grad_bundle"]
                T_inv = plan["T_info"]["T"]
                U_inv = plan["U_info"]["U"]

                est_P = compute_four_estimators(
                    R_pi=slot_outputs["est_pi"]["score_all"],
                    R_Tpi=slot_outputs["est_Tpi"]["score_all"],
                    R_Upi=slot_outputs["est_Upi"]["score_all"],
                    R_pi2=slot_outputs["est_pi2"]["score_all"],
                    baseline_b=b_score,
                    logp_pi=gb.list_log_probs[0],
                    logp_Tpi=gb.list_log_probs[1],
                    logp_Upi=gb.list_log_probs[2],
                    grad_pi=gb.list_grads[0],
                    grad_Tpi=gb.list_grads[1],
                    grad_Upi=gb.list_grads[2],
                    grad_pi2=gb.list_grads[3],
                    T_is_identity=T_inv.is_identity,
                    U_is_identity=U_inv.is_identity,
                )

                qg = plan["q_ctrl_grads"]
                est_q = compute_four_estimators(
                    R_pi=slot_outputs["est_pi"]["score_all"],
                    R_Tpi=slot_outputs["est_Tpi"]["score_all"],
                    R_Upi=slot_outputs["est_Upi"]["score_all"],
                    R_pi2=slot_outputs["est_pi2"]["score_all"],
                    baseline_b=b_score,
                    logp_pi=gb.list_log_probs[0],
                    logp_Tpi=gb.list_log_probs[1],
                    logp_Upi=gb.list_log_probs[2],
                    grad_pi=qg[0],
                    grad_Tpi=qg[1],
                    grad_Upi=qg[2],
                    grad_pi2=qg[3],
                    T_is_identity=T_inv.is_identity,
                    U_is_identity=U_inv.is_identity,
                )

                pi_eff_key = slot_outputs["est_pi"]["effective_input_identity_key"]
                Tpi_eff_key = slot_outputs["est_Tpi"]["effective_input_identity_key"]
                Upi_eff_key = slot_outputs["est_Upi"]["effective_input_identity_key"]
                changed_T_render = (Tpi_eff_key != pi_eff_key)
                changed_U_render = (Upi_eff_key != pi_eff_key)
                changed_slots_T = sum(1 for a, b in zip(plan["pi_slate"], plan["T_pi_slate"]) if a != b)
                changed_slots_U = sum(1 for a, b in zip(plan["pi_slate"], plan["U_pi_slate"]) if a != b)
                covered = (
                    bool(plan["U_info"]["matched"])
                    and (not T_inv.is_identity)
                    and (not U_inv.is_identity)
                    and changed_T_render
                    and changed_U_render
                    and (COND_WEIGHT_MIN <= est_P["w_T"] <= COND_WEIGHT_MAX)
                    and (COND_WEIGHT_MIN <= est_P["w_U"] <= COND_WEIGHT_MAX)
                    and (abs(changed_slots_T - changed_slots_U) <= 1)
                )

                # D09: Counterfactual 4-arm cost replay (cold, pre-stored b with seeded b key, no reuse, shared pipeline total)
                from .cost_replay import replay_four_arm_costs

                arm_slates_map = {
                    "T": [plan["pi_slate"], plan["T_pi_slate"]],
                    "U": [plan["pi_slate"], plan["U_pi_slate"]],
                    "I": [plan["pi_slate"], plan["pi2_slate"]],
                    "R": [plan["pi_slate"], plan["pi2_slate"]],
                }
                cost_rep = replay_four_arm_costs(
                    scan_gpu_sec=float(plan["scan_gpu_sec"]),
                    scan_wall_sec=float(plan["scan_wall_sec"]),
                    shared_tail_vjp_gpu_sec=float(plan["shared_tail_vjp_sec"]),
                    shared_tail_vjp_wall_sec=float(plan["shared_tail_vjp_sec"]),
                    per_row_vjp_gpu_sec=plan["per_row_vjp_sec"],
                    per_row_vjp_wall_sec=plan["per_row_vjp_sec"],
                    sampling_wall_sec=float(plan["sampling_wall_sec"]),
                    T_table_wall_sec=float(plan["T_tbl_wall_sec"]),
                    U_table_wall_sec=float(plan["U_tbl_wall_sec"]),
                    scoring_wall_sec_per_slot=0.0,
                    io_wall_sec=0.0,
                    gpu_sync_wall_sec=0.0,
                    arm_slates=arm_slates_map,
                    slot_outputs=slot_outputs,
                )
                arm_gpu_cold = cost_rep["cold_cache_gpu"]
                arm_wall_cold = cost_rep["cold_cache_wall"]
                arm_gpu_pre = cost_rep["prestored_b_gpu"]
                arm_wall_pre = cost_rep["prestored_b_wall"]

                # D10: Single-draw algebraic identity verification fields: w*||H_pi||^2 + (1-w)*||H_Tpi||^2 - ||G_T||^2 == w*(1-w)*||H_pi - H_Tpi||^2
                g0_std = np.asarray(gb.list_grads[0], dtype=np.float64)
                g1_std = np.asarray(gb.list_grads[1], dtype=np.float64)
                H_pi_s = (slot_outputs["est_pi"]["score_all"] - b_score) * g0_std
                H_Tpi_s = (slot_outputs["est_Tpi"]["score_all"] - b_score) * g1_std
                w_T_val = float(est_P["w_T"])
                if T_inv.is_identity:
                    id_lhs = 0.0
                    id_rhs = 0.0
                else:
                    id_lhs = w_T_val * float(np.dot(H_pi_s, H_pi_s)) + (1.0 - w_T_val) * float(np.dot(H_Tpi_s, H_Tpi_s)) - float(est_P["norm2_T"])
                    diff_H = H_pi_s - H_Tpi_s
                    id_rhs = w_T_val * (1.0 - w_T_val) * float(np.dot(diff_H, diff_H))

                orig_s = slot_outputs["full_500k_orig"]
                simp_s = slot_outputs["full_500k_simple_rerank"]
                prb_s = slot_outputs["full_500k_q_probe"]
                opp_comp = bool(plan["probe_meta"].get("has_target", False)) and (not bool(plan["probe_meta"].get("degenerate", True)))

                source_summaries.append(
                    {
                        "canonical_source_key": str(src["canonical_source_key"]),
                        "video_id": vid,
                        "T_non_identity": not T_inv.is_identity,
                        "T_n_edges": T_inv.n_edges,
                        "U_non_identity": not U_inv.is_identity,
                        "U_match_type": plan["U_info"]["match_type"],
                        "prior_matched": bool(plan["U_info"]["matched"]),
                        "covered": covered,
                        "logp_pi": gb.list_log_probs[0],
                        "logp_Tpi": gb.list_log_probs[1],
                        "logp_Upi": gb.list_log_probs[2],
                        "logp_pi2": gb.list_log_probs[3],
                        "w_T": est_P["w_T"],
                        "w_U": est_P["w_U"],
                        "w_T_var": est_P["w_T_var"],
                        "w_U_var": est_P["w_U_var"],
                        "norm2_T": est_P["norm2_T"],
                        "norm2_I": est_P["norm2_I"],
                        "norm2_R": est_P["norm2_R"],
                        "norm2_U": est_P["norm2_U"],
                        "d_I": est_P["d_I"],
                        "d_R": est_P["d_R"],
                        "d_U": est_P["d_U"],
                        "v_T": est_P["v_T"],
                        "v_I": est_P["v_I"],
                        "v_R": est_P["v_R"],
                        "v_U": est_P["v_U"],
                        "delta_diff_T_minus_I": est_P["delta_diff_T_minus_I"],
                        "q_control_internal": {
                            "norm2_T": est_q["norm2_T"],
                            "norm2_I": est_q["norm2_I"],
                            "norm2_R": est_q["norm2_R"],
                            "norm2_U": est_q["norm2_U"],
                            "d_I": est_q["d_I"],
                            "d_R": est_q["d_R"],
                            "d_U": est_q["d_U"],
                        },
                        "arm_cost_gpu_cold": arm_gpu_cold,
                        "arm_cost_wall_cold": arm_wall_cold,
                        "arm_cost_gpu_prestored_b": arm_gpu_pre,
                        "arm_cost_wall_prestored_b": arm_wall_pre,
                        "arm_cost_gpu_no_reuse": cost_rep["no_reuse_gpu"],
                        "arm_cost_wall_no_reuse": cost_rep["no_reuse_wall"],
                        "actual_shared_pipeline_total": cost_rep["actual_shared_pipeline_total"],
                        "cost_identifiable": bool(cost_rep["cost_identifiable"]),
                        "tau": float(tau),
                        "budget_B": int(budget_B),
                        "seed_pi": str(plan["seed_pi"]),
                        "seed_pi2": str(plan["seed_pi2"]),
                        "single_draw_identity_lhs": float(id_lhs),
                        "single_draw_identity_rhs": float(id_rhs),
                        "opportunity_comparable": opp_comp,
                        "probe_meta": plan["probe_meta"],
                        "probe_gain_over_orig": prb_s["score_all"] - orig_s["score_all"],
                        "probe_gain_over_simple": prb_s["score_all"] - simp_s["score_all"],
                        "probe_gain_over_orig_half_a": prb_s["score_half_a"] - orig_s["score_half_a"],
                        "probe_gain_over_orig_half_b": prb_s["score_half_b"] - orig_s["score_half_b"],
                        "probe_gain_over_simple_half_a": prb_s["score_half_a"] - simp_s["score_half_a"],
                        "probe_gain_over_simple_half_b": prb_s["score_half_b"] - simp_s["score_half_b"],
                        "slots": slot_outputs,
                    }
                )

            # Time-slicing release: unload generator before next retrieval batch!
            if hasattr(generation_backend, "release"):
                generation_backend.release()

            # STAGE A GATE: Check full end-to-end first-8 projection (including pending one-time stats/IO reserve!)
            if is_stage_a and n_sources > stage_a_n:
                stage_a_elapsed = max(0.0, guard.elapsed_seconds() - batch_t0)
                n_rem_batches = max(1, int(math.ceil((n_sources - stage_a_n) / max(1, int(batch_size)))))
                pending_oneshot = min(300.0, 5.0 * n_rem_batches + 15.0) if execution_mode == "production_gpu" else 0.0
                guard.check_first8_projection(
                    completed_sources=stage_a_n,
                    total_sources=n_sources,
                    first8_elapsed_seconds=stage_a_elapsed,
                    pending_oneshot_seconds=pending_oneshot,
                )

    except IntegrityViolationError as exc:
        integrity_errors.append(str(exc))
    except ResourceLimitExceededError as exc:
        engineering_errors.append(str(exc))
    except Exception as exc:
        engineering_errors.append(f"ENGINEERING_STOP: unexpected execution error: {exc}")

    decision = evaluate_pilot_decision(
        source_summaries,
        integrity_errors=integrity_errors,
        engineering_errors=engineering_errors,
        n_bootstrap=n_bootstrap,
        min_comparable_sources=min_comparable_sources,
        min_opportunity_sources=min_opportunity_sources,
        expected_n_sources=n_sources,
    )
    verdict_out = decision["verdict"]
    if execution_mode != "production_gpu" and verdict_out == VERDICT_PILOT_PASS:
        verdict_out = "LOCAL_TEST_ONLY_NOT_SERVER_PILOT_PASS"

    report = {
        "schema_version": "uarcap_v42_frozen_pilot_result_v2",
        "generated_at_utc": utc_now_iso(),
        "execution_mode": execution_mode,
        "verdict": verdict_out,
        "raw_decision_verdict": decision["verdict"],
        "reasons": decision["reasons"],
        "tau": float(tau),
        "budget_B": int(budget_B),
        "resource_accounting": guard.to_dict(),
        "decision": decision,
        "n_source_records": len(source_summaries),
    }
    atomic_write_json(out_path / "PILOT_DECISION_SUMMARY.json", report)
    atomic_write_json(out_path / "PILOT_PER_SOURCE_LEDGER.json", {"sources": source_summaries})
    atomic_write_json(
        out_path / "PILOT_RESOURCE_LEDGER.json",
        {
            "schema_version": "uarcap_v42_pilot_resource_ledger_v1",
            "generated_at_utc": utc_now_iso(),
            "execution_mode": execution_mode,
            "resource_accounting": guard.to_dict(),
            "continuous_ledger": guard.budget_ledger.snapshot() if guard.budget_ledger is not None else None,
            "verdict": verdict_out,
            "reasons": decision["reasons"],
        },
    )
    return report
