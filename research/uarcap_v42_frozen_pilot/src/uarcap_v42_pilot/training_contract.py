"""D11 Non-Executable CPU Fake-Data Limited-Training Contract (D12 Explicitly DEFERRED).

Strictly implements `DEVELOPMENT_TASKS.json` D11 & `METHOD_DEVELOPMENT_SPEC_ZH.md` Section 3:
- `TRAINING_EXECUTION_ENABLED = False`: NEVER runs GPU training, NEVER reads real training sources!
- Pure CPU contract & fake-data fixture verifier covering:
  * Arm selector: chooses `best(I, R)` by smaller 2nd moment (exact tie -> `I`), yielding up to 4 arms:
    `["P+T", "P+U", "P+I" | "P+R", "q+T"]`.
  * Strict source mutual-exclusivity & deterministic `SHA256('42-train-lock|'+source_key)` selection
    for `32` new train sources + `16` independent monitor sources (disjoint from pilot, calibration,
    eval, and donor components!).
  * Frozen 8-step batch-4 schedule (`seed=421220`, `lr=1e-4`, reward scaled `/ 100.0`, dual multiplier
    `lambda <- max(0, lambda + 0.01 * (J_S0 - J_S))`, `lambda_0 = 0`, checkpoint audit at steps `4` & `8`,
    rollback to original weights if ANY small-corpus point diff `< 0` or NaN/Inf, mandatory cache flush
    across weight updates!).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from .atomic_io import sha256_json
from .protocol import SEED_FACTOR_INIT, VERDICT_PILOT_PASS

TRAINING_EXECUTION_ENABLED: bool = False  # Hardcoded lock until D12 separate authorization!
TRAIN_LOCK_PREFIX = "42-train-lock"
LIMITED_TRAIN_SOURCES = 32
LIMITED_MONITOR_SOURCES = 16
LIMITED_TRAIN_STEPS = 8
LIMITED_BATCH_SIZE = 4
LIMITED_LR = 1e-4
LIMITED_LAMBDA_LR = 0.01
LIMITED_REWARD_SCALE = 100.0
CHECKPOINT_STEPS = (4, 8)


def select_training_arms_from_pilot_result(pilot_decision: Mapping[str, Any]) -> dict[str, Any]:
    """Select the up-to-4 frozen arms from a pilot decision summary (`P+T`, `P+U`, `P+best(I,R)`, `q+T`).

    Tie-break between `I` and `R`: exact tie (or `<=`) selects `I` per `METHOD_DEVELOPMENT_SPEC_ZH.md` Section 3.
    """
    if pilot_decision.get("verdict") != VERDICT_PILOT_PASS:
        raise RuntimeError(
            f"TRAINING_CONTRACT_BLOCKED: pilot verdict is {pilot_decision.get('verdict')!r}, not PILOT_PASS."
        )
    mean_n2 = pilot_decision.get("mechanism", {}).get("mean_norm2", {})
    if "I" not in mean_n2 or "R" not in mean_n2:
        raise ValueError("Missing I/R second moments in pilot decision mechanism block")
    n2_i = float(mean_n2["I"])
    n2_r = float(mean_n2["R"])
    best_ir = "I" if n2_i <= n2_r else "R"  # Tie -> I!
    arms = ["P+T", "P+U", f"P+{best_ir}", "q+T"]
    return {
        "best_ir_control": best_ir,
        "norm2_I": n2_i,
        "norm2_R": n2_r,
        "selected_arms": arms,
        "seed": SEED_FACTOR_INIT,
    }


def _train_lock_hash(canonical_source_key: str) -> str:
    return hashlib.sha256(f"{TRAIN_LOCK_PREFIX}|{canonical_source_key}".encode("utf-8")).hexdigest()


def build_limited_training_source_plan_dryrun(
    *,
    candidate_clean_sources: Sequence[str],
    pilot_sources: Sequence[str],
    calibration_sources: Sequence[str],
    eval_sources: Sequence[str],
    donor_component_sources: Sequence[str],
    n_train: int = LIMITED_TRAIN_SOURCES,
    n_monitor: int = LIMITED_MONITOR_SOURCES,
) -> dict[str, Any]:
    """Pure contract check for mutually exclusive 32 train + 16 monitor source selection (fake data only!)."""
    forbidden = set(pilot_sources) | set(calibration_sources) | set(eval_sources) | set(donor_component_sources)
    leaked = sorted(set(candidate_clean_sources) & forbidden)
    if leaked:
        raise RuntimeError(f"TRAINING_SOURCE_LEAKAGE_DETECTED: {leaked[:5]}")

    ordered = sorted(set(candidate_clean_sources), key=lambda s: (_train_lock_hash(s), s))
    if len(ordered) < int(n_train) + int(n_monitor):
        raise ValueError(f"Insufficient disjoint sources: have {len(ordered)}, need {int(n_train) + int(n_monitor)}")

    train_sel = ordered[: int(n_train)]
    mon_sel = ordered[int(n_train) : int(n_train) + int(n_monitor)]
    assert not (set(train_sel) & set(mon_sel))
    assert not (set(train_sel) & forbidden)
    assert not (set(mon_sel) & forbidden)
    return {
        "schema_version": "uarcap_v42_d11_training_plan_contract_v1",
        "executable": False,
        "train_sources": train_sel,
        "monitor_sources": mon_sel,
        "n_batches": int(n_train) // LIMITED_BATCH_SIZE,
        "steps_per_arm": LIMITED_TRAIN_STEPS,
        "batch_size": LIMITED_BATCH_SIZE,
        "checkpoint_steps": list(CHECKPOINT_STEPS),
        "plan_sha256": sha256_json({"train": train_sel, "monitor": mon_sel}),
    }


@dataclass
class DualMultiplierState:
    step: int = 0
    lam: float = 0.0
    weight_version: int = 0
    cache_generation_token: str = "init_v0"
    rolled_back: bool = False
    rollback_reason: str | None = None


def simulate_dual_step_and_checkpoint_contract(
    state: DualMultiplierState,
    *,
    j_s0: float,
    j_s_cur: float,
    small_hard_diff: float,
    small_stoch_diff: float,
    grad_finite: bool = True,
) -> dict[str, Any]:
    """Simulate one projected dual-multiplier update + 4/8 checkpoint guard + mandatory cache flush (CPU fake data!)."""
    if state.step >= LIMITED_TRAIN_STEPS:
        raise ValueError(f"STEP_LIMIT_EXCEEDED: cannot step past {LIMITED_TRAIN_STEPS}")
    if not grad_finite:
        state.rolled_back = True
        state.rollback_reason = "NON_FINITE_GRADIENT_STOP"
        return {"action": "STOP_AND_ROLLBACK_ORIGINAL", "state": asdict(state)}

    next_step = state.step + 1
    new_lam = max(0.0, float(state.lam) + LIMITED_LAMBDA_LR * (float(j_s0) - float(j_s_cur)))
    # Weight updated -> cache MUST be invalidated (new cache_generation_token)!
    state.step = next_step
    state.lam = new_lam
    state.weight_version += 1
    state.cache_generation_token = f"weight_v{state.weight_version}_step_{next_step}"

    action = "CONTINUE"
    if next_step in CHECKPOINT_STEPS:
        if float(small_hard_diff) < 0.0 or float(small_stoch_diff) < 0.0:
            state.rolled_back = True
            state.rollback_reason = f"SMALL_CORPUS_DEGRADATION_AT_STEP_{next_step}:hard={small_hard_diff},stoch={small_stoch_diff}"
            action = "ROLLBACK_TO_ORIGINAL_AT_CHECKPOINT"
        else:
            action = "CHECKPOINT_ACCEPTED"

    return {
        "action": action,
        "cache_flushed": True,
        "state": asdict(state),
    }


def attempt_execute_limited_training(*_args: Any, **_kwargs: Any) -> None:
    """Explicit fail-closed guard: D12 real training execution is DEFERRED and UNAUTHORIZED."""
    raise RuntimeError(
        "TRAINING_NOT_AUTHORIZED_D12_DEFERRED: `TRAINING_EXECUTION_ENABLED=False`. "
        "D11 is a non-executable CPU fake-data contract only; D12 requires PILOT_PASS and separate approval."
    )
