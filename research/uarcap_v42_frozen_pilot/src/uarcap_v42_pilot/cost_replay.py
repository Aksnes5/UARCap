"""D09 Counterfactual 4-Arm Cost Replay & Continuous Resource Accounting.

Strictly implements `DEVELOPMENT_TASKS.json` D09 & `METHOD_DEVELOPMENT_SPEC_ZH.md` D09:
- Separates per-source operator timings cleanly across GPU seconds vs wall seconds:
  `scan`, `shared_tail_vjp`, `per_row_vjp` (keyed by corpus row index so each arm pays ONLY
  the union of rows in its own 2 lists, NEVER the 4-list combined wall time!), `sampling`,
  `T_table`, `U_table`, `scoring`, `decode`, `gpu_sync`, `io`, and `peak_memory_gib`.
- Replays 4 distinct accounting views per source:
  1. `cold_cache`: T/U/I bear `b` + their 2 lists (deduplicated by effective input identity key);
     `R` does NOT bear `b`! T pays `T_table`, U pays `U_table`, I/R pay 0 table cost.
  2. `prestored_b`: seeds `seen_eff = {b_effective_key}` BEFORE pricing T/U/I lists so any list
     collapsing to `b`'s exact effective input identity reuses `b` for free; `R` does NOT assume `b`!
  3. `no_reuse`: every slot bears full decode cost with zero key reuse.
  4. `actual_shared_pipeline_total`: closes the actual shared execution total.
- If per-arm GPU/wall/VJP breakdown is missing or ambiguous, marks `cost_identifiable = False`
  so downstream verdict emits `UNIDENTIFIED` instead of falsely claiming a cost win!
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def replay_four_arm_costs(
    *,
    scan_gpu_sec: float | None,
    scan_wall_sec: float | None,
    shared_tail_vjp_gpu_sec: float | None,
    shared_tail_vjp_wall_sec: float | None,
    per_row_vjp_gpu_sec: Mapping[int, float] | None,
    per_row_vjp_wall_sec: Mapping[int, float] | None,
    sampling_wall_sec: float,
    T_table_wall_sec: float,
    U_table_wall_sec: float,
    scoring_wall_sec_per_slot: float,
    io_wall_sec: float,
    gpu_sync_wall_sec: float,
    arm_slates: Mapping[str, Sequence[tuple[int, ...]]],
    slot_outputs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Counterfactually replay exact cold-cache, pre-stored-b, no-reuse & actual shared pipeline costs."""
    # Check identifiability: must have real non-None GPU & wall timings for scan, shared tail, and per-row VJP!
    required_scalars = (scan_gpu_sec, scan_wall_sec, shared_tail_vjp_gpu_sec, shared_tail_vjp_wall_sec)
    if any(x is None for x in required_scalars) or per_row_vjp_gpu_sec is None or per_row_vjp_wall_sec is None:
        return {
            "cost_identifiable": False,
            "reason": "AMBIGUOUS_OR_MISSING_PER_OPERATOR_GPU_OR_VJP_TIMINGS",
            "cold_cache_gpu": None,
            "cold_cache_wall": None,
            "prestored_b_gpu": None,
            "prestored_b_wall": None,
            "no_reuse_gpu": None,
            "no_reuse_wall": None,
            "actual_shared_pipeline_total": None,
        }

    # Verify every row appearing in any arm's slates has a recorded per-row VJP timing
    all_rows_needed: set[int] = set()
    for arm in ("T", "U", "I", "R"):
        for sl in arm_slates.get(arm, ()):
            for r in sl:
                all_rows_needed.add(int(r))
    missing_vjp_rows = [r for r in sorted(all_rows_needed) if (r not in per_row_vjp_gpu_sec or r not in per_row_vjp_wall_sec)]
    if missing_vjp_rows:
        return {
            "cost_identifiable": False,
            "reason": f"MISSING_PER_ROW_VJP_TIMINGS:{missing_vjp_rows[:8]}",
            "cold_cache_gpu": None,
            "cold_cache_wall": None,
            "prestored_b_gpu": None,
            "prestored_b_wall": None,
            "no_reuse_gpu": None,
            "no_reuse_wall": None,
            "actual_shared_pipeline_total": None,
        }

    arm_slots_cold = {
        "T": ["full_500k_orig", "est_pi", "est_Tpi"],
        "U": ["full_500k_orig", "est_pi", "est_Upi"],
        "I": ["full_500k_orig", "est_pi", "est_pi2"],
        "R": ["est_pi", "est_pi2"],  # R does NOT bear baseline b!
    }
    arm_slots_pre = {
        "T": ["est_pi", "est_Tpi"],
        "U": ["est_pi", "est_Upi"],
        "I": ["est_pi", "est_pi2"],
        "R": ["est_pi", "est_pi2"],
    }
    arm_table_wall = {
        "T": float(T_table_wall_sec),
        "U": float(U_table_wall_sec),
        "I": 0.0,
        "R": 0.0,
    }
    b_eff_key = str(slot_outputs["full_500k_orig"]["effective_input_identity_key"])

    def _decode_and_score_cost(slot_keys: Sequence[str], metric: str, *, seed_keys: set[str] | None, reuse: bool) -> tuple[float, int]:
        seen = set(seed_keys or ())
        total = 0.0
        n_dec = 0
        for sk in slot_keys:
            so = slot_outputs[sk]
            ek = str(so["effective_input_identity_key"])
            if (not reuse) or (ek not in seen):
                seen.add(ek)
                total += float(so[metric])
                n_dec += 1
        return total, n_dec

    cold_gpu: dict[str, float] = {}
    cold_wall: dict[str, float] = {}
    pre_gpu: dict[str, float] = {}
    pre_wall: dict[str, float] = {}
    noreuse_gpu: dict[str, float] = {}
    noreuse_wall: dict[str, float] = {}

    for arm in ("T", "U", "I", "R"):
        arm_rows = sorted({int(r) for sl in arm_slates[arm] for r in sl})
        vjp_gpu_arm = float(shared_tail_vjp_gpu_sec) + sum(float(per_row_vjp_gpu_sec[r]) for r in arm_rows)
        vjp_wall_arm = float(shared_tail_vjp_wall_sec) + sum(float(per_row_vjp_wall_sec[r]) for r in arm_rows)
        base_gpu = float(scan_gpu_sec) + vjp_gpu_arm
        base_wall = float(scan_wall_sec) + vjp_wall_arm + float(sampling_wall_sec) + arm_table_wall[arm] + float(gpu_sync_wall_sec) + float(io_wall_sec)

        # 1. Cold cache
        dc_g, n_g = _decode_and_score_cost(arm_slots_cold[arm], "first_decode_gpu_sec", seed_keys=None, reuse=True)
        dc_w, n_w = _decode_and_score_cost(arm_slots_cold[arm], "first_decode_wall_sec", seed_keys=None, reuse=True)
        cold_gpu[arm] = base_gpu + dc_g
        cold_wall[arm] = base_wall + dc_w + float(scoring_wall_sec_per_slot) * len(arm_slots_cold[arm])

        # 2. Pre-stored b (ONLY T/U/I pre-seed `b_eff_key` so slots collapsing to b's key pay 0 decode!)
        pre_seed = {b_eff_key} if arm in {"T", "U", "I"} else set()
        dp_g, _ = _decode_and_score_cost(arm_slots_pre[arm], "first_decode_gpu_sec", seed_keys=pre_seed, reuse=True)
        dp_w, _ = _decode_and_score_cost(arm_slots_pre[arm], "first_decode_wall_sec", seed_keys=pre_seed, reuse=True)
        pre_gpu[arm] = base_gpu + dp_g
        pre_wall[arm] = base_wall + dp_w + float(scoring_wall_sec_per_slot) * len(arm_slots_pre[arm])

        # 3. No reuse (every slot in cold arm pays full decode)
        dn_g, _ = _decode_and_score_cost(arm_slots_cold[arm], "first_decode_gpu_sec", seed_keys=None, reuse=False)
        dn_w, _ = _decode_and_score_cost(arm_slots_cold[arm], "first_decode_wall_sec", seed_keys=None, reuse=False)
        noreuse_gpu[arm] = base_gpu + dn_g
        noreuse_wall[arm] = base_wall + dn_w + float(scoring_wall_sec_per_slot) * len(arm_slots_cold[arm])

    # 4. Actual shared pipeline total (all unique rows in 4 lists + all unique effective keys across all estimator slots)
    all_rows_sorted = sorted(all_rows_needed)
    shared_vjp_gpu = float(shared_tail_vjp_gpu_sec) + sum(float(per_row_vjp_gpu_sec[r]) for r in all_rows_sorted)
    shared_vjp_wall = float(shared_tail_vjp_wall_sec) + sum(float(per_row_vjp_wall_sec[r]) for r in all_rows_sorted)
    shared_slots = ["full_500k_orig", "est_pi", "est_Tpi", "est_Upi", "est_pi2"]
    sh_dec_g, sh_n_unique = _decode_and_score_cost(shared_slots, "first_decode_gpu_sec", seed_keys=None, reuse=True)
    sh_dec_w, _ = _decode_and_score_cost(shared_slots, "first_decode_wall_sec", seed_keys=None, reuse=True)
    actual_shared = {
        "n_unique_rows_vjp": len(all_rows_sorted),
        "n_unique_effective_decodes": sh_n_unique,
        "total_gpu_sec": float(scan_gpu_sec) + shared_vjp_gpu + sh_dec_g,
        "total_wall_sec": (
            float(scan_wall_sec)
            + shared_vjp_wall
            + float(sampling_wall_sec)
            + float(T_table_wall_sec)
            + float(U_table_wall_sec)
            + sh_dec_w
            + float(scoring_wall_sec_per_slot) * len(shared_slots)
            + float(gpu_sync_wall_sec)
            + float(io_wall_sec)
        ),
    }

    return {
        "cost_identifiable": True,
        "reason": None,
        "cold_cache_gpu": cold_gpu,
        "cold_cache_wall": cold_wall,
        "prestored_b_gpu": pre_gpu,
        "prestored_b_wall": pre_wall,
        "no_reuse_gpu": noreuse_gpu,
        "no_reuse_wall": noreuse_wall,
        "actual_shared_pipeline_total": actual_shared,
    }
