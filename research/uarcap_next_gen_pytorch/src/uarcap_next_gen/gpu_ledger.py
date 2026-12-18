"""Independent Per-Gate GPU Authorization, Persistent Multi-Process Budget Ledger, and Cost Accounting.

Safety & Accounting Guarantees (Requirement 6 + Separated LLM vs Retriever Backward Accounting):
  1. Independent per-gate JSON authorization file (`--auth-token-file`):
     Every GPU command MUST present an explicit authorization JSON matching `authorized_gate`,
     `approved: true`, and explicit resource ceilings:
       - `max_wall_seconds`
       - `max_beam5_decodes`
       - `max_u_idf_passes`
       - `max_llm_backward_steps` (legacy alias `max_backward_steps`; strictly `0` whenever frozen 7B LLM backward is forbidden!)
       - `max_retriever_backward_steps` (strictly independent auditable cap for lightweight retriever/query-adapter backward; default `0` fail-closed!)
       - `max_vram_gib <= 42.0`
  2. Persistent atomic budget ledger (`PersistentGPUBudgetLedger`):
     - Never resets elapsed wall clock or operation counts across crash-resumes / CLI restarts.
     - Never conflates frozen 7B LLM backward with lightweight retriever/adapter backward.
     - Reserves physical operations AND checks live VRAM ceiling BEFORE invoking GPU compute,
       re-checks VRAM ceiling AFTER completion, and atomically flushes ledger state on any
       exception / OOM / `BUDGET_STOP`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from .protocol_lock import atomic_write_json, read_json, sha256_file, utc_now_iso

MAX_ALLOWED_A6000_VRAM_GIB = 42.0


def create_gate_authorization_payload(
    *,
    authorized_gate: str,
    max_wall_seconds: float,
    max_beam5_decodes: int,
    max_u_idf_passes: int,
    max_backward_steps: int = 0,
    max_llm_backward_steps: int | None = None,
    max_retriever_backward_steps: int = 0,
    max_vram_gib: float = 42.0,
    issued_by: str = "operator",
    notes: str = "",
) -> dict[str, Any]:
    if float(max_vram_gib) > MAX_ALLOWED_A6000_VRAM_GIB:
        raise ValueError(f"max_vram_gib={max_vram_gib} exceeds hard A6000 safety cap {MAX_ALLOWED_A6000_VRAM_GIB}")
    llm_cap = int(max_llm_backward_steps) if max_llm_backward_steps is not None else int(max_backward_steps)
    if max_llm_backward_steps is not None and int(max_llm_backward_steps) != int(max_backward_steps) and int(max_backward_steps) != 0:
        raise ValueError(
            f"Conflicting LLM backward caps: max_backward_steps={max_backward_steps} vs max_llm_backward_steps={max_llm_backward_steps}"
        )
    ret_cap = int(max_retriever_backward_steps)
    if llm_cap < 0 or ret_cap < 0:
        raise ValueError(f"Backward step caps must be >= 0 (got llm={llm_cap}, retriever={ret_cap})")
    return {
        "schema_version": "uarcap_next_gen_gpu_auth_v1",
        "approved": True,
        "authorized_gate": str(authorized_gate),
        "issued_by": str(issued_by),
        "issued_utc": utc_now_iso(),
        "limits": {
            "max_wall_seconds": float(max_wall_seconds),
            "max_beam5_decodes": int(max_beam5_decodes),
            "max_u_idf_passes": int(max_u_idf_passes),
            "max_backward_steps": llm_cap,
            "max_llm_backward_steps": llm_cap,
            "max_retriever_backward_steps": ret_cap,
            "max_vram_gib": float(max_vram_gib),
        },
        "notes": str(notes),
    }


def load_and_verify_gpu_authorization(
    auth_file: str | Path,
    *,
    expected_gate: str,
) -> dict[str, Any]:
    """Verify independent per-gate authorization JSON before acquiring GPU or launching compute."""
    p = Path(auth_file)
    if not p.exists() or not p.is_file():
        raise RuntimeError(
            f"GPU_AUTH_MISSING: independent authorization file not found at {p} for gate={expected_gate!r}."
        )
    data = read_json(p)
    if data.get("schema_version") != "uarcap_next_gen_gpu_auth_v1":
        raise RuntimeError(f"GPU_AUTH_INVALID_SCHEMA: {data.get('schema_version')!r}")
    if data.get("approved") is not True:
        raise RuntimeError(f"GPU_AUTH_NOT_APPROVED: approved={data.get('approved')!r} in {p}")
    if str(data.get("authorized_gate")) != str(expected_gate):
        raise RuntimeError(
            f"GPU_AUTH_GATE_MISMATCH: auth file authorizes {data.get('authorized_gate')!r}, "
            f"not requested gate {expected_gate!r}."
        )
    limits = data.get("limits")
    if not isinstance(limits, Mapping):
        raise RuntimeError(f"GPU_AUTH_INVALID_LIMITS: missing limits dict in {p}")
    for key in ("max_wall_seconds", "max_beam5_decodes", "max_u_idf_passes", "max_vram_gib"):
        if key not in limits:
            raise RuntimeError(f"GPU_AUTH_INVALID_LIMITS: missing {key!r} in {p}")
    if "max_backward_steps" not in limits and "max_llm_backward_steps" not in limits:
        raise RuntimeError(f"GPU_AUTH_INVALID_LIMITS: missing 'max_backward_steps'/'max_llm_backward_steps' in {p}")
    if "max_backward_steps" in limits and "max_llm_backward_steps" in limits:
        if int(limits["max_backward_steps"]) != int(limits["max_llm_backward_steps"]):
            raise RuntimeError(
                f"GPU_AUTH_CONFLICTING_LLM_BACKWARD_LIMITS: max_backward_steps={limits['max_backward_steps']} "
                f"!= max_llm_backward_steps={limits['max_llm_backward_steps']} in {p}"
            )
    if float(limits["max_vram_gib"]) > MAX_ALLOWED_A6000_VRAM_GIB:
        raise RuntimeError(
            f"GPU_AUTH_VRAM_EXCEEDS_HARD_CAP: {limits['max_vram_gib']} > {MAX_ALLOWED_A6000_VRAM_GIB} GiB"
        )
    llm_cap = int(limits.get("max_llm_backward_steps", limits.get("max_backward_steps", 0)))
    # Fail closed to 0 if an older authorization file omits max_retriever_backward_steps!
    ret_cap = int(limits.get("max_retriever_backward_steps", 0))
    if llm_cap < 0 or ret_cap < 0:
        raise RuntimeError(f"GPU_AUTH_NEGATIVE_BACKWARD_LIMIT: llm={llm_cap}, retriever={ret_cap} in {p}")
    norm_limits = dict(limits)
    norm_limits["max_backward_steps"] = llm_cap
    norm_limits["max_llm_backward_steps"] = llm_cap
    norm_limits["max_retriever_backward_steps"] = ret_cap
    return {
        **data,
        "limits": norm_limits,
        "auth_file_path": str(p),
        "auth_file_sha256": sha256_file(p),
    }


def compute_dir_disk_bytes(path: str | Path) -> int:
    root = Path(path)
    if not root.exists():
        return 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            try:
                total += (Path(dirpath) / fn).stat().st_size
            except OSError:
                pass
    return int(total)


class PersistentGPUBudgetLedger:
    """Crash-resumable, disk-backed GPU budget & full cost ledger (never resets on restart).

    Strictly separates:
      - Frozen 7B LLM backward (`physical_llm_backward_steps` / legacy alias `physical_backward_steps`,
        cap `max_llm_backward_steps` / `max_backward_steps`, timing `cumulative_llm_backward_gpu_sec`)
      - Lightweight retriever/query-adapter backward (`physical_retriever_backward_steps`,
        cap `max_retriever_backward_steps`, timing `cumulative_retriever_backward_gpu_sec`)
    """

    def __init__(
        self,
        ledger_path: str | Path,
        *,
        gate_name: str,
        max_wall_seconds: float,
        max_beam5_decodes: int,
        max_u_idf_passes: int,
        max_backward_steps: int = 0,
        max_llm_backward_steps: int | None = None,
        max_retriever_backward_steps: int = 0,
        max_vram_gib: float = 42.0,
        auth_sha256: str | None = None,
        wall_clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.wall_clock_fn = wall_clock_fn
        llm_cap = int(max_llm_backward_steps) if max_llm_backward_steps is not None else int(max_backward_steps)
        if max_llm_backward_steps is not None and int(max_llm_backward_steps) != int(max_backward_steps) and int(max_backward_steps) != 0:
            raise ValueError(
                f"Conflicting LLM backward caps: max_backward_steps={max_backward_steps} vs max_llm_backward_steps={max_llm_backward_steps}"
            )
        self._state = self._load_or_init(
            gate_name=gate_name,
            max_wall_seconds=max_wall_seconds,
            max_beam5_decodes=max_beam5_decodes,
            max_u_idf_passes=max_u_idf_passes,
            max_llm_backward_steps=llm_cap,
            max_retriever_backward_steps=int(max_retriever_backward_steps),
            max_vram_gib=max_vram_gib,
            auth_sha256=auth_sha256,
        )

    def _load_or_init(
        self,
        *,
        gate_name: str,
        max_wall_seconds: float,
        max_beam5_decodes: int,
        max_u_idf_passes: int,
        max_llm_backward_steps: int,
        max_retriever_backward_steps: int,
        max_vram_gib: float,
        auth_sha256: str | None,
    ) -> dict[str, Any]:
        if self.ledger_path.exists():
            data = read_json(self.ledger_path)
            if data.get("gate_name") != str(gate_name):
                raise RuntimeError(
                    f"BUDGET_LEDGER_GATE_MISMATCH: ledger is for {data.get('gate_name')!r}, not {gate_name!r}"
                )
            # Upgrade legacy v1 fields in place WITHOUT resetting any counters or clock!
            lim = data.setdefault("limits", {})
            llm_cap_persisted = int(lim.get("max_llm_backward_steps", lim.get("max_backward_steps", max_llm_backward_steps)))
            lim["max_backward_steps"] = llm_cap_persisted
            lim["max_llm_backward_steps"] = llm_cap_persisted
            lim.setdefault("max_retriever_backward_steps", int(max_retriever_backward_steps))

            cnt = data.setdefault("counts", {})
            llm_cnt = int(cnt.get("physical_llm_backward_steps", cnt.get("physical_backward_steps", 0)))
            cnt["physical_backward_steps"] = llm_cnt
            cnt["physical_llm_backward_steps"] = llm_cnt
            cnt.setdefault("physical_retriever_backward_steps", 0)
            cnt.setdefault("retriever_backward_failures", 0)
            cnt.setdefault("llm_backward_failures", 0)

            tm = data.setdefault("timings_sec", {})
            llm_sec = float(tm.get("cumulative_llm_backward_gpu_sec", tm.get("cumulative_backward_gpu_sec", 0.0)))
            tm["cumulative_backward_gpu_sec"] = llm_sec
            tm["cumulative_llm_backward_gpu_sec"] = llm_sec
            tm.setdefault("cumulative_retriever_backward_gpu_sec", 0.0)

            data.setdefault("retriever_backward_by_arm", {})
            data["resume_count"] = int(data.get("resume_count", 0)) + 1
            data["last_resumed_utc"] = utc_now_iso()
            atomic_write_json(self.ledger_path, data)
            return data

        now = float(self.wall_clock_fn())
        state: dict[str, Any] = {
            "schema_version": "uarcap_next_gen_gpu_budget_ledger_v2",
            "gate_name": str(gate_name),
            "auth_file_sha256": auth_sha256,
            "clock_started_utc": utc_now_iso(),
            "clock_started_epoch": now,
            "resume_count": 0,
            "limits": {
                "max_wall_seconds": float(max_wall_seconds),
                "max_beam5_decodes": int(max_beam5_decodes),
                "max_u_idf_passes": int(max_u_idf_passes),
                "max_backward_steps": int(max_llm_backward_steps),
                "max_llm_backward_steps": int(max_llm_backward_steps),
                "max_retriever_backward_steps": int(max_retriever_backward_steps),
                "max_vram_gib": float(max_vram_gib),
            },
            "counts": {
                "physical_beam5_decodes": 0,
                "cached_beam5_hits": 0,
                "physical_u_idf_passes": 0,
                "cached_u_idf_hits": 0,
                "physical_backward_steps": 0,
                "physical_llm_backward_steps": 0,
                "llm_backward_failures": 0,
                "physical_retriever_backward_steps": 0,
                "retriever_backward_failures": 0,
                "xclip_full_scans": 0,
                "xclip_stage1_queries": 0,
            },
            "retriever_backward_by_arm": {},
            "timings_sec": {
                "cumulative_beam5_gpu_sec": 0.0,
                "cumulative_u_idf_gpu_sec": 0.0,
                "cumulative_backward_gpu_sec": 0.0,
                "cumulative_llm_backward_gpu_sec": 0.0,
                "cumulative_retriever_backward_gpu_sec": 0.0,
                "cumulative_xclip_gpu_sec": 0.0,
                "elapsed_wall_sec": 0.0,
            },
            "peak_cuda_vram_gib": 0.0,
            "output_disk_bytes": 0,
            "events": [],
        }
        atomic_write_json(self.ledger_path, state)
        return state

    @classmethod
    def from_authorization(
        cls,
        ledger_path: str | Path,
        auth_record: Mapping[str, Any],
        *,
        wall_clock_fn: Callable[[], float] = time.time,
    ) -> "PersistentGPUBudgetLedger":
        lim = auth_record["limits"]
        llm_cap = int(lim.get("max_llm_backward_steps", lim.get("max_backward_steps", 0)))
        ret_cap = int(lim.get("max_retriever_backward_steps", 0))
        return cls(
            ledger_path,
            gate_name=str(auth_record["authorized_gate"]),
            max_wall_seconds=float(lim["max_wall_seconds"]),
            max_beam5_decodes=int(lim["max_beam5_decodes"]),
            max_u_idf_passes=int(lim["max_u_idf_passes"]),
            max_backward_steps=llm_cap,
            max_llm_backward_steps=llm_cap,
            max_retriever_backward_steps=ret_cap,
            max_vram_gib=float(lim["max_vram_gib"]),
            auth_sha256=auth_record.get("auth_file_sha256"),
            wall_clock_fn=wall_clock_fn,
        )

    def elapsed_wall_seconds(self) -> float:
        return max(0.0, float(self.wall_clock_fn()) - float(self._state["clock_started_epoch"]))

    def save(self, *, output_dir_for_disk_audit: str | Path | None = None) -> None:
        self._state["timings_sec"]["elapsed_wall_sec"] = round(self.elapsed_wall_seconds(), 4)
        self._state["updated_utc"] = utc_now_iso()
        if output_dir_for_disk_audit is not None:
            self._state["output_disk_bytes"] = compute_dir_disk_bytes(output_dir_for_disk_audit)
        atomic_write_json(self.ledger_path, self._state)

    def check_limits(self, stage: str = "step", *, current_vram_gib: float = 0.0) -> None:
        lim = self._state["limits"]
        if float(current_vram_gib) > 0.0:
            self._state["peak_cuda_vram_gib"] = max(float(self._state["peak_cuda_vram_gib"]), float(current_vram_gib))
        el = self.elapsed_wall_seconds()
        if el > float(lim["max_wall_seconds"]):
            self.save()
            raise RuntimeError(
                f"BUDGET_STOP ({stage}): elapsed wall {el:.2f}s > limit {lim['max_wall_seconds']}s"
            )
        if float(self._state["peak_cuda_vram_gib"]) > float(lim["max_vram_gib"]):
            self.save()
            raise RuntimeError(
                f"BUDGET_STOP ({stage}): peak VRAM {self._state['peak_cuda_vram_gib']:.2f}GiB > limit {lim['max_vram_gib']}GiB"
            )

    def reserve_beam5_decode(self) -> int:
        self.check_limits("before_beam5")
        nxt = int(self._state["counts"]["physical_beam5_decodes"]) + 1
        cap = int(self._state["limits"]["max_beam5_decodes"])
        if nxt > cap:
            self.save()
            raise RuntimeError(f"BUDGET_STOP: physical_beam5_decodes would reach {nxt} > cap {cap}")
        self._state["counts"]["physical_beam5_decodes"] = nxt
        self.save()
        return nxt

    def record_beam5_completion(self, gpu_sec: float, peak_vram_gib: float = 0.0) -> None:
        self._state["timings_sec"]["cumulative_beam5_gpu_sec"] = round(
            float(self._state["timings_sec"]["cumulative_beam5_gpu_sec"]) + float(gpu_sec), 5
        )
        self._state["peak_cuda_vram_gib"] = max(float(self._state["peak_cuda_vram_gib"]), float(peak_vram_gib))
        self.save()

    def record_beam5_cache_hit(self) -> None:
        self._state["counts"]["cached_beam5_hits"] = int(self._state["counts"]["cached_beam5_hits"]) + 1

    def reserve_u_idf_pass(self) -> int:
        self.check_limits("before_u_idf")
        nxt = int(self._state["counts"]["physical_u_idf_passes"]) + 1
        cap = int(self._state["limits"]["max_u_idf_passes"])
        if nxt > cap:
            self.save()
            raise RuntimeError(f"BUDGET_STOP: physical_u_idf_passes would reach {nxt} > cap {cap}")
        self._state["counts"]["physical_u_idf_passes"] = nxt
        return nxt

    def record_u_idf_completion(self, gpu_sec: float, peak_vram_gib: float = 0.0) -> None:
        self._state["timings_sec"]["cumulative_u_idf_gpu_sec"] = round(
            float(self._state["timings_sec"]["cumulative_u_idf_gpu_sec"]) + float(gpu_sec), 5
        )
        self._state["peak_cuda_vram_gib"] = max(float(self._state["peak_cuda_vram_gib"]), float(peak_vram_gib))

    def record_u_idf_cache_hit(self) -> None:
        self._state["counts"]["cached_u_idf_hits"] = int(self._state["counts"]["cached_u_idf_hits"]) + 1

    # ------------------------------------------------------------------
    # Frozen 7B LLM Backward Accounting (STRICTLY SEPARATED from retriever!)
    # ------------------------------------------------------------------

    def reserve_llm_backward_step(self, *, current_vram_gib: float = 0.0) -> int:
        self.check_limits("before_llm_backward", current_vram_gib=current_vram_gib)
        nxt = int(self._state["counts"]["physical_llm_backward_steps"]) + 1
        cap = int(self._state["limits"]["max_llm_backward_steps"])
        if nxt > cap:
            self.save()
            raise RuntimeError(f"BUDGET_STOP: physical_llm_backward_steps would reach {nxt} > cap {cap}")
        self._state["counts"]["physical_llm_backward_steps"] = nxt
        self._state["counts"]["physical_backward_steps"] = nxt
        return nxt

    def record_llm_backward_completion(self, gpu_sec: float, peak_vram_gib: float = 0.0, *, flush: bool = False) -> None:
        new_sec = round(float(self._state["timings_sec"]["cumulative_llm_backward_gpu_sec"]) + float(gpu_sec), 5)
        self._state["timings_sec"]["cumulative_llm_backward_gpu_sec"] = new_sec
        self._state["timings_sec"]["cumulative_backward_gpu_sec"] = new_sec
        self._state["peak_cuda_vram_gib"] = max(float(self._state["peak_cuda_vram_gib"]), float(peak_vram_gib))
        self.check_limits("after_llm_backward", current_vram_gib=peak_vram_gib)
        if flush:
            self.save()

    def record_llm_backward_failure(self, reason: str, *, peak_vram_gib: float = 0.0) -> None:
        self._state["counts"]["llm_backward_failures"] = int(self._state["counts"].get("llm_backward_failures", 0)) + 1
        self._state["peak_cuda_vram_gib"] = max(float(self._state["peak_cuda_vram_gib"]), float(peak_vram_gib))
        self.log_event("llm_backward_failure", {"reason": str(reason), "peak_vram_gib": round(float(peak_vram_gib), 4)})

    # Backward-compatible aliases strictly bound to Frozen LLM backward ONLY (NEVER retriever!)
    def reserve_backward_step(self, *, current_vram_gib: float = 0.0) -> int:
        return self.reserve_llm_backward_step(current_vram_gib=current_vram_gib)

    def record_backward_completion(self, gpu_sec: float, peak_vram_gib: float = 0.0) -> None:
        self.record_llm_backward_completion(gpu_sec, peak_vram_gib=peak_vram_gib)

    # ------------------------------------------------------------------
    # Lightweight Retriever / Query-Adapter Backward Accounting (INDEPENDENT!)
    # ------------------------------------------------------------------

    def reserve_retriever_backward_step(
        self,
        *,
        arm_name: str | None = None,
        current_vram_gib: float = 0.0,
    ) -> int:
        self.check_limits("before_retriever_backward", current_vram_gib=current_vram_gib)
        nxt = int(self._state["counts"]["physical_retriever_backward_steps"]) + 1
        cap = int(self._state["limits"]["max_retriever_backward_steps"])
        if nxt > cap:
            self.save()
            raise RuntimeError(
                f"BUDGET_STOP: physical_retriever_backward_steps would reach {nxt} > cap {cap} "
                f"(arm={arm_name!r}; note: LLM backward cap is separate at {self._state['limits']['max_llm_backward_steps']})"
            )
        self._state["counts"]["physical_retriever_backward_steps"] = nxt
        if arm_name:
            by_arm = self._state.setdefault("retriever_backward_by_arm", {})
            by_arm[str(arm_name)] = int(by_arm.get(str(arm_name), 0)) + 1
        return nxt

    def record_retriever_backward_completion(
        self,
        gpu_sec: float,
        peak_vram_gib: float = 0.0,
        *,
        flush: bool = False,
    ) -> None:
        self._state["timings_sec"]["cumulative_retriever_backward_gpu_sec"] = round(
            float(self._state["timings_sec"]["cumulative_retriever_backward_gpu_sec"]) + float(gpu_sec), 5
        )
        self._state["peak_cuda_vram_gib"] = max(float(self._state["peak_cuda_vram_gib"]), float(peak_vram_gib))
        self.check_limits("after_retriever_backward", current_vram_gib=peak_vram_gib)
        if flush:
            self.save()

    def record_retriever_backward_failure(
        self,
        reason: str,
        *,
        arm_name: str | None = None,
        peak_vram_gib: float = 0.0,
    ) -> None:
        self._state["counts"]["retriever_backward_failures"] = (
            int(self._state["counts"].get("retriever_backward_failures", 0)) + 1
        )
        self._state["peak_cuda_vram_gib"] = max(float(self._state["peak_cuda_vram_gib"]), float(peak_vram_gib))
        self.log_event(
            "retriever_backward_failure",
            {"arm_name": arm_name, "reason": str(reason), "peak_vram_gib": round(float(peak_vram_gib), 4)},
        )

    def record_xclip_op(self, *, full_scan: bool, gpu_sec: float, peak_vram_gib: float = 0.0) -> None:
        key = "xclip_full_scans" if full_scan else "xclip_stage1_queries"
        self._state["counts"][key] = int(self._state["counts"][key]) + 1
        self._state["timings_sec"]["cumulative_xclip_gpu_sec"] = round(
            float(self._state["timings_sec"]["cumulative_xclip_gpu_sec"]) + float(gpu_sec), 5
        )
        self._state["peak_cuda_vram_gib"] = max(float(self._state["peak_cuda_vram_gib"]), float(peak_vram_gib))

    def log_event(self, event: str, detail: Mapping[str, Any] | None = None) -> None:
        self._state["events"].append(
            {
                "utc": utc_now_iso(),
                "event": str(event),
                "elapsed_wall_sec": round(self.elapsed_wall_seconds(), 4),
                "detail": dict(detail or {}),
            }
        )
        self.save()

    def snapshot(self, *, output_dir_for_disk_audit: str | Path | None = None) -> dict[str, Any]:
        self.save(output_dir_for_disk_audit=output_dir_for_disk_audit)
        return dict(self._state)
