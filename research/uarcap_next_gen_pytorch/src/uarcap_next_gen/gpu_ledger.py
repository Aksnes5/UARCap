"""Independent Per-Gate GPU Authorization, Persistent Multi-Process Budget Ledger, and Cost Accounting.

Safety & Accounting Guarantees (Requirement 6):
  1. Independent per-gate JSON authorization file (`--auth-token-file`):
     Every GPU command MUST present an explicit authorization JSON matching `authorized_gate`,
     `approved: true`, and explicit resource ceilings (`max_wall_seconds`, `max_beam5_decodes`,
     `max_u_idf_passes`, `max_backward_steps`, `max_vram_gib <= 42.0`).
  2. Persistent atomic budget ledger (`PersistentGPUBudgetLedger`):
     - Never resets elapsed wall clock or operation counts across crash-resumes / CLI restarts.
     - Reserves physical operations BEFORE invoking GPU compute so hard caps can never be exceeded.
     - Tracks physical vs. cache-hit counts, cumulative GPU seconds, wall seconds, peak CUDA VRAM,
       and output disk bytes written.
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
    max_vram_gib: float = 42.0,
    issued_by: str = "operator",
    notes: str = "",
) -> dict[str, Any]:
    if float(max_vram_gib) > MAX_ALLOWED_A6000_VRAM_GIB:
        raise ValueError(f"max_vram_gib={max_vram_gib} exceeds hard A6000 safety cap {MAX_ALLOWED_A6000_VRAM_GIB}")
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
            "max_backward_steps": int(max_backward_steps),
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
    for key in ("max_wall_seconds", "max_beam5_decodes", "max_u_idf_passes", "max_backward_steps", "max_vram_gib"):
        if key not in limits:
            raise RuntimeError(f"GPU_AUTH_INVALID_LIMITS: missing {key!r} in {p}")
    if float(limits["max_vram_gib"]) > MAX_ALLOWED_A6000_VRAM_GIB:
        raise RuntimeError(
            f"GPU_AUTH_VRAM_EXCEEDS_HARD_CAP: {limits['max_vram_gib']} > {MAX_ALLOWED_A6000_VRAM_GIB} GiB"
        )
    return {
        **data,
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
    """Crash-resumable, disk-backed GPU budget & full cost ledger (never resets on restart)."""

    def __init__(
        self,
        ledger_path: str | Path,
        *,
        gate_name: str,
        max_wall_seconds: float,
        max_beam5_decodes: int,
        max_u_idf_passes: int,
        max_backward_steps: int = 0,
        max_vram_gib: float = 42.0,
        auth_sha256: str | None = None,
        wall_clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.wall_clock_fn = wall_clock_fn
        self._state = self._load_or_init(
            gate_name=gate_name,
            max_wall_seconds=max_wall_seconds,
            max_beam5_decodes=max_beam5_decodes,
            max_u_idf_passes=max_u_idf_passes,
            max_backward_steps=max_backward_steps,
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
        max_backward_steps: int,
        max_vram_gib: float,
        auth_sha256: str | None,
    ) -> dict[str, Any]:
        if self.ledger_path.exists():
            data = read_json(self.ledger_path)
            if data.get("gate_name") != str(gate_name):
                raise RuntimeError(
                    f"BUDGET_LEDGER_GATE_MISMATCH: ledger is for {data.get('gate_name')!r}, not {gate_name!r}"
                )
            # Preserve existing clock_started_epoch and accumulated counters!
            data["resume_count"] = int(data.get("resume_count", 0)) + 1
            data["last_resumed_utc"] = utc_now_iso()
            atomic_write_json(self.ledger_path, data)
            return data

        now = float(self.wall_clock_fn())
        state: dict[str, Any] = {
            "schema_version": "uarcap_next_gen_gpu_budget_ledger_v1",
            "gate_name": str(gate_name),
            "auth_file_sha256": auth_sha256,
            "clock_started_utc": utc_now_iso(),
            "clock_started_epoch": now,
            "resume_count": 0,
            "limits": {
                "max_wall_seconds": float(max_wall_seconds),
                "max_beam5_decodes": int(max_beam5_decodes),
                "max_u_idf_passes": int(max_u_idf_passes),
                "max_backward_steps": int(max_backward_steps),
                "max_vram_gib": float(max_vram_gib),
            },
            "counts": {
                "physical_beam5_decodes": 0,
                "cached_beam5_hits": 0,
                "physical_u_idf_passes": 0,
                "cached_u_idf_hits": 0,
                "physical_backward_steps": 0,
                "xclip_full_scans": 0,
                "xclip_stage1_queries": 0,
            },
            "timings_sec": {
                "cumulative_beam5_gpu_sec": 0.0,
                "cumulative_u_idf_gpu_sec": 0.0,
                "cumulative_backward_gpu_sec": 0.0,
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
        return cls(
            ledger_path,
            gate_name=str(auth_record["authorized_gate"]),
            max_wall_seconds=float(lim["max_wall_seconds"]),
            max_beam5_decodes=int(lim["max_beam5_decodes"]),
            max_u_idf_passes=int(lim["max_u_idf_passes"]),
            max_backward_steps=int(lim["max_backward_steps"]),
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

    def check_limits(self, stage: str = "step") -> None:
        lim = self._state["limits"]
        el = self.elapsed_wall_seconds()
        if el > float(lim["max_wall_seconds"]):
            raise RuntimeError(
                f"BUDGET_STOP ({stage}): elapsed wall {el:.2f}s > limit {lim['max_wall_seconds']}s"
            )
        if float(self._state["peak_cuda_vram_gib"]) > float(lim["max_vram_gib"]):
            raise RuntimeError(
                f"BUDGET_STOP ({stage}): peak VRAM {self._state['peak_cuda_vram_gib']:.2f}GiB > limit {lim['max_vram_gib']}GiB"
            )

    def reserve_beam5_decode(self) -> int:
        self.check_limits("before_beam5")
        nxt = int(self._state["counts"]["physical_beam5_decodes"]) + 1
        cap = int(self._state["limits"]["max_beam5_decodes"])
        if nxt > cap:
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

    def reserve_backward_step(self) -> int:
        self.check_limits("before_backward")
        nxt = int(self._state["counts"]["physical_backward_steps"]) + 1
        cap = int(self._state["limits"]["max_backward_steps"])
        if nxt > cap:
            raise RuntimeError(f"BUDGET_STOP: physical_backward_steps would reach {nxt} > cap {cap}")
        self._state["counts"]["physical_backward_steps"] = nxt
        return nxt

    def record_backward_completion(self, gpu_sec: float, peak_vram_gib: float = 0.0) -> None:
        self._state["timings_sec"]["cumulative_backward_gpu_sec"] = round(
            float(self._state["timings_sec"]["cumulative_backward_gpu_sec"]) + float(gpu_sec), 5
        )
        self._state["peak_cuda_vram_gib"] = max(float(self._state["peak_cuda_vram_gib"]), float(peak_vram_gib))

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
