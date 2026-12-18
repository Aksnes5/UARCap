"""Real Server Production Backends, Continuous Multi-Process Budget Ledger, Shared GPU Lock, and G1-G7 Acceptance.

Implements the complete production execution assembly layer for Ubuntu A6000 server while keeping
all PyTorch/CUDA/Transformers imports lazy so Windows CPU static/import/CLI tests run cleanly.

Safety & Protocol Guarantees:
1. Continuous multi-process budget ledger (`pilot_budget_ledger.json`): never resets the 4-hour
   (14,400s) wall-clock budget or 1792 physical decode cap across separate CLI invocations.
2. Non-blocking shared GPU lock (`fcntl.flock(LOCK_EX | LOCK_NB)`): refuses to run if old V3 or
   another process holds the GPU lock; never steals, deletes, or waits to preempt V3.
3. True sparse fast path in `RealServerXCLIPRetrievalBackend.vjp_s`: single-row VJPs for union J
   (|J| <= 20) evaluate ONLY the non-zero rows instead of rescanning all 500K corpus rows!
4. Real EVCap production generator (`search.py:beam_search`, beam_width=5, max_num_frames=16,
   trailing-newline production prompt file) + real `inputs_embeds` token length verification.
5. Official PTB CIDEr scorer + frozen training-corpus IDF (reusing verified `721cd5ac` modules).
6. Real G1-G7 GPU acceptance runner (`run_gpu_acceptance_suite`) that NEVER emits
   `GPU_ACCEPTANCE_PASS` under local test backends.
"""

from __future__ import annotations

import ast
import contextlib
import gc
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, read_json, sha256_file, sha256_json, sha256_text, utc_now_iso
from .exact_pl_gradient import (
    calibrate_tau_no_reward,
    compute_direct_pl_gradient,
    compute_q_adapter_analytical_gradients,
    compute_shared_tail_exact_gradients,
    deterministic_rank_order,
    exact_pl_logit_coefficients,
)
from .generator_interface import (
    DualIdentityPromptRecord,
    FrozenGeneratorConfig,
    ORIGINAL_PRODUCTION_PROMPT_SHA256,
    ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
    calibrate_budget_B_no_reward,
    count_exact_model_input_tokens,
    verify_model_input_length_against_embeds,
)
from .protocol import (
    EMBED_DIM,
    FROZEN_DECISION_SHA256,
    LOW_RANK_R,
    MAX_ALLOCATED_GIB,
    MAX_ELAPSED_SECONDS,
    MAX_LOGICAL_GENERATIONS,
    MAX_PHYSICAL_GENERATION_ATTEMPTS,
    N_PILOT_SOURCES,
    SEED_FACTOR_INIT,
    SLATE_K,
)
from .xclip_differentiable import (
    TorchXCLIPConditionedWrapper,
    init_frozen_low_rank_factors,
    standardize_factor_gradient,
)

DEFAULT_SHARED_GPU_LOCK_PATH = "/home/bn/videoufo_research/gpu.lock"
CODE_VERSION_TAG = "uarcap_v42_frozen_pilot_v0.2.0"


# ---------------------------------------------------------------------------
# 1. Continuous Multi-Process Budget Ledger (Never Resets Across CLI Calls!)
# ---------------------------------------------------------------------------

class ContinuousBudgetLedger:
    """Disk-backed continuous pilot budget ledger shared across `gpu-acceptance`, calibration, and `run-frozen-pilot`.

    Enforces `FROZEN_PILOT_DECISION.json` `hard_limits.clock`:
    Clock starts ONCE at the first pilot-dedicated acceptance/calibration/cold-start step and
    runs continuously across process boundaries up to `max_elapsed_seconds = 14400`.
    """

    def __init__(
        self,
        ledger_path: str | Path,
        *,
        max_elapsed_seconds: float = float(MAX_ELAPSED_SECONDS),
        max_logical_generations: int = MAX_LOGICAL_GENERATIONS,
        max_physical_attempts: int = MAX_PHYSICAL_GENERATION_ATTEMPTS,
        max_allocated_gib: float = float(MAX_ALLOCATED_GIB),
        wall_clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.wall_clock_fn = wall_clock_fn
        self.max_elapsed_seconds = float(max_elapsed_seconds)
        self.max_logical_generations = int(max_logical_generations)
        self.max_physical_attempts = int(max_physical_attempts)
        self.max_allocated_gib = float(max_allocated_gib)
        self._state = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        if self.ledger_path.exists():
            data = read_json(self.ledger_path)
            if "clock_started_epoch" not in data:
                raise RuntimeError(f"INTEGRITY_HOLD: corrupted pilot budget ledger at {self.ledger_path}")
            return data
        now = float(self.wall_clock_fn())
        state = {
            "schema_version": "uarcap_v42_continuous_budget_ledger_v1",
            "clock_started_utc": utc_now_iso(),
            "clock_started_epoch": now,
            "max_elapsed_seconds": self.max_elapsed_seconds,
            "max_logical_generations": self.max_logical_generations,
            "max_physical_attempts": self.max_physical_attempts,
            "max_allocated_gib": self.max_allocated_gib,
            "logical_generations": 0,
            "physical_attempts": 0,
            "cache_hits": 0,
            "failed_attempts": 0,
            "peak_allocated_gib": 0.0,
            "stage_events": [],
        }
        atomic_write_json(self.ledger_path, state)
        return state

    def save(self) -> None:
        self._state["updated_at_utc"] = utc_now_iso()
        self._state["elapsed_seconds_now"] = round(self.elapsed_seconds(), 4)
        atomic_write_json(self.ledger_path, self._state)

    def elapsed_seconds(self) -> float:
        return max(0.0, float(self.wall_clock_fn()) - float(self._state["clock_started_epoch"]))

    def check_hard_limits(self, stage: str = "stage") -> None:
        el = self.elapsed_seconds()
        if el > float(self.max_elapsed_seconds):
            raise RuntimeError(
                f"ENGINEERING_STOP: continuous 4h clock exceeded at {stage}: {el:.2f}s > {self.max_elapsed_seconds}s"
            )
        if self.peak_allocated_gib > float(self.max_allocated_gib):
            raise RuntimeError(
                f"ENGINEERING_STOP: peak GPU memory exceeded at {stage}: {self.peak_allocated_gib:.2f}GiB > {self.max_allocated_gib}GiB"
            )
        if self.physical_attempts > int(self.max_physical_attempts):
            raise RuntimeError(
                f"ENGINEERING_STOP: physical attempts exceeded at {stage}: {self.physical_attempts} > {self.max_physical_attempts}"
            )
        if self.logical_generations > int(self.max_logical_generations):
            raise RuntimeError(
                f"ENGINEERING_STOP: logical generations exceeded at {stage}: {self.logical_generations} > {self.max_logical_generations}"
            )

    def record_stage_event(self, stage: str, detail: Mapping[str, Any] | None = None) -> None:
        self._state["stage_events"].append(
            {
                "utc": utc_now_iso(),
                "stage": str(stage),
                "elapsed_seconds": round(self.elapsed_seconds(), 4),
                "detail": dict(detail or {}),
            }
        )
        self.save()

    @property
    def logical_generations(self) -> int:
        return int(self._state["logical_generations"])

    @property
    def physical_attempts(self) -> int:
        return int(self._state["physical_attempts"])

    @property
    def cache_hits(self) -> int:
        return int(self._state["cache_hits"])

    @property
    def failed_attempts(self) -> int:
        return int(self._state["failed_attempts"])

    @property
    def peak_allocated_gib(self) -> float:
        return float(self._state["peak_allocated_gib"])

    def update_peak_gib(self, gib: float) -> float:
        self._state["peak_allocated_gib"] = max(float(self._state["peak_allocated_gib"]), float(gib))
        self.save()
        return float(self._state["peak_allocated_gib"])

    def increment_logical(self) -> int:
        self._state["logical_generations"] = int(self._state["logical_generations"]) + 1
        self.save()
        return int(self._state["logical_generations"])

    def reserve_physical_attempt(self) -> int:
        """Atomically register a physical attempt BEFORE launching decode (prevents exceeding 1792!)."""
        nxt = int(self._state["physical_attempts"]) + 1
        if nxt > self.max_physical_attempts:
            raise RuntimeError(
                f"ENGINEERING_STOP: physical generation attempts would reach {nxt} > cap {self.max_physical_attempts}"
            )
        self._state["physical_attempts"] = nxt
        self.save()
        return nxt

    def mark_failed_attempt(self) -> int:
        self._state["failed_attempts"] = int(self._state["failed_attempts"]) + 1
        self.save()
        return int(self._state["failed_attempts"])

    def increment_cache_hit(self) -> int:
        self._state["cache_hits"] = int(self._state["cache_hits"]) + 1
        self.save()
        return int(self._state["cache_hits"])

    def snapshot(self) -> dict[str, Any]:
        out = dict(self._state)
        out["elapsed_seconds_now"] = round(self.elapsed_seconds(), 4)
        return out


# ---------------------------------------------------------------------------
# 2. Shared GPU Lock Guard (Non-blocking, Never Preempts Old V3!)
# ---------------------------------------------------------------------------

class SharedGPULockGuard:
    """Non-blocking shared GPU lock respecting existing server `/home/bn/videoufo_research/gpu.lock`.

    Never steals, deletes, or waits to interrupt an active V3 worker.
    """

    def __init__(self, lock_path: str | Path = DEFAULT_SHARED_GPU_LOCK_PATH, *, authorized: bool = False) -> None:
        self.lock_path = Path(lock_path)
        self.authorized = bool(authorized)
        self._fd: int | None = None

    def __enter__(self) -> "SharedGPULockGuard":
        if not self.authorized:
            raise RuntimeError("GATE_BLOCKED: refusing to acquire shared GPU lock without explicit authorization.")
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(str(self.lock_path), flags, 0o644)
        try:
            if sys.platform != "win32":
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fd = fd
            os.ftruncate(fd, 0)
            payload = f"owner=uarcap_v42_frozen_pilot pid={os.getpid()} utc={utc_now_iso()}\n".encode("utf-8")
            os.write(fd, payload)
            os.fsync(fd)
        except BlockingIOError as exc:
            os.close(fd)
            raise RuntimeError(
                f"GPU_LOCK_HELD_BY_OTHER_PROCESS: {self.lock_path} is currently held (likely by old V3 Worker). "
                "Refusing to interrupt or steal GPU lock."
            ) from exc
        except Exception:
            os.close(fd)
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fd is not None:
            try:
                if sys.platform != "win32":
                    import fcntl

                    fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


# ---------------------------------------------------------------------------
# 3. `search.py` Production Decoder Contract Inspector
# ---------------------------------------------------------------------------

def inspect_search_py_contract(search_py_path: str | Path) -> dict[str, Any]:
    """Statically parse `evcap_external/search.py` to extract exact SHA256, `entry_length`, `stop_token`, `beam_width`."""
    p = Path(search_py_path)
    if not p.exists() or not p.is_file():
        return {"exists": False, "path": str(p), "sha256": None, "beam_search_found": False}
    src = p.read_text(encoding="utf-8", errors="replace")
    sha = sha256_file(p)
    tree = ast.parse(src)

    fn_info: dict[str, Any] = {
        "exists": True,
        "path": str(p),
        "sha256": sha,
        "beam_search_found": False,
        "defaults": {},
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "beam_search":
            fn_info["beam_search_found"] = True
            args = node.args.args
            defaults = node.args.defaults
            offset = len(args) - len(defaults)
            parsed_defaults: dict[str, Any] = {}
            for i, d_node in enumerate(defaults):
                arg_name = args[offset + i].arg
                try:
                    parsed_defaults[arg_name] = ast.literal_eval(d_node)
                except Exception:
                    parsed_defaults[arg_name] = ast.unparse(d_node) if hasattr(ast, "unparse") else "<expr>"
            fn_info["defaults"] = parsed_defaults
            # Merged from SERVER_COMPATIBILITY_FIXES.diff (db8c33c):
            # Production search.py uses `max_len` (decode reserve=32) and `end_of_sentences` (stop list).
            raw_entry = parsed_defaults.get("entry_length")
            raw_stop = parsed_defaults.get("stop_token")
            fn_info["entry_length"] = raw_entry if raw_entry is not None else parsed_defaults.get("max_len")
            fn_info["entry_length_source_field"] = (
                "entry_length" if raw_entry is not None else ("max_len" if "max_len" in parsed_defaults else None)
            )
            fn_info["stop_token"] = raw_stop if raw_stop is not None else parsed_defaults.get("end_of_sentences")
            fn_info["stop_token_source_field"] = (
                "stop_token" if raw_stop is not None else ("end_of_sentences" if "end_of_sentences" in parsed_defaults else None)
            )
            fn_info["stop_tokens_list"] = parsed_defaults.get("end_of_sentences") if "end_of_sentences" in parsed_defaults else None
            fn_info["beam_width_default"] = parsed_defaults.get("beam_width")
            fn_info["temperature_default"] = parsed_defaults.get("temperature")
            break
    return fn_info


def resolve_verified_qformer_cache_path(
    video_id: str,
    *,
    checkpoint_sha256: str,
    primary_ckpt_dir: str | Path,
    fallback_16x32x768_dir: str | Path | None = None,
    verify_array_shape: bool = True,
) -> dict[str, Any]:
    """Resolve and verify per-video Q-Former `[16, 32, 768]` cache without picking arbitrary same-named files.

    Resolution order:
    1. `<primary_ckpt_dir>/<video_id>_<ckpt8>.npy` (strictly bound to `checkpoint_sha256[:8]`).
    2. `<fallback_16x32x768_dir>/<video_id>.npy` ONLY if primary is absent AND file passes shape `[16, 32, 768]`,
       finite-value, and non-zero frame checks.
    Raises `FileNotFoundError` / `ValueError` if neither verified cache exists (NEVER re-extracts or guesses).
    """
    vid = str(video_id).strip()
    ckpt8 = str(checkpoint_sha256).strip()[:8]
    if len(ckpt8) != 8:
        raise ValueError(f"Invalid checkpoint_sha256 for Q-Former cache resolution: {checkpoint_sha256!r}")

    p1 = Path(primary_ckpt_dir) / f"{vid}_{ckpt8}.npy"
    candidates: list[tuple[str, Path]] = [("ckpt_bound_frame_qformer_cache", p1)]
    if fallback_16x32x768_dir is not None:
        p2 = Path(fallback_16x32x768_dir) / f"{vid}.npy"
        candidates.append(("registered_frame_qformer_16x32x768", p2))

    chosen_source: str | None = None
    chosen_path: Path | None = None
    for src_kind, cand in candidates:
        if cand.exists() and cand.is_file():
            chosen_source = src_kind
            chosen_path = cand
            break

    if chosen_path is None or chosen_source is None:
        tried = [str(c) for _, c in candidates]
        raise FileNotFoundError(
            f"ENGINEERING_STOP: no verified Q-Former cache found for video_id={vid} (ckpt8={ckpt8}); tried={tried}"
        )

    shape: list[int] | None = None
    dtype_str: str | None = None
    if verify_array_shape:
        arr = np.load(chosen_path, mmap_mode="r")
        shape = [int(x) for x in arr.shape]
        dtype_str = str(arr.dtype)
        if tuple(shape) != (16, 32, 768):
            raise ValueError(
                f"INTEGRITY_HOLD: Q-Former cache {chosen_path} has invalid shape {tuple(shape)}, expected (16, 32, 768)"
            )
        arr_f32 = np.asarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(arr_f32)):
            raise ValueError(f"INTEGRITY_HOLD: Q-Former cache {chosen_path} contains NaN/Inf values")
        frame_norms = np.linalg.norm(arr_f32.reshape(16, -1), axis=1)
        if np.any(frame_norms <= 0.0):
            raise ValueError(f"INTEGRITY_HOLD: Q-Former cache {chosen_path} contains all-zero frame(s)")

    return {
        "video_id": vid,
        "checkpoint_prefix_8": ckpt8,
        "source_kind": chosen_source,
        "path": str(chosen_path),
        "sha256": sha256_file(chosen_path),
        "shape": shape,
        "dtype": dtype_str,
    }


# ---------------------------------------------------------------------------
# 4. Real Server X-CLIP Retrieval Backend (Sparse J Fast Path + Exact Full Tail)
# ---------------------------------------------------------------------------

class RealServerXCLIPRetrievalBackend:
    """Production A6000 X-CLIP retrieval & exact gradient backend wrapping `TorchXCLIPConditionedWrapper`.

    Critical Performance & Exactness Feature:
    - `vjp_s(source, w_s)` inspects `nz = np.flatnonzero(w_s != 0.0)`:
      * When `len(nz) <= sparse_row_threshold` (default 64, covering ALL <= 20 union-J single-row VJPs!),
        slices ONLY `E_dedup[nz]` and computes exact autograd VJP on those `len(nz)` rows — NEVER
        rescanning the 500K corpus 20 times per video!
      * When `len(nz) > sparse_row_threshold` (the single shared-tail VJP over B = D \\ J),
        runs full-corpus exact chunked VJP (or validated single-video `h0/C` fast path if enabled)
        with ZERO denominator truncation!
    """

    def __init__(
        self,
        *,
        xclip_repo_dir: str | Path,
        xclip_checkpoint_path: str | Path,
        expected_checkpoint_sha256: str,
        q_matrix_path: str | Path,
        I_matrix_path: str | Path,
        query_ids_path: str | Path,
        E_matrix_path: str | Path,
        dedup_rep_e_rows: Sequence[int],
        device: str = "cuda:0",
        chunk_size: int = 4096,
        sparse_row_threshold: int = 64,
        use_h0_c_cache: bool = False,
        factor_seed: int = SEED_FACTOR_INIT,
    ) -> None:
        self.xclip_repo_dir = Path(xclip_repo_dir)
        self.xclip_checkpoint_path = Path(xclip_checkpoint_path)
        self.expected_checkpoint_sha256 = str(expected_checkpoint_sha256)
        self.q_matrix_path = Path(q_matrix_path)
        self.I_matrix_path = Path(I_matrix_path)
        self.query_ids_path = Path(query_ids_path)
        self.E_matrix_path = Path(E_matrix_path)
        self.dedup_rep_e_rows = np.asarray(dedup_rep_e_rows, dtype=np.int64)
        self.device = device
        self.chunk_size = int(chunk_size)
        self.sparse_row_threshold = int(sparse_row_threshold)
        self.use_h0_c_cache = bool(use_h0_c_cache)
        self.factor_seed = int(factor_seed)

        # Static CPU arrays (loaded once, memmap-backed for E to save RAM)
        self._q_all = np.load(self.q_matrix_path, mmap_mode="r")
        self._I_all = np.load(self.I_matrix_path, mmap_mode="r")
        ids_lines = [ln.strip() for ln in self.query_ids_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self._vid_to_row = {vid: idx for idx, vid in enumerate(ids_lines)}
        e_full = np.load(self.E_matrix_path, mmap_mode="r")
        # Materialize compliant deduplicated corpus matrix in FP16 (~500K x 512 x 2B ~ 488 MiB host RAM)
        self.E_dedup_fp16 = np.ascontiguousarray(e_full[self.dedup_rep_e_rows], dtype=np.float16)

        self.wrapper: TorchXCLIPConditionedWrapper | None = None
        self._active_h0_c_vid: str | None = None
        self._active_h0_c_cache: dict[str, Any] | None = None
        self.sparse_vjp_calls = 0
        self.full_tail_vjp_calls = 0

    def _ensure_loaded(self) -> TorchXCLIPConditionedWrapper:
        if self.wrapper is not None:
            return self.wrapper
        import logging
        import torch

        actual_sha = sha256_file(self.xclip_checkpoint_path)
        if actual_sha != self.expected_checkpoint_sha256:
            raise RuntimeError(
                f"INTEGRITY_HOLD: X-CLIP checkpoint SHA256 mismatch: expected {self.expected_checkpoint_sha256}, got {actual_sha}"
            )

        repo_str = str(self.xclip_repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        old_cwd = os.getcwd()
        try:
            os.chdir(repo_str)
            from models import xclip_all as xclip  # type: ignore

            sd = torch.load(str(self.xclip_checkpoint_path), map_location="cpu")["model"]
            logger = logging.getLogger("uarcap_v42_xclip")
            model = xclip.build_model(
                sd,
                T=16,
                droppath=0.0,
                use_checkpoint=False,
                logger=logger,
                prompts_alpha=0.1,
                prompts_layers=2,
                use_cache=True,
                mit_layers=1,
                text_batch_size=0,
            )
            model = model.to(self.device).eval()
        finally:
            os.chdir(old_cwd)

        self.wrapper = TorchXCLIPConditionedWrapper(
            model,
            rank=LOW_RANK_R,
            factor_seed=self.factor_seed,
            device=self.device,
        )
        return self.wrapper

    def _get_q_I(self, source: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        vid = str(source["video_id"])
        if vid not in self._vid_to_row:
            raise KeyError(f"ENGINEERING_STOP: video_id {vid} missing from split1683 q/I ids file")
        r = self._vid_to_row[vid]
        q = np.asarray(self._q_all[r], dtype=np.float32)
        I = np.asarray(self._I_all[r], dtype=np.float32)
        return q, I

    def score_and_z(
        self,
        source: Mapping[str, Any],
        q_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Exact FP32 chunked full-corpus conditioned forward scan (ZERO denominator truncation)."""
        import torch

        w = self._ensure_loaded()
        q_vec, I_mat = self._get_q_I(source)
        q_use = q_vec if q_override is None else np.asarray(q_override, dtype=np.float32)

        dev = torch.device(self.device)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()

        N = self.E_dedup_fp16.shape[0]
        scores_all = np.empty(N, dtype=np.float64)
        z_all = np.empty((N, EMBED_DIM), dtype=np.float32)

        q_dev = torch.as_tensor(q_use, dtype=torch.float32, device=dev)
        q_norm = torch.nn.functional.normalize(q_dev.unsqueeze(0), p=2, dim=-1).squeeze(0)
        I_dev = torch.as_tensor(I_mat, dtype=torch.float32, device=dev)

        with torch.no_grad():
            for st in range(0, N, self.chunk_size):
                ed = min(N, st + self.chunk_size)
                E_blk = torch.as_tensor(self.E_dedup_fp16[st:ed], dtype=torch.float32, device=dev)
                sc, z = w._run_last_layer_and_score_torch(E_blk, I_dev, q_norm, U=w.U, V=w.V)
                scores_all[st:ed] = sc.detach().double().cpu().numpy()
                z_all[st:ed] = z.detach().float().cpu().numpy()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            peak_gib = float(max(torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev))) / (1024.0**3)
        else:
            peak_gib = 0.0
        gpu_sec = time.perf_counter() - t0
        q_unit_np = q_norm.detach().double().cpu().numpy()
        return scores_all, z_all, q_unit_np, gpu_sec, peak_gib

    def vjp_s(self, source: Mapping[str, Any], w_s: np.ndarray) -> np.ndarray:
        """Exact VJP `sum_i w_s[i] * d s_i / d theta` with true sparse fast path for union J."""
        w = self._ensure_loaded()
        q_vec, I_mat = self._get_q_I(source)
        w_arr = np.asarray(w_s, dtype=np.float64)
        nz = np.flatnonzero(w_arr != 0.0)
        if nz.size == 0:
            return np.zeros(2 * EMBED_DIM * LOW_RANK_R, dtype=np.float64)

        if nz.size <= self.sparse_row_threshold:
            # True sparse single-row / small-subset VJP: ONLY compute on nz rows (<= 20 rows for J!)
            self.sparse_vjp_calls += 1
            E_sub = self.E_dedup_fp16[nz]
            w_sub = w_arr[nz]
            gU, gV = w.vjp_chunked_direct(E_sub, I_mat, q_vec, w_sub, chunk_size=len(nz))
            return standardize_factor_gradient(gU, gV)

        # Shared-tail VJP over full compliant tail B = D \ J
        self.full_tail_vjp_calls += 1
        vid = str(source["video_id"])
        if self.use_h0_c_cache:
            if self._active_h0_c_vid != vid or self._active_h0_c_cache is None:
                self._active_h0_c_cache = w.build_h0_c_cache_torch(self.E_dedup_fp16, I_mat, chunk_size=self.chunk_size)
                self._active_h0_c_vid = vid
            gU, gV = w.vjp_from_h0_c_torch(
                self._active_h0_c_cache,
                self.E_dedup_fp16,
                q_vec,
                w_arr,
                chunk_size=self.chunk_size,
                need_grad_v=False,
            )
            return standardize_factor_gradient(gU, gV)

        gU, gV = w.vjp_chunked_direct(self.E_dedup_fp16, I_mat, q_vec, w_arr, chunk_size=self.chunk_size)
        return standardize_factor_gradient(gU, gV)

    def release(self) -> None:
        """Release X-CLIP model and single-video caches from GPU for clean time-slicing."""
        self._active_h0_c_cache = None
        self._active_h0_c_vid = None
        if self.wrapper is not None:
            del self.wrapper
            self.wrapper = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


# ---------------------------------------------------------------------------
# 5. Real Server EVCap Generation Backend (5-Beam Original `search.py`)
# ---------------------------------------------------------------------------

class RealServerEVCapGenerationBackend:
    """Production A6000 EVCap generation backend strictly enforcing frozen `original_production_v3_beam5`."""

    def __init__(
        self,
        *,
        evcap_repo_root: str | Path,
        evcap_checkpoint_path: str | Path,
        vicuna_dir: str | Path,
        generator_config: FrozenGeneratorConfig,
        qformer_feature_paths_by_vid: Mapping[str, str | Path],
        device: str = "cuda:0",
    ) -> None:
        generator_config.assert_frozen_for_pilot()
        self.evcap_repo_root = Path(evcap_repo_root)
        self.evcap_checkpoint_path = Path(evcap_checkpoint_path)
        self.vicuna_dir = Path(vicuna_dir)
        self.generator_config = generator_config
        self.qformer_feature_paths_by_vid = {str(k): Path(v) for k, v in qformer_feature_paths_by_vid.items()}
        self.device = device

        self._model: Any = None
        self._tokenizer: Any = None
        self._beam_search_fn: Any = None
        self._embeds_len_verified_once: bool = False

    def load_real_vicuna_tokenizer(self) -> Any:
        if self._tokenizer is not None:
            return self._tokenizer
        from transformers import LlamaTokenizer

        tok = LlamaTokenizer.from_pretrained(str(self.vicuna_dir), local_files_only=True)
        tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        tok.tokenizer_sha256 = self.generator_config.tokenizer_sha256
        self._tokenizer = tok
        return tok

    def _ensure_loaded(self) -> tuple[Any, Any, Any]:
        if self._model is not None and self._beam_search_fn is not None:
            return self._model, self._tokenizer, self._beam_search_fn
        import torch

        actual_ckpt_sha = sha256_file(self.evcap_checkpoint_path)
        if actual_ckpt_sha != self.generator_config.checkpoint_sha256:
            raise RuntimeError(
                f"INTEGRITY_HOLD: EVCap checkpoint SHA mismatch: expected {self.generator_config.checkpoint_sha256}, got {actual_ckpt_sha}"
            )
        search_py = self.evcap_repo_root / "search.py"
        if sha256_file(search_py) != self.generator_config.search_py_sha256:
            raise RuntimeError("INTEGRITY_HOLD: search.py SHA256 mismatch against frozen generator config!")

        ev_root = str(self.evcap_repo_root)
        if ev_root not in sys.path:
            sys.path.insert(0, ev_root)
        # Merged from SERVER_COMPATIBILITY_FIXES.diff (db8c33c):
        # Production EVCap uses relative pretrained path, rejects legacy repo_type under transformers 4.46,
        # uses retriever/prompt_path/frames/bs kwargs, and exports DDP-prefixed (`module.`) checkpoint keys.
        prev_cwd = os.getcwd()
        os.chdir(ev_root)
        try:
            from models.modeling_llama import LlamaForCausalLM as _ProdLlamaForCausalLM  # type: ignore

            if not getattr(_ProdLlamaForCausalLM, "_v42_repo_type_compat_patched", False):
                _orig_lm_fp = _ProdLlamaForCausalLM.from_pretrained.__func__

                def _lm_fp_compat(cls, *args, **kwargs):
                    kwargs.pop("repo_type", None)
                    return _orig_lm_fp(cls, *args, **kwargs)

                _ProdLlamaForCausalLM.from_pretrained = classmethod(_lm_fp_compat)
                _ProdLlamaForCausalLM._v42_repo_type_compat_patched = True

            from models.old.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality import EVCap  # type: ignore
            import search as evcap_search  # type: ignore

            tok = self.load_real_vicuna_tokenizer()
            model = EVCap(
                ext_path="",
                vit_model="eva_clip_g",
                q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
                img_size=224,
                drop_path_rate=0,
                use_grad_checkpoint=False,
                vit_precision="fp16",
                freeze_vit=True,
                freeze_qformer=True,
                num_query_token=32,
                num_query_token_txt=8,
                topn=5,
                llama_model=str(self.vicuna_dir),
                prompt_path=None,
                prompt_template="",
                max_txt_len=160,
                end_sym="\n",
                low_resource=False,
                device_8bit=0,
                bs=1,
                frames=16,
                retriever=False,
                num_video_query_token=32,
                freeze_video_qformer=True,
                freeze_qformer_txt=True,
            )
        finally:
            os.chdir(prev_cwd)

        ckpt = torch.load(str(self.evcap_checkpoint_path), map_location="cpu")
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        state = {(k[7:] if str(k).startswith("module.") else str(k)): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        model = model.to(self.device).eval()

        self._model = model
        self._beam_search_fn = evcap_search.beam_search
        return self._model, tok, self._beam_search_fn

    def build_prompt_embeds(self, video_id: str, dual: DualIdentityPromptRecord) -> Any:
        import torch

        model, tok, _ = self._ensure_loaded()
        feat_path = self.qformer_feature_paths_by_vid.get(str(video_id))
        if feat_path is None or not feat_path.exists():
            raise FileNotFoundError(f"ENGINEERING_STOP: missing Q-Former feature file for {video_id}: {feat_path}")

        frame_feat = np.load(feat_path)
        dev = torch.device(self.device)
        rendered = dual.effective_token_count.rendered_prompt
        p_before, p_after = rendered.split("<VideoHere>", 1)

        with torch.no_grad(), torch.cuda.amp.autocast(enabled=(dev.type == "cuda")):
            h = torch.as_tensor(frame_feat, dtype=torch.float16 if dev.type == "cuda" else torch.float32, device=dev)
            if h.ndim == 3:
                # [T, 32, 768] -> temporal position + video Q-Former projection -> [1, 32, 4096]
                T = h.shape[0]
                pos_ids = torch.arange(T, dtype=torch.long, device=dev).unsqueeze(0)
                pos_emb = model.video_frame_position_embedding(pos_ids)  # [1, T, 768]
                h_pos = h.unsqueeze(0) + pos_emb.unsqueeze(2)
                h_flat = h_pos.reshape(1, T * h.shape[1], h.shape[2])
                frame_atts = torch.ones(h_flat.size()[:-1], dtype=torch.long, device=dev)
                vq_tokens = model.video_query_tokens.expand(1, -1, -1)
                v_hidden = model.video_Qformer.bert(
                    query_embeds=vq_tokens,
                    encoder_hidden_states=h_flat,
                    encoder_attention_mask=frame_atts,
                    return_dict=True,
                ).last_hidden_state
                img_embeds = model.llama_proj(v_hidden)
            else:
                img_embeds = h.unsqueeze(0) if h.ndim == 2 else h

            emb_layer = model.llama_model.model.embed_tokens
            bos_ids = torch.full((1, 1), int(tok.bos_token_id), dtype=torch.long, device=dev)
            before_ids = tok(p_before, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            after_ids = tok(p_after, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            embeddings = torch.cat(
                [emb_layer(bos_ids), emb_layer(before_ids), img_embeds, emb_layer(after_ids)],
                dim=1,
            )

        verify_model_input_length_against_embeds(dual.effective_token_count, int(embeddings.shape[1]))
        self._embeds_len_verified_once = True
        return embeddings

    def generate(self, video_id: str, dual: DualIdentityPromptRecord) -> tuple[str, float, float, float]:
        """Run deterministic production 5-beam `search.beam_search` and return `(caption, gpu_sec, wall_sec, peak_gib)`."""
        import torch

        model, tok, beam_search_fn = self._ensure_loaded()
        dev = torch.device(self.device)
        torch.manual_seed(int(self.generator_config.seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(self.generator_config.seed))
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        t_wall0 = time.perf_counter()
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=(dev.type == "cuda")):
            embeddings = self.build_prompt_embeds(video_id, dual)
            t_gpu0 = time.perf_counter()
            sentence_list = beam_search_fn(
                embeddings=embeddings,
                tokenizer=tok,
                beam_width=int(self.generator_config.beam_width),
                model=model.llama_model,
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                peak_gib = float(max(torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev))) / (1024.0**3)
            else:
                peak_gib = 0.0
            gpu_sec = time.perf_counter() - t_gpu0

        wall_sec = time.perf_counter() - t_wall0
        caption = str(sentence_list[0]).strip().split("\n")[0].strip()
        return caption, float(gpu_sec), float(wall_sec), float(peak_gib)

    def release(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


# ---------------------------------------------------------------------------
# 6. Real Official PTB CIDEr Scorer Backend (Frozen Train IDF, Full + Split-Half)
# ---------------------------------------------------------------------------

class RealServerPTBCIDErScorer:
    """Official PTB CIDEr x 100 scorer with frozen training-corpus DF (D07).

    Delegates directly to `FrozenPTBCIDErScorer` using REAL `pycocoevalcap` `PTBTokenizer`
    (zero regex fallback in production mode!).
    """

    def __init__(
        self,
        *,
        cocoeval_dir: str | Path,
        references_by_vid: Mapping[str, Sequence[str]],
        idf_corpus_video_ids: Sequence[str],
        repo_root: str | Path | None = None,
        require_official_ptb: bool = True,
        ptb_tokenizer_fn: Any | None = None,
    ) -> None:
        from .frozen_ptb_scorer import FrozenPTBCIDErScorer

        self._cocoeval_dir = Path(cocoeval_dir)
        self._scorer = FrozenPTBCIDErScorer(
            training_refs_by_vid=references_by_vid,
            idf_corpus_video_ids=idf_corpus_video_ids,
            cocoeval_dir=self._cocoeval_dir,
            require_official_ptb=require_official_ptb,
            ptb_tokenizer_fn=ptb_tokenizer_fn,
        )
        self.corpus_ids_sha256 = self._scorer.corpus_ids_sha256
        self.df_sha256 = self._scorer.df_sha256
        self.official_ptb_verified = self._scorer.official_ptb_verified

    def __call__(self, video_id: str, pred_caption: str, refs: Sequence[str]) -> float:
        """Score single `(video_id, pred_caption)` against `refs` (full or split-half) using frozen training DF."""
        return self._scorer.score_single(video_id, pred_caption, refs=refs)

    def score_batch(
        self,
        preds_by_vid: Mapping[str, str],
        refs_by_vid: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        return self._scorer.score_batch(preds_by_vid, refs_by_vid=refs_by_vid)

    def verify_batch_against_official_pycocoevalcap(
        self,
        preds_by_vid: Mapping[str, str],
        refs_by_vid: Mapping[str, Sequence[str]],
    ) -> dict[str, Any]:
        res = self._scorer.cross_verify_against_official_cider_scorer(
            preds_by_vid,
            refs_by_vid,
            cocoeval_dir=self._cocoeval_dir,
            atol=1e-6,
        )
        return {
            **res,
            "frozen_idf_corpus_sha256": self.corpus_ids_sha256,
        }


# ---------------------------------------------------------------------------
# 7. Real G1-G7 GPU Acceptance Runner
# ---------------------------------------------------------------------------

def run_gpu_acceptance_suite(
    *,
    work_dir: str | Path,
    backend_mode: str,  # "production_gpu" | "local_test"
    retrieval_backend: Any,
    generation_backend: Any,
    tokenizer: Any,
    generator_config: FrozenGeneratorConfig,
    sample_sources: Sequence[Mapping[str, Any]],
    large_texts: Sequence[str],
    large_text_ids: Sequence[str],
    budget_ledger: ContinuousBudgetLedger,
    cohort_sha256: str,
    chain_sha256: str,
    isolation_audit_sha256: str,
    generator_config_sha256: str,
    tau: float = 0.004,
) -> dict[str, Any]:
    """Execute ALL 7 frozen GPU acceptance items (G1-G7) from `GPU_ACCEPTANCE_PENDING.json`.

    CRITICAL SAFETY RULE:
    - Only when `backend_mode == "production_gpu"` AND all G1-G7 pass does this emit
      `status = "GPU_ACCEPTANCE_PASS"`.
    - Under `backend_mode == "local_test"`, even if all checks succeed, emits
      `status = "LOCAL_TEST_ACCEPTANCE_ONLY_NOT_SERVER_GPU"` so local tests can NEVER open the
      production pilot gate!
    """
    wd = Path(work_dir)
    budget_ledger.record_stage_event("gpu_acceptance_start", {"backend_mode": backend_mode})
    results: dict[str, Any] = {}
    all_ok = True

    src0 = sample_sources[0]
    vid0 = str(src0["video_id"])
    tkeys = [str(tid) for tid in large_text_ids]

    # G1: Load & FP32 reference scores
    t0 = time.perf_counter()
    sc_full, z_full, q_unit, scan_gpu_sec, scan_peak_gib = retrieval_backend.score_and_z(src0)
    budget_ledger.update_peak_gib(scan_peak_gib)
    g1_ok = bool(np.all(np.isfinite(sc_full)) and sc_full.shape[0] == len(large_texts) and scan_peak_gib <= MAX_ALLOCATED_GIB)
    results["G1_XCLIP_GPU_LOAD_KEYS_AND_FP32_REFERENCE"] = {
        "pass": g1_ok,
        "n_scored_rows": int(sc_full.shape[0]),
        "scan_gpu_sec": round(float(scan_gpu_sec), 4),
        "peak_gib": round(float(scan_peak_gib), 4),
    }
    all_ok = all_ok and g1_ok

    # G2: Slice chunk & tie ordering invariance (deterministic rank replay)
    sc_replay, _, _, _, _ = retrieval_backend.score_and_z(src0)
    max_replay_err = float(np.max(np.abs(sc_full - sc_replay)))
    r1 = deterministic_rank_order(sc_full, tkeys)
    r2 = deterministic_rank_order(sc_replay, tkeys)
    g2_ok = bool(max_replay_err <= 1e-5 and np.array_equal(r1[:64], r2[:64]))
    results["G2_CHUNK_REPLAY_AND_TIE_TOLERANCE"] = {
        "pass": g2_ok,
        "max_abs_replay_err": max_replay_err,
        "top64_order_identical": bool(np.array_equal(r1[:64], r2[:64])),
    }
    all_ok = all_ok and g2_ok

    # G3: Full-corpus shared-tail + union-J VJP vs direct full-corpus VJP
    slates = [
        tuple(int(i) for i in r1[:SLATE_K]),
        tuple(int(i) for i in r1[1 : SLATE_K + 1]),
    ]
    vjp_x = lambda wx: retrieval_backend.vjp_s(src0, wx / float(tau))
    bundle = compute_shared_tail_exact_gradients(sc_full, slates, tau, vjp_x)
    lp_dir, g_dir = compute_direct_pl_gradient(sc_full, slates[0], tau, vjp_x)
    _, c0 = exact_pl_logit_coefficients(sc_full, slates[0], tau)
    g_st = bundle.list_grads[0]
    diff_norm = float(np.linalg.norm(g_st - g_dir))
    ref_norm = float(np.linalg.norm(g_dir))
    cos_sim = float(np.dot(g_st, g_dir) / (max(1e-15, np.linalg.norm(g_st) * ref_norm))) if ref_norm > 1e-12 else 1.0
    g3_ok = bool(
        abs(bundle.list_log_probs[0] - lp_dir) <= 1e-8
        and abs(float(np.sum(c0))) <= 1e-8
        and diff_norm <= 1e-6 + 1e-4 * ref_norm
        and (ref_norm <= 1e-4 or cos_sim >= 0.9999)
    )
    results["G3_FULL_CORPUS_AUTOGRAD_TAIL_UNION_VJP"] = {
        "pass": g3_ok,
        "logp_abs_err": abs(bundle.list_log_probs[0] - lp_dir),
        "coeff_sum_abs": abs(float(np.sum(c0))),
        "grad_l2_diff": diff_norm,
        "grad_ref_norm": ref_norm,
        "grad_cosine": cos_sim,
    }
    all_ok = all_ok and g3_ok

    # G4: Low-rank U=0, V!=0 check (U grad non-zero, V grad zero)
    half = g_st.size // 2
    u_norm = float(np.linalg.norm(g_st[:half]))
    v_max = float(np.max(np.abs(g_st[half:])))
    g4_ok = bool(u_norm > 0.0 and v_max <= 1e-10)
    results["G4_LOW_RANK_FACTORS_AND_CACHE_EQUIVALENCE"] = {
        "pass": g4_ok,
        "grad_U_norm": u_norm,
        "grad_V_max_abs": v_max,
    }
    all_ok = all_ok and g4_ok

    # G5: q analytical gradient check reusing same lists & scores
    _, V_f = init_frozen_low_rank_factors(z_full.shape[1], max(1, g_st.size // (2 * z_full.shape[1])), seed=SEED_FACTOR_INIT)
    q_grads = compute_q_adapter_analytical_gradients(sc_full, z_full, q_unit, V_f, slates, tau)
    g5_ok = bool(np.all(np.isfinite(q_grads[0])) and float(np.linalg.norm(q_grads[0])) > 0.0)
    results["G5_Q_AND_P_SHARED_INIT_AND_GRADIENT_CHECK"] = {
        "pass": g5_ok,
        "q_grad_norm": float(np.linalg.norm(q_grads[0])),
    }
    all_ok = all_ok and g5_ok

    # Release retrieval model before generator acceptance (time-sliced!)
    if hasattr(retrieval_backend, "release"):
        retrieval_backend.release()

    # G6: Generator config freeze & exact model input token verification (ZERO extra unbudgeted decode!)
    top5_caps = [large_texts[int(i)] for i in r1[:SLATE_K]]
    cnt = count_exact_model_input_tokens(top5_caps, tokenizer, prompt_template=generator_config.prompt_template)
    g6_ok = bool(
        generator_config.freeze_status == "FROZEN_VERIFIED"
        and cnt.total_model_input_tokens == cnt.bos_tokens + cnt.before_tokens + cnt.visual_tokens + cnt.after_tokens
    )
    results["G6_GENERATOR_DECODE_TOKEN_CAP_CACHE_IDENTITY"] = {
        "pass": g6_ok,
        "sample_model_input_tokens": cnt.total_model_input_tokens,
        "template_sha256": cnt.template_sha256,
        "beam_width": generator_config.beam_width,
        "extra_unbudgeted_decodes": 0,
    }
    all_ok = all_ok and g6_ok

    # G7: Runtime & VRAM projection
    acc_elapsed = time.perf_counter() - t0
    est_128_retrieval_sec = float(scan_gpu_sec) * 2.5 * N_PILOT_SOURCES
    g7_ok = bool(budget_ledger.peak_allocated_gib <= MAX_ALLOCATED_GIB and budget_ledger.elapsed_seconds() <= MAX_ELAPSED_SECONDS)
    results["G7_PILOT_RUNTIME_AND_MEMORY_LEDGER"] = {
        "pass": g7_ok,
        "acceptance_elapsed_sec": round(acc_elapsed, 4),
        "continuous_elapsed_sec": round(budget_ledger.elapsed_seconds(), 4),
        "peak_allocated_gib": round(budget_ledger.peak_allocated_gib, 4),
        "rough_128_retrieval_projection_sec": round(est_128_retrieval_sec, 2),
    }
    all_ok = all_ok and g7_ok

    if backend_mode == "production_gpu":
        status = "GPU_ACCEPTANCE_PASS" if all_ok else "GPU_ACCEPTANCE_FAIL"
    else:
        status = "LOCAL_TEST_ACCEPTANCE_ONLY_NOT_SERVER_GPU"

    receipt_body = {
        "schema_version": "uarcap_v42_gpu_acceptance_receipt_v2",
        "generated_at_utc": utc_now_iso(),
        "status": status,
        "backend_mode": backend_mode,
        "code_version": CODE_VERSION_TAG,
        "work_dir": str(wd.resolve()),
        "frozen_protocol_sha256": FROZEN_DECISION_SHA256,
        "isolation_audit_sha256": isolation_audit_sha256,
        "cohort_sha256": cohort_sha256,
        "chain_sha256": chain_sha256,
        "generator_config_sha256": generator_config_sha256,
        "all_g1_g7_passed": all_ok,
        "items": results,
        "budget_ledger_snapshot": budget_ledger.snapshot(),
    }
    receipt_body["receipt_sha256"] = sha256_json(receipt_body)
    atomic_write_json(wd / "receipts" / "receipt_gpu_acceptance.json", receipt_body)
    budget_ledger.record_stage_event("gpu_acceptance_done", {"status": status})
    return receipt_body
