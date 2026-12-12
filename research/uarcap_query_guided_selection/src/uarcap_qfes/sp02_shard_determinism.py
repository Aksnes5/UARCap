"""SP02 Shard-Invariance Offline Root-Cause Audit & Deterministic RNG Checkpoint Candidate.

Root Cause Identified (Offline Audit of `eval_adapter.py` & `preflight.py`):
    Under `INFERENCE_CONFIG_ID_FAITHFUL`, the original author's EVCap inference harness does NOT call
    `model.eval()` (preserving `training=True` to reproduce the historical 70.792 CIDEr baseline).
    Active Dropout layers therefore consume Python/NumPy/Torch/CUDA RNG state on every sample.
    During shard resume (`sp02__shard_full_30` interrupted at sample 15 and resumed), calling
    `_set_faithful_seeds(42)` resets the RNG stream back to sample 0, and `if image_id in done_set: continue`
    skips samples 0..14 WITHOUT advancing or restoring the post-sample-14 RNG state. Samples 15..29
    consequently receive sample-0..14 dropout masks instead of sample-15..29 dropout masks, explaining
    the observed 27/30 partial match on server SP02.

IMPORTANT PRODUCTION SAFETY INVARIANT:
    This module provides an auditable, CPU-tested RNG state checkpoint/restore utility as a
    *candidate* improvement ONLY. It NEVER authorizes formal shard resume (`SHARD_RESUME_AUTHORIZED`
    remains False until real Ubuntu A6000 GPU SP02 30/30 exact bit-for-bit invariance is re-verified).
"""

from __future__ import annotations

import base64
import pickle
import random
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, load_json, sha256_json, utc_now_iso

# Hard production safeguard: offline CPU tests CANNOT authorize server shard resume.
SHARD_RESUME_AUTHORIZED_BY_OFFLINE_TEST = False

_RNG_DIGEST_FIELDS = ("python_random_b64", "numpy_random_b64", "torch_cpu_b64", "torch_cuda_b64")


def _compute_rng_state_sha256(snap: Mapping[str, Any]) -> str:
    return sha256_json({k: snap.get(k) for k in _RNG_DIGEST_FIELDS})


def capture_rng_state(include_torch: bool = True) -> dict[str, Any]:
    """Capture serializable RNG snapshot across Python `random`, NumPy, and (optionally) PyTorch."""
    py_state = base64.b64encode(pickle.dumps(random.getstate())).decode("ascii")
    np_state = base64.b64encode(pickle.dumps(np.random.get_state())).decode("ascii")
    torch_ver: str | None = None
    snap: dict[str, Any] = {
        "schema": "uarcap_v3.sp02_rng_checkpoint.v2",
        "captured_utc": utc_now_iso(),
        "python_version": sys.version.split()[0],
        "numpy_version": str(np.__version__),
        "torch_version": None,
        "python_random_b64": py_state,
        "numpy_random_b64": np_state,
        "torch_cpu_b64": None,
        "torch_cuda_b64": None,
    }
    if include_torch:
        try:
            import torch  # type: ignore

            torch_ver = str(getattr(torch, "__version__", "unknown"))
            snap["torch_version"] = torch_ver
            snap["torch_cpu_b64"] = base64.b64encode(
                pickle.dumps(torch.get_rng_state().cpu().numpy())
            ).decode("ascii")
            if torch.cuda.is_available():
                cuda_states = [s.cpu().numpy() for s in torch.cuda.get_rng_state_all()]
                snap["torch_cuda_b64"] = base64.b64encode(pickle.dumps(cuda_states)).decode("ascii")
        except ImportError:
            pass
    snap["state_sha256"] = _compute_rng_state_sha256(snap)
    return snap


def restore_rng_state(snapshot: Mapping[str, Any], include_torch: bool = True) -> dict[str, bool]:
    """Verify integrity digest (D03) BEFORE unpickling and restoring RNG snapshot."""
    recorded = snapshot.get("state_sha256")
    if not isinstance(recorded, str) or not recorded:
        raise ValueError("RNG_STATE_DIGEST_MISSING: refusing to unpickle unauthenticated RNG checkpoint.")
    expected = _compute_rng_state_sha256(snapshot)
    if recorded != expected:
        raise ValueError(
            f"RNG_STATE_DIGEST_MISMATCH: recorded={recorded} != computed={expected}; refusing to restore tampered state."
        )
    random.setstate(pickle.loads(base64.b64decode(snapshot["python_random_b64"].encode("ascii"))))
    np.random.set_state(pickle.loads(base64.b64decode(snapshot["numpy_random_b64"].encode("ascii"))))
    restored = {"python": True, "numpy": True, "torch_cpu": False, "torch_cuda": False}
    if include_torch and snapshot.get("torch_cpu_b64"):
        try:
            import torch  # type: ignore

            cpu_arr = pickle.loads(base64.b64decode(snapshot["torch_cpu_b64"].encode("ascii")))
            torch.set_rng_state(torch.from_numpy(cpu_arr))
            restored["torch_cpu"] = True
            if snapshot.get("torch_cuda_b64") and torch.cuda.is_available():
                cuda_arrs = pickle.loads(base64.b64decode(snapshot["torch_cuda_b64"].encode("ascii")))
                torch.cuda.set_rng_state_all([torch.from_numpy(a) for a in cuda_arrs])
                restored["torch_cuda"] = True
        except ImportError:
            pass
    return restored


def save_shard_rng_checkpoint(path: str | Path, sample_index: int, last_image_id: str) -> dict[str, Any]:
    """Persist RNG state atomically after processing `sample_index` (1-based)."""
    snap = capture_rng_state()
    snap["samples_completed"] = int(sample_index)
    snap["last_image_id"] = str(last_image_id)
    atomic_write_json(path, snap)
    return snap


def load_and_restore_shard_rng_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load and restore a previously saved shard RNG checkpoint."""
    snap = load_json(path)
    status = restore_rng_state(snap)
    return {
        "samples_completed": int(snap["samples_completed"]),
        "last_image_id": str(snap["last_image_id"]),
        "state_sha256": snap["state_sha256"],
        "restored": status,
    }


def simulate_dropout_shard_invariance_cpu(
    sample_ids: Sequence[str],
    infer_one_fn: Callable[[str], str],
    interrupt_after: int,
    seed: int = 42,
    tmp_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Offline CPU proof-of-concept reproducing the SP02 bug AND verifying the RNG-checkpoint fix.

    NOTE: This simulation tests stochastic dropout-like RNG consumption on CPU only.
    It does NOT authorize server shard resume; real GPU SP02 30/30 exact match is still mandatory.
    """
    # 1. Uninterrupted full pass
    random.seed(seed)
    np.random.seed(seed)
    full_outputs = {sid: infer_one_fn(sid) for sid in sample_ids}

    # 2. Naive resume (reproduces historical server SP02 bug: re-seeds to 42 and skips done samples)
    random.seed(seed)
    np.random.seed(seed)
    naive_part1 = {sid: infer_one_fn(sid) for sid in sample_ids[:interrupt_after]}
    random.seed(seed)
    np.random.seed(seed)
    naive_all = dict(naive_part1)
    for sid in sample_ids:
        if sid in naive_all:
            continue
        naive_all[sid] = infer_one_fn(sid)

    # 3. Checkpointed resume (candidate fix: restores exact RNG state at boundary)
    random.seed(seed)
    np.random.seed(seed)
    ckpt_part1: dict[str, str] = {}
    ckpt_path = Path(tmp_dir) / "sp02_rng_ckpt.json" if tmp_dir is not None else None
    for idx, sid in enumerate(sample_ids[:interrupt_after], 1):
        ckpt_part1[sid] = infer_one_fn(sid)
    snap = (
        save_shard_rng_checkpoint(ckpt_path, interrupt_after, sample_ids[interrupt_after - 1])
        if ckpt_path is not None
        else capture_rng_state(include_torch=False)
    )

    # Corrupt RNG state deliberately to verify restore is genuine
    random.seed(seed + 9999)
    np.random.seed(seed + 9999)
    if ckpt_path is not None:
        load_and_restore_shard_rng_checkpoint(ckpt_path)
    else:
        restore_rng_state(snap, include_torch=False)

    ckpt_all = dict(ckpt_part1)
    for sid in sample_ids:
        if sid in ckpt_all:
            continue
        ckpt_all[sid] = infer_one_fn(sid)

    naive_matches = sum(1 for sid in sample_ids if naive_all[sid] == full_outputs[sid])
    ckpt_matches = sum(1 for sid in sample_ids if ckpt_all[sid] == full_outputs[sid])
    return {
        "n_samples": len(sample_ids),
        "interrupt_after": interrupt_after,
        "naive_resume_exact_matches": naive_matches,
        "checkpointed_resume_exact_matches": ckpt_matches,
        "cpu_simulation_invariance_achieved": ckpt_matches == len(sample_ids),
        "shard_resume_authorized": SHARD_RESUME_AUTHORIZED_BY_OFFLINE_TEST,
        "gpu_reverification_required": True,
    }
