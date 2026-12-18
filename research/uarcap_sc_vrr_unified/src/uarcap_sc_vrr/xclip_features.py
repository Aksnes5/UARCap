"""Real X-CLIP Multi-Aspect Visual Feature Interface & Chunked Million-Scale Hubness Calibrator.

Directly interfaces with the server-verified `faithful_v2` FP16 `.npy` memmaps (`V5_ASSET_AUDIT_RUNTIME.json`):
  - `q`: `[N_q, 512]` FP16 global video features
  - `I`: `[N_q, 196, 512]` FP16 temporally-pooled spatial visual patch features
  - Optional `F_temp`: `[N_q, 16, 512]` FP16 per-frame temporal residual fallback (if Gate 1b shows
    temporally-pooled spatial patches blur fast actions!)
  - `E`: `[1,091,712, 512]` FP16 VideoUFO static text features (memmap-streamed, never loaded full into VRAM)

Zero test-set query access: corpus hubness statistics `mu_C(i)` and `sigma_C(i)` are strictly computed
against the frozen training reference query bank `Q_ref` (`train_512` ONLY).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .protocol import (
    SC_VRR_PROTOCOL_REVISION,
    assert_not_sealed_video_ids,
    atomic_write_json,
    read_json,
    sha256_json,
)


@dataclass
class MultiAspectVisualQuery:
    """Normalized FP32 multi-aspect visual representation for a single video."""

    video_id: str
    source_id: str
    q_global: torch.Tensor  # [D] unit-norm FP32
    I_patches: torch.Tensor  # [P, D] unit-norm FP32 (spatial 196 OR temporal 16 OR hybrid 212)
    feature_mode: str  # "spatial_196" | "temporal_16" | "hybrid_spatial_temporal"


class XCLIPMultiAspectFeatureStore:
    """Bounded-memory memmap reader for real server X-CLIP `q`, `I`, and optional `F_temp` arrays."""

    def __init__(
        self,
        *,
        q_array: np.ndarray | str | Path,
        I_array: np.ndarray | str | Path,
        video_ids: Sequence[str],
        video_to_source: dict[str, str] | None = None,
        F_temp_array: np.ndarray | str | Path | None = None,
        feature_mode: str = "spatial_196",
        allow_sealed_eval: bool = False,
    ) -> None:
        self.q_mmap = np.load(q_array, mmap_mode="r") if isinstance(q_array, (str, Path)) else np.asarray(q_array)
        self.I_mmap = np.load(I_array, mmap_mode="r") if isinstance(I_array, (str, Path)) else np.asarray(I_array)
        self.F_temp_mmap = (
            np.load(F_temp_array, mmap_mode="r")
            if isinstance(F_temp_array, (str, Path))
            else (np.asarray(F_temp_array) if F_temp_array is not None else None)
        )
        self.video_ids = [str(v).strip() for v in video_ids]
        if not allow_sealed_eval:
            assert_not_sealed_video_ids(self.video_ids, context="XCLIPMultiAspectFeatureStore.__init__")

        if self.q_mmap.ndim != 2 or self.I_mmap.ndim != 3:
            raise ValueError(f"Expected q [N,D] and I [N,P,D], got {self.q_mmap.shape} and {self.I_mmap.shape}")
        if self.q_mmap.shape[0] != len(self.video_ids) or self.I_mmap.shape[0] != len(self.video_ids):
            raise ValueError("Row count mismatch between q/I arrays and video_ids.")
        if self.q_mmap.shape[1] != self.I_mmap.shape[2]:
            raise ValueError(f"Embedding dim mismatch: q D={self.q_mmap.shape[1]} vs I D={self.I_mmap.shape[2]}")
        if feature_mode not in ("spatial_196", "temporal_16", "hybrid_spatial_temporal"):
            raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")
        if feature_mode != "spatial_196" and self.F_temp_mmap is None:
            raise ValueError(f"feature_mode={feature_mode!r} requires F_temp_array [N, T, D].")

        self.embed_dim = int(self.q_mmap.shape[1])
        self.feature_mode = str(feature_mode)
        self.vid_to_row = {v: idx for idx, v in enumerate(self.video_ids)}
        self.video_to_source = dict(video_to_source) if video_to_source is not None else {v: v for v in self.video_ids}

    def get_query(self, video_id: str, *, device: str | torch.device = "cpu") -> MultiAspectVisualQuery:
        vid = str(video_id).strip()
        row = self.vid_to_row[vid]
        dev = torch.device(device)
        q_t = F.normalize(torch.as_tensor(np.asarray(self.q_mmap[row], dtype=np.float32), device=dev), dim=-1)
        if self.feature_mode == "spatial_196":
            I_t = F.normalize(torch.as_tensor(np.asarray(self.I_mmap[row], dtype=np.float32), device=dev), dim=-1)
        elif self.feature_mode == "temporal_16":
            assert self.F_temp_mmap is not None
            I_t = F.normalize(torch.as_tensor(np.asarray(self.F_temp_mmap[row], dtype=np.float32), device=dev), dim=-1)
        else:
            assert self.F_temp_mmap is not None
            sp = F.normalize(torch.as_tensor(np.asarray(self.I_mmap[row], dtype=np.float32), device=dev), dim=-1)
            tm = F.normalize(torch.as_tensor(np.asarray(self.F_temp_mmap[row], dtype=np.float32), device=dev), dim=-1)
            I_t = torch.cat([sp, tm], dim=0)
        return MultiAspectVisualQuery(
            video_id=vid,
            source_id=str(self.video_to_source.get(vid, vid)),
            q_global=q_t,
            I_patches=I_t,
            feature_mode=self.feature_mode,
        )

    def get_reference_query_bank(self, train_video_ids: Sequence[str]) -> np.ndarray:
        """Build strictly training-only reference query matrix `Q_ref [N_ref, D]` (unit-norm FP32)."""
        assert_not_sealed_video_ids(train_video_ids, context="XCLIPMultiAspectFeatureStore.get_reference_query_bank")
        rows = [self.vid_to_row[str(v).strip()] for v in train_video_ids]
        Q = np.asarray(self.q_mmap[rows], dtype=np.float32)
        norms = np.linalg.norm(Q, axis=1, keepdims=True)
        return Q / np.maximum(norms, 1e-12)


@dataclass
class CorpusHubnessStats:
    """Per-scale corpus hubness statistics computed strictly against frozen training `Q_ref`."""

    scale_name: str
    active_row_indices: np.ndarray  # [N_active] int64 global row IDs into E
    hubness_z: np.ndarray  # [N_active] float32 standardized top-k_hub mean similarity
    mean_sim: np.ndarray  # [N_active] float32 raw top-k_hub mean similarity
    std_sim: np.ndarray  # [N_active] float32 std across Q_ref (for QB-Norm Z-score baseline)
    ref_bank_sha256: str
    k_hub: int

    def save(self, out_dir: str | Path, prefix: str) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(
            d / f"{prefix}.npz",
            active_row_indices=self.active_row_indices,
            hubness_z=self.hubness_z,
            mean_sim=self.mean_sim,
            std_sim=self.std_sim,
        )
        atomic_write_json(
            d / f"{prefix}_meta.json",
            {
                "schema_version": "uarcap_sc_vrr_hubness_v1",
                "protocol_revision": SC_VRR_PROTOCOL_REVISION,
                "scale_name": self.scale_name,
                "n_active": int(len(self.active_row_indices)),
                "ref_bank_sha256": self.ref_bank_sha256,
                "k_hub": int(self.k_hub),
            },
        )

    @classmethod
    def load(cls, out_dir: str | Path, prefix: str) -> "CorpusHubnessStats":
        d = Path(out_dir)
        meta = read_json(d / f"{prefix}_meta.json")
        if meta.get("schema_version") != "uarcap_sc_vrr_hubness_v1":
            raise ValueError(f"Incompatible hubness cache schema: {meta.get('schema_version')!r}")
        npz = np.load(d / f"{prefix}.npz")
        return cls(
            scale_name=str(meta["scale_name"]),
            active_row_indices=np.asarray(npz["active_row_indices"], dtype=np.int64),
            hubness_z=np.asarray(npz["hubness_z"], dtype=np.float32),
            mean_sim=np.asarray(npz["mean_sim"], dtype=np.float32),
            std_sim=np.asarray(npz["std_sim"], dtype=np.float32),
            ref_bank_sha256=str(meta["ref_bank_sha256"]),
            k_hub=int(meta["k_hub"]),
        )


class ChunkedHubnessCalibrator:
    """Bounded-memory million-scale hubness calibrator (QB-Norm / CSLS reference-bank statistics).

    Streams `E_source [1,091,712, 512]` in FP16 chunks -> FP32 dot product against `Q_ref [N_ref, 512]`,
    never materializing an `[N, N]` or `[N, N_ref]` full matrix in RAM or VRAM!
    """

    def __init__(self, *, k_hub: int = 15, chunk_size: int = 65536, device: str = "cpu") -> None:
        self.k_hub = max(1, int(k_hub))
        self.chunk_size = max(256, int(chunk_size))
        self.device = torch.device(device)

    @torch.no_grad()
    def compute(
        self,
        E_source: np.ndarray,  # [N_total, D] FP16/FP32 memmap
        ref_query_bank: np.ndarray,  # [N_ref, D] training queries ONLY!
        *,
        active_row_indices: np.ndarray,
        scale_name: str,
    ) -> CorpusHubnessStats:
        act = np.asarray(active_row_indices, dtype=np.int64)
        Q_np = np.asarray(ref_query_bank, dtype=np.float32)
        Q_t = F.normalize(torch.as_tensor(Q_np, dtype=torch.float32, device=self.device), dim=-1)  # [R, D]
        R = int(Q_t.shape[0])
        k_eff = min(self.k_hub, R)
        N_act = int(len(act))

        mean_sim = np.empty((N_act,), dtype=np.float32)
        std_sim = np.empty((N_act,), dtype=np.float32)

        for st in range(0, N_act, self.chunk_size):
            ed = min(N_act, st + self.chunk_size)
            rows = act[st:ed]
            ec = F.normalize(torch.as_tensor(np.asarray(E_source[rows], dtype=np.float32), device=self.device), dim=-1)
            sims = torch.matmul(ec, Q_t.T)  # [chunk, R]
            top_vals = torch.topk(sims, k=k_eff, dim=1).values
            mean_sim[st:ed] = top_vals.mean(dim=1).detach().cpu().numpy()
            std_sim[st:ed] = sims.std(dim=1, unbiased=False).clamp(min=1e-4).detach().cpu().numpy()

        mu = float(np.mean(mean_sim)) if N_act > 0 else 0.0
        sd = float(np.std(mean_sim)) if N_act > 0 else 1.0
        hub_z = ((mean_sim - mu) / max(sd, 1e-6)).astype(np.float32)

        ref_sha = sha256_json({"shape": list(Q_np.shape), "mean_l2": round(float(np.mean(np.linalg.norm(Q_np, axis=1))), 6)})
        return CorpusHubnessStats(
            scale_name=str(scale_name),
            active_row_indices=act,
            hubness_z=hub_z,
            mean_sim=mean_sim,
            std_sim=std_sim,
            ref_bank_sha256=ref_sha,
            k_hub=k_eff,
        )
