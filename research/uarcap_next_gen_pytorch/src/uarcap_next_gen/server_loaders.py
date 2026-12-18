"""Real Ubuntu A6000 Server Model Loaders, Q-Former Cache Resolver, and Non-Blocking GPU Lock.

Strictly reuses the server-verified loading conventions recorded in:
  - `992a6f90`: `ANTIGRAVITY_INTERFACE_HANDOFF.md`, `SERVER_ASSET_REGISTRY.json`
  - `db8c33ce` / `9139e8f8`: `server_backends.py` (`repo_type` compat patch, DDP `module.` strip,
    `local_files_only=True` Vicuna tokenizer, `[16, 32, 768]` checkpoint-bound Q-Former cache).
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .protocol_lock import sha256_file, utc_now_iso

DEFAULT_GPU_LOCK_PATH = "/home/bn/videoufo_research/gpu.lock"


def safe_torch_load(path: str | Path, *, map_location: str = "cpu") -> Any:
    """Version-safe torch.load compatible with BOTH server torch 2.2.0 and local torch 2.6-2.16+."""
    sig = inspect.signature(torch.load)
    if "weights_only" in sig.parameters:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    return torch.load(str(path), map_location=map_location)


def resolve_v42_ptb_scorer_class() -> type:
    """Safely resolve `FrozenPTBCIDErScorer` from `<repo>/research/uarcap_v42_frozen_pilot/src`.

    Fixes the earlier `parents[3]` bug (`scripts/uarcap_next_gen_cli.py` -> `parents[2]` is `research/`!).
    """
    # server_loaders.py sits at <repo>/research/uarcap_next_gen_pytorch/src/uarcap_next_gen/server_loaders.py
    # parents[3] == <repo>/research/!
    research_dir = Path(__file__).resolve().parents[3]
    v42_src = research_dir / "uarcap_v42_frozen_pilot" / "src"
    if not v42_src.exists():
        raise FileNotFoundError(
            f"Cannot locate V4.2 frozen_ptb_scorer source directory at {v42_src}"
        )
    v42_str = str(v42_src)
    if v42_str not in sys.path:
        sys.path.insert(0, v42_str)
    from uarcap_v42_pilot.frozen_ptb_scorer import FrozenPTBCIDErScorer  # type: ignore

    return FrozenPTBCIDErScorer


class NonBlockingGPULock:
    """Respects existing `/home/bn/videoufo_research/gpu.lock`; never preempts or steals from V3/V4.2."""

    def __init__(self, lock_path: str | Path = DEFAULT_GPU_LOCK_PATH, *, authorized: bool = False) -> None:
        self.lock_path = Path(lock_path)
        self.authorized = bool(authorized)
        self._fd: int | None = None

    def __enter__(self) -> "NonBlockingGPULock":
        if not self.authorized:
            raise RuntimeError("GPU_LOCK_DENIED: pass --authorize-gpu explicitly to acquire server GPU lock.")
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            if sys.platform != "win32":
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fd = fd
            os.ftruncate(fd, 0)
            os.write(fd, f"owner=uarcap_next_gen pid={os.getpid()} utc={utc_now_iso()}\n".encode("utf-8"))
            os.fsync(fd)
        except BlockingIOError as exc:
            os.close(fd)
            raise RuntimeError(
                f"GPU_LOCK_BUSY: {self.lock_path} is currently held by another process. Refusing to interrupt."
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


def load_real_xclip_model(
    *,
    xclip_repo_dir: str | Path,
    checkpoint_path: str | Path,
    expected_sha256: str | None = None,
    device: str = "cuda:0",
) -> torch.nn.Module:
    """Load verified server X-CLIP (`k600_16_16.pth`, T=16, prompts_layers=2, mit_layers=1)."""
    ckpt_p = Path(checkpoint_path)
    if expected_sha256 is not None:
        actual = sha256_file(ckpt_p)
        if actual != expected_sha256:
            raise RuntimeError(f"X-CLIP SHA256 mismatch: expected {expected_sha256}, got {actual}")

    repo_str = str(Path(xclip_repo_dir))
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    old_cwd = os.getcwd()
    try:
        os.chdir(repo_str)
        # Compatibility fix (Linux server X-CLIP package): preload `clip` before `models.xclip_all`
        # to avoid circular import models.xclip_all -> models.mit -> clip -> models.xclip -> models.mit.
        import clip as _xclip_clip_pkg  # noqa: F401  # type: ignore
        from models import xclip_all as xclip  # type: ignore

        sd = safe_torch_load(ckpt_p, map_location="cpu")["model"]
        model = xclip.build_model(
            sd,
            T=16,
            droppath=0.0,
            use_checkpoint=False,
            logger=logging.getLogger("uarcap_next_gen_xclip"),
            prompts_alpha=0.1,
            prompts_layers=2,
            use_cache=True,
            mit_layers=1,
            text_batch_size=0,
        )
    finally:
        os.chdir(old_cwd)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_real_evcap_and_vicuna(
    *,
    evcap_repo_root: str | Path,
    evcap_checkpoint_path: str | Path,
    vicuna_dir: str | Path,
    expected_ckpt_sha256: str | None = None,
    device: str = "cuda:0",
) -> tuple[torch.nn.Module, Any, Any]:
    """Load frozen server EVCap + local Vicuna-7B-v1.3 + production `search.beam_search`."""
    ckpt_p = Path(evcap_checkpoint_path)
    if expected_ckpt_sha256 is not None:
        actual = sha256_file(ckpt_p)
        if actual != expected_ckpt_sha256:
            raise RuntimeError(f"EVCap checkpoint SHA256 mismatch: expected {expected_ckpt_sha256}, got {actual}")

    from transformers import LlamaTokenizer

    tok = LlamaTokenizer.from_pretrained(str(vicuna_dir), local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    ev_root = str(Path(evcap_repo_root))
    if ev_root not in sys.path:
        sys.path.insert(0, ev_root)
    old_cwd = os.getcwd()
    try:
        os.chdir(ev_root)
        from models.modeling_llama import LlamaForCausalLM as _ProdLlama  # type: ignore

        if not getattr(_ProdLlama, "_nextgen_repo_type_patched", False):
            _orig = _ProdLlama.from_pretrained.__func__

            def _compat(cls, *args, **kwargs):
                kwargs.pop("repo_type", None)
                return _orig(cls, *args, **kwargs)

            _ProdLlama.from_pretrained = classmethod(_compat)
            _ProdLlama._nextgen_repo_type_patched = True

        from models.old.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality import EVCap  # type: ignore
        import search as evcap_search  # type: ignore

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
            llama_model=str(vicuna_dir),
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
        os.chdir(old_cwd)

    ckpt = safe_torch_load(ckpt_p, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state = {(k[7:] if str(k).startswith("module.") else str(k)): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, evcap_search.beam_search


@torch.no_grad()
def project_qformer_cache_to_llama_visual_embeds(
    evcap_model: torch.nn.Module,
    frame_qformer_16x32x768: np.ndarray,
    *,
    device: str | torch.device = "cuda:0",
) -> torch.Tensor:
    """Convert cached `[16, 32, 768]` per-frame Q-Former features -> `[1, 32, 4096]` Llama visual prefix."""
    dev = torch.device(device)
    arr = np.asarray(frame_qformer_16x32x768, dtype=np.float32)
    if arr.shape != (16, 32, 768):
        raise ValueError(f"Expected frame Q-Former cache shape (16, 32, 768), got {arr.shape}")
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    h = torch.as_tensor(arr, dtype=dtype, device=dev)
    T = int(h.shape[0])
    pos_ids = torch.arange(T, dtype=torch.long, device=dev).unsqueeze(0)
    pos_emb = evcap_model.video_frame_position_embedding(pos_ids)  # [1, T, 768]
    h_pos = h.unsqueeze(0) + pos_emb.unsqueeze(2)
    h_flat = h_pos.reshape(1, T * int(h.shape[1]), int(h.shape[2]))
    frame_atts = torch.ones(h_flat.size()[:-1], dtype=torch.long, device=dev)
    vq_tokens = evcap_model.video_query_tokens.expand(1, -1, -1)
    v_hidden = evcap_model.video_Qformer.bert(
        query_embeds=vq_tokens,
        encoder_hidden_states=h_flat,
        encoder_attention_mask=frame_atts,
        return_dict=True,
    ).last_hidden_state
    return evcap_model.llama_proj(v_hidden)  # [1, 32, 4096]


def resolve_qformer_cache_file(
    video_id: str,
    *,
    checkpoint_sha256: str,
    primary_ckpt_dir: str | Path,
    fallback_dir: str | Path | None = None,
) -> Path:
    vid = str(video_id).strip()
    ckpt8 = str(checkpoint_sha256).strip()[:8]
    p1 = Path(primary_ckpt_dir) / f"{vid}_{ckpt8}.npy"
    if p1.exists():
        return p1
    if fallback_dir is not None:
        p2 = Path(fallback_dir) / f"{vid}.npy"
        if p2.exists():
            return p2
    raise FileNotFoundError(f"Missing verified Q-Former [16,32,768] cache for video_id={vid} (checked {p1})")


def load_videoufo_captions_and_sources_chunked(
    csv_path: str | Path,
    active_row_indices: Sequence[int] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Stream-read `VideoUFO.csv` returning `(clip_ids, source_ids, brief_captions)` ONLY for requested rows.

    Avoids loading all 1.2 GB of unused VideoUFO columns into RAM when only a subset/index is needed.
    """
    import csv

    wanted = set(int(i) for i in active_row_indices) if active_row_indices is not None else None
    max_wanted = max(wanted) if wanted else -1
    clip_ids: list[str] = []
    source_ids: list[str] = []
    captions: list[str] = []

    with Path(csv_path).open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            if wanted is not None:
                if row_idx > max_wanted:
                    break
                if row_idx not in wanted:
                    continue
            cid = str(row.get("ID") or row.get("clip_id") or "").strip()
            src = cid.split(".")[0] if "." in cid else cid
            cap = str(row.get("Brief Caption") or row.get("caption") or "").strip()
            clip_ids.append(cid)
            source_ids.append(src)
            captions.append(cap)
    return clip_ids, source_ids, captions
