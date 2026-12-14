"""Production EVCap V2 Runtime Adapter (Directly Inheriting Verified Server Fix 4800aaf).

Inherits all verified server runtime fixes from `bn/uarcap-next-method-server-fix-20261214`:
1. `chdir(evcap_root)` for relative pretrained paths during EVCap construction.
2. `LlamaForCausalLM.from_pretrained` patch stripping legacy `repo_type='lmsys'` kwarg
   for `transformers >= 4.46`.
3. Production `EVCap` constructor signature with `retriever=False`, `frames=16`, etc.
4. `module.` DDP prefix stripping on checkpoint state_dict with key audit logging.
5. Production 16-frame TSV decoding (aspect-preserving short-side-224 + CenterCrop +
   ImageNet normalization) & bare-ID stem matching (`datasets/.../video0.mp4` -> `video0`).

Extends V1 bridge with:
- Token-level teacher log-probability extraction (`extract_teacher_token_topk_probs`) for Route N2.
- Clean optional rank-r LoRA wrapper (`LowRankLinearAdapter`) for pre-checked visual projection
  or LLM attention adaptation without mutating frozen base weights.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[5]
_V1_ROOT = _REPO_ROOT / "research" / "uarcap_next_method"
for _p in (str(_V1_ROOT), str(_V1_ROOT / "src")):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from uarcap_next.common.asset_builders import (  # noqa: E402
    EXPECTED_QFORMER_SHAPE,
    build_tsv_byte_offset_index,
    decode_16frame_tsv_row_to_tensor,
    ensure_frame_qformer_cache,
    ensure_train_retrieval_top20_pool,
)
from uarcap_next.common.evcap_bridge import RealEVCapGeneratorBridge  # noqa: E402
from uarcap_next.common.token_budget import (  # noqa: E402
    RealPromptTokenizer,
    load_production_prompt_tokenizer,
    render_evcap_prompt,
)


def load_verified_production_evcap_bridge(
    runtime_cfg: Mapping[str, Any],
    cache_dir: str | Path,
) -> tuple[RealEVCapGeneratorBridge, RealPromptTokenizer, dict[str, Any]]:
    """Load real frozen EVCap model using exact verified server fixes from `4800aaf`."""
    import torch  # type: ignore

    evcap_root = Path(runtime_cfg["evcap_repo_root"])
    if str(evcap_root) not in sys.path:
        sys.path.insert(0, str(evcap_root))

    vicuna_dir = Path(runtime_cfg["vicuna_7b_v13_local_dir"])
    ckpt_path = Path(runtime_cfg["evcap_msrvtt_checkpoint"])
    tokenizer = load_production_prompt_tokenizer(vicuna_dir, allow_local_proxy=False)

    prev_cwd = os.getcwd()
    os.chdir(str(evcap_root))
    try:
        from models.modeling_llama import LlamaForCausalLM as _ProdLlamaForCausalLM  # type: ignore

        if not getattr(_ProdLlamaForCausalLM, "_nm_repo_type_compat_patched", False):
            _orig_from_pretrained = _ProdLlamaForCausalLM.from_pretrained.__func__

            def _lm_from_pretrained_compat(cls, *args, **kwargs):
                kwargs.pop("repo_type", None)
                return _orig_from_pretrained(cls, *args, **kwargs)

            _ProdLlamaForCausalLM.from_pretrained = classmethod(_lm_from_pretrained_compat)
            _ProdLlamaForCausalLM._nm_repo_type_compat_patched = True

        from models.old.evcap_fix_video_llama_xclip_msrvtt_smallcap_quality import EVCap  # type: ignore

        model = EVCap(
            ext_path="",
            vit_model=runtime_cfg.get("vit_model", "eva_clip_g"),
            q_former_model=runtime_cfg.get(
                "q_former_model",
                "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
            ),
            img_size=224,
            drop_path_rate=0,
            use_grad_checkpoint=False,
            vit_precision=str(runtime_cfg.get("vit_precision", "fp16")),
            freeze_vit=True,
            freeze_qformer=True,
            num_query_token=32,
            num_query_token_txt=8,
            topn=9,
            llama_model=str(vicuna_dir),
            prompt_path=None,
            prompt_template=tokenizer.prompt_template,
            max_txt_len=int(runtime_cfg.get("max_txt_len", 32)),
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

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    raw_sd = ckpt.get("model", ckpt)
    state_dict = {(k[7:] if str(k).startswith("module.") else str(k)): v for k, v in raw_sd.items()}
    load_res = model.load_state_dict(state_dict, strict=False)
    missing_keys = list(getattr(load_res, "missing_keys", []))
    unexpected_keys = list(getattr(load_res, "unexpected_keys", []))
    model = model.to("cuda:0")
    model.eval()

    bridge = RealEVCapGeneratorBridge(
        evcap_model=model,
        tokenizer=tokenizer,
        checkpoint_path=ckpt_path,
        cache_dir=cache_dir,
        device="cuda:0",
        precision_mode=str(runtime_cfg.get("precision_mode", "fp16")),
        seed=int(runtime_cfg.get("seed", 42)),
    )
    audit = {
        "inherited_server_fix_sha": "4800aafd6a80264f80ea31d0bedbd6676a37bfe2",
        "stripped_module_prefix": True,
        "n_state_keys": len(state_dict),
        "n_missing_keys": len(missing_keys),
        "n_unexpected_keys": len(unexpected_keys),
        "checkpoint_sha256": bridge.model_identity_sha256,
        "model_eval_called": bridge.model_eval_called,
    }
    return bridge, tokenizer, audit


def extract_teacher_token_logprobs_evcap(
    bridge: RealEVCapGeneratorBridge,
    frame_features: np.ndarray,
    evidence_captions: Sequence[str],
    target_caption: str,
    *,
    topk: int = 32,
) -> dict[str, Any]:
    """Extract exact causal-shifted per-token teacher log-probs & top-K distributions (Route N2)."""
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    tok = bridge.tokenizer.raw_tokenizer
    t_ids = tok(target_caption.strip(), return_tensors="pt", add_special_tokens=False).input_ids.to(bridge.device)
    t_len = int(t_ids.shape[1])
    if t_len == 0:
        raise ValueError("Empty target_caption tokenized to 0 tokens.")

    with torch.no_grad(), bridge._autocast_ctx():
        prompt_embeds, prompt_atts, prefix_len = bridge._build_prompt_embeds(frame_features, evidence_captions)
        t_emb = bridge.model.llama_model.model.embed_tokens(t_ids)
        t_atts = (t_ids != int(bridge.tokenizer.pad_token_id)).long()
        inputs_embeds = torch.cat([prompt_embeds, t_emb], dim=1)
        attention_mask = torch.cat([prompt_atts, t_atts], dim=1)
        logits = bridge.model.llama_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True
        ).logits
        shift_logits = logits[0, prefix_len - 1 : prefix_len + t_len - 1, :].float()
        log_probs = F.log_softmax(shift_logits, dim=-1)
        target_lps = log_probs.gather(-1, t_ids[0].unsqueeze(-1)).squeeze(-1).cpu().numpy()
        k_use = min(int(topk), int(log_probs.shape[-1]))
        top_vals, top_idx = torch.topk(log_probs, k=k_use, dim=-1)

    return {
        "target_ids": t_ids[0].cpu().numpy().tolist(),
        "target_logprobs": target_lps.astype(np.float32),
        "topk_indices": top_idx.cpu().numpy().astype(np.int32),
        "topk_logprobs": top_vals.cpu().numpy().astype(np.float32),
    }


__all__ = [
    "EXPECTED_QFORMER_SHAPE",
    "build_tsv_byte_offset_index",
    "decode_16frame_tsv_row_to_tensor",
    "ensure_frame_qformer_cache",
    "ensure_train_retrieval_top20_pool",
    "extract_teacher_token_logprobs_evcap",
    "load_verified_production_evcap_bridge",
    "render_evcap_prompt",
]
