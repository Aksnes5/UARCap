"""Frozen-EVCap Teacher-Forcing, Per-Frame Feature Cache & Generation Bridge.

Implements the exact architectural interface verified against
`evcap_external/models/old/evcap_fix_video_llama_xclip_msrvtt_smallcap_quality.py`:

1. Visual encoding cache before frame positional embedding:
   `image [16,3,224,224]` -> `visual_encoder` -> `ln_vision` -> `Qformer.bert`
   -> per-frame queries `H_frames [16, 32, 768]`.
   Replacing a temporal window W=[s, e) BEFORE adding `video_frame_position_embedding(0..15)`
   avoids positional-encoding mismatch and eliminates redundant ViT-g/Q-Former forwards.
2. Exact causal decoder shift for teacher-forcing:
   `inputs_embeds = concat([bos_embeds (1), prompt_embeds (P), target_embeds (T_len)])`.
   `prefix_len = 1 + P`. Target token `t` is predicted by `logits[:, prefix_len + t - 1, :]`.
   Padding tokens are strictly excluded and log-probabilities are averaged only over the
   aligned target event content-token mask `M_T` (identical across all 4 cells).
3. Disk-backed caches for per-frame visual features, teacher-forcing log-likelihoods, and
   generated captions so identical contexts are never recomputed across tasks or restarts.

Also provides a pure-NumPy `LocalToyGeneratorBridge` explicitly tagged
`backend_kind="local_cpu_toy_unit_test_only"` strictly for torch-free Windows unit tests.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, load_json, sha256_file, sha256_json
from .token_budget import RealPromptTokenizer, render_evcap_prompt

STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "and", "or",
        "is", "are", "was", "were", "be", "being", "been", "by", "from", "as",
        "it", "its", "this", "that", "these", "those", "their", "his", "her",
        "there", "here", "into", "onto", "about", "while", "during", "some", "very",
    }
)


def extract_content_words(text: str) -> list[str]:
    return [
        w.lower()
        for w in re.findall(r"[A-Za-z0-9']+", text)
        if w.lower() not in STOPWORDS and len(w) > 1
    ]


def align_content_words_to_subwords(
    caption_text: str,
    target_content_words: Sequence[str],
    tokenizer: RealPromptTokenizer,
) -> dict[str, Any]:
    """Align target content words to exact tokenizer subword positions.

    Handles SentencePiece (`▁` prefix) and BPE (`Ġ` prefix) word boundaries so multi-subword
    content words (e.g., `▁volley` + `ball`) have EVERY constituent subword masked True.
    """
    token_ids = tokenizer.encode(caption_text.strip())
    token_strs = tokenizer.convert_ids_to_tokens(token_ids)
    target_set = {w.lower().strip() for w in target_content_words if w and w.strip()}

    # Group contiguous subwords into word spans
    word_spans: list[tuple[str, list[int]]] = []
    cur_chars: list[str] = []
    cur_indices: list[int] = []

    def _flush() -> None:
        if cur_indices:
            word = re.sub(r"[^a-z0-9']", "", "".join(cur_chars).lower())
            word_spans.append((word, list(cur_indices)))
            cur_chars.clear()
            cur_indices.clear()

    for idx, piece in enumerate(token_strs):
        if piece in {"<pad>", "<s>", "</s>", "<unk>"}:
            _flush()
            continue
        is_new_word = piece.startswith("▁") or piece.startswith("Ġ") or idx == 0
        clean = piece.lstrip("▁Ġ")
        # Pure punctuation starts its own boundary
        if clean and not re.search(r"[A-Za-z0-9]", clean):
            _flush()
            continue
        if is_new_word and cur_indices:
            _flush()
        cur_chars.append(clean)
        cur_indices.append(idx)
    _flush()

    mask = [False] * len(token_ids)
    aligned_words: list[str] = []
    for word, idxs in word_spans:
        if word and word in target_set:
            aligned_words.append(word)
            for i in idxs:
                mask[i] = True

    # Fallback: if no specific subset matched, align all non-stopword content words
    if not any(mask) and word_spans:
        for word, idxs in word_spans:
            if word and word not in STOPWORDS and len(word) > 1:
                aligned_words.append(word)
                for i in idxs:
                    mask[i] = True

    return {
        "caption_text": caption_text.strip(),
        "token_ids": token_ids,
        "token_strs": token_strs,
        "target_mask": mask,
        "n_tokens": len(token_ids),
        "n_masked_tokens": sum(1 for m in mask if m),
        "aligned_words": aligned_words,
        "mask_sha256": sha256_json({"token_ids": token_ids, "target_mask": mask}),
    }


def compute_masked_causal_log_likelihood_numpy(
    logits: np.ndarray,
    prefix_len: int,
    target_ids: Sequence[int],
    target_mask: Sequence[bool],
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Exact causal-shifted masked average conditional log-likelihood (NumPy reference).

    Input `logits` has shape `[seq_len, vocab_size]` where sequence is
    `[BOS, prompt_tokens..., target_tokens...]`.
    Token `target_ids[t]` sits at sequence index `prefix_len + t`, so it MUST be
    predicted from `logits[prefix_len + t - 1]`.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [seq_len, vocab], got {logits.shape}")
    t_len = len(target_ids)
    if len(target_mask) != t_len:
        raise ValueError("target_mask length must match target_ids length")
    if prefix_len < 1:
        raise ValueError(f"prefix_len must be >= 1 (BOS required), got {prefix_len}")
    if logits.shape[0] < prefix_len + t_len:
        raise ValueError(
            f"Logits length {logits.shape[0]} < prefix_len({prefix_len}) + target_len({t_len})"
        )

    shift_logits = logits[prefix_len - 1 : prefix_len + t_len - 1, :].astype(np.float64)
    # Numerically stable log_softmax
    max_l = np.max(shift_logits, axis=-1, keepdims=True)
    log_probs = shift_logits - max_l - np.log(np.sum(np.exp(shift_logits - max_l), axis=-1, keepdims=True))

    selected_lps: list[float] = []
    n_pad_excluded = 0
    for t, (tid, keep) in enumerate(zip(target_ids, target_mask)):
        if int(tid) == int(pad_token_id):
            n_pad_excluded += 1
            continue
        if keep:
            selected_lps.append(float(log_probs[t, int(tid)]))

    if not selected_lps:
        raise ValueError("Zero valid non-padding masked target tokens available for log-likelihood.")

    return {
        "mean_log_likelihood": float(np.mean(selected_lps)),
        "sum_log_likelihood": float(np.sum(selected_lps)),
        "n_valid_tokens": len(selected_lps),
        "n_pad_excluded": n_pad_excluded,
        "prefix_len": int(prefix_len),
        "shift_verified": True,
    }


@dataclass
class TeacherForcingResult:
    mean_log_likelihood: float
    sum_log_likelihood: float
    n_valid_tokens: int
    n_pad_excluded: int
    cache_hit: bool
    cache_key: str
    backend_kind: str


class DiskCacheStore:
    """Lightweight deterministic JSON cache for TF scores and generated captions."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, dict[str, Any]] = {}

    def _path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key[:2]}" / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if key in self._mem:
            return self._mem[key]
        p = self._path_for(key)
        if p.exists():
            data = load_json(p)
            self._mem[key] = data
            return data
        return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        self._mem[key] = value
        atomic_write_json(self._path_for(key), value)


class BaseGeneratorBridge:
    """Abstract interface shared by real GPU EVCap bridge and local CPU unit-test bridge."""

    backend_kind: str = "abstract"
    model_identity_sha256: str = "UNSET"
    precision_mode: str = "fp16"

    def make_tf_cache_key(
        self,
        video_id: str,
        visual_variant_id: str,
        evidence_captions: Sequence[str],
        target_ids: Sequence[int],
        target_mask: Sequence[bool],
    ) -> str:
        return sha256_json(
            {
                "video_id": video_id,
                "visual_variant_id": visual_variant_id,
                "evidence_captions": [str(c).strip() for c in evidence_captions],
                "target_ids": [int(x) for x in target_ids],
                "target_mask": [bool(x) for x in target_mask],
                "model_identity_sha256": self.model_identity_sha256,
                "precision_mode": self.precision_mode,
                "backend_kind": self.backend_kind,
            }
        )

    def make_gen_cache_key(
        self,
        video_id: str,
        evidence_captions: Sequence[str],
        decode_cfg: Mapping[str, Any],
    ) -> str:
        return sha256_json(
            {
                "video_id": video_id,
                "evidence_captions": [str(c).strip() for c in evidence_captions],
                "decode_cfg": dict(decode_cfg),
                "model_identity_sha256": self.model_identity_sha256,
                "precision_mode": self.precision_mode,
                "backend_kind": self.backend_kind,
            }
        )

    def score_teacher_forcing(
        self,
        video_id: str,
        visual_variant_id: str,
        frame_features: np.ndarray,
        evidence_captions: Sequence[str],
        target_ids: Sequence[int],
        target_mask: Sequence[bool],
        tokenizer: RealPromptTokenizer,
    ) -> TeacherForcingResult:
        raise NotImplementedError

    def generate_caption(
        self,
        video_id: str,
        frame_features: np.ndarray,
        evidence_captions: Sequence[str],
        *,
        decode_cfg: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class LocalToyGeneratorBridge(BaseGeneratorBridge):
    """Deterministic torch-free generator bridge STRICTLY for local Windows CPU unit tests.

    Computes real softmax logits of shape `[prefix_len + target_len, vocab_size]` whose
    token probabilities depend sensitively on BOTH visual frame features and evidence text
    overlap, exercising exact causal decoder shift, padding exclusion, and disk caching.
    NEVER presented as real EVCap GPU evaluation.
    """

    backend_kind = "local_cpu_toy_unit_test_only"

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        vocab_size: int = 512,
        seed: int = 42,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.seed = int(seed)
        self.precision_mode = "fp64_cpu_toy"
        self.model_identity_sha256 = sha256_json({"toy": True, "vocab": vocab_size, "seed": seed})
        self.tf_cache = DiskCacheStore(Path(cache_dir) / "tf_cache") if cache_dir else None
        self.gen_cache = DiskCacheStore(Path(cache_dir) / "gen_cache") if cache_dir else None
        self.n_tf_forwards = 0
        self.n_gen_forwards = 0

    def _build_logits(
        self,
        frame_features: np.ndarray,
        evidence_captions: Sequence[str],
        prefix_len: int,
        target_ids: Sequence[int],
        tokenizer: RealPromptTokenizer,
    ) -> np.ndarray:
        seq_len = prefix_len + len(target_ids)
        logits = np.full((seq_len, self.vocab_size), -2.0, dtype=np.float64)

        # Visual signal vector from frame_features (mean over temporal & token dims)
        v_vec = np.asarray(frame_features, dtype=np.float64).reshape(-1)
        v_norm = float(np.linalg.norm(v_vec)) + 1e-8
        v_mean = float(np.mean(v_vec))
        # Split temporal energy (first half vs second half) so window swaps produce genuine visual delta
        half = max(1, frame_features.shape[0] // 2)
        event_energy = float(np.mean(frame_features[:half])) - float(np.mean(frame_features[half:]))

        ev_tokens = set()
        for cap in evidence_captions:
            ev_tokens.update(tokenizer.encode(cap))

        for t, tid in enumerate(target_ids):
            pos = prefix_len + t - 1  # causal shift position
            tid_mod = int(tid) % self.vocab_size
            in_ev = 1.0 if int(tid) in ev_tokens else 0.0
            # Event-dependent interaction term: evidence helps specifically when event_energy > 0
            interaction = 1.4 * in_ev * math.tanh(event_energy * 2.0) + 0.35 * in_ev + 0.25 * math.tanh(v_mean)
            # Base deterministic hash noise per token
            h_val = (int(hashlib.sha256(f"{self.seed}:{tid}:{t}".encode()).hexdigest()[:8], 16) % 100) / 100.0
            logits[pos, tid_mod] = -0.2 + interaction + 0.1 * h_val + 0.05 * math.sin(v_norm)
        return logits

    def score_teacher_forcing(
        self,
        video_id: str,
        visual_variant_id: str,
        frame_features: np.ndarray,
        evidence_captions: Sequence[str],
        target_ids: Sequence[int],
        target_mask: Sequence[bool],
        tokenizer: RealPromptTokenizer,
    ) -> TeacherForcingResult:
        key = self.make_tf_cache_key(video_id, visual_variant_id, evidence_captions, target_ids, target_mask)
        if self.tf_cache is not None:
            hit = self.tf_cache.get(key)
            if hit is not None:
                return TeacherForcingResult(
                    mean_log_likelihood=float(hit["mean_log_likelihood"]),
                    sum_log_likelihood=float(hit["sum_log_likelihood"]),
                    n_valid_tokens=int(hit["n_valid_tokens"]),
                    n_pad_excluded=int(hit["n_pad_excluded"]),
                    cache_hit=True,
                    cache_key=key,
                    backend_kind=self.backend_kind,
                )

        self.n_tf_forwards += 1
        prompt_text = render_evcap_prompt(evidence_captions, tokenizer.prompt_template)
        prefix_len = 1 + max(1, len(tokenizer.encode(prompt_text)))
        logits = self._build_logits(frame_features, evidence_captions, prefix_len, target_ids, tokenizer)
        res = compute_masked_causal_log_likelihood_numpy(
            logits=logits,
            prefix_len=prefix_len,
            target_ids=[int(t) % self.vocab_size for t in target_ids],
            target_mask=target_mask,
            pad_token_id=tokenizer.pad_token_id,
        )
        if self.tf_cache is not None:
            self.tf_cache.put(key, res)
        return TeacherForcingResult(
            mean_log_likelihood=res["mean_log_likelihood"],
            sum_log_likelihood=res["sum_log_likelihood"],
            n_valid_tokens=res["n_valid_tokens"],
            n_pad_excluded=res["n_pad_excluded"],
            cache_hit=False,
            cache_key=key,
            backend_kind=self.backend_kind,
        )

    def generate_caption(
        self,
        video_id: str,
        frame_features: np.ndarray,
        evidence_captions: Sequence[str],
        *,
        decode_cfg: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = dict(decode_cfg or {"num_beams": 3, "max_new_tokens": 30, "seed": self.seed})
        key = self.make_gen_cache_key(video_id, evidence_captions, cfg)
        if self.gen_cache is not None:
            hit = self.gen_cache.get(key)
            if hit is not None:
                out = dict(hit)
                out["cache_hit"] = True
                return out

        t0 = time.perf_counter()
        self.n_gen_forwards += 1
        # Produce deterministic caption combining visual-aligned evidence tokens
        words: list[str] = []
        for cap in evidence_captions[:2]:
            words.extend(extract_content_words(cap)[:4])
        uniq = list(dict.fromkeys(words))[:6]
        caption = "a video showing " + (" ".join(uniq) if uniq else "an activity")
        rec = {
            "video_id": video_id,
            "caption": caption,
            "latency_sec": round(time.perf_counter() - t0, 6),
            "peak_vram_gib": 0.0,
            "cache_hit": False,
            "cache_key": key,
            "backend_kind": self.backend_kind,
        }
        if self.gen_cache is not None:
            self.gen_cache.put(key, rec)
        return rec


class RealEVCapGeneratorBridge(BaseGeneratorBridge):
    """Production Frozen-EVCap GPU Bridge for Ubuntu RTX A6000 48GB execution.

    Requires PyTorch + CUDA + certified local Vicuna-7B-v1.3 + EVCap checkpoint.
    Enforces `model.eval()`, fixed seeds, mixed precision (`bf16`/`fp16`), cached
    per-frame Q-Former features `[16, 32, 768]`, exact causal shift, and disk caches.
    """

    backend_kind = "real_frozen_evcap_gpu"

    def __init__(
        self,
        evcap_model: Any,
        tokenizer: RealPromptTokenizer,
        checkpoint_path: str | Path,
        cache_dir: str | Path,
        *,
        device: str = "cuda:0",
        precision_mode: str = "fp16",
        seed: int = 42,
    ) -> None:
        import torch  # type: ignore

        self.torch = torch
        self.model = evcap_model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.precision_mode = precision_mode
        self.seed = int(seed)
        self.checkpoint_path = str(checkpoint_path)
        self.model_identity_sha256 = (
            sha256_file(checkpoint_path) if Path(checkpoint_path).exists() else "UNKNOWN_CKPT"
        )

        # Enforce deterministic eval mode across entire frozen generator
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model_eval_called = True
        self.feature_cache_dir = Path(cache_dir) / "frame_qformer_cache"
        self.feature_cache_dir.mkdir(parents=True, exist_ok=True)
        self.tf_cache = DiskCacheStore(Path(cache_dir) / "tf_cache")
        self.gen_cache = DiskCacheStore(Path(cache_dir) / "gen_cache")

    def _autocast_ctx(self):
        dtype = self.torch.bfloat16 if self.precision_mode == "bf16" else self.torch.float16
        return self.torch.cuda.amp.autocast(enabled=(self.device.type == "cuda"), dtype=dtype)

    def extract_or_load_frame_qformer_queries(
        self,
        video_id: str,
        raw_frames_tensor: Any | None = None,
    ) -> np.ndarray:
        """Return per-frame Q-Former outputs `[16, 32, 768]` BEFORE frame position embeddings."""
        cache_file = self.feature_cache_dir / f"{video_id}_{self.model_identity_sha256[:12]}.npy"
        if cache_file.exists():
            return np.load(cache_file)

        if raw_frames_tensor is None:
            raise FileNotFoundError(
                f"Cached frame Q-Former queries missing for {video_id} and no raw_frames_tensor provided."
            )

        torch = self.torch
        with torch.no_grad(), self._autocast_ctx():
            # raw_frames_tensor: [16, 3, 224, 224]
            imgs = raw_frames_tensor.to(self.device)
            if imgs.ndim == 5:
                imgs = imgs.squeeze(0)
            image_embeds = self.model.ln_vision(self.model.visual_encoder(imgs))
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)
            query_tokens = self.model.query_tokens.expand(image_embeds.shape[0], -1, -1)
            q_out = self.model.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            ).last_hidden_state  # [16, 32, 768]
            arr = q_out.detach().to(torch.float16).cpu().numpy()

        tmp = cache_file.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(cache_file)
        return arr

    def project_frame_queries_to_llama(self, frame_queries_np: np.ndarray) -> tuple[Any, Any]:
        """Run `video_frame_position_embedding` -> `video_Qformer` -> `llama_proj` on `[16, 32, 768]`.

        Applying frame positional embeddings AFTER any temporal window swap preserves clean
        positional alignment across all 16 frame slots.
        """
        torch = self.torch
        with torch.no_grad(), self._autocast_ctx():
            h = torch.from_numpy(np.asarray(frame_queries_np)).to(self.device)
            if h.ndim == 3:
                h = h.unsqueeze(0)  # [1, 16, 32, 768]
            bs, t_frames, n_q, dim = h.shape
            pos_ids = torch.arange(t_frames, dtype=torch.long, device=self.device)
            pos_ids = pos_ids.unsqueeze(0).expand(bs, -1)
            pos_emb = self.model.video_frame_position_embedding(pos_ids).unsqueeze(-2)  # [1, 16, 1, 768]
            h = (h + pos_emb).reshape(bs, t_frames * n_q, dim)
            frame_atts = torch.ones(h.size()[:-1], dtype=torch.long, device=self.device)
            vq_tokens = self.model.video_query_tokens.expand(bs, -1, -1)
            v_hidden = self.model.video_Qformer.bert(
                query_embeds=vq_tokens,
                encoder_hidden_states=h,
                encoder_attention_mask=frame_atts,
                return_dict=True,
            ).last_hidden_state
            proj = self.model.llama_proj(v_hidden)
            atts = torch.ones(proj.size()[:-1], dtype=torch.long, device=self.device)
            return proj, atts

    def _build_prompt_embeds(
        self,
        frame_features: np.ndarray,
        evidence_captions: Sequence[str],
    ) -> tuple[Any, Any, int]:
        torch = self.torch
        img_embeds, atts_img = self.project_frame_queries_to_llama(frame_features)
        prompt_text = render_evcap_prompt(evidence_captions, self.tokenizer.prompt_template)
        p_before, p_after = prompt_text.split("<VideoHere>")
        tok = self.tokenizer.raw_tokenizer
        emb_layer = self.model.llama_model.model.embed_tokens

        with torch.no_grad(), self._autocast_ctx():
            before_ids = tok(p_before, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            after_ids = tok(p_after, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            bos_ids = torch.full((1, 1), self.tokenizer.bos_token_id, dtype=torch.long, device=self.device)
            bos_emb = emb_layer(bos_ids)
            before_emb = emb_layer(before_ids)
            after_emb = emb_layer(after_ids)
            prompt_embeds = torch.cat([bos_emb, before_emb, img_embeds, after_emb], dim=1)
            prompt_atts = torch.ones(prompt_embeds.size()[:-1], dtype=torch.long, device=self.device)
            return prompt_embeds, prompt_atts, int(prompt_embeds.shape[1])

    def score_teacher_forcing(
        self,
        video_id: str,
        visual_variant_id: str,
        frame_features: np.ndarray,
        evidence_captions: Sequence[str],
        target_ids: Sequence[int],
        target_mask: Sequence[bool],
        tokenizer: RealPromptTokenizer,
    ) -> TeacherForcingResult:
        key = self.make_tf_cache_key(video_id, visual_variant_id, evidence_captions, target_ids, target_mask)
        hit = self.tf_cache.get(key)
        if hit is not None:
            return TeacherForcingResult(
                mean_log_likelihood=float(hit["mean_log_likelihood"]),
                sum_log_likelihood=float(hit["sum_log_likelihood"]),
                n_valid_tokens=int(hit["n_valid_tokens"]),
                n_pad_excluded=int(hit["n_pad_excluded"]),
                cache_hit=True,
                cache_key=key,
                backend_kind=self.backend_kind,
            )

        torch = self.torch
        with torch.no_grad(), self._autocast_ctx():
            prompt_embeds, prompt_atts, prefix_len = self._build_prompt_embeds(frame_features, evidence_captions)
            t_ids = torch.tensor([list(target_ids)], dtype=torch.long, device=self.device)
            t_emb = self.model.llama_model.model.embed_tokens(t_ids)
            t_atts = (t_ids != int(tokenizer.pad_token_id)).long()

            inputs_embeds = torch.cat([prompt_embeds, t_emb], dim=1)
            attention_mask = torch.cat([prompt_atts, t_atts], dim=1)

            outputs = self.model.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
            )
            # Exact causal shift: target token t is predicted by logits[:, prefix_len + t - 1, :]
            t_len = len(target_ids)
            shift_logits = outputs.logits[0, prefix_len - 1 : prefix_len + t_len - 1, :].float()
            log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)

            valid_vals: list[float] = []
            n_pad_excluded = 0
            for t, (tid, keep) in enumerate(zip(target_ids, target_mask)):
                if int(tid) == int(tokenizer.pad_token_id):
                    n_pad_excluded += 1
                    continue
                if keep:
                    valid_vals.append(float(log_probs[t, int(tid)].item()))

        if not valid_vals:
            raise ValueError(f"No valid non-padding target tokens for {video_id}")

        res = {
            "mean_log_likelihood": float(np.mean(valid_vals)),
            "sum_log_likelihood": float(np.sum(valid_vals)),
            "n_valid_tokens": len(valid_vals),
            "n_pad_excluded": n_pad_excluded,
            "prefix_len": prefix_len,
            "shift_verified": True,
        }
        self.tf_cache.put(key, res)
        return TeacherForcingResult(
            mean_log_likelihood=res["mean_log_likelihood"],
            sum_log_likelihood=res["sum_log_likelihood"],
            n_valid_tokens=res["n_valid_tokens"],
            n_pad_excluded=res["n_pad_excluded"],
            cache_hit=False,
            cache_key=key,
            backend_kind=self.backend_kind,
        )

    def generate_caption(
        self,
        video_id: str,
        frame_features: np.ndarray,
        evidence_captions: Sequence[str],
        *,
        decode_cfg: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = {
            "num_beams": 3,
            "max_new_tokens": 30,
            "min_length": 1,
            "do_sample": False,
            "repetition_penalty": 1.0,
            "length_penalty": 1.0,
            "seed": self.seed,
        }
        if decode_cfg:
            cfg.update(dict(decode_cfg))

        key = self.make_gen_cache_key(video_id, evidence_captions, cfg)
        hit = self.gen_cache.get(key)
        if hit is not None:
            out = dict(hit)
            out["cache_hit"] = True
            return out

        torch = self.torch
        torch.manual_seed(int(cfg["seed"]))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(cfg["seed"]))
            torch.cuda.reset_peak_memory_stats(self.device)

        t0 = time.perf_counter()
        with torch.no_grad(), self._autocast_ctx():
            prompt_embeds, prompt_atts, _ = self._build_prompt_embeds(frame_features, evidence_captions)
            out_ids = self.model.llama_model.generate(
                inputs_embeds=prompt_embeds,
                attention_mask=prompt_atts,
                max_new_tokens=int(cfg["max_new_tokens"]),
                min_length=int(cfg["min_length"]),
                num_beams=int(cfg["num_beams"]),
                do_sample=bool(cfg["do_sample"]),
                repetition_penalty=float(cfg["repetition_penalty"]),
                length_penalty=float(cfg["length_penalty"]),
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            caption = self.tokenizer.raw_tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
            caption = caption.split("\n")[0].strip()

        latency = round(time.perf_counter() - t0, 4)
        peak_vram = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3)
            if self.device.type == "cuda"
            else 0.0
        )
        rec = {
            "video_id": video_id,
            "caption": caption,
            "latency_sec": latency,
            "peak_vram_gib": peak_vram,
            "cache_hit": False,
            "cache_key": key,
            "backend_kind": self.backend_kind,
        }
        self.gen_cache.put(key, rec)
        return rec
