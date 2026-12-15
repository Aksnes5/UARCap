"""Stage 4: Generator Interface, Exact Model Input Token Counter, Config Freeze, and Dual-Identity Cache.

Fixes the verified preflight discrepancy (`GENERATOR_INTERFACE_REGISTRY.json`):
- Legacy `count_full_prompt_tokens` counted raw text string tokens (incl. `<VideoHere>` as text,
  omitting 32 projected visual tokens; sample `video2364`: 68 vs actual 99/100).
- Implements exact model input token counting matching `RealEVCapGeneratorBridge._build_prompt_embeds`
  and `EVCap.prompt_wrap`:
    `total_input_tokens = bos_tokens(1) + len(tok(p_before, add_special_tokens=False)) + visual_tokens(32) + len(tok(p_after, add_special_tokens=False))`
- Strictly separates:
  1. `raw_list_identity_key`: raw ordered retrieval list (for PL probability & statistics — NEVER renormalized on fallback).
  2. `effective_input_identity_key`: exact rendered prompt + video + frames + full weights + template + tokenizer + precision + decode config (for deterministic cache reuse).
- Explicitly rejects legacy V1/V2 cache entries lacking required identity fields.
- Explicitly enforces `CONFIG_FREEZE_REQUIRED` until exact template bytes, decoder engine (`search.py` 5-beam vs V2 3-beam),
  and decode reserve are verified and locked without mixing configurations.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .atomic_io import atomic_write_json, read_json, sha256_json, sha256_text, utc_now_iso
from .protocol import SLATE_K, TOP_RERANK_POOL

# Exact templates verified in GENERATOR_INTERFACE_REGISTRY.json (992a6f90)
ORIGINAL_PRODUCTION_PROMPT_TEMPLATE = (
    "<Video><VideoHere></Video> \n"
    "Similar videos show \n"
    "{}.\n"
    "This video shows\n"
)
ORIGINAL_PRODUCTION_PROMPT_SHA256 = "119769a19d782a6c61394c013e5d38a815fe3e9a8ca3baae87698f2c819ae4dc"

LEGACY_V2_DEFAULT_PROMPT_TEMPLATE = (
    "<Video><VideoHere></Video> \n"
    "Similar videos show \n"
    "{}.\n"
    "This video shows"
)
LEGACY_V2_DEFAULT_PROMPT_SHA256 = "41c1ca640f9bf7f14529697a7f5f60cc7ca9b081cb12da54b7b589c38ddca115"

VIDEO_PLACEHOLDER = "<VideoHere>"
DEFAULT_VISUAL_TOKENS = 32
DEFAULT_BOS_TOKENS = 1
DEFAULT_CONTEXT_WINDOW = 2048

V42_CACHE_SCHEMA_VERSION = "uarcap_v42_gen_cache_v1"
REQUIRED_V42_CACHE_IDENTITY_FIELDS = (
    "cache_schema_version",
    "video_id",
    "frame_features_sha256",
    "full_model_weights_sha256",
    "prompt_template_sha256",
    "tokenizer_sha256",
    "effective_prompt_sha256",
    "precision_mode",
    "decode_cfg",
)


def render_evcap_prompt(
    captions: Sequence[str],
    prompt_template: str = ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
) -> str:
    """Exact smallcap prompt renderer preserving template bytes (incl. trailing newline!)."""
    cleaned = [str(c).strip() for c in captions if str(c).strip()]
    cap_block = ("\n" + "\n".join(cleaned)) if cleaned else ""
    if "{}" in prompt_template:
        return prompt_template.format(cap_block)
    return prompt_template


class ExactNewlineAwareLocalTokenizer:
    """Deterministic offline tokenizer for torch-free CPU unit tests.

    Unlike legacy whitespace-stripping mocks, explicitly emits a dedicated token for `\\n`
    so trailing-newline sensitivity (`100` vs `99` tokens) is faithfully tested on CPU!
    Strictly labeled `local_cpu_test_only_not_vicuna`.
    """

    def __init__(self) -> None:
        self.provenance = "local_cpu_test_only_not_vicuna"
        self.is_real_vicuna = False
        self.tokenizer_sha256 = sha256_text("ExactNewlineAwareLocalTokenizer_v1")
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self._vocab: dict[str, int] = {"<pad>": 0, "<s>": 1, "</s>": 2, "<0x0A>": 13}

    def _tok_id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = len(self._vocab) + 100
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens: list[str] = []
        for tok in re.findall(r"\n|<[^>]+>|[A-Za-z]+|[0-9]+|[^\s\w]", text):
            if tok == "\n":
                tokens.append("<0x0A>")
            else:
                low = tok.lower()
                if low.isalpha() and len(low) > 7:
                    tokens.append("▁" + low[:4])
                    tokens.append(low[4:])
                else:
                    tokens.append("▁" + low)
        ids = [self._tok_id(t) for t in tokens]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids


@dataclass(frozen=True)
class ModelInputTokenCount:
    bos_tokens: int
    before_tokens: int
    visual_tokens: int
    after_tokens: int
    total_model_input_tokens: int
    rendered_prompt: str
    rendered_prompt_sha256: str
    template_sha256: str
    has_trailing_newline: bool


def count_exact_model_input_tokens(
    captions: Sequence[str],
    tokenizer: Any,
    *,
    prompt_template: str = ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
    visual_tokens: int = DEFAULT_VISUAL_TOKENS,
    bos_tokens: int = DEFAULT_BOS_TOKENS,
) -> ModelInputTokenCount:
    """Exact model input sequence length matching EVCap `_build_prompt_embeds` & `prompt_wrap`:

    `total = bos_tokens + len(tok(p_before, add_special_tokens=False)) + visual_tokens + len(tok(p_after, add_special_tokens=False))`
    """
    rendered = render_evcap_prompt(captions, prompt_template)
    if VIDEO_PLACEHOLDER not in rendered:
        raise ValueError(f"Prompt template missing required placeholder {VIDEO_PLACEHOLDER!r}")
    p_before, p_after = rendered.split(VIDEO_PLACEHOLDER, 1)

    if hasattr(tokenizer, "encode"):
        try:
            before_ids = tokenizer.encode(p_before, add_special_tokens=False)
            after_ids = tokenizer.encode(p_after, add_special_tokens=False)
        except TypeError:
            before_ids = tokenizer.encode(p_before)
            after_ids = tokenizer.encode(p_after)
    else:
        raise TypeError("Tokenizer must implement .encode(text, add_special_tokens=False)")

    b_len = len(before_ids)
    a_len = len(after_ids)
    total = int(bos_tokens) + b_len + int(visual_tokens) + a_len
    return ModelInputTokenCount(
        bos_tokens=int(bos_tokens),
        before_tokens=b_len,
        visual_tokens=int(visual_tokens),
        after_tokens=a_len,
        total_model_input_tokens=total,
        rendered_prompt=rendered,
        rendered_prompt_sha256=sha256_text(rendered),
        template_sha256=sha256_text(prompt_template),
        has_trailing_newline=prompt_template.endswith("\n"),
    )


def count_independent_caption_tokens(caption: str, tokenizer: Any) -> int:
    """Independent token count of a single caption text (used for matched placebo length diff <= 3)."""
    txt = str(caption).strip()
    try:
        return len(tokenizer.encode(txt, add_special_tokens=False))
    except TypeError:
        return len(tokenizer.encode(txt))


def verify_model_input_length_against_embeds(
    counted: ModelInputTokenCount,
    actual_inputs_embeds_seq_len: int,
) -> dict[str, Any]:
    """GPU acceptance assertion: counted token length must exactly equal `inputs_embeds.shape[1]`."""
    ok = int(counted.total_model_input_tokens) == int(actual_inputs_embeds_seq_len)
    if not ok:
        raise RuntimeError(
            f"INTEGRITY_HOLD: Model input token count mismatch! "
            f"counted={counted.total_model_input_tokens} vs actual inputs_embeds.shape[1]={actual_inputs_embeds_seq_len}"
        )
    return {
        "matched": True,
        "counted": counted.total_model_input_tokens,
        "actual_inputs_embeds_seq_len": int(actual_inputs_embeds_seq_len),
    }


# ---------------------------------------------------------------------------
# Strict Generator Configuration Freeze Contract
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrozenGeneratorConfig:
    freeze_status: str  # "FROZEN_VERIFIED" | "CONFIG_FREEZE_REQUIRED"
    profile_id: str  # e.g. "original_production_v3_beam5"
    prompt_template: str
    prompt_template_sha256: str
    decoder_engine: str
    beam_width: int
    max_num_frames: int
    do_sample: bool
    seed: int
    precision_mode: str
    context_window_tokens: int
    decode_reserve_tokens: int
    visual_tokens: int
    bos_tokens: int
    checkpoint_sha256: str
    full_model_weights_sha256: str
    tokenizer_sha256: str
    search_py_sha256: str | None

    def assert_frozen_for_pilot(self) -> None:
        if self.freeze_status != "FROZEN_VERIFIED":
            raise RuntimeError(
                f"CONFIG_FREEZE_REQUIRED: generator config status is {self.freeze_status!r}; "
                f"cannot run formal pilot until template bytes, decoder engine, search.py SHA256, "
                f"and decode_reserve_tokens are verified and frozen."
            )
        if sha256_text(self.prompt_template) != self.prompt_template_sha256:
            raise RuntimeError("INTEGRITY_HOLD: prompt_template bytes do not match prompt_template_sha256")
        if self.decode_reserve_tokens <= 0 or self.context_window_tokens <= self.decode_reserve_tokens:
            raise RuntimeError("ENGINEERING_STOP: invalid context_window_tokens / decode_reserve_tokens")
        if not self.search_py_sha256:
            raise RuntimeError("CONFIG_FREEZE_REQUIRED: missing verified search_py_sha256")
        # Forbid mixing V2 3-beam parameters with V3 original 5-beam profile
        if self.profile_id == "original_production_v3_beam5" and self.beam_width != 5:
            raise RuntimeError("INTEGRITY_HOLD: original_production_v3_beam5 requires beam_width=5 (never mix 3-beam!)")

    def decode_cfg_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "decoder_engine": self.decoder_engine,
            "beam_width": int(self.beam_width),
            "max_num_frames": int(self.max_num_frames),
            "do_sample": bool(self.do_sample),
            "seed": int(self.seed),
            "decode_reserve_tokens": int(self.decode_reserve_tokens),
            "search_py_sha256": self.search_py_sha256,
        }


# ---------------------------------------------------------------------------
# Budget Calibration (8 Sources) & Unified Cap/Fallback Resolution
# ---------------------------------------------------------------------------

def calibrate_budget_B_no_reward(
    calib_top5_captions_by_source: Mapping[str, Sequence[str]],
    tokenizer: Any,
    *,
    prompt_template: str = ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
    context_window_tokens: int = DEFAULT_CONTEXT_WINDOW,
    decode_reserve_tokens: int = 64,
    percentile: float = 0.95,
) -> dict[str, Any]:
    """Compute frozen token cap `B` on the 8 independent reward-free calibration sources.

    Per `FROZEN_PILOT_DECISION.json` `shared.calibration` & `shared.cap`:
    - Nearest-rank 95th percentile of original 500K Top-5 actual model input tokens
      (for `N=8`: `ceil(0.95 * 8) = 8` -> exact maximum, no truncation).
    - `B = min(context_window_tokens - decode_reserve_tokens, p95_calib_tokens)`.
    """
    if not calib_top5_captions_by_source:
        raise ValueError("Calibration sources cannot be empty")
    per_source: list[dict[str, Any]] = []
    lengths: list[int] = []
    for src_key in sorted(calib_top5_captions_by_source.keys()):
        caps = list(calib_top5_captions_by_source[src_key])
        cnt = count_exact_model_input_tokens(caps, tokenizer, prompt_template=prompt_template)
        lengths.append(cnt.total_model_input_tokens)
        per_source.append(
            {
                "source_key": src_key,
                "n_captions": len(caps),
                "total_model_input_tokens": cnt.total_model_input_tokens,
                "before_tokens": cnt.before_tokens,
                "visual_tokens": cnt.visual_tokens,
                "after_tokens": cnt.after_tokens,
            }
        )
    sorted_lens = sorted(lengths)
    rank_idx = max(0, min(len(sorted_lens) - 1, int(math.ceil(percentile * len(sorted_lens))) - 1))
    p95_val = int(sorted_lens[rank_idx])
    window_cap = int(context_window_tokens) - int(decode_reserve_tokens)
    budget_B = min(window_cap, p95_val)
    return {
        "budget_B": int(budget_B),
        "p95_calib_tokens": p95_val,
        "window_minus_reserve_cap": window_cap,
        "context_window_tokens": int(context_window_tokens),
        "decode_reserve_tokens": int(decode_reserve_tokens),
        "n_calibration_sources": len(sorted_lens),
        "sorted_calibration_lengths": sorted_lens,
        "nearest_rank_index_0based": rank_idx,
        "template_sha256": sha256_text(prompt_template),
        "per_source": per_source,
    }


@dataclass(frozen=True)
class FeasiblePromptBaseline:
    captions: tuple[str, ...]
    text_ids: tuple[str, ...]
    token_count: ModelInputTokenCount
    has_five_sentence_baseline: bool
    used_no_retrieval_fallback: bool
    skipped_over_budget_count: int


def build_feasible_original_prompt(
    ranked_top256_items: Sequence[Mapping[str, Any]],
    budget_B: int,
    tokenizer: Any,
    *,
    prompt_template: str = ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
    k: int = SLATE_K,
) -> FeasiblePromptBaseline:
    """Build per-video per-corpus fixed feasible prompt per `FROZEN_PILOT_DECISION.json` `shared.fallback`.

    Greedily scans original ranked Top-256 taking complete sentences without exceeding `budget_B`
    (skipping over-budget sentences, NEVER truncating or adding dummy padding).
    If fewer than `k=5` complete sentences fit, falls back to the common no-retrieval prompt
    (`captions=[]`) and marks `used_no_retrieval_fallback=True`, `has_five_sentence_baseline=False`.
    """
    chosen_caps: list[str] = []
    chosen_ids: list[str] = []
    skipped = 0

    for item in ranked_top256_items[:TOP_RERANK_POOL]:
        cand_cap = str(item["text"])
        cand_id = str(item["text_id"])
        trial = chosen_caps + [cand_cap]
        cnt = count_exact_model_input_tokens(trial, tokenizer, prompt_template=prompt_template)
        if cnt.total_model_input_tokens <= int(budget_B):
            chosen_caps.append(cand_cap)
            chosen_ids.append(cand_id)
            if len(chosen_caps) == k:
                return FeasiblePromptBaseline(
                    captions=tuple(chosen_caps),
                    text_ids=tuple(chosen_ids),
                    token_count=cnt,
                    has_five_sentence_baseline=True,
                    used_no_retrieval_fallback=False,
                    skipped_over_budget_count=skipped,
                )
        else:
            skipped += 1

    # Fewer than 5 feasible sentences -> common no-retrieval fallback
    empty_cnt = count_exact_model_input_tokens([], tokenizer, prompt_template=prompt_template)
    return FeasiblePromptBaseline(
        captions=(),
        text_ids=(),
        token_count=empty_cnt,
        has_five_sentence_baseline=False,
        used_no_retrieval_fallback=True,
        skipped_over_budget_count=skipped,
    )


@dataclass(frozen=True)
class DualIdentityPromptRecord:
    """Strictly separates raw ordered retrieval list identity from effective generation input identity."""

    video_id: str
    corpus_id: str
    raw_ordered_text_ids: tuple[str, ...]
    raw_ordered_captions: tuple[str, ...]
    raw_list_identity_key: str
    raw_model_input_tokens: int
    over_budget: bool
    used_cap_fallback: bool
    used_no_retrieval_fallback: bool
    effective_captions: tuple[str, ...]
    effective_text_ids: tuple[str, ...]
    effective_token_count: ModelInputTokenCount
    effective_input_identity_key: str


def resolve_prompt_with_cap_and_fallback(
    *,
    video_id: str,
    corpus_id: str,
    raw_ordered_text_ids: Sequence[str],
    raw_ordered_captions: Sequence[str],
    budget_B: int,
    fixed_fallback: FeasiblePromptBaseline,
    tokenizer: Any,
    frame_features_sha256: str,
    full_model_weights_sha256: str,
    precision_mode: str,
    decode_cfg: Mapping[str, Any],
    prompt_template: str = ORIGINAL_PRODUCTION_PROMPT_TEMPLATE,
) -> DualIdentityPromptRecord:
    """Render full ordered 5-tuple; if `> budget_B`, substitute fixed video+corpus fallback.

    Preserves BOTH:
    - `raw_list_identity_key` (for PL probability — NEVER renormalized when fallback happens!)
    - `effective_input_identity_key` (for safe deterministic generation cache reuse).
    """
    raw_ids = tuple(str(x) for x in raw_ordered_text_ids)
    raw_caps = tuple(str(x) for x in raw_ordered_captions)
    raw_cnt = count_exact_model_input_tokens(raw_caps, tokenizer, prompt_template=prompt_template)
    raw_list_key = sha256_json(
        {
            "kind": "raw_ordered_retrieval_list_v1",
            "video_id": str(video_id),
            "corpus_id": str(corpus_id),
            "raw_ordered_text_ids": list(raw_ids),
        }
    )

    if raw_cnt.total_model_input_tokens <= int(budget_B):
        over_budget = False
        used_cap_fb = False
        used_nr_fb = False
        eff_caps = raw_caps
        eff_ids = raw_ids
        eff_cnt = raw_cnt
    else:
        over_budget = True
        used_cap_fb = True
        used_nr_fb = bool(fixed_fallback.used_no_retrieval_fallback)
        eff_caps = fixed_fallback.captions
        eff_ids = fixed_fallback.text_ids
        eff_cnt = fixed_fallback.token_count

    tok_sha = str(getattr(tokenizer, "tokenizer_sha256", "unknown_tokenizer"))
    eff_key = make_v42_effective_cache_key(
        video_id=video_id,
        frame_features_sha256=frame_features_sha256,
        full_model_weights_sha256=full_model_weights_sha256,
        prompt_template_sha256=eff_cnt.template_sha256,
        tokenizer_sha256=tok_sha,
        effective_prompt_sha256=eff_cnt.rendered_prompt_sha256,
        precision_mode=precision_mode,
        decode_cfg=decode_cfg,
    )
    return DualIdentityPromptRecord(
        video_id=str(video_id),
        corpus_id=str(corpus_id),
        raw_ordered_text_ids=raw_ids,
        raw_ordered_captions=raw_caps,
        raw_list_identity_key=raw_list_key,
        raw_model_input_tokens=raw_cnt.total_model_input_tokens,
        over_budget=over_budget,
        used_cap_fallback=used_cap_fb,
        used_no_retrieval_fallback=used_nr_fb,
        effective_captions=eff_caps,
        effective_text_ids=eff_ids,
        effective_token_count=eff_cnt,
        effective_input_identity_key=eff_key,
    )


def make_v42_effective_cache_key(
    *,
    video_id: str,
    frame_features_sha256: str,
    full_model_weights_sha256: str,
    prompt_template_sha256: str,
    tokenizer_sha256: str,
    effective_prompt_sha256: str,
    precision_mode: str,
    decode_cfg: Mapping[str, Any],
) -> str:
    payload = {
        "cache_schema_version": V42_CACHE_SCHEMA_VERSION,
        "video_id": str(video_id),
        "frame_features_sha256": str(frame_features_sha256),
        "full_model_weights_sha256": str(full_model_weights_sha256),
        "prompt_template_sha256": str(prompt_template_sha256),
        "tokenizer_sha256": str(tokenizer_sha256),
        "effective_prompt_sha256": str(effective_prompt_sha256),
        "precision_mode": str(precision_mode),
        "decode_cfg": dict(decode_cfg),
    }
    return sha256_json(payload)


def validate_v42_cache_record(record: Mapping[str, Any], expected_key: str) -> None:
    """Strictly reject legacy V1/V2 caches or under-specified records."""
    if str(record.get("cache_schema_version")) != V42_CACHE_SCHEMA_VERSION:
        raise RuntimeError(
            f"INCOMPATIBLE_LEGACY_CACHE: expected schema {V42_CACHE_SCHEMA_VERSION!r}, "
            f"got {record.get('cache_schema_version')!r}. Refusing to reuse legacy V1/V2 cache."
        )
    identity = record.get("identity")
    if not isinstance(identity, Mapping):
        raise RuntimeError("INCOMPATIBLE_LEGACY_CACHE: missing structured 'identity' object.")
    missing = [f for f in REQUIRED_V42_CACHE_IDENTITY_FIELDS if f not in identity or identity[f] in (None, "")]
    if missing:
        raise RuntimeError(f"INCOMPATIBLE_LEGACY_CACHE: missing required identity fields {missing}")
    if str(record.get("effective_input_identity_key")) != str(expected_key):
        raise RuntimeError("INTEGRITY_HOLD: cache key mismatch inside V4.2 cache file.")


class V42GenerationCache:
    """Isolated V4.2 disk-backed generation cache keyed strictly by `effective_input_identity_key`."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, dict[str, Any]] = {}

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if key in self._mem:
            return dict(self._mem[key])
        p = self._path(key)
        if not p.exists():
            return None
        rec = read_json(p)
        validate_v42_cache_record(rec, key)
        self._mem[key] = rec
        return dict(rec)

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        validate_v42_cache_record(record, key)
        rec = dict(record)
        self._mem[key] = rec
        atomic_write_json(self._path(key), rec)
