"""Real-Tokenizer Prompt Budget Counter & Stage-0 Budget Audit.

Reuses the production Vicuna LlamaTokenizer resolution and exact smallcap prompt template
from `uarcap_qfes` without ever triggering HuggingFace network downloads.

Distinguishes strictly between:
- `real_vicuna_llama_tokenizer`: exact server Vicuna-7B-v1.3 tokenizer (required for GPU runs).
- `local_cpu_subword_proxy_test_only`: deterministic offline tokenizer for Windows CPU unit tests
  (explicitly flagged so it can never be confused with real server Vicuna tokenization).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .atomic_io import sha256_json, utc_now_iso

DEFAULT_EVCAP_PROMPT_TEMPLATE = (
    "<Video><VideoHere></Video> \n"
    "Similar videos show \n"
    "{}.\n"
    "This video shows"
)

_QFES_SRC = Path(__file__).resolve().parents[4] / "uarcap_query_guided_selection" / "src"
if _QFES_SRC.exists() and str(_QFES_SRC) not in sys.path:
    sys.path.insert(0, str(_QFES_SRC))


def render_evcap_prompt(
    captions: Sequence[str],
    prompt_template: str = DEFAULT_EVCAP_PROMPT_TEMPLATE,
) -> str:
    """Render the exact smallcap prompt string delivered to EVCap.prompt_wrap."""
    cap_block = "\n" + "\n".join(str(c).strip() for c in captions if str(c).strip()) if captions else ""
    if "{}" in prompt_template:
        return prompt_template.format(cap_block)
    return prompt_template


class LocalProxySubwordTokenizer:
    """Deterministic BPE-like offline tokenizer strictly for torch-free local CPU unit tests.

    Mimics LlamaTokenizer's `encode` / `convert_ids_to_tokens` / `pad_token_id` interface
    so subword alignment, padding exclusion, and causal shift tests exercise real token IDs.
    """

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self._vocab: dict[str, int] = {"<pad>": 0, "<s>": 1, "</s>": 2}
        self._inv_vocab: dict[int, str] = {0: "<pad>", 1: "<s>", 2: "</s>"}

    def _piece_split(self, text: str) -> list[str]:
        raw = re.findall(r"<[^>]+>|\s+|[A-Za-z]+|[0-9]+|[^\w\s]", text)
        pieces: list[str] = []
        for tok in raw:
            if tok.isspace():
                continue
            low = tok.lower()
            # Split long words (>7 chars) into two subwords to genuinely test multi-subword alignment
            if low.isalpha() and len(low) > 7:
                pieces.append("▁" + low[:4])
                pieces.append(low[4:])
            else:
                pieces.append("▁" + low)
        return pieces

    def _id_for(self, piece: str) -> int:
        if piece not in self._vocab:
            idx = len(self._vocab)
            self._vocab[piece] = idx
            self._inv_vocab[idx] = piece
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [self._id_for(p) for p in self._piece_split(text)]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]:
        return [self._inv_vocab.get(int(i), "<unk>") for i in ids]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        toks = self.convert_ids_to_tokens(ids)
        if skip_special_tokens:
            toks = [t for t in toks if t not in {"<pad>", "<s>", "</s>"}]
        return "".join(t.replace("▁", " ") for t in toks).strip()


@dataclass
class RealPromptTokenizer:
    """Unified prompt + target tokenizer supporting real Vicuna and local test proxy."""

    encode_fn: Callable[[str], list[int]]
    decode_tokens_fn: Callable[[Sequence[int]], list[str]]
    pad_token_id: int
    bos_token_id: int
    eos_token_id: int
    prompt_template: str
    provenance: str
    tokenizer_path: str | None = None
    raw_tokenizer: Any = None

    @property
    def is_real_vicuna(self) -> bool:
        return self.provenance == "real_vicuna_llama_tokenizer"

    def encode(self, text: str) -> list[int]:
        return list(self.encode_fn(text))

    def count_text_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def count_full_prompt_tokens(self, captions: Sequence[str]) -> int:
        return len(self.encode(render_evcap_prompt(captions, self.prompt_template)))

    def count_base_template_tokens(self) -> int:
        return len(self.encode(render_evcap_prompt([], self.prompt_template)))

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]:
        return list(self.decode_tokens_fn(ids))


def load_production_prompt_tokenizer(
    vicuna_model_dir: str | Path | None = None,
    *,
    prompt_template_path: str | Path | None = None,
    server_paths: Mapping[str, Any] | None = None,
    allow_local_proxy: bool = False,
) -> RealPromptTokenizer:
    """Load real server Vicuna LlamaTokenizer in offline mode.

    If `allow_local_proxy=False` (default for production/server), hard-fails whenever the
    certified local Vicuna directory is missing or cannot be loaded offline.
    """
    template = (
        Path(prompt_template_path).read_text(encoding="utf-8")
        if (prompt_template_path is not None and Path(prompt_template_path).exists())
        else DEFAULT_EVCAP_PROMPT_TEMPLATE
    )

    resolved_dir: Path | None = Path(vicuna_model_dir) if vicuna_model_dir else None
    if resolved_dir is None and server_paths is not None:
        try:
            from uarcap_qfes.eval_adapter import resolve_local_vicuna_model_dir  # type: ignore

            d_str, _ = resolve_local_vicuna_model_dir(server_paths, require_exists=False)
            if d_str:
                resolved_dir = Path(d_str)
        except Exception:
            resolved_dir = None

    if resolved_dir is not None and resolved_dir.exists():
        from transformers import LlamaTokenizer  # type: ignore

        tok = LlamaTokenizer.from_pretrained(str(resolved_dir), local_files_only=True)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 2)
        return RealPromptTokenizer(
            encode_fn=lambda s: tok.encode(s, add_special_tokens=False),
            decode_tokens_fn=lambda ids: tok.convert_ids_to_tokens(list(ids)),
            pad_token_id=int(pad_id),
            bos_token_id=int(tok.bos_token_id if tok.bos_token_id is not None else 1),
            eos_token_id=int(tok.eos_token_id if tok.eos_token_id is not None else 2),
            prompt_template=template,
            provenance="real_vicuna_llama_tokenizer",
            tokenizer_path=str(resolved_dir),
            raw_tokenizer=tok,
        )

    if not allow_local_proxy:
        raise FileNotFoundError(
            f"Real local Vicuna tokenizer directory not available ({resolved_dir}); "
            "online HuggingFace downloads are disabled. Pass a certified local path or "
            "set allow_local_proxy=True strictly for local CPU unit tests."
        )

    proxy = LocalProxySubwordTokenizer()
    return RealPromptTokenizer(
        encode_fn=lambda s: proxy.encode(s, add_special_tokens=False),
        decode_tokens_fn=lambda ids: proxy.convert_ids_to_tokens(ids),
        pad_token_id=proxy.pad_token_id,
        bos_token_id=proxy.bos_token_id,
        eos_token_id=proxy.eos_token_id,
        prompt_template=template,
        provenance="local_cpu_subword_proxy_test_only",
        tokenizer_path=None,
        raw_tokenizer=proxy,
    )


def evaluate_slot_replacement_budget(
    base_captions: Sequence[str],
    slot_index: int,
    replacement_text: str,
    tokenizer: RealPromptTokenizer,
    *,
    budget_mode: str = "non_increasing",
    equal_tolerance_tokens: int = 0,
) -> dict[str, Any]:
    """Check real full-prompt token budget for replacing `base_captions[slot_index]`.

    `budget_mode`:
    - `"non_increasing"` (default): `new_prompt_tokens <= orig_prompt_tokens`
    - `"equal"`: `abs(new_prompt_tokens - orig_prompt_tokens) <= equal_tolerance_tokens`
    """
    if slot_index < 0 or slot_index >= len(base_captions):
        raise IndexError(f"slot_index {slot_index} out of range for {len(base_captions)} captions")
    orig_tokens = tokenizer.count_full_prompt_tokens(base_captions)
    new_captions = list(base_captions)
    new_captions[slot_index] = str(replacement_text).strip()
    new_tokens = tokenizer.count_full_prompt_tokens(new_captions)
    delta = new_tokens - orig_tokens

    if budget_mode == "equal":
        allowed = abs(delta) <= equal_tolerance_tokens
    elif budget_mode == "non_increasing":
        allowed = delta <= 0
    else:
        raise ValueError(f"Unknown budget_mode: {budget_mode}")

    return {
        "slot_index": slot_index,
        "orig_prompt_tokens": orig_tokens,
        "new_prompt_tokens": new_tokens,
        "delta_tokens": delta,
        "is_exact_equal_tokens": (delta == 0),
        "is_non_increasing_tokens": (delta <= 0),
        "allowed": allowed,
        "budget_mode": budget_mode,
        "tokenizer_provenance": tokenizer.provenance,
    }


def audit_token_budget_feasibility(
    video_ids: Sequence[str],
    base_captions_by_vid: Mapping[str, Sequence[str]],
    in_db_pool_by_vid: Mapping[str, Sequence[Mapping[str, Any]]],
    cross_db_pool_by_vid: Mapping[str, Sequence[Mapping[str, Any]]],
    tokenizer: RealPromptTokenizer,
    *,
    max_candidates_per_pool: int = 20,
    min_actionable_coverage_rate: float = 0.60,
) -> dict[str, Any]:
    """Run Stage-0 real-tokenizer budget coverage audit across all query videos.

    Measures in-db and cross-db actionable coverage, equal-token vs non-increasing ratios,
    pool balance, candidate length bias, and full-denominator irreplaceable rate.
    """
    per_video: list[dict[str, Any]] = []
    n_indb_actionable = 0
    n_crossdb_actionable = 0
    n_either_actionable = 0
    n_indb_equal = 0
    n_crossdb_equal = 0

    indb_cand_lens: list[int] = []
    crossdb_cand_lens: list[int] = []
    orig_prompt_lens: list[int] = []
    slot_actionable_counts: dict[int, int] = {}

    for vid in video_ids:
        base = [str(c).strip() for c in base_captions_by_vid.get(vid, []) if str(c).strip()]
        if not base:
            per_video.append({"video_id": vid, "has_base": False, "actionable_any": False})
            continue

        orig_tok = tokenizer.count_full_prompt_tokens(base)
        orig_prompt_lens.append(orig_tok)
        base_lower = {c.lower() for c in base}

        def _dedup_pool(pool: Sequence[Mapping[str, Any]]) -> list[str]:
            seen: set[str] = set()
            out: list[str] = []
            for item in pool:
                txt = str(item.get("caption") or item.get("text") or "").strip()
                if not txt:
                    continue
                low = txt.lower()
                if low in base_lower or low in seen:
                    continue
                seen.add(low)
                out.append(txt)
                if len(out) >= max_candidates_per_pool:
                    break
            return out

        indb_texts = _dedup_pool(in_db_pool_by_vid.get(vid, []))
        crossdb_texts = _dedup_pool(cross_db_pool_by_vid.get(vid, []))
        # Enforce balanced pool cap across in-db and cross-db
        balanced_cap = min(len(indb_texts), len(crossdb_texts)) if (indb_texts and crossdb_texts) else max_candidates_per_pool
        indb_bal = indb_texts[: max(balanced_cap, 0)] if balanced_cap > 0 else indb_texts[:max_candidates_per_pool]
        crossdb_bal = crossdb_texts[: max(balanced_cap, 0)] if balanced_cap > 0 else crossdb_texts[:max_candidates_per_pool]

        indb_noninc = 0
        indb_eq = 0
        crossdb_noninc = 0
        crossdb_eq = 0

        for txt in indb_bal:
            indb_cand_lens.append(tokenizer.count_text_tokens(txt))
            for slot in range(len(base)):
                chk = evaluate_slot_replacement_budget(base, slot, txt, tokenizer, budget_mode="non_increasing")
                if chk["is_non_increasing_tokens"]:
                    indb_noninc += 1
                    slot_actionable_counts[slot] = slot_actionable_counts.get(slot, 0) + 1
                if chk["is_exact_equal_tokens"]:
                    indb_eq += 1

        for txt in crossdb_bal:
            crossdb_cand_lens.append(tokenizer.count_text_tokens(txt))
            for slot in range(len(base)):
                chk = evaluate_slot_replacement_budget(base, slot, txt, tokenizer, budget_mode="non_increasing")
                if chk["is_non_increasing_tokens"]:
                    crossdb_noninc += 1
                    slot_actionable_counts[slot] = slot_actionable_counts.get(slot, 0) + 1
                if chk["is_exact_equal_tokens"]:
                    crossdb_eq += 1

        if indb_noninc > 0:
            n_indb_actionable += 1
        if crossdb_noninc > 0:
            n_crossdb_actionable += 1
        if indb_noninc > 0 or crossdb_noninc > 0:
            n_either_actionable += 1
        if indb_eq > 0:
            n_indb_equal += 1
        if crossdb_eq > 0:
            n_crossdb_equal += 1

        per_video.append(
            {
                "video_id": vid,
                "has_base": True,
                "k_base": len(base),
                "orig_prompt_tokens": orig_tok,
                "n_indb_dedup": len(indb_bal),
                "n_crossdb_dedup": len(crossdb_bal),
                "indb_non_increasing_moves": indb_noninc,
                "indb_equal_moves": indb_eq,
                "crossdb_non_increasing_moves": crossdb_noninc,
                "crossdb_equal_moves": crossdb_eq,
                "actionable_any": (indb_noninc > 0 or crossdb_noninc > 0),
            }
        )

    n_total = max(len(video_ids), 1)
    either_rate = n_either_actionable / n_total
    status = "PASS" if either_rate >= min_actionable_coverage_rate else "FAILED"

    report = {
        "schema_version": "uarcap_next_token_budget_audit_v1",
        "created_at_utc": utc_now_iso(),
        "status": status,
        "tokenizer_provenance": tokenizer.provenance,
        "tokenizer_path": tokenizer.tokenizer_path,
        "is_real_vicuna": tokenizer.is_real_vicuna,
        "base_template_tokens": tokenizer.count_base_template_tokens(),
        "max_candidates_per_pool": max_candidates_per_pool,
        "min_actionable_coverage_rate": min_actionable_coverage_rate,
        "n_videos_total": len(video_ids),
        "coverage": {
            "in_db_actionable_videos": n_indb_actionable,
            "in_db_actionable_rate": round(n_indb_actionable / n_total, 6),
            "in_db_equal_token_rate": round(n_indb_equal / n_total, 6),
            "cross_db_actionable_videos": n_crossdb_actionable,
            "cross_db_actionable_rate": round(n_crossdb_actionable / n_total, 6),
            "cross_db_equal_token_rate": round(n_crossdb_equal / n_total, 6),
            "either_actionable_videos": n_either_actionable,
            "either_actionable_rate": round(either_rate, 6),
            "irreplaceable_videos_kept_in_full_denominator": len(video_ids) - n_either_actionable,
        },
        "length_bias": {
            "orig_prompt_tokens_mean": float(np.mean(orig_prompt_lens)) if orig_prompt_lens else 0.0,
            "in_db_cand_tokens_mean": float(np.mean(indb_cand_lens)) if indb_cand_lens else 0.0,
            "cross_db_cand_tokens_mean": float(np.mean(crossdb_cand_lens)) if crossdb_cand_lens else 0.0,
            "slot_actionable_move_distribution": dict(sorted(slot_actionable_counts.items())),
        },
        "full_denominator_policy": "Irreplaceable samples keep original baseline output and remain in full evaluation mean.",
    }
    report["audit_sha256"] = sha256_json(report["coverage"])
    return report
