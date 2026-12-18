"""Persistent, Cryptographically Keyed Production 5-Beam Generation Cache.

Guarantees safe cross-run and cross-stage reuse (e.g., Gate 0R -> Fixed V5 / Phase 2 Unified Shootout)
ONLY when EVERY required scientific identity factor matches bit-for-bit:
  1. Model identity (`evcap_checkpoint_sha256`, `evcap_model_file_sha256`, `vicuna_tokenizer_sha256`, `model_dtype`)
  2. Prompt identity (`prompt_template_sha256`, `prompt_tokenization_mode`)
  3. Candidate combination AND exact order (`ordered_captions`)
  4. Beam configuration (`search_impl`, `beam_width`, `max_len`, `end_sym`, `decode_seed`, `autocast_enabled`)
  5. Reference captions (`references_sha256`, `n_references`)
  6. Scoring protocol (`scorer_name`, `official_ptb_verified`, `idf_df_sha256`, `idf_corpus_ids_sha256`, `idf_n_corpus_videos`)
  7. Validity cache compatibility salt (`V5_CACHE_COMPAT_SALT`)

ANY mismatch across any of the 7 axes results in a guaranteed cache MISS (zero silent mixing).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .protocol import (
    V5_CACHE_COMPAT_SALT,
    atomic_write_json,
    read_json,
    sha256_json,
    utc_now_iso,
)

BEAM5_GEN_CACHE_SCHEMA = "uarcap_prod_beam5_gen_cache_v1"


def normalize_caption_list(captions: Sequence[str]) -> list[str]:
    """Canonical whitespace normalization preserving exact candidate ordering."""
    return [" ".join(str(c).splitlines()).strip() for c in captions]


@dataclass(frozen=True)
class Beam5CacheIdentity:
    """Complete immutable identity binding a cached 5-beam prediction & CIDEr score."""

    evcap_checkpoint_sha256: str
    evcap_model_file_sha256: str
    vicuna_tokenizer_sha256: str
    model_dtype: str
    prompt_template_sha256: str
    prompt_tokenization_mode: str = "single_string_p_after_v2_validity_fixed"
    search_impl: str = "evcap_external_search_beam_search"
    beam_width: int = 5
    max_len: int = 32
    end_sym: str = "\n"
    decode_seed: int = 42
    autocast_enabled: bool = True
    scorer_name: str = "pycocoevalcap_ptb_cider_x100"
    official_ptb_verified: bool = True
    idf_df_sha256: str = ""
    idf_corpus_ids_sha256: str = ""
    idf_n_corpus_videos: int = 0
    cache_compat_salt: str = V5_CACHE_COMPAT_SALT

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def identity_sha256(self) -> str:
        return sha256_json(self.to_dict())


def build_server_beam5_cache_identity(
    *,
    server_spec: Mapping[str, Any],
    prompt_template_sha256: str,
    ptb_scorer: Any,
    model_dtype: str,
    autocast_enabled: bool,
    beam_width: int = 5,
    max_len: int = 32,
    decode_seed: int = 42,
    search_impl: str = "evcap_external_search_beam_search",
) -> Beam5CacheIdentity:
    """Build strict cryptographic identity from server handoff spec, prompt builder, and PTB scorer."""
    ev = server_spec.get("evcap", {})
    return Beam5CacheIdentity(
        evcap_checkpoint_sha256=str(ev.get("checkpoint_sha256", "")),
        evcap_model_file_sha256=str(ev.get("model_file_sha256", "")),
        vicuna_tokenizer_sha256=str(ev.get("vicuna_tokenizer_model_sha256", "")),
        model_dtype=str(model_dtype),
        prompt_template_sha256=str(prompt_template_sha256),
        prompt_tokenization_mode="single_string_p_after_v2_validity_fixed",
        search_impl=str(search_impl),
        beam_width=int(beam_width),
        max_len=int(max_len),
        end_sym="\n",
        decode_seed=int(decode_seed),
        autocast_enabled=bool(autocast_enabled),
        scorer_name="pycocoevalcap_ptb_cider_x100",
        official_ptb_verified=bool(getattr(ptb_scorer, "official_ptb_verified", False)),
        idf_df_sha256=str(getattr(ptb_scorer, "df_sha256", "")),
        idf_corpus_ids_sha256=str(getattr(ptb_scorer, "corpus_ids_sha256", "")),
        idf_n_corpus_videos=int(getattr(ptb_scorer, "n_corpus_videos", 0)),
        cache_compat_salt=V5_CACHE_COMPAT_SALT,
    )


class PersistentBeam5GenerationCache:
    """Sharded atomic JSON cache for real 5-beam generations & PTB CIDEr scores."""

    SCHEMA_VERSION = BEAM5_GEN_CACHE_SCHEMA

    def __init__(
        self,
        cache_dir: str | Path,
        identity: Beam5CacheIdentity,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self._identity_dict = identity.to_dict()
        self._identity_sha = identity.identity_sha256()
        self.hits = 0
        self.misses = 0
        self.rejected_incompatible = 0

    @property
    def identity_sha256(self) -> str:
        return self._identity_sha

    def _entry_key_and_meta(
        self,
        video_id: str,
        ordered_captions: Sequence[str],
        references: Sequence[str],
    ) -> tuple[str, list[str], str, int]:
        norm_caps = normalize_caption_list(ordered_captions)
        norm_refs = normalize_caption_list(references)
        refs_sha = sha256_json(norm_refs)
        key = sha256_json(
            {
                "cache_schema_version": self.SCHEMA_VERSION,
                "identity": self._identity_dict,
                "video_id": str(video_id),
                "ordered_captions": norm_caps,
                "references_sha256": refs_sha,
                "n_references": len(norm_refs),
            }
        )
        return key, norm_caps, refs_sha, len(norm_refs)

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def get(
        self,
        video_id: str,
        ordered_captions: Sequence[str],
        references: Sequence[str],
        *,
        require_prediction: bool = False,
        record_stats: bool = True,
    ) -> dict[str, Any] | None:
        """Return validated cached record ONLY if all 7 scientific identity axes match exactly."""
        key, norm_caps, refs_sha, n_refs = self._entry_key_and_meta(video_id, ordered_captions, references)
        p = self._entry_path(key)
        if not p.exists():
            if record_stats:
                self.misses += 1
            return None

        try:
            rec = read_json(p)
        except Exception:
            if record_stats:
                self.rejected_incompatible += 1
                self.misses += 1
            return None

        cider_val = rec.get("cider_x100")
        valid = (
            rec.get("cache_schema_version") == self.SCHEMA_VERSION
            and rec.get("cache_compat_salt") == self.identity.cache_compat_salt
            and rec.get("cache_key") == key
            and rec.get("identity") == self._identity_dict
            and rec.get("video_id") == str(video_id)
            and rec.get("ordered_captions") == norm_caps
            and rec.get("references_sha256") == refs_sha
            and int(rec.get("n_references", -1)) == n_refs
            and isinstance(rec.get("prediction"), str)
            and cider_val is not None
            and math.isfinite(float(cider_val))
            and ((not require_prediction) or bool(rec.get("prediction_recorded", False)))
        )
        if not valid:
            if record_stats:
                self.rejected_incompatible += 1
                self.misses += 1
            return None

        if record_stats:
            self.hits += 1
        return rec

    def contains(
        self,
        video_id: str,
        ordered_captions: Sequence[str],
        references: Sequence[str],
        *,
        require_prediction: bool = False,
    ) -> bool:
        return (
            self.get(
                video_id,
                ordered_captions,
                references,
                require_prediction=require_prediction,
                record_stats=False,
            )
            is not None
        )

    def put(
        self,
        video_id: str,
        ordered_captions: Sequence[str],
        references: Sequence[str],
        *,
        prediction: str,
        cider_x100: float,
        prediction_recorded: bool = True,
        source_stage: str = "",
    ) -> dict[str, Any]:
        c_val = float(cider_x100)
        if not math.isfinite(c_val):
            raise ValueError(f"Refusing to cache non-finite CIDEr={cider_x100!r} for {video_id}")
        key, norm_caps, refs_sha, n_refs = self._entry_key_and_meta(video_id, ordered_captions, references)
        rec = {
            "cache_schema_version": self.SCHEMA_VERSION,
            "cache_compat_salt": self.identity.cache_compat_salt,
            "cache_key": key,
            "identity_sha256": self._identity_sha,
            "identity": self._identity_dict,
            "video_id": str(video_id),
            "ordered_captions": norm_caps,
            "references_sha256": refs_sha,
            "n_references": n_refs,
            "prediction": str(prediction),
            "prediction_recorded": bool(prediction_recorded),
            "cider_x100": c_val,
            "source_stage": str(source_stage),
            "created_utc": utc_now_iso(),
        }
        atomic_write_json(self._entry_path(key), rec)
        return rec

    def stats(self) -> dict[str, Any]:
        return {
            "cache_schema_version": self.SCHEMA_VERSION,
            "cache_dir": str(self.cache_dir),
            "identity_sha256": self._identity_sha,
            "cache_compat_salt": self.identity.cache_compat_salt,
            "hits": int(self.hits),
            "misses": int(self.misses),
            "rejected_incompatible": int(self.rejected_incompatible),
        }
