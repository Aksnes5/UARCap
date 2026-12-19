"""Production Zero-Callback Server Execution Runner, Honest Budget Accounting & Multi-Scale Evaluation for `Scale-QDPP`.

Directly closes Production Requirements 1, 2, 3, 4, 5, and 6:
  1. Zero ad-hoc callbacks: wires real EVCap + Vicuna-7B (`load_real_evcap_and_vicuna`), real `EVCapPromptBuilder`,
     real official Java PTB CIDEr (`resolve_v42_ptb_scorer_class`, `require_official_ptb=True`, frozen `train_512` DF),
     real Q-Former `[16,32,768]` cache projection, real X-CLIP `q [N,512]` & `I [N,196,512]` pooled to `4x4` aspects,
     and 7-axis `PersistentBeam5GenerationCache` (shared-cache compatible with `SC-VRR` / `Fixed-V5`).
  2. Exact 1:1 arm-count & full cost accounting (`DEFAULT_STAGE_Q1_EVAL_ARMS`, `DEFAULT_STAGE_Q2_PER_SCALE_ARMS`):
     explicitly budgets retrieval/hubness scan, candidate pool build, startup/PTB warmup, Round-1 rollouts (`8` slates),
     5-fold OOF (`0` extra decodes in `cached_slate_rerank` mode or explicit count in `live_decode` mode),
     DAgger rollouts, multi-scale evaluation (`10k -> 100k -> 500k -> full_isolated`), adapter contingency,
     retriever backward steps, and >= 1.75x wall-clock safety buffer (`llm_backward_steps == 0` always!).
  3. Fail-closed small-tier integrity: `evaluate_all_arms_on_queries` calls `select_independent_small_top_k(...)`
     (NEVER falling back to `large_raw` if `< 5` true small-tier candidates exist!).
  4. Real `PersistentGPUBudgetLedger`, `load_and_verify_gpu_authorization`, `NonBlockingGPULock`, live CUDA VRAM
     ceiling (`<= 42.0 GiB`), and full cryptographic S4 `v2_1_pdqx` seal + `full_closure_sha256` verification!
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .loo_mbr_optional import build_loo_short_views, select_pure_consensus_mbr
from .nested_pool_builder import (
    IndependentNestedPoolBuilder,
    NestedScaleCandidatePool,
    VerifiedS4NestedAssetChain,
    fit_scale_geometry_stats_chunked,
    sha256_file_stream,
    sha256_json_canonical,
    verify_s4_full_seal_and_build_nested_chain,
    verify_s4_receipt_cryptographic_seal,
)
from .qdpp_model import (
    CorpusGeometryStats,
    ScaleQDPPConfig,
    ScaleQDPPNet,
)
from .set_dpo_trainer import (
    N_STRUCTURED_TRAIN_SLATES_NO_ASPECTS,
    N_STRUCTURED_TRAIN_SLATES_WITH_ASPECTS,
    QueryRolloutRecord,
    ScaleSetDPOConfig,
    build_structured_multiscale_slates,
    select_independent_small_top_k,
    source_grouped_oof_model_selection,
    source_grouped_oof_objective_comparison,
    train_scale_setdpo_with_dagger,
)


SEALED_TEST_MIN_VIDEO_NUM = 7010
SCALE_QDPP_CACHE_SCHEMA = "uarcap_scale_qdpp_beam5_cache_v2"
SCALE_QDPP_PROTOCOL_VERSION = "uarcap_scale_qdpp_v2_20261220"

# SINGLE SOURCE OF TRUTH for evaluation arm lists (1:1 parity with FROZEN_SCALE_QDPP_PROTOCOL.json & budget planner!)
DEFAULT_STAGE_Q1_EVAL_ARMS: tuple[str, ...] = (
    "small_orig_k5",
    "large_raw_k5",
    "large_raw_k7",
    "qb_norm_k5",
    "qb_norm_mmr_k5",
    "scale_qdpp_reg_adak",
    "scale_qdpp_ltr_adak",
    "scale_qdpp_setdpo_k5_pure_gain",
    "scale_qdpp_setdpo_adak",
)

DEFAULT_STAGE_Q2_PER_SCALE_ARMS: tuple[str, ...] = (
    "raw_k5",
    "raw_k7",
    "qb_norm_k5",
    "qb_norm_mmr_k5",
    "scale_qdpp_reg_adak",
    "scale_qdpp_ltr_adak",
    "scale_qdpp_setdpo_k5_pure_gain",
    "scale_qdpp_setdpo_adak",
)

STAGE_Q2_NESTED_SCALES: tuple[str, ...] = ("10k", "100k", "500k", "full_isolated")


def _atomic_write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def _live_vram_gib(device_str: str) -> float:
    if str(device_str).startswith("cuda") and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(torch.device(device_str)) / float(1024**3))
    return 0.0


def _ensure_shared_server_packages_on_path() -> None:
    """Add sibling `uarcap_next_gen_pytorch/src` and `uarcap_sc_vrr_unified/src` to `sys.path` cleanly."""
    research_root = Path(__file__).resolve().parents[3]
    for sub in ("uarcap_next_gen_pytorch/src", "uarcap_sc_vrr_unified/src"):
        cand = research_root / sub
        if cand.exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def load_frozen_protocol_config() -> dict[str, Any]:
    cfg_p = Path(__file__).resolve().parents[2] / "configs" / "FROZEN_SCALE_QDPP_PROTOCOL.json"
    return json.loads(cfg_p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Honest Full-Pipeline Cost & Budget Accounting (Item 2 — 1:1 Arm Parity!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScaleQDPPServerBudgetPlan:
    mode: str
    n_train_sources: int
    n_slates_per_train_query: int
    n_dagger_trained_models: int
    oof_eval_mode: str
    n_oof_extra_decodes: int
    n_dev_sources: int
    n_eval_scales: int
    eval_arms: tuple[str, ...]
    n_eval_arms: int
    adapter_contingency_decodes: int
    mean_beam5_sec_measured_a6000: float
    estimated_train_decodes: int
    estimated_dagger_decodes: int
    estimated_eval_decodes: int
    estimated_total_decodes: int
    authorized_max_beam5_decodes: int
    estimated_decode_gpu_minutes: float
    estimated_retrieval_and_pool_minutes: float
    estimated_startup_and_ptb_minutes: float
    estimated_training_and_oof_minutes: float
    estimated_total_wall_minutes: float
    recommended_authorized_wall_minutes: float
    estimated_retriever_backward_steps: int
    max_retriever_backward_steps: int
    max_llm_backward_steps: int = 0
    max_vram_gib: float = 42.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eval_arms"] = list(self.eval_arms)
        return d


def estimate_a6000_budget_plan(
    *,
    mode: str = "stage_q1_minimal_discriminating_128",
    n_train_sources: int = 128,
    n_slates_per_train_query: int = N_STRUCTURED_TRAIN_SLATES_WITH_ASPECTS,
    n_dagger_trained_models: int = 3,
    oof_eval_mode: str = "cached_slate_rerank",
    n_oof_live_variants: int = 2,
    n_dev_sources: int = 128,
    n_eval_scales: int = 1,
    eval_arms: Sequence[str] | None = None,
    include_adapter_contingency: bool = True,
    mean_beam5_sec: float = 0.36,
    epochs_round1: int = 24,
    epochs_dagger: int = 16,
    n_oof_folds: int = 5,
    n_oof_variants_total: int = 7,  # 4 learning objectives + 8-scalar no-cov + 2 adapter gate variants
    wall_safety_multiplier: float = 1.80,
) -> ScaleQDPPServerBudgetPlan:
    """Honest, end-to-end A6000 budget planner strictly matching actual evaluated arms & all pipeline phases."""
    if eval_arms is None:
        arms_tuple = DEFAULT_STAGE_Q2_PER_SCALE_ARMS if int(n_eval_scales) > 1 else DEFAULT_STAGE_Q1_EVAL_ARMS
    else:
        arms_tuple = tuple(str(a) for a in eval_arms)
    n_arms = len(arms_tuple)

    tr_dec = int(n_train_sources) * int(n_slates_per_train_query)
    oof_dec = 0 if oof_eval_mode == "cached_slate_rerank" else int(n_oof_live_variants) * int(n_train_sources)
    dag_dec = int(n_dagger_trained_models) * int(n_train_sources)
    ev_dec = int(n_dev_sources) * int(n_eval_scales) * int(n_arms)
    adp_cont = (int(n_train_sources) + int(n_dev_sources) * int(n_eval_scales)) if include_adapter_contingency else 0
    tot_dec = tr_dec + oof_dec + dag_dec + ev_dec + adp_cont
    auth_dec = int(math.ceil(tot_dec * 1.12 / 100.0) * 100)

    decode_min = (float(tot_dec) * float(mean_beam5_sec)) / 60.0
    # Chunked X-CLIP hubness + nested pool build (~2.0 min per scale + 0.015 min/query) + CSV/memmap I/O
    ret_pool_min = round(1.5 + 1.5 * float(n_eval_scales) + 0.008 * float(n_train_sources + n_dev_sources * n_eval_scales), 2)
    startup_min = 1.5
    # Retriever backward steps: OOF folds + final models (round1 + dagger) + adapter contingency
    est_ret_bwd = (
        int(n_oof_variants_total) * int(n_oof_folds) * int(epochs_round1)
        + (int(n_dagger_trained_models) + (1 if include_adapter_contingency else 0)) * (int(epochs_round1) + int(epochs_dagger))
    )
    max_ret_bwd = int(math.ceil(max(est_ret_bwd * 2.0, 1024) / 256.0) * 256)
    train_oof_min = round(max(1.0, (float(est_ret_bwd) * 0.08) / 60.0), 2)
    total_wall_min = round(decode_min + ret_pool_min + startup_min + train_oof_min + 2.0, 2)
    auth_wall_min = float(math.ceil((total_wall_min * float(wall_safety_multiplier)) / 15.0) * 15.0)

    return ScaleQDPPServerBudgetPlan(
        mode=str(mode),
        n_train_sources=int(n_train_sources),
        n_slates_per_train_query=int(n_slates_per_train_query),
        n_dagger_trained_models=int(n_dagger_trained_models),
        oof_eval_mode=str(oof_eval_mode),
        n_oof_extra_decodes=int(oof_dec),
        n_dev_sources=int(n_dev_sources),
        n_eval_scales=int(n_eval_scales),
        eval_arms=arms_tuple,
        n_eval_arms=n_arms,
        adapter_contingency_decodes=int(adp_cont),
        mean_beam5_sec_measured_a6000=float(mean_beam5_sec),
        estimated_train_decodes=int(tr_dec),
        estimated_dagger_decodes=int(dag_dec),
        estimated_eval_decodes=int(ev_dec),
        estimated_total_decodes=int(tot_dec),
        authorized_max_beam5_decodes=int(auth_dec),
        estimated_decode_gpu_minutes=round(decode_min, 2),
        estimated_retrieval_and_pool_minutes=ret_pool_min,
        estimated_startup_and_ptb_minutes=startup_min,
        estimated_training_and_oof_minutes=train_oof_min,
        estimated_total_wall_minutes=total_wall_min,
        recommended_authorized_wall_minutes=auth_wall_min,
        estimated_retriever_backward_steps=int(est_ret_bwd),
        max_retriever_backward_steps=int(max_ret_bwd),
        max_llm_backward_steps=0,
        max_vram_gib=42.0,
    )


# ---------------------------------------------------------------------------
# Strict Source Isolation, Full S4 Seal, Cache Key & Bootstrap CI
# ---------------------------------------------------------------------------

def assert_strict_source_disjoint_and_unsealed(
    train_vids: Sequence[str],
    eval_vids: Sequence[str],
    video_to_source: Mapping[str, str],
    *,
    allow_sealed_final_eval: bool = False,
) -> dict[str, Any]:
    """Fail-closed source isolation & sealed-test guard (`IDs >= 7010` forbidden during train/dev/OOF!)."""
    import re

    def _vid_num(v: str) -> int:
        m = re.search(r"(\d+)", str(v))
        return int(m.group(1)) if m else -1

    sealed_tr = [v for v in train_vids if _vid_num(v) >= SEALED_TEST_MIN_VIDEO_NUM]
    if sealed_tr:
        raise RuntimeError(f"SEALED_TEST_LEAK_IN_TRAIN: {sealed_tr[:5]}")
    if not allow_sealed_final_eval:
        sealed_ev = [v for v in eval_vids if _vid_num(v) >= SEALED_TEST_MIN_VIDEO_NUM]
        if sealed_ev:
            raise RuntimeError(f"SEALED_TEST_LEAK_IN_DEV_EVAL: {sealed_ev[:5]}")

    tr_src = {str(video_to_source[v]) for v in train_vids}
    ev_src = {str(video_to_source[v]) for v in eval_vids}
    overlap = tr_src & ev_src
    if overlap:
        raise RuntimeError(f"SOURCE_LEAKAGE_DETECTED: {len(overlap)} shared sources, e.g. {sorted(overlap)[:5]}")
    return {
        "n_train_vids": len(train_vids),
        "n_train_sources": len(tr_src),
        "n_eval_vids": len(eval_vids),
        "n_eval_sources": len(ev_src),
        "source_disjoint_verified": True,
        "sealed_test_clean": not allow_sealed_final_eval,
    }


def verify_s4_isolation_receipt_strict(
    receipt_path: str | Path,
    *,
    allowed_protocols: Sequence[str] = ("v2_1_pdqx",),
    require_production_eligible: bool = True,
    closure_override_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed cryptographic verification of S4 `receipt_pdq_isolation*.json` & `full_closure_sha256`."""
    res = verify_s4_receipt_cryptographic_seal(
        receipt_path,
        allowed_protocols=allowed_protocols,
        require_production_eligible=require_production_eligible,
        closure_override_path=closure_override_path,
    )
    return {k: v for k, v in res.items() if k != "receipt"}


def compute_strict_beam5_cache_key(
    *,
    video_id: str,
    ordered_evidence_captions: Sequence[str],
    model_identity_tag: str,
    prompt_template_sha256: str,
    beam_cfg_dict: Mapping[str, Any],
    refs_sha256: str,
    scorer_df_sha256: str,
) -> str:
    """7-axis collision-free cache key ensuring incompatible decodes/orders/scorers are NEVER reused."""
    payload = {
        "schema": SCALE_QDPP_CACHE_SCHEMA,
        "video_id": str(video_id),
        "ordered_captions": [" ".join(str(c).splitlines()).strip() for c in ordered_evidence_captions],
        "model_identity_tag": str(model_identity_tag),
        "prompt_template_sha256": str(prompt_template_sha256),
        "beam_cfg": dict(sorted((str(k), v) for k, v in beam_cfg_dict.items())),
        "refs_sha256": str(refs_sha256),
        "scorer_df_sha256": str(scorer_df_sha256),
    }
    return sha256_json_canonical(payload)


def source_clustered_paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    source_ids: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Exact source-clustered paired bootstrap CI (`A - B`) respecting video source dependence."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b) or len(a) != len(source_ids) or len(a) == 0:
        raise ValueError("Mismatched or empty arrays for paired bootstrap.")
    by_src: dict[str, list[int]] = {}
    for i, s in enumerate(source_ids):
        by_src.setdefault(str(s), []).append(i)
    clusters = list(by_src.values())
    n_c = len(clusters)
    diff = a - b
    obs_diff = float(diff.mean())
    rng = np.random.default_rng(int(seed))
    c_sums = np.array([float(diff[idxs].sum()) for idxs in clusters], dtype=np.float64)
    c_cnts = np.array([float(len(idxs)) for idxs in clusters], dtype=np.float64)
    draws = rng.integers(0, n_c, size=(int(n_boot), n_c))
    boot_diffs = c_sums[draws].sum(axis=1) / np.maximum(c_cnts[draws].sum(axis=1), 1.0)
    lo, hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
    p_one = float(np.mean(boot_diffs <= 0.0))
    p_two = float(2.0 * min(np.mean(boot_diffs <= 0.0), np.mean(boot_diffs >= 0.0)))
    return {
        "n_videos": len(a),
        "n_unique_sources": n_c,
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "mean_diff": round(obs_diff, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "ci95_strictly_positive": bool(lo > 0.0),
        "p_one_sided_a_gt_b": round(p_one, 6),
        "p_two_sided": round(min(1.0, p_two), 6),
    }


# ---------------------------------------------------------------------------
# Real Production EVCap + Vicuna-7B + Official PTB + 7-Axis Cache Engine (Item 1)
# ---------------------------------------------------------------------------

class ProductionEVCapDecodeEngine:
    """Zero-callback real Ubuntu A6000 decode & official Java PTB CIDEr engine with persistent 7-axis caching."""

    def __init__(
        self,
        *,
        evcap: Any,
        tokenizer: Any,
        beam_fn: Callable[..., list[str]],
        prompt_builder: Any,
        ptb_scorer: Any,
        beam5_cache: Any,
        get_visual_embeds_fn: Callable[[str], torch.Tensor],
        refs_by_vid: Mapping[str, Sequence[str]],
        device: str = "cuda:0",
        beam_width: int = 5,
        decode_seed: int = 42,
        ledger: Any | None = None,
    ) -> None:
        self.evcap = evcap
        self.tokenizer = tokenizer
        self.beam_fn = beam_fn
        self.prompt_builder = prompt_builder
        self.ptb_scorer = ptb_scorer
        self.beam5_cache = beam5_cache
        self.get_visual_embeds_fn = get_visual_embeds_fn
        self.refs_by_vid = refs_by_vid
        self.device = str(device)
        self.beam_width = int(beam_width)
        self.decode_seed = int(decode_seed)
        self.ledger = ledger
        self._tok_len_cache: dict[str, float] = {}

    @classmethod
    def from_server_config(
        cls,
        *,
        server_spec: Mapping[str, Any],
        train512_vids: Sequence[str],
        refs_by_vid: Mapping[str, Sequence[str]],
        cache_dir: str | Path,
        device: str = "cuda:0",
        beam_width: int = 5,
        decode_seed: int = 42,
        ledger: Any | None = None,
        require_official_ptb: bool = True,
    ) -> "ProductionEVCapDecodeEngine":
        _ensure_shared_server_packages_on_path()
        from uarcap_next_gen.server_loaders import (
            load_real_evcap_and_vicuna,
            project_qformer_cache_to_llama_visual_embeds,
            resolve_qformer_cache_file,
            resolve_v42_ptb_scorer_class,
        )
        from uarcap_next_gen.u_idf_scorer import EVCapPromptBuilder
        from uarcap_sc_vrr.beam5_cache import PersistentBeam5GenerationCache, build_server_beam5_cache_identity

        ev_cfg = server_spec["evcap"]
        ft_cfg = server_spec["features"]
        FrozenPTBCIDErScorer = resolve_v42_ptb_scorer_class()
        ptb = FrozenPTBCIDErScorer(
            training_refs_by_vid=refs_by_vid,
            idf_corpus_video_ids=list(train512_vids),
            cocoeval_dir=ev_cfg["scorer_dir"],
            require_official_ptb=bool(require_official_ptb),
        )
        evcap, tok, beam_fn = load_real_evcap_and_vicuna(
            evcap_repo_root=ev_cfg["repo_root"],
            evcap_checkpoint_path=ev_cfg["checkpoint_path"],
            vicuna_dir=ev_cfg["vicuna_dir"],
            expected_ckpt_sha256=ev_cfg["checkpoint_sha256"],
            device=device,
        )
        prompt_text = Path(ev_cfg["production_prompt_file_path"]).read_text(encoding="utf-8")
        builder = EVCapPromptBuilder(tok, evcap.llama_model.model.embed_tokens, prompt_template=prompt_text)

        autocast_on = bool(str(device).startswith("cuda") and torch.cuda.is_available())
        model_dtype = str(next(evcap.llama_model.parameters()).dtype)
        ident = build_server_beam5_cache_identity(
            server_spec=server_spec,
            prompt_template_sha256=builder.template_sha256,
            ptb_scorer=ptb,
            model_dtype=model_dtype,
            autocast_enabled=autocast_on,
            beam_width=int(beam_width),
            max_len=32,
            decode_seed=int(decode_seed),
        )
        b5_cache = PersistentBeam5GenerationCache(cache_dir, ident)
        vis_cache: dict[str, torch.Tensor] = {}

        def _get_vis(vid: str) -> torch.Tensor:
            if vid not in vis_cache:
                p = resolve_qformer_cache_file(
                    vid,
                    checkpoint_sha256=ev_cfg["checkpoint_sha256"],
                    primary_ckpt_dir=ft_cfg["qformer_cache_ckpt_dir"],
                    fallback_dir=ft_cfg["qformer_cache_16x32x768_dir"],
                )
                vis_cache[vid] = project_qformer_cache_to_llama_visual_embeds(evcap, np.load(p), device=device)
            return vis_cache[vid]

        return cls(
            evcap=evcap,
            tokenizer=tok,
            beam_fn=beam_fn,
            prompt_builder=builder,
            ptb_scorer=ptb,
            beam5_cache=b5_cache,
            get_visual_embeds_fn=_get_vis,
            refs_by_vid=refs_by_vid,
            device=device,
            beam_width=beam_width,
            decode_seed=decode_seed,
            ledger=ledger,
        )

    def token_len(self, caption: str) -> float:
        s = " ".join(str(caption).splitlines()).strip()
        if s not in self._tok_len_cache:
            ids = self.tokenizer(s, add_special_tokens=False).input_ids
            self._tok_len_cache[s] = float(max(1, len(ids)))
        return self._tok_len_cache[s]

    def _score_ptb(self, vid: str, pred: str, refs: Sequence[str]) -> float:
        tok_refs_map = getattr(self.ptb_scorer, "_tok_refs_by_vid", None)
        if isinstance(tok_refs_map, dict) and str(vid) in tok_refs_map:
            return float(self.ptb_scorer.score_single(vid, pred, refs=None))
        return float(self.ptb_scorer.score_single(vid, pred, refs=list(refs)))

    def decode_and_score(
        self,
        video_id: str,
        ordered_captions: Sequence[str],
        *,
        source_stage: str = "scale_qdpp",
    ) -> tuple[str, float]:
        refs = [str(r) for r in self.refs_by_vid[str(video_id)]]
        if self.beam5_cache is not None:
            hit = self.beam5_cache.get(video_id, ordered_captions, refs, require_prediction=True)
            if hit is not None:
                if self.ledger is not None and hasattr(self.ledger, "record_beam5_cache_hit"):
                    self.ledger.record_beam5_cache_hit()
                return str(hit["prediction"]), float(hit["cider_x100"])

        if self.ledger is not None:
            if hasattr(self.ledger, "check_limits"):
                self.ledger.check_limits("before_beam5", current_vram_gib=_live_vram_gib(self.device))
            if hasattr(self.ledger, "reserve_beam5_decode"):
                self.ledger.reserve_beam5_decode()

        t0 = time.perf_counter()
        built = self.prompt_builder.build(self.get_visual_embeds_fn(str(video_id)), list(ordered_captions))
        torch.manual_seed(int(self.decode_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(self.decode_seed))
        autocast_ctx = (
            torch.amp.autocast("cuda", enabled=True)
            if (self.device.startswith("cuda") and torch.cuda.is_available())
            else contextlib.nullcontext()
        )
        with torch.no_grad(), autocast_ctx:
            sent = self.beam_fn(
                embeddings=built.prompt_embeds,
                tokenizer=self.tokenizer,
                beam_width=int(self.beam_width),
                model=self.evcap.llama_model,
            )[0]
        pred = str(sent).strip().split("\n")[0].strip()
        cider = self._score_ptb(str(video_id), pred, refs)
        dt = time.perf_counter() - t0

        if self.beam5_cache is not None:
            self.beam5_cache.put(
                video_id, ordered_captions, refs, prediction=pred, cider_x100=cider, source_stage=source_stage
            )
        if self.ledger is not None and hasattr(self.ledger, "record_beam5_completion"):
            self.ledger.record_beam5_completion(dt, _live_vram_gib(self.device))
        return pred, float(cider)


# ---------------------------------------------------------------------------
# Fair Multi-Arm Evaluation (Strict 1:1 Arm Parity + Fail-Closed Small Pool!)
# ---------------------------------------------------------------------------

def evaluate_all_arms_on_queries(
    *,
    model_9scalar: ScaleQDPPNet,
    eval_records: Sequence[QueryRolloutRecord],
    decode_and_score_fn: Callable[[QueryRolloutRecord, list[int]], tuple[str, float]],
    model_reg: ScaleQDPPNet | None = None,
    model_ltr: ScaleQDPPNet | None = None,
    model_adapter: ScaleQDPPNet | None = None,
    include_small_anchor_arm: bool = True,
    include_distorted_greedy: bool = False,
    include_optional_loo_mbr: bool = False,
    ngram_idf: Mapping[tuple[str, ...], float] | None = None,
) -> dict[str, Any]:
    """Run fair matched-pool evaluation across all core baselines + `Scale-QDPP` + Item 6 objective comparators.

    Fail-closed guarantee (Item 3):
      When `include_small_anchor_arm=True`, `small_orig_k5` uses `select_independent_small_top_k(...)`,
      which RAISES `ValueError("INSUFFICIENT_INDEPENDENT_SMALL_CANDIDATES")` instead of silently falling back
      to `large_raw`!
    """
    arms_scores: dict[str, list[float]] = {}
    if include_small_anchor_arm:
        arms_scores["small_orig_k5"] = []
        arms_scores["large_raw_k5"] = []
        arms_scores["large_raw_k7"] = []
    else:
        arms_scores["raw_k5"] = []
        arms_scores["raw_k7"] = []
    arms_scores["qb_norm_k5"] = []
    arms_scores["qb_norm_mmr_k5"] = []
    if model_reg is not None:
        arms_scores["scale_qdpp_reg_adak"] = []
    if model_ltr is not None:
        arms_scores["scale_qdpp_ltr_adak"] = []
    arms_scores["scale_qdpp_setdpo_k5_pure_gain"] = []
    arms_scores["scale_qdpp_setdpo_adak"] = []
    if model_adapter is not None:
        arms_scores["scale_qdpp_adapter_adak"] = []
    if include_distorted_greedy:
        arms_scores["scale_qdpp_distorted_greedy"] = []
    if include_optional_loo_mbr:
        arms_scores["scale_qdpp_opt_loo_mbr"] = []

    adak_counts: list[int] = []
    source_ids = [r.source_id for r in eval_records]
    raw5_key = "large_raw_k5" if include_small_anchor_arm else "raw_k5"
    raw7_key = "large_raw_k7" if include_small_anchor_arm else "raw_k7"

    with torch.no_grad():
        for rec in eval_records:
            E = rec.pool_embs_unit.cpu().numpy()
            q = rec.q_unit.cpu().numpy()
            zh = rec.z_hub.cpu().numpy()
            sims = E @ q
            z_s = (sims - float(sims.mean())) / (float(sims.std()) + 1e-6)
            M = len(sims)
            va_t, aw_t = rec.resolved_aspects()

            if include_small_anchor_arm:
                s_sm = select_independent_small_top_k(
                    sims=sims,
                    is_small_mask=rec.is_small_mask,
                    k=5,
                    small_only_local_top=rec.small_only_local_top,
                    video_id=rec.video_id,
                )
                arms_scores["small_orig_k5"].append(decode_and_score_fn(rec, s_sm)[1])

            s_raw5 = np.argsort(-sims, kind="mergesort")[: min(5, M)].tolist()
            s_raw7 = np.argsort(-sims, kind="mergesort")[: min(7, M)].tolist()
            s_qb5 = np.argsort(-(z_s - 0.55 * zh), kind="mergesort")[: min(5, M)].tolist()

            s_mmr: list[int] = []
            used: set[int] = set()
            for _ in range(min(5, M)):
                sc = z_s - 0.55 * zh
                if s_mmr:
                    sc = sc - 1.20 * (E @ E[s_mmr].T).max(axis=1)
                for ui in used:
                    sc[ui] = -1e9
                bi = int(np.argmax(sc))
                s_mmr.append(bi)
                used.add(bi)

            # Fixed-k=5 maximizing pure monotone submodular gain G_theta(S) -> exact (1-1/e) Nemhauser-Wolsey!
            sel_k5_pg = model_9scalar.select_slate(
                q_unit=rec.q_unit, pool_embs_unit=rec.pool_embs_unit, z_hub=rec.z_hub,
                cap_tokens=rec.cap_tokens, z_dens=rec.z_dens, mu_corpus_unit=rec.mu_corpus_unit,
                visual_aspects=va_t, aspect_weights=aw_t, fixed_k=5, inference_mode="fixed_k_pure_gain",
            )["selected_indices"]
            sel_ada_info = model_9scalar.select_slate(
                q_unit=rec.q_unit, pool_embs_unit=rec.pool_embs_unit, z_hub=rec.z_hub,
                cap_tokens=rec.cap_tokens, z_dens=rec.z_dens, mu_corpus_unit=rec.mu_corpus_unit,
                visual_aspects=va_t, aspect_weights=aw_t, inference_mode="greedy_equilibrium",
            )
            sel_ada = sel_ada_info["selected_indices"]
            adak_counts.append(len(sel_ada))

            arms_scores[raw5_key].append(decode_and_score_fn(rec, s_raw5)[1])
            arms_scores[raw7_key].append(decode_and_score_fn(rec, s_raw7)[1])
            arms_scores["qb_norm_k5"].append(decode_and_score_fn(rec, s_qb5)[1])
            arms_scores["qb_norm_mmr_k5"].append(decode_and_score_fn(rec, s_mmr)[1])
            arms_scores["scale_qdpp_setdpo_k5_pure_gain"].append(decode_and_score_fn(rec, sel_k5_pg)[1])
            arms_scores["scale_qdpp_setdpo_adak"].append(decode_and_score_fn(rec, sel_ada)[1])

            if model_reg is not None:
                sel_reg = model_reg.select_slate(
                    q_unit=rec.q_unit, pool_embs_unit=rec.pool_embs_unit, z_hub=rec.z_hub,
                    cap_tokens=rec.cap_tokens, z_dens=rec.z_dens, mu_corpus_unit=rec.mu_corpus_unit,
                    visual_aspects=va_t, aspect_weights=aw_t,
                )["selected_indices"]
                arms_scores["scale_qdpp_reg_adak"].append(decode_and_score_fn(rec, sel_reg)[1])

            if model_ltr is not None:
                sel_ltr = model_ltr.select_slate(
                    q_unit=rec.q_unit, pool_embs_unit=rec.pool_embs_unit, z_hub=rec.z_hub,
                    cap_tokens=rec.cap_tokens, z_dens=rec.z_dens, mu_corpus_unit=rec.mu_corpus_unit,
                    visual_aspects=va_t, aspect_weights=aw_t,
                )["selected_indices"]
                arms_scores["scale_qdpp_ltr_adak"].append(decode_and_score_fn(rec, sel_ltr)[1])

            if model_adapter is not None:
                sel_adp = model_adapter.select_slate(
                    q_unit=rec.q_unit, pool_embs_unit=rec.pool_embs_unit, z_hub=rec.z_hub,
                    cap_tokens=rec.cap_tokens, z_dens=rec.z_dens, mu_corpus_unit=rec.mu_corpus_unit,
                    visual_aspects=va_t, aspect_weights=aw_t,
                )["selected_indices"]
                arms_scores["scale_qdpp_adapter_adak"].append(decode_and_score_fn(rec, sel_adp)[1])

            if include_distorted_greedy:
                sel_dg = model_9scalar.select_slate(
                    q_unit=rec.q_unit, pool_embs_unit=rec.pool_embs_unit, z_hub=rec.z_hub,
                    cap_tokens=rec.cap_tokens, z_dens=rec.z_dens, mu_corpus_unit=rec.mu_corpus_unit,
                    visual_aspects=va_t, aspect_weights=aw_t, inference_mode="distorted_greedy",
                )["selected_indices"]
                arms_scores["scale_qdpp_distorted_greedy"].append(decode_and_score_fn(rec, sel_dg)[1])

            if include_optional_loo_mbr:
                views = build_loo_short_views(sel_k5_pg)
                hyps_and_sc = [decode_and_score_fn(rec, v) for v in views]
                mbr = select_pure_consensus_mbr([h for h, _ in hyps_and_sc], ngram_idf=ngram_idf)
                arms_scores["scale_qdpp_opt_loo_mbr"].append(hyps_and_sc[int(mbr["selected_index"])][1])

    means = {k: round(float(np.mean(v)), 6) for k, v in arms_scores.items()}
    comparisons: dict[str, Any] = {
        "adak_vs_raw_k5": source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_setdpo_adak"], arms_scores[raw5_key], source_ids
        ),
        "adak_vs_qb_norm_mmr_k5": source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_setdpo_adak"], arms_scores["qb_norm_mmr_k5"], source_ids
        ),
        "adak_vs_k5_pure_gain": source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_setdpo_adak"], arms_scores["scale_qdpp_setdpo_k5_pure_gain"], source_ids
        ),
    }
    if include_small_anchor_arm:
        comparisons["adak_vs_small_orig_k5"] = source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_setdpo_adak"], arms_scores["small_orig_k5"], source_ids
        )
    if model_reg is not None:
        comparisons["setdpo_vs_real_utility_reg"] = source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_setdpo_adak"], arms_scores["scale_qdpp_reg_adak"], source_ids
        )
    if model_ltr is not None:
        comparisons["setdpo_vs_listwise_ltr"] = source_clustered_paired_bootstrap_ci(
            arms_scores["scale_qdpp_setdpo_adak"], arms_scores["scale_qdpp_ltr_adak"], source_ids
        )
    return {
        "schema_version": SCALE_QDPP_PROTOCOL_VERSION,
        "evaluated_arms": list(arms_scores.keys()),
        "n_evaluated_arms": len(arms_scores),
        "n_eval_queries": len(eval_records),
        "mean_adak": round(float(np.mean(adak_counts)), 4) if adak_counts else 0.0,
        "arm_mean_cider_x100": means,
        "per_query_scores": {k: [round(float(x), 4) for x in v] for k, v in arms_scores.items()},
        "source_ids": list(source_ids),
        "paired_bootstrap": comparisons,
    }


# ---------------------------------------------------------------------------
# End-to-End Production Stage Q1 & Stage Q2 Runners (Zero Ad-Hoc Callbacks!)
# ---------------------------------------------------------------------------

def _pool_to_rollout_record(
    pool: NestedScaleCandidatePool,
    q_unit: np.ndarray,
    *,
    decode_engine: ProductionEVCapDecodeEngine | None,
    build_slates: bool,
    source_stage: str,
) -> QueryRolloutRecord:
    if build_slates:
        snames, slates = build_structured_multiscale_slates(
            q_unit=q_unit,
            pool_embs_unit=pool.pool_embs_unit,
            z_hub=pool.z_hub,
            z_dens=pool.z_dens,
            cap_tokens=pool.cap_tokens,
            is_small_mask=pool.is_small_mask,
            visual_aspects=pool.visual_aspects,
            aspect_weights=pool.aspect_weights,
            small_only_local_top=pool.small_only_local_top,
            video_id=pool.video_id,
        )
        assert decode_engine is not None
        rewards = [
            decode_engine.decode_and_score(
                pool.video_id, [pool.captions[i] for i in sl], source_stage=source_stage
            )[1]
            for sl in slates
        ]
    else:
        snames, slates, rewards = [], [], []

    return QueryRolloutRecord(
        video_id=pool.video_id,
        source_id=pool.source_id,
        q_unit=torch.from_numpy(np.asarray(q_unit, dtype=np.float32)),
        pool_embs_unit=torch.from_numpy(pool.pool_embs_unit),
        z_hub=torch.from_numpy(pool.z_hub),
        z_dens=torch.from_numpy(pool.z_dens),
        cap_tokens=torch.from_numpy(pool.cap_tokens),
        is_small_mask=pool.is_small_mask,
        slates=slates,
        slate_names=snames,
        real_cider_rewards=rewards,
        mu_corpus_unit=torch.from_numpy(pool.mu_corpus_unit),
        visual_aspects=None if pool.visual_aspects is None else torch.from_numpy(pool.visual_aspects),
        aspect_weights=None if pool.aspect_weights is None else torch.from_numpy(pool.aspect_weights),
        captions=list(pool.captions),
        global_e_rows=list(pool.global_e_rows),
        small_only_local_top=list(pool.small_only_local_top),
    )


def _load_real_server_data_and_s4_chain(
    *,
    server_config_path: str | Path,
    s4_receipt_path: str | Path,
    n_train_sources: int,
    n_dev_sources: int,
    require_production_s4: bool = True,
    s4_closure_override: str | Path | None = None,
    tier_targets: Sequence[tuple[str, int]] = (("10k", 10_000), ("100k", 100_000), ("500k", 500_000)),
) -> dict[str, Any]:
    _ensure_shared_server_packages_on_path()
    from uarcap_next_gen.cohort_builder import extract_source_isolated_splits, select_canonical_one_video_per_source
    from uarcap_next_gen.server_loaders import load_videoufo_captions_and_sources_chunked
    from uarcap_sc_vrr.xclip_features import XCLIPMultiAspectFeatureStore

    spec = json.loads(Path(server_config_path).read_text(encoding="utf-8"))
    feat = spec["features"]
    vid_ids = [ln.strip() for ln in Path(feat["ids_train_split1683_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    split_manifest = json.loads(Path(feat["source_split_manifest_path"]).read_text(encoding="utf-8"))
    splits = extract_source_isolated_splits(split_manifest, vid_ids)
    refs_all = json.loads(Path(feat["references_json_path"]).read_text(encoding="utf-8"))
    store = XCLIPMultiAspectFeatureStore(
        q_array=feat["q_train_split1683_path"],
        I_array=feat["I_train_split1683_path"],
        video_ids=vid_ids,
        video_to_source=splits["video_to_source"],
    )

    train_pairs = select_canonical_one_video_per_source(
        splits["train_512_vids"], splits["video_to_source"], n_sources=int(n_train_sources), salt="ScaleQDPP_Train_v2"
    )
    dev_pairs = select_canonical_one_video_per_source(
        splits["heldout_dev_vids"], splits["video_to_source"], n_sources=int(n_dev_sources), salt="ScaleQDPP_Dev_v2"
    )
    split_guard = assert_strict_source_disjoint_and_unsealed(
        [v for v, _ in train_pairs], [v for v, _ in dev_pairs], splits["video_to_source"], allow_sealed_final_eval=False
    )

    E_mmap = np.load(feat["E_videoufo_path"], mmap_mode="r")
    csv_cids, csv_srcs, all_caps = load_videoufo_captions_and_sources_chunked(feat["videoufo_csv_path"])
    n_e = int(E_mmap.shape[0])
    spot_indices = sorted({0, n_e // 4, n_e // 2, (3 * n_e) // 4, n_e - 1})
    spot_rows = {i: str(csv_cids[i]) for i in spot_indices if 0 <= i < len(csv_cids)}
    brief_ids_path = feat.get("E_videoufo_ids_path") or feat.get("videoufo_brief_ids_path")
    if not brief_ids_path:
        raise KeyError("server_config['features'] missing E_videoufo_ids_path / videoufo_brief_ids_path")

    all_query_sources = sorted(set(splits["train_512_sources"]) | set(splits["heldout_dev_sources"]))
    s4_chain = verify_s4_full_seal_and_build_nested_chain(
        receipt_path=s4_receipt_path,
        e_rows_total=n_e,
        videoufo_brief_ids_path=brief_ids_path,
        query_source_ids=all_query_sources,
        caption_csv_check_rows=spot_rows,
        tier_targets=tier_targets,
        allowed_protocols=("v2_1_pdqx",),
        require_production_eligible=require_production_s4,
        closure_override_path=s4_closure_override,
    )
    return {
        "spec": spec,
        "splits": splits,
        "refs_all": refs_all,
        "store": store,
        "train_pairs": train_pairs,
        "dev_pairs": dev_pairs,
        "split_guard": split_guard,
        "E_mmap": E_mmap,
        "all_caps": all_caps,
        "csv_srcs": csv_srcs,
        "s4_chain": s4_chain,
    }


def run_stage_q1_production(
    *,
    server_config_path: str | Path,
    s4_receipt_path: str | Path,
    auth_token_file: str | Path,
    budget_ledger_path: str | Path,
    output_dir: str | Path,
    shared_beam5_cache_dir: str | Path | None = None,
    device: str = "cuda:0",
    gpu_lock_path: str | Path | None = None,
    authorize_gpu: bool = False,
    n_train_sources: int = 128,
    n_dev_sources: int = 128,
    small_anchor_tier: str = "100k",
    target_large_tier: str = "full_isolated",
    oof_eval_mode: str = "cached_slate_rerank",
    epochs_round1: int = 24,
    epochs_dagger: int = 16,
    chunk_size: int = 65536,
    seed: int = 20261220,
    # Internal test-only dependency injection hooks (NEVER exposed as ad-hoc user CLI callbacks!)
    _engine_override: ProductionEVCapDecodeEngine | None = None,
    _require_production_s4: bool = True,
    _s4_closure_override: str | Path | None = None,
    _tier_targets_override: Sequence[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """End-to-end zero-callback production Stage Q1 (128-source discriminating validation + Item 6 objective shootout)."""
    _ensure_shared_server_packages_on_path()
    from uarcap_next_gen.gpu_ledger import PersistentGPUBudgetLedger, load_and_verify_gpu_authorization
    from uarcap_next_gen.server_loaders import DEFAULT_GPU_LOCK_PATH, NonBlockingGPULock

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    auth = load_and_verify_gpu_authorization(auth_token_file, expected_gate="scale_qdpp_stage_q1")
    ledger = PersistentGPUBudgetLedger.from_authorization(budget_ledger_path, auth)

    tiers = _tier_targets_override or (("10k", 10_000), ("100k", 100_000), ("500k", 500_000))
    data = _load_real_server_data_and_s4_chain(
        server_config_path=server_config_path,
        s4_receipt_path=s4_receipt_path,
        n_train_sources=n_train_sources,
        n_dev_sources=n_dev_sources,
        require_production_s4=_require_production_s4,
        s4_closure_override=_s4_closure_override,
        tier_targets=tiers,
    )
    spec, splits, refs_all, store = data["spec"], data["splits"], data["refs_all"], data["store"]
    s4_chain: VerifiedS4NestedAssetChain = data["s4_chain"]
    E_mmap, all_caps, csv_srcs = data["E_mmap"], data["all_caps"], data["csv_srcs"]

    lock_ctx = (
        NonBlockingGPULock(gpu_lock_path or DEFAULT_GPU_LOCK_PATH, authorized=bool(authorize_gpu))
        if str(device).startswith("cuda")
        else contextlib.nullcontext()
    )

    with lock_ctx:
        b5_dir = Path(shared_beam5_cache_dir) if shared_beam5_cache_dir else (out_dir / "beam5_gen_cache")
        engine = (
            _engine_override
            if _engine_override is not None
            else ProductionEVCapDecodeEngine.from_server_config(
                server_spec=spec,
                train512_vids=splits["train_512_vids"],
                refs_by_vid=refs_all,
                cache_dir=b5_dir,
                device=device,
                ledger=ledger,
                require_official_ptb=True,
            )
        )
        if engine.ledger is None:
            engine.ledger = ledger

        # 1. Fit corpus geometry strictly against train_512 reference query bank
        ref_bank = store.get_reference_query_bank(splits["train_512_vids"])
        large_rows = s4_chain.scale_rows[target_large_tier]
        small_rows = s4_chain.scale_rows[small_anchor_tier]
        geom_large, row_to_loc_large = fit_scale_geometry_stats_chunked(
            E_source=E_mmap, active_rows=large_rows, query_bank_unit=ref_bank,
            top_q=20, chunk_size=chunk_size, device=device, ledger=ledger,
        )

        # 2. Build independent nested pools for train & dev (ZERO silent fallback to large_raw!)
        pool_builder = IndependentNestedPoolBuilder(
            m_small=24, m_large=48, m_aspect=16, max_pool_size=88,
            min_required_small=5, chunk_size=chunk_size, device=device,
        )
        clip_src_fn = lambda r: s4_chain.clip_id_to_canonical_source.get(s4_chain.all_clip_ids[r], csv_srcs[r])

        train_records: list[QueryRolloutRecord] = []
        for vid, src_id in data["train_pairs"]:
            qobj = store.get_query(vid, device="cpu")
            pool = pool_builder.build_pool_for_query(
                video_id=vid, source_id=src_id, q_unit=qobj.q_global.numpy(),
                E_source=E_mmap, target_active_rows=large_rows, target_scale_name=target_large_tier,
                target_geom=geom_large, target_row_to_loc=row_to_loc_large,
                caption_lookup_fn=lambda r: all_caps[r], token_len_fn=engine.token_len,
                small_active_rows=small_rows, small_scale_name=small_anchor_tier,
                clip_source_lookup_fn=clip_src_fn, I_patches=qobj.I_patches.numpy(), ledger=ledger,
            )
            train_records.append(
                _pool_to_rollout_record(pool, qobj.q_global.numpy(), decode_engine=engine, build_slates=True, source_stage="stage_q1_r1")
            )

        dev_records: list[QueryRolloutRecord] = []
        for vid, src_id in data["dev_pairs"]:
            qobj = store.get_query(vid, device="cpu")
            pool = pool_builder.build_pool_for_query(
                video_id=vid, source_id=src_id, q_unit=qobj.q_global.numpy(),
                E_source=E_mmap, target_active_rows=large_rows, target_scale_name=target_large_tier,
                target_geom=geom_large, target_row_to_loc=row_to_loc_large,
                caption_lookup_fn=lambda r: all_caps[r], token_len_fn=engine.token_len,
                small_active_rows=small_rows, small_scale_name=small_anchor_tier,
                clip_source_lookup_fn=clip_src_fn, I_patches=qobj.I_patches.numpy(), ledger=ledger,
            )
            dev_records.append(
                _pool_to_rollout_record(pool, qobj.q_global.numpy(), decode_engine=None, build_slates=False, source_stage="stage_q1_dev")
            )

        def _decode_slate(rec: QueryRolloutRecord, sl: list[int]) -> tuple[str, float]:
            assert rec.captions is not None
            return engine.decode_and_score(rec.video_id, [rec.captions[i] for i in sl], source_stage="stage_q1_eval")

        # 3. Zero-extra-decode 5-fold source-grouped OOF shootout across ALL 4 Item-6 objectives + Adapter Gate!
        embed_dim = int(E_mmap.shape[1])
        base_cfg = ScaleQDPPConfig(embed_dim=embed_dim, use_query_adapter=False)
        tcfg_base = ScaleSetDPOConfig(
            loss_type="expansion_setdpo", epochs_round1=epochs_round1, epochs_dagger=epochs_dagger, seed=seed
        )
        oof_objectives = source_grouped_oof_objective_comparison(
            train_records, base_cfg=base_cfg, train_cfg=tcfg_base, n_folds=5, ledger=ledger
        )
        oof_adapter_gate = source_grouped_oof_model_selection(
            train_records,
            base_cfg=base_cfg,
            train_cfg=tcfg_base,
            eval_slate_reward_fn=(lambda r, s: _decode_slate(r, s)[1]) if oof_eval_mode == "live_decode" else None,
            oof_eval_mode=oof_eval_mode,
            n_folds=5,
            ledger=ledger,
        )

        # 4. Train 3 direct real-generation models (Expansion-SetDPO, RealUtility-HuberReg, Listwise-LTR) + optional adapter
        ckpt_dir = out_dir / "checkpoints"
        trained_summaries: dict[str, Any] = {}
        models_by_obj: dict[str, ScaleQDPPNet] = {}
        for obj_name in ("expansion_setdpo", "real_utility_reg", "listwise_ltr"):
            m = ScaleQDPPNet(base_cfg)
            tc = ScaleSetDPOConfig(
                loss_type=obj_name, epochs_round1=epochs_round1, epochs_dagger=epochs_dagger, seed=seed
            )
            tr_info = train_scale_setdpo_with_dagger(
                m, train_records, cfg=tc,
                on_policy_reward_fn=lambda r, s: _decode_slate(r, s)[1],
                ledger=ledger, arm_tag=f"q1_{obj_name}",
                checkpoint_path=ckpt_dir / f"q1_{obj_name}.pt", resume_if_exists=True,
            )
            models_by_obj[obj_name] = m
            trained_summaries[obj_name] = tr_info

        model_adapter: ScaleQDPPNet | None = None
        if oof_adapter_gate["selected_use_query_adapter"]:
            m_adp = ScaleQDPPNet(ScaleQDPPConfig(**{**base_cfg.to_dict(), "use_query_adapter": True}))
            trained_summaries["expansion_setdpo_adapter"] = train_scale_setdpo_with_dagger(
                m_adp, train_records, cfg=tcfg_base,
                on_policy_reward_fn=lambda r, s: _decode_slate(r, s)[1],
                ledger=ledger, arm_tag="q1_adapter",
                checkpoint_path=ckpt_dir / "q1_adapter.pt", resume_if_exists=True,
            )
            model_adapter = m_adp

        # 5. Evaluate ALL 9 default arms (+ optional adapter if OOF-approved) on held-out dev128!
        eval_res = evaluate_all_arms_on_queries(
            model_9scalar=models_by_obj["expansion_setdpo"],
            eval_records=dev_records,
            decode_and_score_fn=_decode_slate,
            model_reg=models_by_obj["real_utility_reg"],
            model_ltr=models_by_obj["listwise_ltr"],
            model_adapter=model_adapter,
            include_small_anchor_arm=True,
        )

        # Stage Q1 Pass/Fail Verdict (checking best learned objective cleanly!)
        learned_arms = [
            a for a in ("scale_qdpp_setdpo_adak", "scale_qdpp_reg_adak", "scale_qdpp_ltr_adak", "scale_qdpp_adapter_adak")
            if a in eval_res["arm_mean_cider_x100"]
        ]
        best_learned_arm = max(learned_arms, key=lambda a: eval_res["arm_mean_cider_x100"][a])
        best_vs_large = source_clustered_paired_bootstrap_ci(
            eval_res["per_query_scores"][best_learned_arm],
            eval_res["per_query_scores"]["large_raw_k5"],
            eval_res["source_ids"],
        )
        best_vs_small = source_clustered_paired_bootstrap_ci(
            eval_res["per_query_scores"][best_learned_arm],
            eval_res["per_query_scores"]["small_orig_k5"],
            eval_res["source_ids"],
        )
        means = eval_res["arm_mean_cider_x100"]
        ledger_snap = ledger.snapshot()
        passed = bool(
            best_vs_large["ci95_strictly_positive"]
            and means[best_learned_arm] > means["qb_norm_mmr_k5"]
            and means[best_learned_arm] >= means["small_orig_k5"]
            and int(ledger_snap["counts"]["physical_llm_backward_steps"]) == 0
        )

        report = {
            "schema_version": "uarcap_scale_qdpp_stage_q1_report_v2",
            "protocol_version": SCALE_QDPP_PROTOCOL_VERSION,
            "verdict": "STAGE_Q1_PASS" if passed else "STAGE_Q1_FAIL",
            "best_learned_arm": best_learned_arm,
            "best_learned_vs_large_raw_k5": best_vs_large,
            "best_learned_vs_small_orig_k5": best_vs_small,
            "s4_chain_verified": s4_chain.summary_dict(),
            "split_guard": data["split_guard"],
            "oof_objective_shootout": oof_objectives,
            "oof_adapter_gate": oof_adapter_gate,
            "training_summaries": trained_summaries,
            "dev_evaluation": {k: v for k, v in eval_res.items() if k != "per_query_scores"},
            "beam5_cache_stats": engine.beam5_cache.stats() if engine.beam5_cache is not None else {},
            "ledger_snapshot": ledger_snap,
        }
        _atomic_write_json(out_dir / "STAGE_Q1_REPORT.json", report)
        return report


def run_stage_q2_production(
    *,
    server_config_path: str | Path,
    s4_receipt_path: str | Path,
    auth_token_file: str | Path,
    budget_ledger_path: str | Path,
    output_dir: str | Path,
    shared_beam5_cache_dir: str | Path | None = None,
    device: str = "cuda:0",
    gpu_lock_path: str | Path | None = None,
    authorize_gpu: bool = False,
    n_train_sources: int = 512,
    n_dev_sources: int = 256,
    small_anchor_tier: str = "10k",
    eval_scales: Sequence[str] = STAGE_Q2_NESTED_SCALES,
    oof_eval_mode: str = "cached_slate_rerank",
    epochs_round1: int = 24,
    epochs_dagger: int = 16,
    chunk_size: int = 65536,
    seed: int = 20261220,
    _engine_override: ProductionEVCapDecodeEngine | None = None,
    _require_production_s4: bool = True,
    _s4_closure_override: str | Path | None = None,
    _tier_targets_override: Sequence[tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """End-to-end zero-callback production Stage Q2 (512-source training + strict nested 10K->100K->500K->Full curve)."""
    _ensure_shared_server_packages_on_path()
    from uarcap_next_gen.gpu_ledger import PersistentGPUBudgetLedger, load_and_verify_gpu_authorization
    from uarcap_next_gen.server_loaders import DEFAULT_GPU_LOCK_PATH, NonBlockingGPULock

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    auth = load_and_verify_gpu_authorization(auth_token_file, expected_gate="scale_qdpp_stage_q2")
    ledger = PersistentGPUBudgetLedger.from_authorization(budget_ledger_path, auth)

    tiers = _tier_targets_override or (("10k", 10_000), ("100k", 100_000), ("500k", 500_000))
    data = _load_real_server_data_and_s4_chain(
        server_config_path=server_config_path,
        s4_receipt_path=s4_receipt_path,
        n_train_sources=n_train_sources,
        n_dev_sources=n_dev_sources,
        require_production_s4=_require_production_s4,
        s4_closure_override=_s4_closure_override,
        tier_targets=tiers,
    )
    spec, splits, refs_all, store = data["spec"], data["splits"], data["refs_all"], data["store"]
    s4_chain: VerifiedS4NestedAssetChain = data["s4_chain"]
    E_mmap, all_caps, csv_srcs = data["E_mmap"], data["all_caps"], data["csv_srcs"]

    lock_ctx = (
        NonBlockingGPULock(gpu_lock_path or DEFAULT_GPU_LOCK_PATH, authorized=bool(authorize_gpu))
        if str(device).startswith("cuda")
        else contextlib.nullcontext()
    )

    with lock_ctx:
        b5_dir = Path(shared_beam5_cache_dir) if shared_beam5_cache_dir else (out_dir / "beam5_gen_cache")
        engine = (
            _engine_override
            if _engine_override is not None
            else ProductionEVCapDecodeEngine.from_server_config(
                server_spec=spec,
                train512_vids=splits["train_512_vids"],
                refs_by_vid=refs_all,
                cache_dir=b5_dir,
                device=device,
                ledger=ledger,
                require_official_ptb=True,
            )
        )
        if engine.ledger is None:
            engine.ledger = ledger

        ref_bank = store.get_reference_query_bank(splits["train_512_vids"])
        full_rows = s4_chain.scale_rows["full_isolated"]
        small_rows = s4_chain.scale_rows[small_anchor_tier]
        geom_full, r2l_full = fit_scale_geometry_stats_chunked(
            E_source=E_mmap, active_rows=full_rows, query_bank_unit=ref_bank,
            top_q=20, chunk_size=chunk_size, device=device, ledger=ledger,
        )
        pool_builder = IndependentNestedPoolBuilder(
            m_small=24, m_large=48, m_aspect=16, max_pool_size=88,
            min_required_small=5, chunk_size=chunk_size, device=device,
        )
        clip_src_fn = lambda r: s4_chain.clip_id_to_canonical_source.get(s4_chain.all_clip_ids[r], csv_srcs[r])

        # 1. Build 512-source training pools & real 5-beam rollouts (anchored against independent small_anchor_tier!)
        train_records: list[QueryRolloutRecord] = []
        for vid, src_id in data["train_pairs"]:
            qobj = store.get_query(vid, device="cpu")
            pool = pool_builder.build_pool_for_query(
                video_id=vid, source_id=src_id, q_unit=qobj.q_global.numpy(),
                E_source=E_mmap, target_active_rows=full_rows, target_scale_name="full_isolated",
                target_geom=geom_full, target_row_to_loc=r2l_full,
                caption_lookup_fn=lambda r: all_caps[r], token_len_fn=engine.token_len,
                small_active_rows=small_rows, small_scale_name=small_anchor_tier,
                clip_source_lookup_fn=clip_src_fn, I_patches=qobj.I_patches.numpy(), ledger=ledger,
            )
            train_records.append(
                _pool_to_rollout_record(pool, qobj.q_global.numpy(), decode_engine=engine, build_slates=True, source_stage="stage_q2_r1")
            )

        def _decode_slate(rec: QueryRolloutRecord, sl: list[int]) -> tuple[str, float]:
            assert rec.captions is not None
            return engine.decode_and_score(rec.video_id, [rec.captions[i] for i in sl], source_stage="stage_q2_eval")

        # 2. 5-fold source-grouped OOF + final training across 3 direct objectives (+ OOF-gated adapter)
        base_cfg = ScaleQDPPConfig(embed_dim=int(E_mmap.shape[1]), use_query_adapter=False)
        tcfg_base = ScaleSetDPOConfig(
            loss_type="expansion_setdpo", epochs_round1=epochs_round1, epochs_dagger=epochs_dagger, seed=seed
        )
        oof_objectives = source_grouped_oof_objective_comparison(
            train_records, base_cfg=base_cfg, train_cfg=tcfg_base, n_folds=5, ledger=ledger
        )
        oof_adapter_gate = source_grouped_oof_model_selection(
            train_records, base_cfg=base_cfg, train_cfg=tcfg_base,
            eval_slate_reward_fn=(lambda r, s: _decode_slate(r, s)[1]) if oof_eval_mode == "live_decode" else None,
            oof_eval_mode=oof_eval_mode, n_folds=5, ledger=ledger,
        )

        ckpt_dir = out_dir / "checkpoints"
        models_by_obj: dict[str, ScaleQDPPNet] = {}
        trained_summaries: dict[str, Any] = {}
        for obj_name in ("expansion_setdpo", "real_utility_reg", "listwise_ltr"):
            m = ScaleQDPPNet(base_cfg)
            tc = ScaleSetDPOConfig(
                loss_type=obj_name, epochs_round1=epochs_round1, epochs_dagger=epochs_dagger, seed=seed
            )
            trained_summaries[obj_name] = train_scale_setdpo_with_dagger(
                m, train_records, cfg=tc, on_policy_reward_fn=lambda r, s: _decode_slate(r, s)[1],
                ledger=ledger, arm_tag=f"q2_{obj_name}",
                checkpoint_path=ckpt_dir / f"q2_{obj_name}.pt", resume_if_exists=True,
            )
            models_by_obj[obj_name] = m

        model_adapter: ScaleQDPPNet | None = None
        if oof_adapter_gate["selected_use_query_adapter"]:
            m_adp = ScaleQDPPNet(ScaleQDPPConfig(**{**base_cfg.to_dict(), "use_query_adapter": True}))
            trained_summaries["expansion_setdpo_adapter"] = train_scale_setdpo_with_dagger(
                m_adp, train_records, cfg=tcfg_base, on_policy_reward_fn=lambda r, s: _decode_slate(r, s)[1],
                ledger=ledger, arm_tag="q2_adapter",
                checkpoint_path=ckpt_dir / "q2_adapter.pt", resume_if_exists=True,
            )
            model_adapter = m_adp

        # 3. Genuine Independent Multi-Scale Evaluation across EVERY nested scale tier (10k -> 100k -> 500k -> full_isolated)!
        per_scale_reports: dict[str, Any] = {}
        per_scale_scores: dict[str, dict[str, list[float]]] = {}
        dev_source_ids: list[str] = []

        for scale_name in eval_scales:
            s_rows = s4_chain.scale_rows[str(scale_name)]
            if scale_name == "full_isolated":
                geom_s, r2l_s = geom_full, r2l_full
            else:
                geom_s, r2l_s = fit_scale_geometry_stats_chunked(
                    E_source=E_mmap, active_rows=s_rows, query_bank_unit=ref_bank,
                    top_q=20, chunk_size=chunk_size, device=device, ledger=ledger,
                )
            # Independent pure single-tier retrieval strictly inside C_{scale_name} (ZERO cross-tier leakage!)
            scale_dev_recs: list[QueryRolloutRecord] = []
            for vid, src_id in data["dev_pairs"]:
                qobj = store.get_query(vid, device="cpu")
                pool_s = pool_builder.build_pool_for_query(
                    video_id=vid, source_id=src_id, q_unit=qobj.q_global.numpy(),
                    E_source=E_mmap, target_active_rows=s_rows, target_scale_name=str(scale_name),
                    target_geom=geom_s, target_row_to_loc=r2l_s,
                    caption_lookup_fn=lambda r: all_caps[r], token_len_fn=engine.token_len,
                    small_active_rows=None, small_scale_name="single_tier_eval",
                    clip_source_lookup_fn=clip_src_fn, I_patches=qobj.I_patches.numpy(), ledger=ledger,
                )
                scale_dev_recs.append(
                    _pool_to_rollout_record(pool_s, qobj.q_global.numpy(), decode_engine=None, build_slates=False, source_stage=f"q2_{scale_name}")
                )

            ev_s = evaluate_all_arms_on_queries(
                model_9scalar=models_by_obj["expansion_setdpo"],
                eval_records=scale_dev_recs,
                decode_and_score_fn=_decode_slate,
                model_reg=models_by_obj["real_utility_reg"],
                model_ltr=models_by_obj["listwise_ltr"],
                model_adapter=model_adapter,
                include_small_anchor_arm=False,
            )
            dev_source_ids = ev_s["source_ids"]
            per_scale_scores[str(scale_name)] = ev_s["per_query_scores"]
            per_scale_reports[str(scale_name)] = {k: v for k, v in ev_s.items() if k != "per_query_scores"}

        # Cross-scale paired bootstrap (full_isolated - smallest_tier) proving true expansion benefit!
        first_scale = str(eval_scales[0])
        last_scale = str(eval_scales[-1])
        scaling_delta_ci: dict[str, Any] = {}
        for arm in per_scale_scores[last_scale]:
            if arm in per_scale_scores[first_scale]:
                scaling_delta_ci[arm] = source_clustered_paired_bootstrap_ci(
                    per_scale_scores[last_scale][arm],
                    per_scale_scores[first_scale][arm],
                    dev_source_ids,
                )

        # Also compare Scale-QDPP@full_isolated directly against raw_k5@first_scale (true expansion beat over small raw!)
        expansion_vs_small_raw = source_clustered_paired_bootstrap_ci(
            per_scale_scores[last_scale]["scale_qdpp_setdpo_adak"],
            per_scale_scores[first_scale]["raw_k5"],
            dev_source_ids,
        )
        ledger_snap = ledger.snapshot()
        passed = bool(
            expansion_vs_small_raw["ci95_strictly_positive"]
            and per_scale_reports[last_scale]["arm_mean_cider_x100"]["scale_qdpp_setdpo_adak"]
            > per_scale_reports[last_scale]["arm_mean_cider_x100"]["qb_norm_mmr_k5"]
            and int(ledger_snap["counts"]["physical_llm_backward_steps"]) == 0
        )

        report = {
            "schema_version": "uarcap_scale_qdpp_stage_q2_report_v2",
            "protocol_version": SCALE_QDPP_PROTOCOL_VERSION,
            "verdict": "STAGE_Q2_PASS" if passed else "STAGE_Q2_FAIL",
            "eval_scales": list(eval_scales),
            "s4_chain_verified": s4_chain.summary_dict(),
            "split_guard": data["split_guard"],
            "oof_objective_shootout": oof_objectives,
            "oof_adapter_gate": oof_adapter_gate,
            "training_summaries": trained_summaries,
            "per_scale_evaluations": per_scale_reports,
            "scaling_delta_last_minus_first_ci": scaling_delta_ci,
            "scale_qdpp_full_vs_small_raw_k5_ci": expansion_vs_small_raw,
            "beam5_cache_stats": engine.beam5_cache.stats() if engine.beam5_cache is not None else {},
            "ledger_snapshot": ledger_snap,
        }
        _atomic_write_json(out_dir / "STAGE_Q2_REPORT.json", report)
        return report
