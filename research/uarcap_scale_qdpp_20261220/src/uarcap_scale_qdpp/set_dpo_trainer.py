"""Direct Real-Generation Learning Objectives (`Scale-SetDPO`, `Uniform-DPO`, `Listwise-LTR`, `RealUtility-HuberReg`)
+ 1-Round On-Policy DAgger + 5-Fold Source-Grouped OOF Selection.

Addresses Production Requirements 2, 3, 4, and 6:
  1. ZERO silent fallback when small-tier candidates are missing (`build_structured_multiscale_slates`
     FAILS CLOSED with `ValueError("INSUFFICIENT_INDEPENDENT_SMALL_CANDIDATES")` if `< 5` true small-tier
     candidates exist — NEVER substituting `large_raw`!).
  2. Fair, unified implementation of 5 direct real-generation learning objectives under identical rollouts,
     model capacity, and compute:
       - `expansion_setdpo`: Expansion-anchored margin-calibrated pairwise preference (`w_exp = 2.0` on small-vs-large)
       - `uniform_dpo`: Uniform pairwise preference (`w_exp = 1.0`, exact ablation of expansion weighting)
       - `listwise_ltr`: Standard Plackett-Luce / temperature-scaled softmax listwise cross-entropy
       - `real_utility_reg`: Direct centered per-video Huber utility regression (`O(G)` simplest comparator!)
       - `huber_plus_exp_anchor`: Centered Huber regression + explicit cross-scale expansion anchor loss
  3. Live CUDA VRAM monitoring (`torch.cuda.max_memory_allocated() / 2**30`) wired into
     `PersistentGPUBudgetLedger` (`physical_llm_backward_steps == 0` strictly separated from
     `physical_retriever_backward_steps`).
  4. Honest OOF decode accounting: supports BOTH `oof_eval_mode="cached_slate_rerank"` (strictly 0 extra
     GPU decodes — selects best among already-decoded real 5-beam slates) AND `oof_eval_mode="live_decode"`
     (explicitly accounted in `ScaleQDPPServerBudgetPlan` and routed through 7-axis `PersistentBeam5GenerationCache`).
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .qdpp_model import ScaleQDPPConfig, ScaleQDPPNet


SUPPORTED_LOSS_TYPES = (
    "expansion_setdpo",
    "uniform_dpo",
    "listwise_ltr",
    "real_utility_reg",
    "huber_plus_exp_anchor",
)

N_STRUCTURED_TRAIN_SLATES_NO_ASPECTS = 7
N_STRUCTURED_TRAIN_SLATES_WITH_ASPECTS = 8


def _live_cuda_vram_gib(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device) / float(1024**3))
    return 0.0


@dataclass(frozen=True)
class ScaleSetDPOConfig:
    loss_type: str = "expansion_setdpo"  # One of SUPPORTED_LOSS_TYPES
    beta: float = 2.0
    reward_margin_scale: float = 0.06
    max_margin: float = 2.0
    min_reward_gap: float = 1.5          # Minimum CIDEr x100 gap to form a preference pair
    expansion_pair_weight: float = 2.0   # Extra weight on pairs contrasting S_small vs S_large (expansion_setdpo)
    listwise_reward_temp: float = 4.0    # Softmax target temperature for listwise_ltr
    reg_reward_scale: float = 6.0        # Reward normalization denominator for real_utility_reg
    reg_huber_beta: float = 1.0          # Smooth-L1 transition threshold for real_utility_reg
    anchor_weight_hybrid: float = 0.5    # Weight on expansion anchor in huber_plus_exp_anchor
    lr_scalars: float = 4e-2
    lr_adapter: float = 5e-3
    weight_decay_scalars: float = 1e-3
    weight_decay_adapter: float = 2e-2
    epochs_round1: int = 24
    epochs_dagger: int = 16
    grad_clip_norm: float = 5.0
    seed: int = 20261220

    def __post_init__(self) -> None:
        if self.loss_type not in SUPPORTED_LOSS_TYPES:
            raise ValueError(f"Unsupported loss_type={self.loss_type!r}; must be in {SUPPORTED_LOSS_TYPES}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueryRolloutRecord:
    """Single source-isolated query bundle with candidate pool tensors & real-decode slates."""

    video_id: str
    source_id: str
    q_unit: torch.Tensor                  # [D]
    pool_embs_unit: torch.Tensor          # [M, D]
    z_hub: torch.Tensor                   # [M]
    cap_tokens: torch.Tensor              # [M]
    is_small_mask: np.ndarray             # [M] bool (True iff member of strictly nested C_small)
    slates: list[list[int]]               # Candidate slates (index 0 MUST be independent small_orig_k5!)
    slate_names: list[str]
    real_cider_rewards: list[float]       # Actual frozen-generator 5-beam CIDEr x100 for each slate
    z_dens: torch.Tensor | None = None
    mu_corpus_unit: torch.Tensor | None = None
    visual_aspects: torch.Tensor | None = None   # [P_a, D] pooled X-CLIP spatial/temporal aspects
    aspect_weights: torch.Tensor | None = None   # [P_a]
    temporal_windows: torch.Tensor | None = None # Backward-compatible alias
    window_weights: torch.Tensor | None = None   # Backward-compatible alias
    captions: list[str] | None = None            # [M] candidate caption strings
    global_e_rows: list[int] | None = None       # [M] global row indices in E_videoufo
    small_only_local_top: list[int] | None = None  # Exact independent Top-M_S local indices inside C_small

    def resolved_aspects(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        va = self.visual_aspects if self.visual_aspects is not None else self.temporal_windows
        aw = self.aspect_weights if self.aspect_weights is not None else self.window_weights
        return va, aw


def select_independent_small_top_k(
    *,
    sims: np.ndarray,
    is_small_mask: np.ndarray,
    k: int = 5,
    small_only_local_top: Sequence[int] | None = None,
    video_id: str = "",
) -> list[int]:
    """Return exact Top-k candidates strictly within `C_small`, FAILING CLOSED if `< k` exist!

    Permanently eliminates the silent fallback bug where missing small-tier rows degraded into `large_raw`.
    """
    mask = np.asarray(is_small_mask, dtype=bool)
    if small_only_local_top is not None:
        clean = [int(i) for i in small_only_local_top if 0 <= int(i) < len(mask) and bool(mask[int(i)])]
        if len(clean) < int(k):
            raise ValueError(
                f"INSUFFICIENT_INDEPENDENT_SMALL_CANDIDATES ({video_id}): "
                f"small_only_local_top has only {len(clean)} valid small-tier items < required k={k}!"
            )
        return clean[: int(k)]

    sm_idx = np.where(mask)[0]
    if len(sm_idx) < int(k):
        raise ValueError(
            f"INSUFFICIENT_INDEPENDENT_SMALL_CANDIDATES ({video_id}): "
            f"pool has only {len(sm_idx)} small-tier items < required k={k}! "
            "Use IndependentNestedPoolBuilder to retrieve Top-M_S independently from C_small."
        )
    order = np.argsort(-sims[sm_idx], kind="mergesort")[: int(k)]
    return [int(sm_idx[i]) for i in order]


def build_structured_multiscale_slates(
    *,
    q_unit: np.ndarray,
    pool_embs_unit: np.ndarray,
    z_hub: np.ndarray,
    z_dens: np.ndarray,
    cap_tokens: np.ndarray,
    is_small_mask: np.ndarray,
    single_cap_ref_tokens: float = 10.4,
    visual_aspects: np.ndarray | None = None,
    aspect_weights: np.ndarray | None = None,
    temporal_windows: np.ndarray | None = None,
    window_weights: np.ndarray | None = None,
    small_only_local_top: Sequence[int] | None = None,
    video_id: str = "",
    require_independent_small_k: int = 5,
) -> tuple[list[str], list[list[int]]]:
    """Build 7 (without aspects) or 8 (with visual aspects) deterministic scale-competing slates per query.

    Slate 0 is ALWAYS genuine independent `small_orig_k5` (strictly inside `C_small`; fails closed if `< 5`!).
    """
    q = np.asarray(q_unit, dtype=np.float32)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    E = np.asarray(pool_embs_unit, dtype=np.float32)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    sims = E @ q
    z_s = (sims - float(sims.mean())) / (float(sims.std()) + 1e-6)
    zh = np.asarray(z_hub, dtype=np.float32)
    zd = np.asarray(z_dens, dtype=np.float32)
    ct = np.maximum(1.0, np.asarray(cap_tokens, dtype=np.float32))
    len_ex = np.maximum(0.0, np.log(ct / float(single_cap_ref_tokens)))
    M = int(E.shape[0])
    if M < 7:
        raise ValueError(f"INSUFFICIENT_CANDIDATE_POOL ({video_id}): M={M} < 7")

    def _top(score: np.ndarray, k: int) -> list[int]:
        kk = min(int(k), M)
        return [int(i) for i in np.argsort(-score, kind="mergesort")[:kk]]

    # FAIL-CLOSED independent small-tier Top-5 (NEVER falls back to large_raw!)
    s_small_5 = select_independent_small_top_k(
        sims=sims,
        is_small_mask=is_small_mask,
        k=int(require_independent_small_k),
        small_only_local_top=small_only_local_top,
        video_id=video_id,
    )
    s_raw_5 = _top(sims, 5)
    s_raw_7 = _top(sims, 7)
    hub_sc = z_s - 0.55 * zh - 0.30 * zd
    s_hub_3 = _top(hub_sc, 3)
    s_hub_5 = _top(hub_sc, 5)
    con_sc = z_s - 0.50 * zh - 0.45 * len_ex
    s_con_3 = _top(con_sc, 3)
    s_con_2 = s_con_3[: min(2, len(s_con_3))]

    names = [
        "small_orig_k5",
        "large_raw_k5",
        "large_raw_k7",
        "large_hub_k3",
        "large_hub_k5",
        "large_concise_k3",
        "large_concise_k2",
    ]
    slates = [s_small_5, s_raw_5, s_raw_7, s_hub_3, s_hub_5, s_con_3, s_con_2]

    aspects = visual_aspects if visual_aspects is not None else temporal_windows
    a_weights = aspect_weights if aspect_weights is not None else window_weights
    if aspects is not None and len(aspects) > 0:
        W = np.asarray(aspects, dtype=np.float32)
        W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        ww = (
            np.full(W.shape[0], 1.0 / W.shape[0], dtype=np.float32)
            if a_weights is None
            else np.asarray(a_weights, dtype=np.float32)
        )
        u_raw = E @ W.T
        u_rel = np.maximum(0.0, u_raw - u_raw.mean(axis=0, keepdims=True))
        cur_m = np.zeros(W.shape[0], dtype=np.float32)
        s_asp: list[int] = []
        used: set[int] = set()
        for _ in range(min(4, M)):
            cov_g = (np.maximum(0.0, u_rel - cur_m[None, :]) * ww[None, :]).sum(axis=1)
            sc = 0.7 * hub_sc - 0.35 * len_ex + 3.0 * cov_g
            if s_asp:
                sc = sc - 0.8 * (E @ E[s_asp].T).max(axis=1)
            for ui in used:
                sc[ui] = -1e9
            bi = int(np.argmax(sc))
            s_asp.append(bi)
            used.add(bi)
            cur_m = np.maximum(cur_m, u_rel[bi])
        names.append("large_aspect_lowred_k4")
        slates.append(s_asp)

    return names, slates


def compute_direct_real_feedback_loss(
    model: ScaleQDPPNet,
    records: Sequence[QueryRolloutRecord],
    cfg: ScaleSetDPOConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified loss dispatcher supporting all 5 fair real-generation learning objectives (Item 6)."""
    dev = next(model.parameters()).device
    total_loss = torch.tensor(0.0, device=dev)
    denom = 0
    n_pairs = 0
    n_correct = 0
    n_exp_pairs = 0
    lt = str(cfg.loss_type)

    for rec in records:
        if len(rec.slates) < 2:
            continue
        va, aw = rec.resolved_aspects()
        f_scores = model.score_slates(
            q_unit=rec.q_unit.to(dev),
            pool_embs_unit=rec.pool_embs_unit.to(dev),
            z_hub=rec.z_hub.to(dev),
            cap_tokens=rec.cap_tokens.to(dev),
            slates=rec.slates,
            z_dens=None if rec.z_dens is None else rec.z_dens.to(dev),
            mu_corpus_unit=None if rec.mu_corpus_unit is None else rec.mu_corpus_unit.to(dev),
            visual_aspects=None if va is None else va.to(dev),
            aspect_weights=None if aw is None else aw.to(dev),
        )
        f_vec = torch.stack(f_scores)
        rews = rec.real_cider_rewards
        r_vec = torch.tensor(rews, dtype=torch.float32, device=dev)
        n_s = len(rec.slates)

        # Track universal pairwise ranking accuracy for fair apples-to-apples logging across all loss types
        for a in range(n_s):
            for b in range(n_s):
                dr = float(rews[a]) - float(rews[b])
                if dr > float(cfg.min_reward_gap):
                    n_pairs += 1
                    if (a == 0) or (b == 0):
                        n_exp_pairs += 1
                    if float((f_scores[a] - f_scores[b]).detach().item()) > 0.0:
                        n_correct += 1

        if lt in ("expansion_setdpo", "uniform_dpo"):
            w_exp = float(cfg.expansion_pair_weight) if lt == "expansion_setdpo" else 1.0
            for a in range(n_s):
                for b in range(n_s):
                    dr = float(rews[a]) - float(rews[b])
                    if dr > float(cfg.min_reward_gap):
                        w_pair = w_exp if ((a == 0) or (b == 0)) else 1.0
                        margin = min(float(cfg.max_margin), float(cfg.reward_margin_scale) * dr)
                        diff = f_scores[a] - f_scores[b]
                        total_loss = total_loss + w_pair * F.softplus(-(float(cfg.beta) * diff - margin))
                        denom += 1
        elif lt == "listwise_ltr":
            p_tgt = F.softmax(r_vec / max(float(cfg.listwise_reward_temp), 1e-4), dim=0)
            log_p = F.log_softmax(float(cfg.beta) * f_vec, dim=0)
            total_loss = total_loss + -(p_tgt * log_p).sum()
            denom += 1
        elif lt == "real_utility_reg":
            fc = f_vec - f_vec.mean()
            rc = (r_vec - r_vec.mean()) / max(float(cfg.reg_reward_scale), 1e-4)
            total_loss = total_loss + F.smooth_l1_loss(fc, rc, beta=float(cfg.reg_huber_beta))
            denom += 1
        elif lt == "huber_plus_exp_anchor":
            fc = f_vec - f_vec.mean()
            rc = (r_vec - r_vec.mean()) / max(float(cfg.reg_reward_scale), 1e-4)
            loss_reg = F.smooth_l1_loss(fc, rc, beta=float(cfg.reg_huber_beta))
            exp_term = torch.tensor(0.0, device=dev)
            exp_cnt = 0
            for b in range(1, n_s):
                dr = float(rews[b]) - float(rews[0])
                if abs(dr) > float(cfg.min_reward_gap):
                    sgn = 1.0 if dr > 0.0 else -1.0
                    margin = min(float(cfg.max_margin), float(cfg.reward_margin_scale) * abs(dr))
                    exp_term = exp_term + F.softplus(-(float(cfg.beta) * sgn * (f_scores[b] - f_scores[0]) - margin))
                    exp_cnt += 1
            total_loss = total_loss + loss_reg + float(cfg.anchor_weight_hybrid) * (exp_term / float(max(1, exp_cnt)))
            denom += 1

    mean_loss = total_loss / float(max(1, denom))
    stats = {
        "loss_type": lt,
        "loss": float(mean_loss.detach().item()),
        "n_pairs": float(n_pairs),
        "n_expansion_pairs": float(n_exp_pairs),
        "pairwise_train_acc": float(n_correct) / float(max(1, n_pairs)),
    }
    return mean_loss, stats


def compute_scale_setdpo_loss(
    model: ScaleQDPPNet,
    records: Sequence[QueryRolloutRecord],
    cfg: ScaleSetDPOConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Backward-compatible alias for `compute_direct_real_feedback_loss`."""
    return compute_direct_real_feedback_loss(model, records, cfg)


def _build_optimizer(model: ScaleQDPPNet, cfg: ScaleSetDPOConfig) -> torch.optim.AdamW:
    adapter_params = []
    scalar_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("adapter_down.", "adapter_up.")):
            adapter_params.append(p)
        else:
            scalar_params.append(p)
    groups = [{"params": scalar_params, "lr": float(cfg.lr_scalars), "weight_decay": float(cfg.weight_decay_scalars)}]
    if adapter_params:
        groups.append({"params": adapter_params, "lr": float(cfg.lr_adapter), "weight_decay": float(cfg.weight_decay_adapter)})
    return torch.optim.AdamW(groups)


def _save_resume_checkpoint(
    ckpt_path: Path,
    model: ScaleQDPPNet,
    opt: torch.optim.Optimizer,
    *,
    stage: str,
    completed_epoch: int,
    loss_type: str,
    loss_history: list[float],
    retriever_backward_steps: int,
    dagger_extra_by_vid: dict[str, tuple[list[int], float]] | None = None,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    payload = {
        "schema_version": "uarcap_scale_qdpp_resume_ckpt_v2",
        "model_cfg": model.cfg.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "torch_rng_state": torch.get_rng_state().cpu(),
        "stage": str(stage),
        "completed_epoch": int(completed_epoch),
        "loss_type": str(loss_type),
        "loss_history": list(loss_history),
        "retriever_backward_steps": int(retriever_backward_steps),
        "llm_backward_steps": 0,
        "dagger_extra_by_vid": dagger_extra_by_vid or {},
    }
    torch.save(payload, tmp)
    tmp.replace(ckpt_path)


def train_scale_setdpo_with_dagger(
    model: ScaleQDPPNet,
    train_records: Sequence[QueryRolloutRecord],
    *,
    cfg: ScaleSetDPOConfig | None = None,
    on_policy_reward_fn: Callable[[QueryRolloutRecord, list[int]], float] | None = None,
    ledger: Any | None = None,
    arm_tag: str = "scale_qdpp",
    checkpoint_path: Path | None = None,
    resume_if_exists: bool = False,
) -> dict[str, Any]:
    """Train `ScaleQDPPNet` under any supported direct real-generation objective + optional 1-Round DAgger.

    Records live CUDA VRAM and separated retriever backward steps (`physical_llm_backward_steps == 0` always!).
    """
    c = cfg or ScaleSetDPOConfig()
    torch.manual_seed(int(c.seed))
    dev = next(model.parameters()).device
    opt = _build_optimizer(model, c)

    loss_history: list[float] = []
    retriever_bwd_steps = 0
    start_stage = "round1"
    start_epoch = 0
    saved_dagger_extra: dict[str, tuple[list[int], float]] = {}

    if resume_if_exists and checkpoint_path is not None and checkpoint_path.exists():
        ck = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("torch_rng_state") is not None:
            torch.set_rng_state(ck["torch_rng_state"].cpu())
        loss_history = [float(x) for x in ck.get("loss_history", [])]
        retriever_bwd_steps = int(ck.get("retriever_backward_steps", 0))
        start_stage = str(ck.get("stage", "round1"))
        start_epoch = int(ck.get("completed_epoch", -1)) + 1
        saved_dagger_extra = dict(ck.get("dagger_extra_by_vid", {}))

    def _run_epochs(
        recs: Sequence[QueryRolloutRecord],
        stage_name: str,
        n_epochs: int,
        ep_start: int,
        dag_map: dict[str, tuple[list[int], float]] | None = None,
    ) -> dict[str, Any]:
        nonlocal retriever_bwd_steps
        last_stats: dict[str, Any] = {
            "loss_type": c.loss_type, "loss": 0.0, "n_pairs": 0.0, "n_expansion_pairs": 0.0, "pairwise_train_acc": 0.0
        }
        for ep in range(ep_start, int(n_epochs)):
            vram_pre = _live_cuda_vram_gib(dev)
            if ledger is not None and hasattr(ledger, "reserve_retriever_backward_step"):
                ledger.reserve_retriever_backward_step(
                    arm_name=f"{arm_tag}_{c.loss_type}_{stage_name}",
                    current_vram_gib=vram_pre,
                )
            t0 = time.perf_counter()
            loss, st = compute_direct_real_feedback_loss(model, recs, c)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(c.grad_clip_norm))
            opt.step()
            dt = time.perf_counter() - t0
            vram_post = _live_cuda_vram_gib(dev)
            retriever_bwd_steps += 1
            if ledger is not None and hasattr(ledger, "record_retriever_backward_completion"):
                ledger.record_retriever_backward_completion(dt, vram_post)
            loss_history.append(round(float(st["loss"]), 6))
            last_stats = st
            if checkpoint_path is not None:
                _save_resume_checkpoint(
                    checkpoint_path,
                    model,
                    opt,
                    stage=stage_name,
                    completed_epoch=ep,
                    loss_type=c.loss_type,
                    loss_history=loss_history,
                    retriever_backward_steps=retriever_bwd_steps,
                    dagger_extra_by_vid=dag_map,
                )
        return last_stats

    r1_stats: dict[str, Any] = {}
    if start_stage == "round1":
        r1_stats = _run_epochs(train_records, "round1", int(c.epochs_round1), start_epoch)
        start_stage = "dagger"
        start_epoch = 0

    dagger_added = 0
    dagger_stats: dict[str, Any] = {}
    if on_policy_reward_fn is not None and int(c.epochs_dagger) > 0:
        aug_records: list[QueryRolloutRecord] = []
        dag_map: dict[str, tuple[list[int], float]] = dict(saved_dagger_extra)
        with torch.no_grad():
            for rec in train_records:
                if rec.video_id in dag_map:
                    sel, r_on = dag_map[rec.video_id]
                    aug_records.append(
                        QueryRolloutRecord(
                            video_id=rec.video_id,
                            source_id=rec.source_id,
                            q_unit=rec.q_unit,
                            pool_embs_unit=rec.pool_embs_unit,
                            z_hub=rec.z_hub,
                            cap_tokens=rec.cap_tokens,
                            is_small_mask=rec.is_small_mask,
                            slates=list(rec.slates) + [list(sel)],
                            slate_names=list(rec.slate_names) + ["dagger_on_policy"],
                            real_cider_rewards=list(rec.real_cider_rewards) + [float(r_on)],
                            z_dens=rec.z_dens,
                            mu_corpus_unit=rec.mu_corpus_unit,
                            visual_aspects=rec.visual_aspects,
                            aspect_weights=rec.aspect_weights,
                            temporal_windows=rec.temporal_windows,
                            window_weights=rec.window_weights,
                            captions=rec.captions,
                            global_e_rows=rec.global_e_rows,
                            small_only_local_top=rec.small_only_local_top,
                        )
                    )
                    continue
                va, aw = rec.resolved_aspects()
                sel = model.select_slate(
                    q_unit=rec.q_unit.to(dev),
                    pool_embs_unit=rec.pool_embs_unit.to(dev),
                    z_hub=rec.z_hub.to(dev),
                    cap_tokens=rec.cap_tokens.to(dev),
                    z_dens=None if rec.z_dens is None else rec.z_dens.to(dev),
                    mu_corpus_unit=None if rec.mu_corpus_unit is None else rec.mu_corpus_unit.to(dev),
                    visual_aspects=None if va is None else va.to(dev),
                    aspect_weights=None if aw is None else aw.to(dev),
                )["selected_indices"]
                existing = {tuple(s): i for i, s in enumerate(rec.slates)}
                if tuple(sel) in existing:
                    aug_records.append(rec)
                else:
                    r_on = float(on_policy_reward_fn(rec, sel))
                    dagger_added += 1
                    dag_map[rec.video_id] = (list(sel), r_on)
                    aug_records.append(
                        QueryRolloutRecord(
                            video_id=rec.video_id,
                            source_id=rec.source_id,
                            q_unit=rec.q_unit,
                            pool_embs_unit=rec.pool_embs_unit,
                            z_hub=rec.z_hub,
                            cap_tokens=rec.cap_tokens,
                            is_small_mask=rec.is_small_mask,
                            slates=list(rec.slates) + [sel],
                            slate_names=list(rec.slate_names) + ["dagger_on_policy"],
                            real_cider_rewards=list(rec.real_cider_rewards) + [r_on],
                            z_dens=rec.z_dens,
                            mu_corpus_unit=rec.mu_corpus_unit,
                            visual_aspects=rec.visual_aspects,
                            aspect_weights=rec.aspect_weights,
                            temporal_windows=rec.temporal_windows,
                            window_weights=rec.window_weights,
                            captions=rec.captions,
                            global_e_rows=rec.global_e_rows,
                            small_only_local_top=rec.small_only_local_top,
                        )
                    )
        dagger_stats = _run_epochs(aug_records, "dagger", int(c.epochs_dagger), start_epoch, dag_map=dag_map)

    return {
        "loss_type": c.loss_type,
        "loss_history": loss_history,
        "loss_first": loss_history[0] if loss_history else 0.0,
        "loss_last": loss_history[-1] if loss_history else 0.0,
        "loss_decreased": bool(len(loss_history) >= 2 and loss_history[-1] < loss_history[0]),
        "round1_stats": r1_stats,
        "dagger_new_on_policy_decodes": int(dagger_added),
        "dagger_stats": dagger_stats,
        "retriever_backward_steps": int(retriever_bwd_steps),
        "llm_backward_steps": 0,
        "learned_params": model.parameter_summary(),
    }


def _assign_source_grouped_folds(records: Sequence[QueryRolloutRecord], n_folds: int, seed: int) -> tuple[dict[str, int], int, int]:
    unique_sources = sorted({str(r.source_id) for r in records})
    k_folds = min(max(2, int(n_folds)), len(unique_sources))

    def _fold_of(src: str) -> int:
        h = int(hashlib.sha256(f"scale_qdpp_oof|{seed}|{src}".encode("utf-8")).hexdigest()[:8], 16)
        return h % k_folds

    src_to_fold = {s: _fold_of(s) for s in unique_sources}
    if len(set(src_to_fold.values())) < k_folds:
        src_to_fold = {s: i % k_folds for i, s in enumerate(unique_sources)}
    return src_to_fold, k_folds, len(unique_sources)


def source_grouped_oof_model_selection(
    records: Sequence[QueryRolloutRecord],
    *,
    base_cfg: ScaleQDPPConfig,
    train_cfg: ScaleSetDPOConfig | None = None,
    eval_slate_reward_fn: Callable[[QueryRolloutRecord, list[int]], float] | None = None,
    oof_eval_mode: str = "cached_slate_rerank",
    n_folds: int = 5,
    adapter_min_oof_gain: float = 0.30,
    ledger: Any | None = None,
) -> dict[str, Any]:
    """5-Fold Source-Grouped OOF Gate arbitrating 9-scalar core vs optional rank-16 query adapter.

    Honest OOF decode modes:
      - `"cached_slate_rerank"` (default, ZERO extra GPU decodes!): ranks the already-decoded real 5-beam
        `rec.slates` on the held-out fold and records real CIDEr of the top-ranked slate + pairwise acc!
      - `"live_decode"` (requires `eval_slate_reward_fn`): evaluates free greedy `select_slate()` on each
        held-out fold (explicitly budgeted in `ScaleQDPPServerBudgetPlan`!).
    """
    if oof_eval_mode not in ("cached_slate_rerank", "live_decode"):
        raise ValueError(f"Unsupported oof_eval_mode={oof_eval_mode!r}")
    if oof_eval_mode == "live_decode" and eval_slate_reward_fn is None:
        raise ValueError("oof_eval_mode='live_decode' requires `eval_slate_reward_fn`!")

    tc = train_cfg or ScaleSetDPOConfig()
    src_to_fold, k_folds, n_unique = _assign_source_grouped_folds(records, n_folds, int(tc.seed))

    def _eval_variant(use_adapter: bool, loss_type: str) -> dict[str, Any]:
        cfg_v = ScaleQDPPConfig(**{**base_cfg.to_dict(), "use_query_adapter": bool(use_adapter)})
        tc_v = ScaleSetDPOConfig(**{**tc.to_dict(), "loss_type": str(loss_type), "epochs_dagger": 0})
        oof_scores: list[float] = []
        oof_ks: list[int] = []
        oof_pair_ok = 0
        oof_pair_tot = 0
        extra_decodes = 0
        for f_idx in range(k_folds):
            tr = [r for r in records if src_to_fold[str(r.source_id)] != f_idx]
            va = [r for r in records if src_to_fold[str(r.source_id)] == f_idx]
            if not tr or not va:
                continue
            m = ScaleQDPPNet(cfg_v)
            train_scale_setdpo_with_dagger(
                m, tr, cfg=tc_v, on_policy_reward_fn=None, ledger=ledger,
                arm_tag=f"oof_adp{int(use_adapter)}_f{f_idx}",
            )
            with torch.no_grad():
                for rec in va:
                    va_t, aw_t = rec.resolved_aspects()
                    f_list = m.score_slates(
                        q_unit=rec.q_unit, pool_embs_unit=rec.pool_embs_unit, z_hub=rec.z_hub,
                        cap_tokens=rec.cap_tokens, slates=rec.slates, z_dens=rec.z_dens,
                        mu_corpus_unit=rec.mu_corpus_unit, visual_aspects=va_t, aspect_weights=aw_t,
                    )
                    f_vals = [float(t.item()) for t in f_list]
                    rews = rec.real_cider_rewards
                    for a in range(len(rews)):
                        for b in range(len(rews)):
                            if float(rews[a]) - float(rews[b]) > float(tc_v.min_reward_gap):
                                oof_pair_tot += 1
                                if f_vals[a] > f_vals[b]:
                                    oof_pair_ok += 1

                    if oof_eval_mode == "cached_slate_rerank":
                        best_g = int(np.argmax(f_vals))
                        oof_scores.append(float(rews[best_g]))
                        oof_ks.append(len(rec.slates[best_g]))
                    else:
                        assert eval_slate_reward_fn is not None
                        sel_info = m.select_slate(
                            q_unit=rec.q_unit, pool_embs_unit=rec.pool_embs_unit, z_hub=rec.z_hub,
                            cap_tokens=rec.cap_tokens, z_dens=rec.z_dens, mu_corpus_unit=rec.mu_corpus_unit,
                            visual_aspects=va_t, aspect_weights=aw_t,
                        )
                        oof_scores.append(float(eval_slate_reward_fn(rec, sel_info["selected_indices"])))
                        oof_ks.append(int(sel_info["k_selected"]))
                        extra_decodes += 1
        return {
            "use_query_adapter": bool(use_adapter),
            "loss_type": str(loss_type),
            "oof_eval_mode": oof_eval_mode,
            "n_oof_queries": len(oof_scores),
            "extra_decodes_triggered": int(extra_decodes),
            "oof_mean_cider": round(float(np.mean(oof_scores)), 6) if oof_scores else 0.0,
            "oof_mean_k": round(float(np.mean(oof_ks)), 4) if oof_ks else 0.0,
            "oof_pairwise_acc": round(float(oof_pair_ok) / float(max(1, oof_pair_tot)), 6),
        }

    res_9scalar = _eval_variant(use_adapter=False, loss_type=tc.loss_type)
    res_adapter = _eval_variant(use_adapter=True, loss_type=tc.loss_type)
    delta = float(res_adapter["oof_mean_cider"] - res_9scalar["oof_mean_cider"])
    approve_adapter = bool(delta >= float(adapter_min_oof_gain))
    return {
        "n_folds": k_folds,
        "n_unique_sources": n_unique,
        "oof_eval_mode": oof_eval_mode,
        "core_9scalar_oof": res_9scalar,
        "optional_adapter_oof": res_adapter,
        "adapter_minus_core_oof_cider": round(delta, 6),
        "adapter_min_oof_gain": float(adapter_min_oof_gain),
        "selected_use_query_adapter": approve_adapter,
        "selected_variant": "scale_qdpp_with_rank_adapter" if approve_adapter else "scale_qdpp_9scalar_core",
    }


def source_grouped_oof_objective_comparison(
    records: Sequence[QueryRolloutRecord],
    *,
    base_cfg: ScaleQDPPConfig,
    train_cfg: ScaleSetDPOConfig | None = None,
    objectives: Sequence[str] = ("real_utility_reg", "listwise_ltr", "uniform_dpo", "expansion_setdpo"),
    include_pure_8scalar_no_cov: bool = True,
    n_folds: int = 5,
    ledger: Any | None = None,
) -> dict[str, Any]:
    """Zero-extra-decode 5-fold source-grouped OOF shootout comparing all direct real-generation objectives
    (Item 6) AND the simpler pure 8-scalar Q-DPP without visual-aspect coverage (Item 8)!
    """
    tc = train_cfg or ScaleSetDPOConfig()
    src_to_fold, k_folds, n_unique = _assign_source_grouped_folds(records, n_folds, int(tc.seed))
    results: dict[str, Any] = {}

    variants: list[tuple[str, str, ScaleQDPPConfig]] = [(str(obj), str(obj), base_cfg) for obj in objectives]
    if include_pure_8scalar_no_cov:
        cfg_8 = ScaleQDPPConfig(**{**base_cfg.to_dict(), "use_visual_aspect_coverage": False})
        variants.append(("expansion_setdpo_pure_8scalar_no_cov", "expansion_setdpo", cfg_8))

    for v_name, obj, v_cfg in variants:
        tc_o = ScaleSetDPOConfig(**{**tc.to_dict(), "loss_type": str(obj), "epochs_dagger": 0})
        oof_cider: list[float] = []
        oof_exp_wins = 0
        oof_pair_ok = 0
        oof_pair_tot = 0
        for f_idx in range(k_folds):
            tr = [r for r in records if src_to_fold[str(r.source_id)] != f_idx]
            va = [r for r in records if src_to_fold[str(r.source_id)] == f_idx]
            if not tr or not va:
                continue
            m = ScaleQDPPNet(v_cfg)
            train_scale_setdpo_with_dagger(
                m, tr, cfg=tc_o, on_policy_reward_fn=None, ledger=ledger, arm_tag=f"oof_obj_{v_name}_f{f_idx}"
            )
            with torch.no_grad():
                for rec in va:
                    va_t, aw_t = rec.resolved_aspects()
                    f_vals = [
                        float(t.item())
                        for t in m.score_slates(
                            q_unit=rec.q_unit, pool_embs_unit=rec.pool_embs_unit, z_hub=rec.z_hub,
                            cap_tokens=rec.cap_tokens, slates=rec.slates, z_dens=rec.z_dens,
                            mu_corpus_unit=rec.mu_corpus_unit, visual_aspects=va_t, aspect_weights=aw_t,
                        )
                    ]
                    rews = rec.real_cider_rewards
                    best_g = int(np.argmax(f_vals))
                    oof_cider.append(float(rews[best_g]))
                    if float(rews[best_g]) >= float(rews[0]):
                        oof_exp_wins += 1
                    for a in range(len(rews)):
                        for b in range(len(rews)):
                            if float(rews[a]) - float(rews[b]) > float(tc_o.min_reward_gap):
                                oof_pair_tot += 1
                                if f_vals[a] > f_vals[b]:
                                    oof_pair_ok += 1
        results[v_name] = {
            "loss_type": str(obj),
            "use_visual_aspect_coverage": bool(v_cfg.use_visual_aspect_coverage),
            "oof_mean_cider_cached_rerank": round(float(np.mean(oof_cider)), 6) if oof_cider else 0.0,
            "oof_pairwise_acc": round(float(oof_pair_ok) / float(max(1, oof_pair_tot)), 6),
            "oof_non_regression_vs_small_rate": round(float(oof_exp_wins) / float(max(1, len(oof_cider))), 6),
            "extra_gpu_decodes": 0,
        }
    best_obj = max(results.keys(), key=lambda k: results[k]["oof_mean_cider_cached_rerank"])
    return {
        "n_folds": k_folds,
        "n_unique_sources": n_unique,
        "oof_eval_mode": "cached_slate_rerank_zero_extra_decodes",
        "objectives": results,
        "best_objective_by_oof_cider": best_obj,
    }
