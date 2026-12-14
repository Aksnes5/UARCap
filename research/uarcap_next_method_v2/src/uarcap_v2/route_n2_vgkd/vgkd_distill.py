"""Route N2 (VGKD): Visually-Grounded Knowledge Distillation to Remove Online Retrieval (Section 7).

Teacher conditions for each training video v (identical target caption prefix):
  1. `no_retrieval`:          (v, [])
  2. `in_db_orig`:            (v, E_indb)
  3. `cross_db_valid`:        (v, E_crossdb)
  4. `best_utility_evidence`: (v, E_best)
  5. `visual_counterfactual`: (v_cf, E_best)  where v_cf is a source-isolated contrasting video

Token-level distillation weight decomposition:
  - `w_stability[t]`      = exp(-Var_{e in {in_db, cross_db, best}}(log p_t(e)))
  - `w_visual_support[t]` = sigmoid(scale * (log p_t(v, E_best) - log p_t(v_cf, E_best)))
  - `w_ref_support[t]`    = 1.0 if token belongs to a multi-ref positively supported content word else 0.25

Compares ALL 6 strict arms with identical frozen backbone & trainable `llama_proj` / LoRA budget:
  1. frozen_no_retrieval
  2. plain_caption_ft
  3. unfiltered_kd
  4. stability_only_kd
  5. visual_support_only_kd
  6. joint_vgkd

Scientific gate: visual-support / joint VGKD MUST beat stability-only KD AND unfiltered KD
without collapsing rare visual content-word coverage!
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[5]
_V1_SRC = _REPO_ROOT / "research" / "uarcap_next_method" / "src"
if str(_V1_SRC) not in sys.path:
    sys.path.insert(0, str(_V1_SRC))

from uarcap_next.common.evcap_bridge import extract_content_words  # noqa: E402

try:
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    F = None  # type: ignore
    TORCH_AVAILABLE = False

ROUTE_N2_SIX_ARMS: tuple[str, ...] = (
    "frozen_no_retrieval",
    "plain_caption_ft",
    "unfiltered_kd",
    "stability_only_kd",
    "visual_support_only_kd",
    "joint_vgkd",
)


def compute_vgkd_token_weights(
    lp_no_ret: np.ndarray,
    lp_in_db: np.ndarray,
    lp_cross_db: np.ndarray,
    lp_best_ev: np.ndarray,
    lp_counterfactual_vis: np.ndarray,
    ref_supported_mask: Sequence[bool],
    *,
    vis_scale: float = 2.0,
    stab_scale: float = 1.5,
) -> dict[str, np.ndarray]:
    """Decompose per-token teacher log-probs into stability, visual-support & joint weights."""
    ev_stack = np.stack([lp_in_db, lp_cross_db, lp_best_ev], axis=0).astype(np.float64)
    ev_var = np.var(ev_stack, axis=0)
    w_stab = np.exp(-stab_scale * ev_var)

    vis_margin = np.asarray(lp_best_ev, dtype=np.float64) - np.asarray(lp_counterfactual_vis, dtype=np.float64)
    w_vis = 1.0 / (1.0 + np.exp(-np.clip(vis_scale * vis_margin, -20.0, 20.0)))

    ref_arr = np.array([1.0 if m else 0.25 for m in ref_supported_mask], dtype=np.float64)
    w_unfiltered = np.ones_like(w_stab)
    w_joint = w_stab * w_vis * ref_arr

    # Normalize each non-zero weighting to mean 1.0 so KD loss magnitude is fair across arms!
    def _norm(w: np.ndarray) -> np.ndarray:
        m = float(np.mean(w))
        return (w / m) if m > 1e-8 else np.ones_like(w)

    return {
        "unfiltered_kd": _norm(w_unfiltered),
        "stability_only_kd": _norm(w_stab),
        "visual_support_only_kd": _norm(w_vis),
        "joint_vgkd": _norm(w_joint),
        "raw_visual_margin": vis_margin,
        "raw_evidence_var": ev_var,
        "retrieval_gain_over_noret": np.asarray(lp_best_ev, dtype=np.float64) - np.asarray(lp_no_ret, dtype=np.float64),
    }


def compute_rare_content_word_coverage(
    predictions: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
    video_ids: Sequence[str],
    *,
    rare_doc_freq_max_ratio: float = 0.05,
) -> dict[str, Any]:
    """Measure recall of rare, visually specific content words (guarding against generic-caption collapse)."""
    doc_freq: Counter[str] = Counter()
    ref_words_by_vid: dict[str, set[str]] = {}
    for vid in video_ids:
        ws: set[str] = set()
        for r in references.get(vid, []):
            ws.update(extract_content_words(r))
        ref_words_by_vid[vid] = ws
        for w in ws:
            doc_freq[w] += 1

    max_df = max(1, int(math.ceil(len(video_ids) * rare_doc_freq_max_ratio)))
    rare_vocab = {w for w, c in doc_freq.items() if c <= max_df}

    recalls: list[float] = []
    n_rare_hits = 0
    n_rare_possible = 0
    for vid in video_ids:
        target_rare = ref_words_by_vid[vid] & rare_vocab
        if not target_rare:
            continue
        pred_ws = set(extract_content_words(predictions.get(vid, "")))
        hits = len(pred_ws & target_rare)
        n_rare_hits += hits
        n_rare_possible += len(target_rare)
        recalls.append(hits / len(target_rare))

    return {
        "rare_vocab_size": len(rare_vocab),
        "mean_rare_word_recall": round(float(np.mean(recalls)) if recalls else 0.0, 6),
        "micro_rare_word_recall": round(n_rare_hits / max(1, n_rare_possible), 6),
    }


@dataclass
class VGKDTrainSummary:
    arm_name: str
    backend: str
    seed: int
    steps: int
    n_trainable_params: int
    initial_loss: float
    final_loss: float
    mean_grad_norm: float
    weight_l2_change: float
    peak_vram_gib: float
    checkpoint_path: str | None


class NumpyVGKDStudentTrainer:
    """Analytical-gradient no-retrieval student projection trainer (local CPU unit-test twin).

    Student maps visual vector v -> logits over vocab via trainable `W_stu [vis_dim, vocab_size]`
    trained with `L_cap(y) + beta_kd * sum_t w[t] * KL(p_teacher[t] || p_student[t])`.
    """

    backend = "numpy_cpu_unit_test_twin"

    def __init__(self, vis_dim: int = 16, vocab_size: int = 24, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.vis_dim = int(vis_dim)
        self.vocab_size = int(vocab_size)
        self.seed = int(seed)
        self.W_init = rng.normal(0.0, math.sqrt(1.0 / vis_dim), size=(vis_dim, vocab_size)).astype(np.float64)
        self.W_stu = self.W_init.copy()

    def reset_to_frozen(self) -> None:
        self.W_stu = self.W_init.copy()

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        e = np.exp(z)
        return e / (np.sum(e) + 1e-12)

    def fit_arm(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        arm_name: str,
        steps: int = 30,
        lr: float = 3e-2,
        beta_kd: float = 0.5,
        checkpoint_path: str | Path | None = None,
    ) -> VGKDTrainSummary:
        self.reset_to_frozen()
        if arm_name == "frozen_no_retrieval":
            return VGKDTrainSummary(arm_name, self.backend, self.seed, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, None)
        if arm_name == "plain_caption_ft":
            beta_kd = 0.0

        init_W = self.W_stu.copy()
        m_st = np.zeros_like(self.W_stu)
        v_st = np.zeros_like(self.W_stu)

        def _eval_loss() -> float:
            tot = 0.0
            for s in samples:
                p_stu = self._softmax(s["v"] @ self.W_stu)
                y_idx = int(s["target_id"])
                l_cap = -math.log(max(float(p_stu[y_idx]), 1e-12))
                l_kd = 0.0
                if beta_kd > 0.0:
                    w = float(s["weights"][arm_name])
                    p_t = np.asarray(s["teacher_probs"], dtype=np.float64)
                    l_kd = w * float(np.sum(p_t * (np.log(np.maximum(p_t, 1e-12)) - np.log(np.maximum(p_stu, 1e-12)))))
                tot += l_cap + beta_kd * l_kd
            return tot / max(1, len(samples))

        init_loss = _eval_loss()
        gnorms: list[float] = []
        for step_idx in range(1, steps + 1):
            grad = np.zeros_like(self.W_stu)
            for s in samples:
                v = np.asarray(s["v"], dtype=np.float64)
                p_stu = self._softmax(v @ self.W_stu)
                y_oh = np.zeros(self.vocab_size, dtype=np.float64)
                y_oh[int(s["target_id"])] = 1.0
                d_logits = p_stu - y_oh
                if beta_kd > 0.0:
                    w = float(s["weights"][arm_name])
                    p_t = np.asarray(s["teacher_probs"], dtype=np.float64)
                    d_logits += beta_kd * w * (p_stu - p_t)
                grad += np.outer(v, d_logits)
            grad /= max(1, len(samples))
            gn = float(np.linalg.norm(grad))
            gnorms.append(gn)
            if gn > 1.0:
                grad *= 1.0 / (gn + 1e-12)
            m_st = 0.9 * m_st + 0.1 * grad
            v_st = 0.999 * v_st + 0.001 * (grad * grad)
            m_hat = m_st / (1.0 - 0.9**step_idx)
            v_hat = v_st / (1.0 - 0.999**step_idx)
            self.W_stu -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        final_loss = _eval_loss()
        w_change = float(np.linalg.norm(self.W_stu - init_W))
        ckpt_str = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cp, W_stu=self.W_stu)
            ckpt_str = str(cp)

        return VGKDTrainSummary(
            arm_name=arm_name,
            backend=self.backend,
            seed=self.seed,
            steps=steps,
            n_trainable_params=int(self.W_stu.size),
            initial_loss=round(init_loss, 8),
            final_loss=round(final_loss, 8),
            mean_grad_norm=round(float(np.mean(gnorms)) if gnorms else 0.0, 8),
            weight_l2_change=round(w_change, 8),
            peak_vram_gib=0.0,
            checkpoint_path=ckpt_str,
        )


class TorchVGKDStudentTrainer:
    """Production PyTorch no-retrieval student trainer updating ONLY `evcap_model.llama_proj`."""

    backend = "pytorch_frozen_backbone_llama_proj_vgkd"

    def __init__(self, evcap_model: Any, tokenizer: Any, *, device: str = "cuda:0", max_vram_gib: float = 44.0, seed: int = 42) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not installed.")
        self.model = evcap_model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.max_vram_gib = float(max_vram_gib)
        self.seed = int(seed)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        for p in self.model.llama_proj.parameters():
            p.requires_grad_(True)
        self.n_trainable_params = int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        self._init_proj = {k: v.detach().clone().cpu() for k, v in self.model.llama_proj.state_dict().items()}

    def restore_frozen(self) -> None:
        self.model.llama_proj.load_state_dict({k: v.to(self.device) for k, v in self._init_proj.items()})

    def fit_arm_real(
        self,
        teacher_records: Sequence[Mapping[str, Any]],
        *,
        arm_name: str,
        steps: int = 500,
        lr: float = 1e-4,
        beta_kd: float = 0.5,
        checkpoint_path: str | Path | None = None,
        budget_guard: Any = None,
    ) -> VGKDTrainSummary:
        self.restore_frozen()
        if arm_name == "frozen_no_retrieval":
            return VGKDTrainSummary(arm_name, self.backend, self.seed, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, None)
        if arm_name == "plain_caption_ft":
            beta_kd = 0.0

        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        trainable = [p for p in self.model.llama_proj.parameters() if p.requires_grad]
        init_vec = torch.cat([p.detach().flatten().cpu().float() for p in trainable])
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

        losses: list[float] = []
        gnorms: list[float] = []
        actual_steps = 0
        n_rec = len(teacher_records)

        for st in range(steps):
            if budget_guard is not None and budget_guard.is_exceeded():
                break
            rec = teacher_records[st % n_rec]
            opt.zero_grad()
            # Student runs with NO retrieval evidence (`[]`), strictly video-conditioned!
            v_hid = rec["video_hidden"].to(self.device)
            proj = self.model.llama_proj(v_hid)
            t_ids = torch.tensor([rec["target_ids"]], dtype=torch.long, device=self.device)
            emb_layer = self.model.llama_model.model.embed_tokens
            with torch.no_grad():
                bos_emb = emb_layer(torch.full((1, 1), self.tokenizer.bos_token_id, dtype=torch.long, device=self.device))
                t_emb = emb_layer(t_ids)
            inp = torch.cat([bos_emb, proj, t_emb], dim=1)
            prefix_len = 1 + int(proj.shape[1])
            t_len = int(t_ids.shape[1])
            logits = self.model.llama_model(inputs_embeds=inp, attention_mask=torch.ones(inp.size()[:-1], dtype=torch.long, device=self.device), return_dict=True).logits
            shift_logits = logits[0, prefix_len - 1 : prefix_len + t_len - 1, :].float()
            log_p_stu = F.log_softmax(shift_logits, dim=-1)
            l_cap = F.nll_loss(log_p_stu, t_ids[0])

            l_kd = torch.tensor(0.0, device=self.device)
            if beta_kd > 0.0:
                topk_idx = torch.tensor(rec["topk_indices"], dtype=torch.long, device=self.device)
                topk_lp_t = torch.tensor(rec["topk_logprobs"], dtype=torch.float32, device=self.device)
                p_t = F.softmax(topk_lp_t, dim=-1)
                stu_topk_lp = log_p_stu.gather(-1, topk_idx)
                kl_per_tok = torch.sum(p_t * (torch.log(torch.clamp(p_t, min=1e-9)) - stu_topk_lp), dim=-1)
                w_tok = torch.tensor(rec["weights"][arm_name], dtype=torch.float32, device=self.device)
                l_kd = torch.mean(w_tok * kl_per_tok)

            loss = l_cap + beta_kd * l_kd
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            opt.step()
            losses.append(float(loss.item()))
            gnorms.append(gn)
            actual_steps += 1

        final_vec = torch.cat([p.detach().flatten().cpu().float() for p in trainable])
        w_change = float(torch.norm(final_vec - init_vec).item())
        peak_vram = round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3) if self.device.type == "cuda" else 0.0
        ckpt_str = None
        if checkpoint_path is not None:
            cp = Path(checkpoint_path)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"arm_name": arm_name, "steps": actual_steps, "llama_proj": self.model.llama_proj.state_dict()}, str(cp))
            ckpt_str = str(cp)

        return VGKDTrainSummary(
            arm_name=arm_name,
            backend=self.backend,
            seed=self.seed,
            steps=actual_steps,
            n_trainable_params=self.n_trainable_params,
            initial_loss=round(losses[0] if losses else 0.0, 8),
            final_loss=round(losses[-1] if losses else 0.0, 8),
            mean_grad_norm=round(float(np.mean(gnorms)) if gnorms else 0.0, 8),
            weight_l2_change=round(w_change, 8),
            peak_vram_gib=peak_vram,
            checkpoint_path=ckpt_str,
        )


def evaluate_route_n2_gate(
    cider_by_arm: Mapping[str, float],
    rare_recall_by_arm: Mapping[str, float],
    *,
    min_gain_over_stability_only: float = 0.25,
    max_rare_recall_drop: float = 0.01,
) -> dict[str, Any]:
    """Route N2 scientific gate: joint VGKD must beat stability-only & unfiltered KD without rare-word loss."""
    joint_sc = float(cider_by_arm["joint_vgkd"])
    stab_sc = float(cider_by_arm["stability_only_kd"])
    unfilt_sc = float(cider_by_arm["unfiltered_kd"])
    plain_sc = float(cider_by_arm["plain_caption_ft"])
    frozen_sc = float(cider_by_arm["frozen_no_retrieval"])
    rare_joint = float(rare_recall_by_arm.get("joint_vgkd", 0.0))
    rare_frozen = float(rare_recall_by_arm.get("frozen_no_retrieval", 0.0))

    checks = {
        "beats_frozen_no_retrieval": joint_sc > frozen_sc,
        "beats_plain_caption_ft": joint_sc > plain_sc,
        "beats_unfiltered_kd": joint_sc > unfilt_sc,
        "visual_filter_beats_stability_only_kd": (joint_sc - stab_sc) >= min_gain_over_stability_only,
        "no_rare_visual_word_collapse": (rare_frozen - rare_joint) <= max_rare_recall_drop,
    }
    passed = all(checks.values())
    return {
        "scientific_passed": passed,
        "scientific_outcome": "PASS" if passed else "FAILED_SCIENTIFIC_VISUAL_KD_NO_EXTRA_VALUE",
        "joint_vgkd_cider_x100": round(joint_sc, 6),
        "stability_only_cider_x100": round(stab_sc, 6),
        "unfiltered_kd_cider_x100": round(unfilt_sc, 6),
        "rare_word_recall_delta": round(rare_joint - rare_frozen, 6),
        "checks": checks,
    }
