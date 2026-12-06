"""Publication-Quality Headless Figure Generator for UARCap V3.0 (Sections 18 & 23)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .constants import HARNESS_BASELINE_CIDER_K7, HISTORICAL_PAPER_REF_CIDER_K7


def _style_ax(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_rq1_scaling_curve(
    cider_by_k_db: Mapping[int, Mapping[str, float]],
    out_path: str | Path,
) -> Path:
    """Figure 1: P0 Strict Original Scaling across MSR-VTT & VideoUFO 10K..FULL (NEVER plots 72.20 fusion!)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dbs = ["msrvtt_orig", "videoufo_10k", "videoufo_50k", "videoufo_100k", "videoufo_250k", "videoufo_500k", "videoufo_full"]
    labels = ["MSR-VTT", "10K", "50K", "100K", "250K", "500K", "FULL"]
    x = np.arange(len(dbs))

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    colors = {7: "#1f77b4", 5: "#ff7f0e", 3: "#2ca02c", 1: "#9467bd"}
    for k in (7, 5, 3, 1):
        if k not in cider_by_k_db:
            continue
        ys = [cider_by_k_db[k].get(db, np.nan) for db in dbs]
        ax.plot(x, ys, marker="o", linewidth=2.0, color=colors[k], label=f"Original Top-{k}")

    ax.axhline(HISTORICAL_PAPER_REF_CIDER_K7, color="#555555", linestyle=":", linewidth=1.2, label=f"Paper Text-only Ref ({HISTORICAL_PAPER_REF_CIDER_K7})")
    ax.axhline(HARNESS_BASELINE_CIDER_K7, color="#d62728", linestyle="--", linewidth=1.2, label=f"Faithful Harness k=7 ({HARNESS_BASELINE_CIDER_K7})")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    _style_ax(ax, "RQ1: Strict Original Retrieval Scaling (Text-only Faithful Model)", "External Retrieval Database Scale", "CIDEr (x100)")
    ax.legend(frameon=True, fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_rq3_qfes_ablation(
    cider_by_db_k_method: Mapping[str, Mapping[str, float]],
    out_path: str | Path,
) -> Path:
    """Figure 3: P2 QFES 6-Method Ablation (Original vs F1..F5)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    methods = [
        ("original", "Orig"),
        ("f1_whole_budget", "F1 Whole"),
        ("f2a_random_span_seedA", "F2-A Rand"),
        ("f2b_random_span_seedB", "F2-B Rand"),
        ("f3_consensus_only", "F3 Cons"),
        ("f4_visual_only", "F4 Vis"),
        ("f5_qfes_joint", "F5 QFES"),
    ]
    groups = list(cider_by_db_k_method.keys())
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=180)
    x = np.arange(len(methods))
    width = 0.8 / max(1, len(groups))
    for gi, gname in enumerate(groups):
        vals = [float(cider_by_db_k_method[gname].get(mkey, 0.0)) for mkey, _ in methods]
        ax.bar(x + (gi - (len(groups) - 1) / 2.0) * width, vals, width=width * 0.92, label=gname)

    ax.set_xticks(x)
    ax.set_xticklabels([ml for _, ml in methods], rotation=12)
    _style_ax(ax, "RQ3: QFES Fine-Grained Evidence Selection vs Controls (Matched Budget)", "Evidence Selection Method", "CIDEr (x100)")
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_rq4_adaptive_vs_fixed(
    policy_scores: Mapping[str, float],
    fixed_scores_by_k: Mapping[int, float],
    oracle_upper_bound: float | None,
    out_path: str | Path,
) -> Path:
    """Figure 4: P5 Adaptive Policies vs Fixed Budgets + Explicitly Labeled Non-Deployable Oracle Ceiling."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=180)

    labels = [f"Fixed k={k}" for k in sorted(fixed_scores_by_k)] + list(policy_scores.keys())
    vals = [float(fixed_scores_by_k[k]) for k in sorted(fixed_scores_by_k)] + [float(v) for v in policy_scores.values()]
    colors = ["#7f7f7f"] * len(fixed_scores_by_k) + ["#1f77b4"] * len(policy_scores)

    x = np.arange(len(labels))
    ax.bar(x, vals, color=colors, width=0.62)
    if oracle_upper_bound is not None:
        ax.axhline(
            float(oracle_upper_bound),
            color="#d62728",
            linestyle="--",
            linewidth=1.5,
            label=f"Exploratory Oracle Ceiling (NON-DEPLOYABLE): {oracle_upper_bound:.2f}",
        )
        ax.legend(frameon=True, fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    _style_ax(ax, "RQ4: Adaptive Retrieval Evidence Budget vs Fixed Baselines", "Budget Policy", "CIDEr (x100)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_p8_conflict_states(
    state_scores: Mapping[str, float],
    downgraded_to_observational: bool,
    out_path: str | Path,
) -> Path:
    """Figure 6: P8-B 4-State Query Relevance x Consensus Conflict with explicit observational caveat."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    order = ["high_rel_high_sup", "high_rel_low_sup", "low_rel_high_sup", "low_rel_low_sup"]
    labels = ["High Rel\nHigh Sup (HH)", "High Rel\nLow Sup (HL)", "Low Rel\nHigh Sup (LH)", "Low Rel\nLow Sup (LL)"]
    vals = [float(state_scores.get(st, 0.0)) for st in order]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=180)
    ax.bar(np.arange(len(order)), vals, color=["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"], width=0.56)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(labels)
    caveat = " [OBSERVATIONAL STRATIFIED ANALYSIS]" if downgraded_to_observational else " [MATCHED QUASI-CONTROLLED]"
    _style_ax(ax, f"P8-B: 4-State Relevance x Consensus Conflict{caveat}", "Natural Evidence State (Not Factual Error)", "CIDEr (x100)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_all_available_figures(
    summary_data: Mapping[str, Any],
    figures_dir: str | Path,
) -> list[str]:
    """Generate whichever figures have non-empty data available in `summary_data`."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    if summary_data.get("rq1_scaling"):
        generated.append(str(plot_rq1_scaling_curve(summary_data["rq1_scaling"], out_dir / "fig1_rq1_scaling_curve.png")))
    if summary_data.get("rq3_qfes"):
        generated.append(str(plot_rq3_qfes_ablation(summary_data["rq3_qfes"], out_dir / "fig3_rq3_qfes_ablation.png")))
    if summary_data.get("rq4_adaptive"):
        ad = summary_data["rq4_adaptive"]
        generated.append(
            str(
                plot_rq4_adaptive_vs_fixed(
                    ad.get("policy_scores", {}),
                    ad.get("fixed_scores_by_k", {}),
                    ad.get("oracle_upper_bound"),
                    out_dir / "fig4_rq4_adaptive_vs_fixed.png",
                )
            )
        )
    if summary_data.get("p8b_conflict"):
        p8 = summary_data["p8b_conflict"]
        generated.append(
            str(
                plot_p8_conflict_states(
                    p8.get("state_scores", {}),
                    bool(p8.get("downgraded_to_observational", True)),
                    out_dir / "fig6_p8_relevance_consensus_conflict.png",
                )
            )
        )
    return generated
