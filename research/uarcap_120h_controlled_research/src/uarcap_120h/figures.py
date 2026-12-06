"""Publication-quality Matplotlib figure generator for RQ1, RQ2, RQ3, and P3 stability."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .constants import HARNESS_BASELINE_CIDER_K7, HISTORICAL_PAPER_REF_CIDER_K7

NAVY = "#1B4965"
TEAL = "#0F766E"
RED = "#C0392B"
ORANGE = "#D97706"
PURPLE = "#6D28D9"
SLATE = "#475569"


def _style_ax(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle=":", alpha=0.45)


def plot_rq1_scaling_curves(
    results_table: Mapping[str, Mapping[str, float]],
    out_path: str | Path,
    split_label: str = "test2990",
) -> Path | None:
    """Plot RQ1: Strict Original-paper scaling curves across MSR-VTT + 6 VideoUFO scales."""
    dbs = ["msrvtt_orig", "videoufo_10k", "videoufo_50k", "videoufo_100k", "videoufo_250k", "videoufo_500k", "videoufo_full"]
    x_labels = ["MSR-VTT\n(Orig)", "10K", "50K", "100K", "250K", "500K", "FULL\n(1.09M)"]
    colors = {1: SLATE, 3: TEAL, 5: ORANGE, 7: RED}

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
    plotted = False
    for k in (1, 3, 5, 7):
        xs, ys = [], []
        for idx, db in enumerate(dbs):
            tid = f"p0__{db}__original__k{k}"
            if tid in results_table and "CIDEr" in results_table[tid]:
                xs.append(idx)
                ys.append(float(results_table[tid]["CIDEr"]))
        if xs:
            plotted = True
            lw = 2.6 if k == 7 else 1.7
            ax.plot(xs, ys, marker="o", lw=lw, color=colors[k], label=f"Original rerank (k={k})")

    if not plotted:
        plt.close(fig)
        return None

    ax.axhline(HISTORICAL_PAPER_REF_CIDER_K7, color=NAVY, linestyle="--", lw=1.3, label=f"Paper text-only ref ({HISTORICAL_PAPER_REF_CIDER_K7:.2f})")
    ax.axhline(HARNESS_BASELINE_CIDER_K7, color=PURPLE, linestyle=":", lw=1.3, label=f"Same-harness k=7 ({HARNESS_BASELINE_CIDER_K7:.3f})")
    ax.set_xticks(range(len(dbs)), x_labels)
    ax.set_ylabel("PTB CIDEr (x100)")
    ax.set_title(f"RQ1: Strict Original-Paper Text-Only Scaling ({split_label})")
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    _style_ax(ax)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_rq2_ranking_budget_interaction(
    results_table: Mapping[str, Mapping[str, float]],
    out_path: str | Path,
    split_label: str = "test2690",
) -> Path | None:
    """Plot RQ2: Ranking (Original / D / CF) x Budget (k=0,1,3,5,7) on MSR-VTT vs VideoUFO-FULL."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=220, sharey=True)
    r_styles = [("original", NAVY, "-o", "Original (Phrase ROUGE)"), ("d", ORANGE, "--s", "D (Sentence ROUGE)"), ("cf", RED, ":^", "CF (Raw X-CLIP)")]
    k0_val = results_table.get("p1__zero_text__none__k0", {}).get("CIDEr")
    any_plotted = False

    for ax, (db, title) in zip(axes, [("msrvtt_orig", "MSR-VTT Original"), ("videoufo_full", "VideoUFO FULL (1.09M)")]):
        for rname, col, fmt, lbl in r_styles:
            xs, ys = [], []
            for k in (1, 3, 5, 7):
                tid = f"p0__{db}__original__k{k}" if rname == "original" else f"p1__{db}__{rname}__k{k}"
                if tid in results_table and "CIDEr" in results_table[tid]:
                    xs.append(k)
                    ys.append(float(results_table[tid]["CIDEr"]))
            if xs:
                any_plotted = True
                ax.plot(xs, ys, fmt, color=col, lw=2.0, label=lbl)
        if k0_val is not None:
            ax.axhline(float(k0_val), color=TEAL, linestyle="-.", lw=1.3, label=f"k=0 no-text ({float(k0_val):.2f})")
        ax.set_xticks([1, 3, 5, 7])
        ax.set_xlabel("Retrieved Captions Budget (k)")
        ax.set_title(f"{title} ({split_label})")
        _style_ax(ax)
    axes[0].set_ylabel("PTB CIDEr (x100)")
    axes[1].legend(loc="best", fontsize=8.2, frameon=True)

    if not any_plotted:
        plt.close(fig)
        return None
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_rq3_fine_grained_filtering(
    results_table: Mapping[str, Mapping[str, float]],
    out_path: str | Path,
    split_label: str = "test2690",
) -> Path | None:
    """Plot RQ3: Original vs F1..F5 fine-grained filtering comparison on MSR-VTT and VideoUFO-FULL (k=7)."""
    methods = [
        ("original", "Original\n(Full)", SLATE),
        ("f1_whole_budget", "F1\nWhole-Tok", NAVY),
        ("f2_random_span", "F2\nRandom", ORANGE),
        ("f3_consensus_span", "F3\nConsensus", TEAL),
        ("f4_visual_span", "F4\nVisual", PURPLE),
        ("f5_joint_span", "F5\nJoint", RED),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220, sharey=True)
    any_plotted = False
    for ax, (db, title) in zip(axes, [("msrvtt_orig", "MSR-VTT Orig (k=7)"), ("videoufo_full", "VideoUFO FULL (k=7)")]):
        xs, ys, cols, lbls = [], [], [], []
        for idx, (m, mlbl, col) in enumerate(methods):
            tid = f"p0__{db}__original__k7" if m == "original" else f"p2__{db}__{m}__k7"
            if tid in results_table and "CIDEr" in results_table[tid]:
                xs.append(idx)
                ys.append(float(results_table[tid]["CIDEr"]))
                cols.append(col)
                lbls.append(mlbl)
        if xs:
            any_plotted = True
            bars = ax.bar(xs, ys, color=cols, width=0.58)
            for b, v in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2)
            ax.set_xticks(xs, lbls, fontsize=8.5)
        ax.set_title(f"{title} ({split_label})")
        _style_ax(ax)
    axes[0].set_ylabel("PTB CIDEr (x100)")

    if not any_plotted:
        plt.close(fig)
        return None
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_p3_nested_chain_stability(
    results_table: Mapping[str, Mapping[str, float]],
    out_path: str | Path,
    split_label: str = "test2690",
) -> Path | None:
    """Plot P3: Scaling stability across canonical Chain A vs independent Chains B & C (k=7, Original)."""
    scales = ["10k", "100k", "500k", "full"]
    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=220)
    chains = [
        ("chain_a", "Chain A (Canonical)", NAVY, "-o"),
        ("chain_b", "Chain B (Independent)", TEAL, "--s"),
        ("chain_c", "Chain C (Independent)", ORANGE, "-.^"),
        ("chain_d", "Chain D (Reserve A)", PURPLE, ":d"),
        ("chain_e", "Chain E (Reserve A)", RED, ":v"),
    ]
    any_plotted = False
    for cid, lbl, col, fmt in chains:
        xs, ys = [], []
        for idx, sc in enumerate(scales):
            if sc == "full":
                tid = "p0__videoufo_full__original__k7"
            elif cid == "chain_a":
                tid = f"p0__videoufo_{sc}__original__k7"
            else:
                prefix = "p3" if cid in ("chain_b", "chain_c") else "reserve_a"
                tid = f"{prefix}__{cid}_videoufo_{sc}__original__k7"
            if tid in results_table and "CIDEr" in results_table[tid]:
                xs.append(idx)
                ys.append(float(results_table[tid]["CIDEr"]))
        if len(xs) >= 2:
            any_plotted = True
            ax.plot(xs, ys, fmt, color=col, lw=2.0, label=lbl)

    if not any_plotted:
        plt.close(fig)
        return None
    ax.set_xticks(range(len(scales)), ["10K", "100K", "500K", "FULL"])
    ax.set_ylabel("PTB CIDEr (x100)")
    ax.set_title(f"P3: Independent Nested Corpus Stability (Original, k=7, {split_label})")
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    _style_ax(ax)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out
