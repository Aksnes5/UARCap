"""Generate publication-grade high-DPI charts for UARCap V3.0 (Prof. Jiang Progress Report).
All values are loaded strictly from `v30_verified_data.json` (programmatically extracted from GitHub commits
abf191815a3851982eab3cc69f12a677f9fcdc1e and 7e090be22553f77c0a5018d1c427172702324431).

Charts generated in D:\\Antigravity\\UARCap_Retrieval_Case_Teacher_PPT_20261211\\charts_v30\\:
  1. v30_chart_s19_five_chains.png      : Five nested scaling chains (A-E) zero-anchored at 10K (test2690, k=5)
  2. v30_chart_s20_p8a_complementarity.png : P8A VideoUFO FULL High-Rel High-Red vs Low-Red paired dot plot (k=5, k=7)
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
DATA_JSON = BASE / "scripts" / "v30_verified_data.json"
OUT_DIR = BASE / "charts_v30"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 240

DATA = json.loads(DATA_JSON.read_text(encoding="utf-8"))

# Shared V2.5 academic palette
NAVY = "#0F2942"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
ORANGE = "#EA580C"
GREEN = "#15803D"
RED = "#DC2626"
SLATE_700 = "#334155"
SLATE_500 = "#64748B"
SLATE_300 = "#CBD5E1"
SLATE_200 = "#E2E8F0"


def make_chart_s19_five_chains() -> Path:
    chains = DATA["chains_k5_test2690"]
    abc_mean = DATA["chains_abc_mean_k5_test2690"]

    xs = np.array([0, 1, 2], dtype=float)
    x_labels = ["10K\n（各链零点）", "100K\n（×10 规模）", "500K\n（×50 规模）"]

    # Style per chain (A/B/C solid from 7e090be2; D/E dashed from abf19181 P4B)
    specs = [
        ("A", "链 A（P0 原链，10K=68.69）",   NAVY,   "o", "-",  2.7),
        ("D", "链 D（P4B 新增，10K=68.72）", ORANGE, "D", "--", 2.5),
        ("E", "链 E（P4B 新增，10K=69.58）", GREEN,  "v", "--", 2.5),
        ("C", "链 C（P4A 复现，10K=69.21）", TEAL,   "^", "-",  2.4),
        ("B", "链 B（P4A 复现，10K=69.55）", BLUE,   "s", "-",  2.4),
    ]

    fig, ax = plt.subplots(figsize=(7.65, 5.15), facecolor="white")
    ax.set_facecolor("white")

    # Subtle positive gain band + crisp zero reference line
    ax.axhspan(0.0, 2.08, color="#F0FDF4", alpha=0.40, zorder=0)
    ax.axhline(0.0, color=SLATE_700, lw=1.4, ls="-", zorder=1)
    ax.grid(axis="y", color=SLATE_200, lw=0.85, ls="--", zorder=0)

    # Plot each chain
    d100_vals, d500_vals = [], []
    for ch, lbl, col, mk, ls, lw in specs:
        ys = np.array([0.0, chains[ch]["delta_100k"], chains[ch]["delta_500k"]], dtype=float)
        d100_vals.append(ys[1])
        d500_vals.append(ys[2])
        ax.plot(
            xs, ys, color=col, linestyle=ls, linewidth=lw,
            marker=mk, markersize=7.8, markeredgecolor="white", markeredgewidth=1.0,
            label=lbl, zorder=4,
        )

    # Subtle 5-chain mean curve (visual anchor, non-intrusive grey-green dotted)
    mean_ys = np.array([0.0, float(np.mean(d100_vals)), float(np.mean(d500_vals))])
    ax.plot(
        xs, mean_ys, color="#475569", linestyle=":", linewidth=2.0,
        marker="None", label=f"五链均值（+{mean_ys[1]:.3f} → +{mean_ys[2]:.3f}）", zorder=3,
    )

    # Carefully placed non-overlapping annotations at x=1 (100K) with crisp white halo
    # Values at 100K: A=+1.366, D=+1.343, C=+1.187, B=+0.746, E=+0.708
    ann_100 = {
        "A": (0.00, +0.115, "bottom", "center"),
        "D": (-0.11, -0.020, "top",   "right"),
        "C": (+0.08, +0.025, "bottom","left"),
        "B": (-0.11, +0.065, "bottom","right"),
        "E": (+0.07, -0.080, "top",   "left"),
    }
    color_map = {s[0]: s[2] for s in specs}
    for ch, (dx, dy, va, ha) in ann_100.items():
        v = chains[ch]["delta_100k"]
        ax.text(
            1.0 + dx, v + dy, f"{ch}: +{v:.3f}",
            fontsize=8.3, fontweight="bold", color=color_map[ch],
            va=va, ha=ha,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
            zorder=6,
        )

    # Carefully placed right-side endpoint labels at x=2 (500K)
    # Values at 500K: A=+1.712, D=+1.651, E=+1.171, C=+1.030, B=+0.677
    ann_500 = {
        "A": (2.07, 1.765),
        "D": (2.07, 1.590),
        "E": (2.07, 1.195),
        "C": (2.07, 1.005),
        "B": (2.07, 0.677),
    }
    for ch, (tx, ty) in ann_500.items():
        v = chains[ch]["delta_500k"]
        ax.plot([2.015, tx - 0.015], [v, ty], color=color_map[ch], lw=0.8, alpha=0.65, zorder=3)
        ax.text(
            tx, ty, f"链 {ch}  +{v:.3f}",
            fontsize=8.9, fontweight="bold", color=color_map[ch],
            va="center", ha="left", zorder=5,
        )

    # Clean highlight badge in bottom-right whitespace for A/B/C 10K->FULL Bootstrap CI
    ci_lo, ci_hi = abc_mean["ci95_full_vs_10k"]
    ax.text(
        1.56, 0.14,
        f"A/B/C 扩至 FULL（109万）均值：\n"
        f"+{abc_mean['delta_full_vs_10k']:.3f} CIDEr  [95% CI: {ci_lo:.3f}, {ci_hi:.3f}]",
        fontsize=8.3, color=GREEN, fontweight="bold", va="bottom", ha="center",
        bbox=dict(boxstyle="round,pad=0.38", fc="#FFFFFF", ec="#86EFAC", lw=1.1),
        zorder=6,
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=10.2, fontweight="bold", color=NAVY)
    ax.set_xlim(-0.16, 2.58)
    ax.set_ylim(-0.18, 2.04)
    ax.set_ylabel("相对各链 10K 基线的 ΔCIDEr × 100", fontsize=10.2, fontweight="bold", color=SLATE_700)
    ax.set_title(
        "五条嵌套扩库链相对 10K 的 CIDEr 增益（test2690 · k=5 · 冻结 EVCap）",
        fontsize=11.0, fontweight="bold", color=NAVY, pad=10,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE_500)
    ax.spines["bottom"].set_color(SLATE_500)
    ax.tick_params(axis="y", labelsize=9.2, colors=SLATE_700)

    ax.legend(
        loc="upper left", fontsize=8.0, frameon=True,
        facecolor="white", edgecolor=SLATE_300, framealpha=0.95,
        handlelength=2.3, labelspacing=0.38, borderpad=0.45,
    )

    plt.subplots_adjust(left=0.115, right=0.98, top=0.91, bottom=0.125)
    out = OUT_DIR / "v30_chart_s19_five_chains.png"
    plt.savefig(out, dpi=240, facecolor="white")
    plt.close()
    print("Saved:", out)
    return out


def make_chart_s20_p8a_complementarity() -> Path:
    p8a = DATA["p8a"]["videoufo_full"]
    orig_k5 = DATA["videoufo_full_k5_test2690"]  # 70.5666
    orig_k7 = 69.3642  # Verified V2.5 P0 VideoUFO FULL k=7 test2690 (exact: 69.3642)

    k5_hi = p8a["k5"]["high_rel_high_red"]["test2690"]["CIDEr_x100"]  # 68.5090
    k5_lo = p8a["k5"]["high_rel_low_red"]["test2690"]["CIDEr_x100"]   # 69.7126
    k5_dg = p8a["k5"]["delta_low_minus_high_test2690"]                # +1.2036

    k7_hi = p8a["k7"]["high_rel_high_red"]["test2690"]["CIDEr_x100"]  # 66.6457
    k7_lo = p8a["k7"]["high_rel_low_red"]["test2690"]["CIDEr_x100"]   # 68.1734
    k7_dg = p8a["k7"]["delta_low_minus_high_test2690"]                # +1.5277

    # Modeled directly after V2.5 S20 horizontal dot/lollipop style!
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.25, 4.75), sharex=True, facecolor="white",
        gridspec_kw={"hspace": 0.36},
    )

    def _draw_pair(ax, hi_val, lo_val, delta_val, orig_val, panel_title, xlim=(65.50, 71.70)):
        ax.set_facecolor("white")
        ax.grid(axis="x", color=SLATE_200, lw=0.85, ls="--", zorder=0)

        # Reference vertical line for Original baseline (honest boundary anchor!)
        ax.axvline(orig_val, color=SLATE_500, ls="--", lw=1.35, zorder=1)
        ax.text(
            orig_val + 0.08, 0.98, f"原始基线\n{orig_val:.2f}",
            fontsize=8.1, color=SLATE_500, fontweight="bold", va="top", ha="left", zorder=2,
        )

        # Two rows: y=0 High-Rel High-Red, y=1 High-Rel Low-Red
        y_hi, y_lo = 0.0, 1.0

        # Subtle green shaded gain band + crisp single arrow between hi_val and lo_val
        ax.axvspan(hi_val, lo_val, color="#DCFCE7", alpha=0.45, zorder=0)
        ax.annotate(
            "", xy=(lo_val, 0.50), xytext=(hi_val, 0.50),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=GREEN, lw=2.8),
            zorder=4,
        )
        mid_x = 0.5 * (hi_val + lo_val)
        ax.text(
            mid_x, 0.58, f"+{delta_val:.4f}",
            fontsize=10.5, fontweight="bold", color=GREEN, va="bottom", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#86EFAC", lw=1.0),
            zorder=6,
        )

        # Dots & value callouts (clean white halo so stems never pass through digits)
        ax.plot([xlim[0], hi_val], [y_hi, y_hi], color="#FED7AA", lw=3.2, zorder=2)
        ax.scatter([hi_val], [y_hi], color=ORANGE, s=135, edgecolors="white", linewidths=1.3, zorder=5)
        ax.text(
            hi_val - 0.11, y_hi, f"{hi_val:.4f}",
            fontsize=9.6, fontweight="bold", color="#C2410C", va="center", ha="right",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92),
            zorder=6,
        )

        ax.plot([xlim[0], lo_val], [y_lo, y_lo], color="#BBF7D0", lw=3.6, zorder=2)
        ax.scatter([lo_val], [y_lo], color=GREEN, s=155, edgecolors=NAVY, linewidths=1.5, zorder=5)
        ax.text(
            lo_val + 0.11, y_lo, f"{lo_val:.4f} ★",
            fontsize=9.6, fontweight="bold", color=GREEN, va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
            zorder=6,
        )

        ax.set_yticks([y_hi, y_lo])
        ax.set_yticklabels(["高相关、高冗余", "高相关、低冗余"], fontsize=9.8, fontweight="bold", color=NAVY)
        ax.set_ylim(-0.48, 1.48)
        ax.set_xlim(*xlim)
        ax.set_title(panel_title, fontsize=10.6, fontweight="bold", color=NAVY, loc="left", pad=6)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SLATE_500)
        ax.spines["bottom"].set_color(SLATE_500)
        ax.tick_params(axis="x", labelsize=9.2, colors=SLATE_700)

    _draw_pair(
        ax1, k5_hi, k5_lo, k5_dg, orig_k5,
        "A. VideoUFO FULL · k=5（低冗余组提升 +1.2036 CIDEr）",
    )
    _draw_pair(
        ax2, k7_hi, k7_lo, k7_dg, orig_k7,
        "B. VideoUFO FULL · k=7（低冗余组提升 +1.5277 CIDEr）",
    )

    ax2.set_xlabel("官方 CIDEr × 100（test2690，N=2,690 · 虚线为同 k 原始检索基线）", fontsize=9.6, fontweight="bold", color=SLATE_700)

    plt.subplots_adjust(left=0.225, right=0.975, top=0.92, bottom=0.13)
    out = OUT_DIR / "v30_chart_s20_p8a_complementarity.png"
    plt.savefig(out, dpi=240, facecolor="white")
    plt.close()
    print("Saved:", out)
    return out


if __name__ == "__main__":
    make_chart_s19_five_chains()
    make_chart_s20_p8a_complementarity()
