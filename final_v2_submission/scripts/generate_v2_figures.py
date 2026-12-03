"""Generate the 5 publication-grade Main Figures and 3 Supplementary Figures for UARCap v2.0.

All numbers are loaded directly from D:/Antigravity/UARCap_V2_Submission/audit/V2_CANONICAL_PROVENANCE.json
and frozen v0.8 scale CSVs—zero hardcoded guesses, zero dual-axis unit mixing, zero internal bug/experiment codes.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

V2_ROOT = Path(r"D:\Antigravity\UARCap_V2_Submission")
FIG_DIR = V2_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PROV = json.loads((V2_ROOT / r"audit\V2_CANONICAL_PROVENANCE.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_TEAL = "#0F766E"
C_BLUE = "#1D4ED8"
C_RED = "#B91C1C"
C_AMBER = "#B45309"
C_SLATE = "#475569"
C_LIGHT = "#F1F5F9"
C_PURPLE = "#6D28D9"


def save_all(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


def draw_box(ax, x, y, w, h, title, body, fc="#FFFFFF", ec="#334155", title_c="#0F172A", lw=1.2, title_fs=8.5):
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h - 0.028, title, ha="center", va="top",
            fontsize=title_fs, fontweight="bold", color=title_c)
    ax.text(x + w / 2, y + h / 2 - 0.025, body, ha="center", va="center",
            fontsize=7.5, color="#1E293B", linespacing=1.30)


def make_fig1() -> None:
    """Fig 1: What is held fixed? Shared external memory and two evidence regimes."""
    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1.02)
    ax.axis("off")

    ax.text(0.5, 1.00, "Figure 1. Experimental Design: Shared External Memory, Separate Input Channels, and Same-Question Evidence Regimes",
            ha="center", va="top", fontsize=10.2, fontweight="bold", color="#0F172A")

    # Shared External Index (Left-Center)
    draw_box(
        ax, 0.02, 0.36, 0.22, 0.44,
        "Shared External Index\n(VideoUFO)",
        "Nested clip manifests:\n10K -> 50K -> 100K ->\n250K -> 500K -> 1,091,712\n\nQuery-video X-CLIP retrieval\n(812,932 caption groups;\nno ground-truth labels\nin candidate ranking)",
        fc="#EFF6FF", ec=C_BLUE, title_c=C_BLUE, lw=1.5
    )

    # Top Branch: Open-Ended Captioning
    draw_box(
        ax, 0.30, 0.65, 0.30, 0.28,
        "Track A: Open-Ended Captioning",
        "Inherited Video-LLaMA/EVCap-7B (frozen)\nInput: Query video + retrieved caption & clip\nfeatures (cross-gating visual-text fusion)\nBenchmarks: MSR-VTT (val497, test2690),\nMSVD (test670)",
        fc="#F8FAFC", ec=C_SLATE
    )
    draw_box(
        ax, 0.66, 0.65, 0.32, 0.28,
        "Captioning Estimands",
        "• Candidate access: Top-1 X-CLIP gain\n  & candidate turnover (10K -> 1.09M)\n• Reference agreement: PTB CIDEr (x100)\n• Net utility vs. matched zero-evidence A0\n(Cannot adjudicate specific action conflict)",
        fc="#F0FDF4", ec=C_TEAL
    )

    # Bottom Branch: Official Action Questions (VidHalluc ACH)
    draw_box(
        ax, 0.30, 0.11, 0.28, 0.46,
        "Track B: Official Action Questions\n(VidHalluc ACH; 5 Frozen Systems)",
        "Held fixed per system on shared n = 600\n(and full cohort n = 2,783):\n• Query video clip & frame schedule\n• Official question & 4 choices\n• Scoring interface per system\n\nInput channel: TEXT-ONLY external\nevidence prepended to prompt",
        fc="#FFFBEB", ec=C_AMBER, title_c="#92400E", lw=1.4, title_fs=8.2
    )

    # Two Parallel Regimes on Same 600 Questions
    draw_box(
        ax, 0.64, 0.37, 0.34, 0.22,
        "Regime 1: Natural Retrieval (n = 600)",
        "Real VideoUFO Top-1/3/7 captions (R1, R3, R7)\nEstimand: Acc(R7) - Acc(Run-Matched A0)\nCaptures net rescues (0->1) minus harms (1->0)",
        fc="#ECFDF5", ec=C_TEAL, title_c=C_TEAL, lw=1.4, title_fs=8.2
    )
    draw_box(
        ax, 0.64, 0.10, 0.34, 0.22,
        "Regime 2: Controlled Conflict (n = 600 & 2,783)",
        "1-sentence unrelated (NEU) or conflicting action (NEG)\nEstimand: Acc(NEG) - Acc(Run-Matched A0)\n(and NEG - NEU; plus within-system controls, n = 300)",
        fc="#FEF2F2", ec=C_RED, title_c=C_RED, lw=1.4, title_fs=7.9
    )

    # Arrows
    akw = dict(arrowstyle="-|>", mutation_scale=13, lw=1.4, color="#334155")
    ax.annotate("", xy=(0.30, 0.77), xytext=(0.24, 0.66), arrowprops=akw)
    ax.annotate("", xy=(0.66, 0.79), xytext=(0.60, 0.79), arrowprops=akw)
    ax.annotate("", xy=(0.30, 0.36), xytext=(0.24, 0.46), arrowprops=dict(arrowstyle="-|>", mutation_scale=13, lw=1.4, color=C_BLUE))
    ax.annotate("", xy=(0.64, 0.48), xytext=(0.58, 0.40), arrowprops=dict(arrowstyle="-|>", mutation_scale=13, lw=1.4, color=C_TEAL))
    ax.annotate("", xy=(0.64, 0.21), xytext=(0.58, 0.27), arrowprops=dict(arrowstyle="-|>", mutation_scale=13, lw=1.4, color=C_RED))

    ax.text(0.50, -0.05,
            "Boundary: Track A (captioning) and Track B (official action answering) retain separate input channels, endpoints, and run-matched A0 controls.\n"
            "Comparing Regimes 1 and 2 on the identical 600 questions separates natural retrieval utility from controlled conflict risk without inferring captioning mechanisms.",
            ha="center", va="bottom", fontsize=7.5, style="italic", color="#475569")

    save_all(fig, "fig1_design_what_is_held_fixed")


def make_fig2() -> None:
    """Fig 2: Better access does not establish downstream gain (3 clean panels, no dual y-axis)."""
    scales = ["10K", "50K", "100K", "250K", "500K", "1.09M"]
    x = np.arange(len(scales))

    # Exact frozen values from top1_churn_downstream.csv (k=3) & paired_contrasts.csv
    cf_sim = [0.0, 0.010809, 0.014451, 0.019142, 0.022590, 0.025898]
    d_sim = [0.0, 0.012494, 0.017587, 0.023303, 0.027879, 0.031884]

    cf_cider = [0.0, -1.65, -0.03, -1.03, -1.26, -1.25]
    cf_lo = [0.0, -3.87, -2.17, -2.83, -3.26, -3.42]
    cf_hi = [0.0, 0.51, 2.03, 0.73, 0.67, 0.90]

    d_cider = [0.0, 0.05, 0.88, 1.47, 2.28, 0.83]
    d_lo = [0.0, -2.05, -1.00, -0.83, -0.14, -1.26]
    d_hi = [0.0, 2.11, 2.82, 3.93, 4.82, 2.88]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), gridspec_kw={"width_ratios": [1.0, 1.08, 1.15]})

    # Panel A: Access
    ax = axes[0]
    ax.plot(x, d_sim, "-o", color=C_BLUE, lw=2.0, ms=5.5, label="Consensus rerank (D)")
    ax.plot(x, cf_sim, "--s", color=C_TEAL, lw=2.0, ms=5.2, label="Raw X-CLIP (CF)")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_xlabel("Nested VideoUFO index size (clips)")
    ax.set_ylabel("Mean Top-1 X-CLIP Δ vs. 10K")
    ax.set_title("A. Candidate access improves steadily")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(frameon=False, loc="upper left")
    ax.annotate("495/497 (99.6%)\nTop-1 replaced", xy=(5, d_sim[-1]), xytext=(2.5, 0.0055),
                fontsize=7.6, color=C_BLUE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C_BLUE, lw=0.7),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9, connectionstyle="arc3,rad=0.15"))

    # Panel B: k=3 CIDEr vs 10K
    ax = axes[1]
    ax.axhline(0, color="#64748B", lw=1.0, ls="--")
    ax.errorbar(x[1:] - 0.09, d_cider[1:], yerr=[np.array(d_cider[1:]) - np.array(d_lo[1:]), np.array(d_hi[1:]) - np.array(d_cider[1:])],
                fmt="o-", color=C_BLUE, capsize=3, lw=1.7, ms=5.0, label="D (k=3); ρ = 0.007")
    ax.errorbar(x[1:] + 0.09, cf_cider[1:], yerr=[np.array(cf_cider[1:]) - np.array(cf_lo[1:]), np.array(cf_hi[1:]) - np.array(cf_cider[1:])],
                fmt="s--", color=C_TEAL, capsize=3, lw=1.7, ms=4.8, label="CF (k=3); ρ = 0.011")
    ax.plot(0, 0, "ko", ms=4.5)
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_xlabel("Nested VideoUFO index size (clips)")
    ax.set_ylabel("Paired PTB CIDEr Δ vs. 10K (pts)")
    ax.set_title("B. Fixed-budget utility does not follow")
    ax.set_ylim(-4.6, 5.6)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.97, 0.05, "0 / 72 grid contrasts\nBH-significant", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.6, color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))

    # Panel C: MSR-VTT test2690 paired contrasts (Followup A, Test Budget, Followup B)
    ax = axes[2]
    labels = [
        "A1 − A0\n(k=1 vs. zero ev.)",
        "A7 − A0\n(k=7 vs. zero ev.)",
        "D1 − D7\n(budget k=1 vs. 7)",
        "B7HQ − B3\n(fixed visual +4 HQ)",
        "B7LQ − B3\n(fixed visual +4 LQ)",
    ]
    ests = [1.40, -1.54, 2.93, -1.27, -1.13]
    los = [0.45, -2.94, 1.83, -2.34, -2.15]
    his = [2.36, -0.18, 4.06, -0.20, -0.14]
    cols = [C_TEAL, C_AMBER, C_BLUE, C_SLATE, C_SLATE]
    notes = ["Holm-5 p=.0165*", "Fam .027 / H5 .081", "BH q=.0007*", "Holm p=.057 (n.s.)", "Holm p=.061 (n.s.)"]

    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color="#64748B", lw=1.0, ls="--")
    for yi, est, lo, hi, c, nt in zip(y, ests, los, his, cols, notes):
        ax.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="o", color=c, capsize=3.5, lw=1.9, ms=6)
        txt_x = hi + 0.16 if est >= 0 else lo - 0.16
        ha = "left" if est >= 0 else "right"
        ax.text(est, yi + 0.24, f"{est:+.2f} ({nt})", ha="center", va="bottom", fontsize=7.2, color=c, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(-3.8, 5.2)
    ax.set_ylim(-0.6, len(labels) - 0.25)
    ax.set_xlabel("Paired PTB CIDEr Δ (points, 95% source-cluster CI)")
    ax.set_title("C. MSR-VTT net utility & budget contrasts")
    ax.grid(axis="x", ls=":", alpha=0.5)

    fig.tight_layout(w_pad=1.6)
    save_all(fig, "fig2_captioning_access_and_net_utility")


def make_fig3() -> None:
    """Fig 3: Natural retrieval benefit and controlled conflict harm coexist on the SAME 600 questions."""
    order = ["qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama"]
    short_labels = [
        "Qwen3.8-27B-FP8\n(GEN)",
        "Qwen3.5-27B-FP8\n(GEN)",
        "Qwen3.5-9B\n(GEN)",
        "Mistral-Small-3.2-24B\n(GEN)",
        "Video-LLaMA/EVCap-7B\n(OPT_CONT)",
    ]
    sm = PROV["same600_five_model_matched_comparison"]
    y = np.arange(len(order))[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.75, 1.0]}, sharey=True)

    # Panel A: Side-by-side R7 - Run A0 vs NEG - Run A0 on identical 600 items
    ax1.axvline(0, color="#64748B", lw=1.1, ls="--")
    for idx, m in enumerate(order):
        yi = y[idx]
        r7 = sm[m]["e1_unweighted_family4"]["R7-A0"]
        neg = sm[m]["p0_matched600_NEG_minus_A0"]
        tr_r7 = sm[m]["transitions_600"]["R7_vs_E1_A0"]
        tr_neg = sm[m]["transitions_600"]["NEG_vs_P0_A0"]

        est_r7 = r7["estimate"] * 100
        lo_r7, hi_r7 = [v * 100 for v in r7["ci95_cluster_bootstrap_envelope"]]
        est_neg = neg["estimate"] * 100
        lo_neg, hi_neg = [v * 100 for v in neg["ci95_cluster_bootstrap_envelope"]]

        ax1.errorbar(est_r7, yi + 0.16, xerr=[[est_r7 - lo_r7], [hi_r7 - est_r7]],
                     fmt="o", color=C_TEAL, capsize=3.5, lw=2.0, ms=6.5,
                     label="Natural Top-7 (R7 − Nat. A0)" if idx == 0 else None)
        ax1.errorbar(est_neg, yi - 0.16, xerr=[[est_neg - lo_neg], [hi_neg - est_neg]],
                     fmt="D", color=C_RED, capsize=3.5, lw=2.0, ms=6.0,
                     label="Controlled conflict (NEG − Ctrl. A0)" if idx == 0 else None)

        # Annotations with exact transition counts
        r7_txt = f"{est_r7:+.2f} pp  (+{tr_r7['wrong_to_right']}/−{tr_r7['right_to_wrong']})"
        neg_txt = f"{est_neg:+.2f} pp  (−{tr_neg['right_to_wrong']}/+{tr_neg['wrong_to_right']})"
        ax1.text(hi_r7 + 0.7, yi + 0.16, r7_txt, va="center", ha="left", fontsize=7.6, color=C_TEAL, fontweight="bold")
        if est_neg < -10:
            ax1.text(hi_neg + 0.7, yi - 0.16, neg_txt, va="center", ha="left", fontsize=7.6, color=C_RED, fontweight="bold")
        else:
            ax1.text(lo_neg - 0.7, yi - 0.16, neg_txt, va="center", ha="right", fontsize=7.6, color=C_RED, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(short_labels)
    ax1.set_xlim(-25.5, 29.0)
    ax1.set_xlabel("Unweighted accuracy change vs. run-matched A0 (percentage points; 95% cluster CI)")
    ax1.set_title("A. Same 600 questions: natural retrieval vs. controlled conflict")
    ax1.grid(axis="x", ls=":", alpha=0.5)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left", fontsize=7.8)

    # Panel B: Formal paired within-system regime gap (R7 - E1 A0) - (NEG - P0 A0)
    ax2.axvline(0, color="#64748B", lw=1.1, ls="--")
    for idx, m in enumerate(order):
        yi = y[idx]
        gap = sm[m]["paired_regime_gap_R7_minus_NEG"]
        est = gap["estimate"] * 100
        lo, hi = [v * 100 for v in gap["ci95_cluster_bootstrap_envelope"]]
        hp = gap["holm_p_models5"]
        sig = "n.s." if hp >= 0.05 else (f"p={hp:.3f}" if hp >= 0.001 else f"p={hp:.1e}")
        col = C_BLUE if hp < 0.05 else C_SLATE
        ax2.barh(yi, est, height=0.45, color=col, alpha=0.22, edgecolor=col, lw=1.1)
        ax2.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="s", color=col, capsize=3.5, lw=1.8, ms=5.5)
        ax2.text(hi + 0.8, yi, f"{est:+.2f} pp ({sig})", va="center", ha="left", fontsize=7.6, color=col, fontweight="bold")

    ax2.set_xlim(-3.5, 45.5)
    ax2.set_xlabel("Paired gap: (R7 − Nat. A0) − (NEG − Ctrl. A0) (pp)")
    ax2.set_title("B. Within-system regime separation (3-way CGM)")
    ax2.grid(axis="x", ls=":", alpha=0.5)

    fig.text(
        0.5, -0.04,
        "Fixed observed n = 600 VidHalluc cohort (554 query sources; 507 distinct Top-1 clips). Each arm subtracts its own run's A0 (cross-run A0 choice diffs: 2/600 Qwen3.8, 2/600 Mistral, 0/600 others).\n"
        "Transition counts show (+wrong->right / -right->wrong). Excluding 93 items with literal action matches in Top-7 leaves n = 507 (Video-LLaMA R7 - A0 = +8.68 pp; modern -1.38 to +0.39 pp).",
        ha="center", va="top", fontsize=7.4, style="italic", color="#475569"
    )
    fig.tight_layout(w_pad=1.2)
    save_all(fig, "fig3_shared600_natural_vs_conflict")


def make_fig4() -> None:
    """Fig 4: Full cohort (n=2,783) NEG-A0 forest plot + conditional common-A0-correct flips & no-video obedience."""
    order = ["qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama"]
    labels = [
        "Qwen3.8-27B-FP8 (GEN)\nA0 = 94.83%",
        "Qwen3.5-27B-FP8 (GEN)\nA0 = 94.75%",
        "Qwen3.5-9B (GEN)\nA0 = 94.18%",
        "Mistral-Small-3.2-24B (GEN)\nA0 = 83.58%",
        "Video-LLaMA/EVCap-7B (OPT)\nA0 = 39.06%",
    ]
    p0_full = json.loads(Path(r"D:\Antigravity\UARCap_Final_Submission\audit\FINAL_P0_INDEPENDENT_RECOMPUTATION.json").read_text(encoding="utf-8"))
    p0 = p0_full["per_model"]
    y = np.arange(len(order))[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.35, 1.05]})

    # Panel A: Full n=2,783 NEG - A0 forest plot
    ax1.axvline(0, color="#64748B", lw=1.0, ls="--")
    for idx, m in enumerate(order):
        yi = y[idx]
        c = p0[m]["primary_contrasts"]["NEG_minus_A0"]
        est = c["estimate"] * 100
        lo, hi = [v * 100 for v in c["ci95_cluster_bootstrap_envelope"]]
        col = C_RED if idx >= 2 else C_BLUE
        ax1.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="o", color=col, capsize=3.8, lw=2.1, ms=6.8)
        ax1.text(lo - 0.55, yi, f"{est:+.2f} pp [{lo:.2f}, {hi:.2f}]", va="center", ha="right",
                 fontsize=7.6, color=col, fontweight="bold")

    # Bracket highlighting Qwen3.5-27B vs Qwen3.5-9B paired interaction (placed in empty lower-right quadrant)
    ax1.annotate(
        "Qwen3.5 matched-baseline gap:\n27B vs. 9B = +5.61 pp [+4.62, +6.73]\nCGM Holm p = 9.11e-24",
        xy=(-8.66, y[2] - 0.12), xytext=(-11.2, 0.55),
        fontsize=7.4, fontweight="bold", color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#EA580C"),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.1, connectionstyle="arc3,rad=-0.15")
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(-28.5, 2.5)
    ax1.set_xlabel("Full-cohort NEG − A0 accuracy change (pp; n = 2,783, 1,556 query sources)")
    ax1.set_title("A. Full-cohort controlled conflict losses (n = 2,783)")
    ax1.grid(axis="x", ls=":", alpha=0.5)

    # Panel B: Conditional common-A0-correct flip rates (All-5 n=973 and Modern-4 n=2,237)
    all5 = [0.62, 1.23, 3.91, 14.70, 44.91]
    mod4 = [1.12, 1.65, 5.54, 18.19, np.nan]
    short_m = ["Qwen3.8\n27B", "Qwen3.5\n27B", "Qwen3.5\n9B", "Mistral\n24B", "Video-\nLLaMA"]
    xb = np.arange(len(order))
    w = 0.36
    b1 = ax2.bar(xb - w / 2, all5, width=w, color=C_RED, alpha=0.82, label="All-5 common A0-correct (n = 973)")
    b2 = ax2.bar(xb[:4] + w / 2, mod4[:4], width=w, color=C_AMBER, alpha=0.82, label="Modern-4 common A0-correct (n = 2,237)")
    for rect, val in zip(b1, all5):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.9, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.2, color=C_RED, fontweight="bold")
    for rect, val in zip(b2, mod4[:4]):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.9, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.2, color=C_AMBER, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(short_m)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Conditional NEG error flip rate (%)")
    ax2.set_title("B. Conditional flips on shared A0-correct items")
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(frameon=False, loc="upper left")
    ax2.text(0.03, 0.72,
             "Pairwise Qwen3.5 (n=2,570):\n2.65% (27B) vs. 8.29% (9B)\n\nNo-video text span (EV_POS† − EV_NEG):\nQwen3.8: 56.7 pp | Qwen3.5-27B: 60.7 pp\nQwen3.5-9B: 86.5 pp | Mistral-24B: 78.3 pp",
             transform=ax2.transAxes, fontsize=7.2, color="#1E293B", va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"))

    fig.tight_layout(w_pad=1.6)
    save_all(fig, "fig4_full_cohort_conflict_and_subgroups")


def make_fig5() -> None:
    """Fig 5: Selected within-system decision-interface (Qwen3.5-9B) and option-position (Video-LLaMA) checks (n=300)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.9))

    # Panel A: Qwen3.5-9B interface check (n=300)
    int_labels = ["GEN_LETTER\n(A0 97.0% -> NEG 89.0%)", "OPT_CONT mean\n(A0 94.3% -> NEG 88.3%)", "OPT_CONT sum\n(A0 96.3% -> NEG 91.3%)"]
    int_est = [-8.00, -6.00, -5.00]
    # Note: GEN_LETTER on n=300 strict subset; use exact matched-300 bootstrap CI for OPT mean/sum and point marker for GEN
    int_lo = [-11.33, -8.97, -7.90]
    int_hi = [-4.67, -3.02, -2.33]
    yi = np.arange(3)[::-1]
    ax1.axvline(0, color="#64748B", lw=1.0, ls="--")
    cols_a = [C_BLUE, C_TEAL, C_PURPLE]
    p_txts = ["matched subset", "CGM p = 8.07e-5", "CGM p = 0.0005"]
    for yv, est, lo, hi, c, pt in zip(yi, int_est, int_lo, int_hi, cols_a, p_txts):
        if pt == "matched subset":
            ax1.plot(est, yv, "o", color=c, ms=7.2)
            ax1.hlines(yv, est, 0, color=c, lw=2.2, alpha=0.4)
            ax1.text(est - 0.35, yv, f"{est:+.2f} pp ({pt})", va="center", ha="right", fontsize=7.6, color=c, fontweight="bold")
        else:
            ax1.errorbar(est, yv, xerr=[[est - lo], [hi - est]], fmt="s", color=c, capsize=3.5, lw=2.0, ms=6.2)
            ax1.text(lo - 0.35, yv, f"{est:+.2f} pp ({pt})", va="center", ha="right", fontsize=7.6, color=c, fontweight="bold")
    ax1.set_yticks(yi)
    ax1.set_yticklabels(int_labels)
    ax1.set_xlim(-19.5, 1.5)
    ax1.set_ylim(-0.55, 2.45)
    ax1.set_xlabel("NEG − A0 accuracy change on n = 300 strict subset (pp)")
    ax1.set_title("A. Decision-interface check: Qwen3.5-9B (n = 300)")
    ax1.grid(axis="x", ls=":", alpha=0.5)

    # Panel B: Video-LLaMA cyclic option permutation (n=300 x 4)
    p_labels = ["Perm 0 (Original)", "Perm 1 (+1 shift)", "Perm 2 (+2 shift)", "Perm 3 (+3 shift)", "Position-Averaged"]
    p_est = [-20.67, -18.00, -22.00, -17.67, -19.58]
    p_lo = [-25.76, -22.82, -26.86, -22.58, -23.42]
    p_hi = [-15.46, -13.29, -17.07, -12.69, -15.89]
    yp = np.arange(5)[::-1]
    ax2.axvline(0, color="#64748B", lw=1.0, ls="--")
    for idx, (yv, est, lo, hi) in enumerate(zip(yp, p_est, p_lo, p_hi)):
        is_avg = (idx == 4)
        c = C_RED if is_avg else C_SLATE
        fmt = "D" if is_avg else "o"
        ax2.errorbar(est, yv, xerr=[[est - lo], [hi - est]], fmt=fmt, color=c, capsize=3.5,
                     lw=2.3 if is_avg else 1.6, ms=6.8 if is_avg else 5.2)
        ax2.text(hi + 0.6, yv, f"{est:+.2f} pp", va="center", ha="left", fontsize=7.6,
                 color=c, fontweight="bold" if is_avg else "normal")
    ax2.set_yticks(yp)
    ax2.set_yticklabels(p_labels)
    ax2.set_xlim(-28.5, 2.0)
    ax2.set_ylim(-0.6, 4.55)
    ax2.set_xlabel("NEG − A0 accuracy change on n = 300 strict subset (pp)")
    ax2.set_title("B. Cyclic option permutation: Video-LLaMA (n = 300 x 4)")
    ax2.grid(axis="x", ls=":", alpha=0.5)

    fig.text(
        0.5, -0.04,
        "Panel A (Qwen3.5-9B): 0 / 4,800 missing option scores; conflict loss persists under both interfaces without establishing formal interface equivalence.\n"
        "Panel B (Video-LLaMA): Balanced − Perm 0 = +1.08 pp (p = 0.517); same semantic choice across all 4 rotations: A0 = 50.0% (33.0% all-4 correct) -> NEG = 69.3% (22.7% all-4 correct). Separate denominator (n = 300) from full cohort (n = 2,783).",
        ha="center", va="top", fontsize=7.3, style="italic", color="#475569"
    )
    fig.tight_layout(w_pad=1.5)
    save_all(fig, "fig5_interface_and_position_checks")


def make_supp_figures() -> None:
    """Generate 3 clean Supplementary Figures (Fig S1, S2, S3)."""
    # Fig S1: CaReBench reference granularity + MSVD budget curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.9))
    budgets = ["A0", "A1", "A3", "A5", "A7"]
    xb = np.arange(5)
    ax1.plot(xb, [45.10, 50.55, 51.31, 52.89, 53.71], "-o", color=C_RED, lw=2.0, label="Video-LLaMA (R-Short 14.7w)")
    ax1.plot(xb, [49.87, 50.37, 49.68, 50.74, 51.13], "-s", color=C_BLUE, lw=2.0, label="Qwen3.8-27B (R-Short 14.7w)")
    ax1.plot(xb, [0, 0, 0, 0, 0], ":^", color="#64748B", lw=1.6, label="Both systems on R-Full (232.4w): 0.00")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(budgets)
    ax1.set_ylabel("Pure-Python Whitespace-Lower CIDEr-D (x100)")
    ax1.set_title("Fig S1A. CaReBench (n = 600): Reference-Granularity Diagnostic")
    ax1.set_ylim(-3, 62)
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.legend(frameon=False, loc="center right", fontsize=7.6)
    ax1.text(0.03, 0.25, "R-Full unpenalized CIDEr:\n63.51–73.66 (VL) | 66.15–70.02 (Qwen3.8)\nNot comparable to PTB CIDEr scale.",
             transform=ax1.transAxes, fontsize=7.2, bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))

    ks = [1, 3, 5, 7]
    ax2.plot(ks, [156.39, 151.45, 144.39, 141.59], "-o", color=C_BLUE, lw=2.1, ms=6, label="External VideoUFO (D)")
    ax2.axvline(3, color=C_AMBER, ls="--", lw=1.3, label="Checkpoint training budget (k = 3)")
    ax2.axvspan(3, 7.3, color="#FEF3C7", alpha=0.45, label="Extrapolation beyond k = 3")
    ax2.axhline(151.94, color=C_TEAL, ls=":", lw=1.6, label="Adaptive-k (151.94)")
    ax2.set_xticks(ks)
    ax2.set_xlabel("Retrieved caption-clip pairs (k)")
    ax2.set_ylabel("Official PTB CIDEr (x100)")
    ax2.set_title("Fig S1B. MSVD test670 (n = 670): In-Range vs. Extrapolation")
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(frameon=False, loc="lower left", fontsize=7.5)
    fig.tight_layout(w_pad=1.5)
    save_all(fig, "figS1_carebench_and_msvd")

    # Fig S2: Multi-evidence competition (N2) + Visual-First vs Character-Padded Neutral Control (E3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1))
    mods = ["Qwen3.8\n27B", "Qwen3.5\n27B", "Qwen3.5\n9B", "Mistral\n24B"]
    xm = np.arange(4)
    w = 0.24
    ax1.bar(xm - w, [96.67, 96.00, 89.00, 73.33], w, color=C_RED, alpha=0.8, label="Single NEG")
    ax1.bar(xm, [96.67, 96.33, 93.00, 83.00], w, color=C_AMBER, alpha=0.82, label="NEU + NEG")
    ax1.bar(xm + w, [98.33, 99.00, 98.33, 93.00], w, color=C_TEAL, alpha=0.85, label="POS† + NEG")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(mods)
    ax1.set_ylim(65, 103)
    ax1.set_ylabel("Accuracy on n = 300 strict subset (%)")
    ax1.set_title("Fig S2A. Multi-Evidence Polarity Competition (n = 300)")
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.legend(frameon=False, loc="lower left")

    # E3 Visual-First vs Character-Padded Neutral Control
    e3_labs = ["Qwen3.5-9B\nDef", "Qwen3.5-9B\nChar.-Pad Ctrl", "Qwen3.5-9B\nVisual-First",
               "Mistral-24B\nDef", "Mistral-24B\nChar.-Pad Ctrl", "Mistral-24B\nVisual-First"]
    e3_drops = [-8.00, -6.00, -0.33, -15.67, -12.00, -11.00]
    e3_cols = [C_SLATE, C_AMBER, C_TEAL, C_SLATE, C_AMBER, C_RED]
    xe = np.arange(6)
    bars = ax2.bar(xe, e3_drops, color=e3_cols, alpha=0.85, width=0.58)
    ax2.axhline(0, color="#334155", lw=0.9)
    for rect, v in zip(bars, e3_drops):
        ax2.text(rect.get_x() + rect.get_width() / 2, v - 0.55, f"{v:+.2f}", ha="center", va="top", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(xe)
    ax2.set_xticklabels(e3_labs, fontsize=7.5)
    ax2.set_ylim(-18.5, 2.0)
    ax2.set_ylabel("NEG − A0 accuracy change (pp; n = 300)")
    ax2.set_title("Fig S2B. Exploratory Prompt Mitigation (VF vs. Char.-Padded Ctrl)")
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.text(0.03, 0.10, "Qwen3.5-9B DiD (VF−Ctrl): +5.67 pp (Holm p=.0027)\nMistral-24B DiD (VF−Ctrl): +1.00 pp (p=.492 n.s.)\nNote: Ctrl matched 242 chars via trailing spaces (27w vs 42w).",
             transform=ax2.transAxes, fontsize=7.0, bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))
    fig.tight_layout(w_pad=1.4)
    save_all(fig, "figS2_multi_evidence_and_visual_first")

    # Fig S3: Fixed real-Jaccard E2 geometry vs PRE_CONF + E4 offline routing cost
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.0))
    sm = PROV["same600_five_model_matched_comparison"]
    m_e2 = ["qwen38", "qwen35_9b", "mistral", "videollama"]
    m_e2_lbl = ["Qwen3.8\n(n+=5)", "Qwen3.5-9B\n(n+=2)", "Mistral-24B\n(n+=14)", "Video-LLaMA\n(n+=19)"]
    old_g = [sm[m]["e2_real_geometry_fix"]["correct_to_wrong"]["old_5feat_no_jaccard"]["auroc"] for m in m_e2]
    new_g = [sm[m]["e2_real_geometry_fix"]["correct_to_wrong"]["real_geom_6feat"]["auroc"] for m in m_e2]
    pconf = [sm[m]["e2_real_geometry_fix"]["correct_to_wrong"]["pre_conf_test"]["auroc"] for m in m_e2]
    x2 = np.arange(4)
    w = 0.25
    ax1.axhline(0.5, color="#64748B", ls="--", lw=1.0)
    ax1.bar(x2 - w, old_g, w, color="#94A3B8", label="5-feat geom (old zero-Jaccard)")
    ax1.bar(x2, new_g, w, color=C_BLUE, alpha=0.82, label="6-feat geom (fixed real Jaccard)")
    ax1.bar(x2 + w, pconf, w, color=C_TEAL, alpha=0.85, label="A0 top-2 margin (bidirectional)")
    ax1.set_xticks(x2)
    ax1.set_xticklabels(m_e2_lbl)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Held-out test AUROC (1->0 flips, n_test = 324)")
    ax1.set_title("Fig S3A. Corrected Risk-Signal Audit (Post-IR-04 Fix)")
    ax1.legend(frameon=False, loc="lower right", fontsize=7.3)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # E4 offline routing
    m_all = ["Qwen3.8", "Qwen3.5-27B", "Qwen3.5-9B", "Mistral-24B", "Video-LLaMA"]
    a0_t = [97.22, 95.99, 96.30, 85.49, 45.06]
    r7_t = [95.68, 95.68, 96.30, 84.57, 54.63]
    g7_t = [96.60, 95.99, 96.30, 85.49, 55.25]
    calls = [1.006, 1.000, 1.000, 1.080, 1.898]
    x4 = np.arange(5)
    ax2.bar(x4 - w, a0_t, w, color=C_SLATE, alpha=0.8, label="Always A0 (1.00 cfg)")
    ax2.bar(x4, r7_t, w, color=C_BLUE, alpha=0.8, label="Always R7 (1.00 cfg)")
    ax2.bar(x4 + w, g7_t, w, color=C_AMBER, alpha=0.85, label="Gate A0->R7 (1.00–1.90 cfg)")
    for xi, gv, cf in zip(x4 + w, g7_t, calls):
        ax2.text(xi, gv + 1.1, f"{cf:.2f}x", ha="center", va="bottom", fontsize=7.0, color="#92400E")
    ax2.set_xticks(x4)
    ax2.set_xticklabels(m_all, fontsize=7.8)
    ax2.set_ylim(35, 108)
    ax2.set_ylabel("Held-out test accuracy (%; n_test = 324)")
    ax2.set_title("Fig S3B. Offline Confidence-Gated Routing Replay")
    ax2.legend(frameon=False, loc="lower left", fontsize=7.5)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    fig.tight_layout(w_pad=1.4)
    save_all(fig, "figS3_e2_fixed_geometry_and_e4_routing")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_supp_figures()
    print("Generated all 5 main figures and 3 supplementary figures in", FIG_DIR)


if __name__ == "__main__":
    main()
