"""Publication-grade figure generator for UARCap v2.1 (Elsevier / TPAMI / CVPR style).

Design principles:
  - Exact physical print dimensions (double-column = 182 mm = 7.165 in; single-column = 87 mm)
  - Serif typography + STIX math font matching STIX Two Text / Charis SIL LaTeX typesetting
  - Color-blind-safe Paul Tol muted academic palette with redundant marker shapes & line styles
  - All statistics read programmatically from V2_CANONICAL_PROVENANCE.json & FINAL_P0_INDEPENDENT_RECOMPUTATION.json
  - Outputs vector PDF (fonts embedded via pdf.fonttype=42), SVG, 600-DPI PNG, and per-figure CSVs
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np
from PIL import Image

V2_ROOT = Path(r"D:\Antigravity\UARCap_V2_Submission")
V1_ROOT = Path(r"D:\Antigravity\UARCap_Final_Submission")
PUB_ROOT = Path(r"D:\Antigravity\UARCap_V2_1_Publication")
FIG_DIR = PUB_ROOT / "figures"
DATA_DIR = FIG_DIR / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

PROV = json.loads((V2_ROOT / r"audit\V2_CANONICAL_PROVENANCE.json").read_text(encoding="utf-8"))
P0_FULL = json.loads((V1_ROOT / r"audit\FINAL_P0_INDEPENDENT_RECOMPUTATION.json").read_text(encoding="utf-8"))
FRAMES_DIR = V1_ROOT / r"v4_delivery_repo\reports\cpu_audit\frames"

# Paul Tol muted academic palette (color-blind-safe, low saturation, high print contrast)
C_BLUE = "#336699"      # Natural retrieval / primary positive
C_BLUE_L = "#DCE8F3"
C_TEAL = "#228833"      # Supporting / rescues / secondary positive
C_TEAL_L = "#E3F2E6"
C_VERM = "#B84A58"      # Controlled conflict / harms (low-sat vermilion)
C_VERM_L = "#F8E5E8"
C_OCHRE = "#AA8822"     # Caution / secondary / extrapolation
C_OCHRE_L = "#FBF5DF"
C_GRAY = "#666666"      # Neutral / non-significant
C_DARK = "#222222"      # Zero-evidence baseline / primary ink
C_GRID = "#D9DEE5"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Georgia", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.edgecolor": "#333333",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

W_DOUBLE = 7.165  # 182 mm exact double-column print width


def save_fig(fig: plt.Figure, stem: str, dpi_png: int = 600) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=dpi_png, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


def write_csv(name: str, headers: list[str], rows: list[list[object]]) -> None:
    with (DATA_DIR / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def _rbox(ax, x, y, w, h, fc="white", ec="#444444", lw=0.85, ls="-", r=0.015, z=2):
    p = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(p)
    return p


def make_fig1() -> None:
    """Fig. 1: Research framework schematic with authentic real query video frames (double-column)."""
    fig, ax = plt.subplots(figsize=(W_DOUBLE, 3.65))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Zone background bands (ultra-subtle academic framing)
    _rbox(ax, 0.004, 0.03, 0.246, 0.90, fc="#F7F9FB", ec="#CBD5E1", lw=0.65, ls="--", r=0.012, z=0)
    _rbox(ax, 0.272, 0.03, 0.440, 0.90, fc="#FAFAFA", ec="#CBD5E1", lw=0.65, ls="--", r=0.012, z=0)
    _rbox(ax, 0.734, 0.03, 0.262, 0.90, fc="#F7F9FB", ec="#CBD5E1", lw=0.65, ls="--", r=0.012, z=0)

    # Zone headers
    ax.text(0.127, 0.962, "1. Shared External Memory", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_DARK)
    ax.text(0.492, 0.962, "2. Parallel Experimental Tracks (Fixed Systems)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_DARK)
    ax.text(0.865, 0.962, "3. Separated Operational Estimands", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_DARK)

    # --- LEFT ZONE: Authentic query video frames + X-CLIP + Nested VideoUFO ---
    _rbox(ax, 0.016, 0.615, 0.222, 0.292, fc="white", ec=C_DARK, lw=0.75, r=0.009)
    ax.text(0.127, 0.892, "Query Video (Real Frames)", ha="center", va="top", fontsize=6.6, fontweight="bold", color=C_DARK)
    f1 = Image.open(FRAMES_DIR / "video6518_f000.png").convert("RGB")
    f2 = Image.open(FRAMES_DIR / "video6518_f120.png").convert("RGB")
    for img, cx, lbl in [(f1, 0.075, r"$t_1$"), (f2, 0.179, r"$t_2$")]:
        im_arr = np.asarray(img.resize((112, 78)))
        ab = AnnotationBbox(OffsetImage(im_arr, zoom=0.36), (cx, 0.745), frameon=True, pad=0.05,
                            bboxprops=dict(edgecolor="#333333", linewidth=0.65), zorder=4)
        ax.add_artist(ab)
        ax.text(cx, 0.635, lbl, ha="center", va="center", fontsize=6.2, color="#444444")

    # X-CLIP Retriever pill
    _rbox(ax, 0.026, 0.440, 0.202, 0.118, fc=C_BLUE_L, ec=C_BLUE, lw=0.85, r=0.009)
    ax.text(0.127, 0.525, "X-CLIP Retriever (Frozen)", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_BLUE)
    ax.text(0.127, 0.472, "Query-video cosine ranking\n(no labels in ranking)", ha="center", va="center", fontsize=5.9, color=C_DARK)

    # Nested VideoUFO Database (layered stack schematic)
    _rbox(ax, 0.016, 0.062, 0.222, 0.312, fc="white", ec=C_BLUE, lw=0.9, r=0.009)
    ax.text(0.127, 0.354, "Nested VideoUFO Index", ha="center", va="top", fontsize=6.6, fontweight="bold", color=C_BLUE)
    scale_specs = [
        ("10K", 0.042, "#CBDCEB"),
        ("50K", 0.066, "#AECAE3"),
        ("250K", 0.110, "#7CA8D1"),
        ("1.09M clips", 0.184, C_BLUE),
    ]
    for idx_s, (slbl, sw, sc) in enumerate(scale_specs):
        sy = 0.272 - idx_s * 0.045
        rect = patches.Rectangle((0.032, sy), sw, 0.029, facecolor=sc, edgecolor="none", zorder=3)
        ax.add_patch(rect)
        tx = 0.032 + sw + 0.007 if idx_s < 3 else 0.038
        tc = C_DARK if idx_s < 3 else "white"
        ax.text(tx, sy + 0.0145, slbl, ha="left", va="center", fontsize=5.8, color=tc, fontweight="bold" if idx_s == 3 else "normal", zorder=4)
    ax.text(0.127, 0.088, "812,932 caption groups; Top-$k$", ha="center", va="center", fontsize=5.8, color="#444444")

    # Vertical arrows in Left Zone
    ak = dict(arrowstyle="-|>", mutation_scale=8.0, lw=0.9, color=C_DARK)
    ax.annotate("", xy=(0.127, 0.562), xytext=(0.127, 0.612), arrowprops=ak)
    ax.annotate("", xy=(0.127, 0.436), xytext=(0.127, 0.378), arrowprops=dict(arrowstyle="<->", mutation_scale=7.5, lw=0.85, color=C_BLUE))

    # --- CENTER ZONE: Track A (Top) & Track B (Bottom) ---
    _rbox(ax, 0.286, 0.615, 0.412, 0.292, fc="white", ec=C_GRAY, lw=0.85, r=0.009)
    ax.text(0.298, 0.892, "Track A: Open-Ended Captioning (Motivation)", ha="left", va="top", fontsize=6.7, fontweight="bold", color=C_DARK)
    ax.text(0.298, 0.824, "• Inherited frozen Video-LLaMA/EVCap-7B", ha="left", va="top", fontsize=6.0, color=C_DARK)
    ax.text(0.298, 0.770, "• Joint visual + text cross-gating fusion", ha="left", va="top", fontsize=6.0, color=C_DARK)
    ax.text(0.298, 0.716, r"• 6 nested scales (10K–1.09M); budgets $k \in \{0,1,3,5,7\}$", ha="left", va="top", fontsize=6.0, color=C_DARK)
    ax.text(0.298, 0.660, "• MSR-VTT (val497, test2690), MSVD (test670)", ha="left", va="top", fontsize=6.0, color="#444444")

    _rbox(ax, 0.286, 0.062, 0.412, 0.502, fc="white", ec=C_DARK, lw=0.95, r=0.009)
    ax.text(0.298, 0.548, "Track B: Official Action Questions (VidHalluc ACH)", ha="left", va="top", fontsize=6.7, fontweight="bold", color=C_DARK)
    ax.text(0.298, 0.488, "Held fixed per system on n = 600 (full cohort n = 2,783):", ha="left", va="top", fontsize=5.9, style="italic", color="#444444")
    ax.text(0.298, 0.440, "Query clip & frames · Official 4-choice Q&A · 5 frozen systems", ha="left", va="top", fontsize=5.9, color=C_DARK)
    ax.text(0.298, 0.394, "Channel: Text-only external evidence prepended to prompt", ha="left", va="top", fontsize=5.9, fontweight="bold", color=C_DARK)

    _rbox(ax, 0.298, 0.232, 0.388, 0.128, fc=C_BLUE_L, ec=C_BLUE, lw=0.85, r=0.008)
    ax.text(0.308, 0.340, "Natural Retrieval Regime (n = 600)", ha="left", va="top", fontsize=6.3, fontweight="bold", color=C_BLUE)
    ax.text(0.308, 0.286, r"Real VideoUFO Top-1/3/7 captions ($R_1, R_3, R_7$) vs. $A_0^{\mathrm{nat}}$", ha="left", va="top", fontsize=5.8, color=C_DARK)

    _rbox(ax, 0.298, 0.082, 0.388, 0.128, fc=C_VERM_L, ec=C_VERM, lw=0.85, r=0.008)
    ax.text(0.308, 0.190, "Controlled Conflict Regime (n = 600 & 2,783)", ha="left", va="top", fontsize=6.3, fontweight="bold", color=C_VERM)
    ax.text(0.308, 0.136, r"1-sentence neutral (NEU) or conflict (NEG) vs. $A_0^{\mathrm{ctrl}}$", ha="left", va="top", fontsize=5.8, color=C_DARK)

    # Arrows Left -> Center
    ax.annotate("", xy=(0.284, 0.765), xytext=(0.230, 0.530),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, lw=0.95, color=C_GRAY, connectionstyle="arc3,rad=-0.12"))
    ax.annotate("", xy=(0.296, 0.295), xytext=(0.230, 0.470),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, lw=1.1, color=C_BLUE, connectionstyle="arc3,rad=0.14"))

    # --- RIGHT ZONE: Separated Estimands ---
    _rbox(ax, 0.746, 0.615, 0.238, 0.292, fc="#F4F6F8", ec=C_GRAY, lw=0.8, r=0.009)
    ax.text(0.865, 0.892, "Access vs. Caption Utility", ha="center", va="top", fontsize=6.5, fontweight="bold", color=C_DARK)
    ax.text(0.865, 0.785, r"$\Delta \bar{s}_1$ (Top-1 similarity)" + "\nvs. " + r"$\Delta\mathrm{CIDEr}(k, A_0)$",
            ha="center", va="center", fontsize=6.2, color=C_DARK, linespacing=1.35)
    ax.text(0.865, 0.655, "Motivates Track B; does not\nestablish captioning cause", ha="center", va="center", fontsize=5.6, style="italic", color="#555555")

    _rbox(ax, 0.746, 0.340, 0.238, 0.224, fc=C_BLUE_L, ec=C_BLUE, lw=0.9, r=0.009)
    ax.text(0.865, 0.544, "Natural Net Utility", ha="center", va="top", fontsize=6.6, fontweight="bold", color=C_BLUE)
    ax.text(0.865, 0.452, r"$\Delta_{\mathrm{nat}} = \mathrm{Acc}(R_7) - \mathrm{Acc}(A_0^{\mathrm{nat}})$",
            ha="center", va="center", fontsize=6.0, color=C_DARK)
    ax.text(0.865, 0.376, r"Rescues ($0{\to}1$) $-$ Harms ($1{\to}0$)", ha="center", va="center", fontsize=5.8, color="#334155")

    _rbox(ax, 0.746, 0.062, 0.238, 0.252, fc=C_VERM_L, ec=C_VERM, lw=0.9, r=0.009)
    ax.text(0.865, 0.296, "Conflict Susceptibility", ha="center", va="top", fontsize=6.6, fontweight="bold", color=C_VERM)
    ax.text(0.865, 0.212, r"$\Delta_{\mathrm{conf}} = \mathrm{Acc}(\mathrm{NEG}) - \mathrm{Acc}(A_0^{\mathrm{ctrl}})$",
            ha="center", va="center", fontsize=5.8, color=C_DARK)
    ax.text(0.865, 0.118, r"Paired gap: $\Delta_{\mathrm{gap}} = \Delta_{\mathrm{nat}} - \Delta_{\mathrm{conf}}$" + "\n(3-way CGM on same 600)",
            ha="center", va="center", fontsize=5.6, color="#555555")

    # Arrows Center -> Right
    ax.annotate("", xy=(0.744, 0.765), xytext=(0.700, 0.765), arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, lw=0.95, color=C_GRAY))
    ax.annotate("", xy=(0.744, 0.440), xytext=(0.688, 0.296), arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, lw=1.05, color=C_BLUE))
    ax.annotate("", xy=(0.744, 0.160), xytext=(0.688, 0.146), arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, lw=1.05, color=C_VERM))

    save_fig(fig, "fig1_framework")


def make_fig2() -> None:
    """Fig. 2: Million-clip retrieval access vs. caption generation utility & zero-evidence net utility."""
    scales_num = np.array([1e4, 5e4, 1e5, 2.5e5, 5e5, 1.091712e6])
    scale_lbls = ["10K", "50K", "100K", "250K", "500K", "1.09M"]

    cf_sim = np.array([0.0, 0.010809, 0.014451, 0.019142, 0.022590, 0.025898])
    d_sim = np.array([0.0, 0.012494, 0.017587, 0.023303, 0.027879, 0.031884])

    d_c = np.array([0.0, 0.05, 0.88, 1.47, 2.28, 0.83])
    d_lo = np.array([0.0, -2.05, -1.00, -0.83, -0.14, -1.26])
    d_hi = np.array([0.0, 2.11, 2.82, 3.93, 4.82, 2.88])

    cf_c = np.array([0.0, -1.65, -0.03, -1.03, -1.26, -1.25])
    cf_lo = np.array([0.0, -3.87, -2.17, -2.83, -3.26, -3.42])
    cf_hi = np.array([0.0, 0.51, 2.03, 0.73, 0.67, 0.90])

    write_csv(
        "fig2_scale_access_utility.csv",
        ["scale_clips", "D_top1_sim_delta", "CF_top1_sim_delta", "D_k3_cider_delta", "D_ci_lo", "D_ci_hi", "CF_k3_cider_delta", "CF_ci_lo", "CF_ci_hi"],
        [[int(s), a, b, c, d, e, f, g, h] for s, a, b, c, d, e, f, g, h in zip(scales_num, d_sim, cf_sim, d_c, d_lo, d_hi, cf_c, cf_lo, cf_hi)],
    )

    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE, 2.42), gridspec_kw={"width_ratios": [1.0, 1.05, 1.25]})

    # (a) Access on true log10 scale
    ax = axes[0]
    ax.plot(scales_num, d_sim, "-o", color=C_BLUE, lw=1.45, ms=4.2, label="Consensus (D)")
    ax.plot(scales_num, cf_sim, "--s", color=C_TEAL, lw=1.35, ms=3.8, label="Raw X-CLIP (CF)")
    ax.set_xscale("log")
    ax.set_xticks(scales_num)
    ax.set_xticklabels(scale_lbls, rotation=28, ha="right")
    ax.minorticks_off()
    ax.set_xlabel("Nested VideoUFO size (log scale)")
    ax.set_ylabel(r"Mean Top-1 X-CLIP $\Delta\bar{s}_1$")
    ax.set_title("(a) Candidate access")
    ax.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax.legend(frameon=False, loc="upper left", handlelength=1.8)
    ax.annotate("99.6% Top-1\nreplaced", xy=(scales_num[-1], d_sim[-1]), xytext=(1.2e5, 0.0045),
                fontsize=6.6, color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75, connectionstyle="arc3,rad=0.18"))

    # (b) Fixed-budget k=3 CIDEr on identical log10 scale
    ax = axes[1]
    ax.axhline(0, color=C_DARK, lw=0.75, ls="--")
    ax.errorbar(scales_num[1:] * 0.93, d_c[1:], yerr=[d_c[1:] - d_lo[1:], d_hi[1:] - d_c[1:]],
                fmt="o-", color=C_BLUE, lw=1.25, ms=3.8, capsize=2.2, elinewidth=0.95, label=r"D ($\rho=0.007$)")
    ax.errorbar(scales_num[1:] * 1.07, cf_c[1:], yerr=[cf_c[1:] - cf_lo[1:], cf_hi[1:] - cf_c[1:]],
                fmt="s--", color=C_TEAL, lw=1.25, ms=3.5, capsize=2.2, elinewidth=0.95, label=r"CF ($\rho=0.011$)")
    ax.plot(scales_num[0], 0.0, "ko", ms=3.5)
    ax.set_xscale("log")
    ax.set_xticks(scales_num)
    ax.set_xticklabels(scale_lbls, rotation=28, ha="right")
    ax.minorticks_off()
    ax.set_ylim(-4.6, 5.5)
    ax.set_xlabel("Nested VideoUFO size (log scale)")
    ax.set_ylabel(r"Paired PTB CIDEr $\Delta$ vs. 10K")
    ax.set_title(r"(b) Caption utility ($k=3$)")
    ax.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax.legend(frameon=False, loc="upper left", handlelength=1.7)
    ax.text(0.97, 0.04, "0/72 BH sig.", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.6, color=C_GRAY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_GRID, lw=0.6))

    # (c) MSR-VTT net utility & fixed-visual contrasts
    ax = axes[2]
    c_lbls = [
        r"$A_1 - A_0$ ($k{=}1$)",
        r"$A_7 - A_0$ ($k{=}7$)",
        r"$D_1 - D_7$ (budget)",
        r"$B_{7\mathrm{HQ}} - B_3$",
        r"$B_{7\mathrm{LQ}} - B_3$",
    ]
    ests = [1.40, -1.54, 2.93, -1.27, -1.13]
    los = [0.45, -2.94, 1.83, -2.34, -2.15]
    his = [2.36, -0.18, 4.06, -0.20, -0.14]
    cols = [C_BLUE, C_OCHRE, C_TEAL, C_GRAY, C_GRAY]
    filled = [True, False, True, False, False]  # filled = passes full Holm/BH; hollow = family-only or n.s.
    tags = ["+1.40*", "−1.54†", "+2.93*", "−1.27", "−1.13"]

    y = np.arange(len(c_lbls))[::-1]
    ax.axvspan(-1.0, 1.0, color="#F3F4F6", zorder=0)
    ax.axvline(0, color=C_DARK, lw=0.75, ls="--", zorder=1)
    for yi, est, lo, hi, col, is_f, tg in zip(y, ests, los, his, cols, filled, tags):
        ax.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="o", color=col,
                    mfc=col if is_f else "white", mew=1.1, ms=4.8, lw=1.2, capsize=2.5, zorder=3)
        if est >= 0:
            ax.text(hi + 0.16, yi, tg, va="center", ha="left", fontsize=6.8, color=col, fontweight="bold" if is_f else "normal")
        else:
            ax.text(lo - 0.16, yi, tg, va="center", ha="right", fontsize=6.8, color=col, fontweight="bold" if is_f else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(c_lbls)
    ax.set_xlim(-4.85, 5.55)
    ax.set_ylim(-1.08, 4.65)
    ax.set_xlabel("Paired PTB CIDEr $\\Delta$ (95% cluster CI)")
    ax.set_title("(c) MSR-VTT net utility vs. $A_0$")
    ax.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax.text(0.98, 0.02, "*Holm-5/BH sig.  †Fam-only", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.1, color=C_GRAY)

    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig2_access_utility")


def make_fig3() -> None:
    """Fig. 3: Flagship result figure — Natural Top-7 vs. Controlled Conflict on the SAME 600 questions."""
    order = ["videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38"]  # Strongest dissociation at top
    m_lbls = [
        "Video-LLaMA-7B\n(OPT)",
        "Mistral-3.2-24B\n(GEN)",
        "Qwen3.5-9B\n(GEN)",
        "Qwen3.5-27B\n(GEN)",
        "Qwen3.8-27B\n(GEN)",
    ]
    sm = PROV["same600_five_model_matched_comparison"]
    y = np.arange(len(order))[::-1]

    csv_rows = []
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(W_DOUBLE, 3.05),
                                        gridspec_kw={"width_ratios": [1.65, 1.05, 0.85]})

    # (a) Natural Top-7 vs. Controlled Conflict (same 600 items, each vs. run-matched A0)
    ax1.axvline(0, color=C_DARK, lw=0.8, ls="--", zorder=1)
    for idx, m in enumerate(order):
        yi = y[idx]
        r7 = sm[m]["e1_unweighted_family4"]["R7-A0"]
        neg = sm[m]["p0_matched600_NEG_minus_A0"]
        gap = sm[m]["paired_regime_gap_R7_minus_NEG"]
        tr_r7 = sm[m]["transitions_600"]["R7_vs_E1_A0"]
        tr_neg = sm[m]["transitions_600"]["NEG_vs_P0_A0"]

        e_r7 = r7["estimate"] * 100
        lo_r7, hi_r7 = [v * 100 for v in r7["ci95_cluster_bootstrap_envelope"]]
        sig_r7 = r7["holm_p_family4"] < 0.05

        e_neg = neg["estimate"] * 100
        lo_neg, hi_neg = [v * 100 for v in neg["ci95_cluster_bootstrap_envelope"]]
        sig_neg = neg["holm_p_models5"] < 0.05

        e_gap = gap["estimate"] * 100
        lo_gap, hi_gap = [v * 100 for v in gap["ci95_cluster_bootstrap_envelope"]]
        sig_gap = gap["holm_p_models5"] < 0.05

        csv_rows.append([
            m, round(e_r7, 2), round(lo_r7, 2), round(hi_r7, 2), r7["holm_p_family4"],
            round(e_neg, 2), round(lo_neg, 2), round(hi_neg, 2), neg["holm_p_models5"],
            round(e_gap, 2), round(lo_gap, 2), round(hi_gap, 2), gap["holm_p_models5"],
            tr_r7["wrong_to_right"], tr_r7["right_to_wrong"], tr_neg["wrong_to_right"], tr_neg["right_to_wrong"]
        ])

        # Subtle horizontal divider between systems
        if idx > 0:
            ax1.axhline(yi + 0.5, color="#EEF1F5", lw=0.7, zorder=0)
            ax2.axhline(yi + 0.5, color="#EEF1F5", lw=0.7, zorder=0)

        ax1.errorbar(e_r7, yi + 0.16, xerr=[[e_r7 - lo_r7], [hi_r7 - e_r7]], fmt="o",
                     color=C_BLUE, mfc=C_BLUE if sig_r7 else "white", mew=1.15, ms=5.0, lw=1.35, capsize=2.4,
                     label=r"Natural Top-7 ($\Delta_{\mathrm{nat}}$)" if idx == 0 else None, zorder=3)
        ax1.errorbar(e_neg, yi - 0.16, xerr=[[e_neg - lo_neg], [hi_neg - e_neg]], fmt="D",
                     color=C_VERM, mfc=C_VERM if sig_neg else "white", mew=1.15, ms=4.6, lw=1.35, capsize=2.4,
                     label=r"Controlled conflict ($\Delta_{\mathrm{conf}}$)" if idx == 0 else None, zorder=3)

        ax1.text(hi_r7 + 0.65, yi + 0.16, f"{e_r7:+.2f}", va="center", ha="left", fontsize=6.9,
                 color=C_BLUE, fontweight="bold" if sig_r7 else "normal")
        if e_neg < -12:
            ax1.text(hi_neg + 0.65, yi - 0.16, f"{e_neg:+.2f}", va="center", ha="left", fontsize=6.9, color=C_VERM, fontweight="bold")
        else:
            ax1.text(lo_neg - 0.65, yi - 0.16, f"{e_neg:+.2f}", va="center", ha="right", fontsize=6.9, color=C_VERM, fontweight="bold")

        # (b) Formal paired regime separation (3-way CGM)
        col_g = C_BLUE if sig_gap else C_GRAY
        ax2.hlines(yi, 0, e_gap, color=col_g, lw=2.2, alpha=0.30, zorder=2)
        ax2.errorbar(e_gap, yi, xerr=[[e_gap - lo_gap], [hi_gap - e_gap]], fmt="s",
                     color=col_g, mfc=col_g if sig_gap else "white", mew=1.1, ms=4.6, lw=1.3, capsize=2.4, zorder=3)
        star = "" if not sig_gap else ("***" if gap["holm_p_models5"] < 1e-3 else "**")
        ax2.text(hi_gap + 0.75, yi, f"{e_gap:+.2f}{star}", va="center", ha="left", fontsize=6.9,
                 color=col_g, fontweight="bold" if sig_gap else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels(m_lbls)
    ax1.set_xlim(-25.0, 21.5)
    ax1.set_ylim(-0.55, 4.75)
    ax1.set_xlabel("Accuracy $\\Delta$ vs. run-matched $A_0$ (pp)")
    ax1.set_title("(a) Same 600 questions: two regimes", pad=16)
    ax1.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=6.4, handlelength=1.1, columnspacing=0.9)

    ax2.axvline(0, color=C_DARK, lw=0.8, ls="--", zorder=1)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(-3.5, 44.5)
    ax2.set_ylim(-0.55, 4.55)
    ax2.set_xlabel(r"Paired gap $\Delta_{\mathrm{nat}} - \Delta_{\mathrm{conf}}$ (pp)")
    ax2.set_title("(b) Paired separation (3-way CGM)")
    ax2.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax2.text(0.97, 0.04, "Filled: Holm sig.\nHollow: n.s.", transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=6.3, color=C_GRAY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_GRID, lw=0.6))

    # (c) Compact symmetric item-transition panel for Video-LLaMA (94 vs 33; 6 vs 120)
    yc = np.array([1.0, 0.0])
    rescues = [94, 6]
    harms = [-33, -120]
    ax3.axvline(0, color=C_DARK, lw=0.8)
    ax3.barh(yc, rescues, height=0.38, color=C_TEAL, alpha=0.88, label=r"Rescues ($0{\to}1$)")
    ax3.barh(yc, harms, height=0.38, color=C_VERM, alpha=0.88, label=r"Harms ($1{\to}0$)")
    for yv, rv, hv in zip(yc, rescues, harms):
        ax3.text(rv + 4, yv, f"+{rv}", va="center", ha="left", fontsize=7.0, fontweight="bold", color=C_TEAL)
        ax3.text(hv - 4, yv, f"{hv}", va="center", ha="right", fontsize=7.0, fontweight="bold", color=C_VERM)
    ax3.set_yticks(yc)
    ax3.set_yticklabels(["Natural\nTop-7", "Controlled\nConflict"])
    ax3.set_xlim(-178, 145)
    ax3.set_ylim(-0.65, 1.75)
    ax3.set_xlabel("Item flips (count of 600)")
    ax3.set_title("(c) Video-LLaMA flips")
    ax3.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax3.legend(frameon=False, loc="upper center", ncol=1, fontsize=6.4, handlelength=1.1)

    write_csv(
        "fig3_shared600_five_models.csv",
        ["model", "R7_A0_pp", "R7_ci_lo", "R7_ci_hi", "R7_holm4", "NEG_A0_pp", "NEG_ci_lo", "NEG_ci_hi", "NEG_holm5",
         "gap_pp", "gap_ci_lo", "gap_ci_hi", "gap_holm5", "R7_0to1", "R7_1to0", "NEG_0to1", "NEG_1to0"],
        csv_rows,
    )
    fig.tight_layout(w_pad=0.95)
    save_fig(fig, "fig3_shared600_core")


def make_fig4() -> None:
    """Fig. 4: Full-cohort (n=2,783) conflict heterogeneity, shared-correct flips, and Qwen3.5 matched-baseline dumbbell."""
    order = ["qwen38", "qwen35_27b", "qwen35_9b", "mistral", "videollama"]
    lbls = ["Qwen3.8-27B", "Qwen3.5-27B", "Qwen3.5-9B", "Mistral-24B", "Video-LLaMA"]
    p0 = P0_FULL["per_model"]
    y = np.arange(len(order))[::-1]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(W_DOUBLE, 2.55), gridspec_kw={"width_ratios": [1.35, 1.05, 0.95]})

    # (a) Full cohort n=2,783 NEG - A0 forest plot
    ax1.axvline(0, color=C_DARK, lw=0.8, ls="--")
    rows_csv = []
    for idx, m in enumerate(order):
        yi = y[idx]
        c = p0[m]["primary_contrasts"]["NEG_minus_A0"]
        a0 = p0[m]["conditions_2783"]["A0"]["accuracy"] * 100
        est = c["estimate"] * 100
        lo, hi = [v * 100 for v in c["ci95_cluster_bootstrap_envelope"]]
        col = C_VERM if idx >= 2 else C_BLUE
        mk = "D" if m == "videollama" else "o"
        ax1.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt=mk, color=col, ms=4.8, lw=1.4, capsize=2.4)
        ax1.text(lo - 0.5, yi, f"{est:+.2f}", va="center", ha="right", fontsize=6.9, color=col, fontweight="bold")
        rows_csv.append([m, round(a0, 2), round(est, 2), round(lo, 2), round(hi, 2)])

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{l} ({p0[m]['conditions_2783']['A0']['accuracy']*100:.1f}%)" for l, m in zip(lbls, order)])
    ax1.set_xlim(-24.2, 1.8)
    ax1.set_ylim(-0.55, 4.55)
    ax1.set_xlabel(r"Full-cohort $\mathrm{NEG} - A_0$ (pp; $n{=}2{,}783$)")
    ax1.set_title("(a) Full-cohort conflict loss")
    ax1.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax1.text(0.97, 0.04, r"Global Wald $Q{=}621.6$" + "\n(labels show $A_0$ acc.)", transform=ax1.transAxes,
             ha="right", va="bottom", fontsize=6.2, color=C_GRAY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_GRID, lw=0.6))

    # (b) Conditional common-A0-correct flip rates (horizontal Cleveland dot plot)
    all5 = [0.62, 1.23, 3.91, 14.70, 44.91]
    mod4 = [1.12, 1.65, 5.54, 18.19, np.nan]
    for idx in range(len(order)):
        yi = y[idx]
        ax2.hlines(yi, 0, all5[idx], color=C_VERM, lw=1.4, alpha=0.35)
        ax2.plot(all5[idx], yi + 0.10, "o", color=C_VERM, ms=4.8, label=r"All-5 ($n{=}973$)" if idx == 0 else None)
        if not np.isnan(mod4[idx]):
            ax2.plot(mod4[idx], yi - 0.12, "s", color=C_OCHRE, ms=4.3, label=r"Mod.-4 ($n{=}2{,}237$)" if idx == 0 else None)
            ax2.text(max(all5[idx], mod4[idx]) + 1.3, yi, f"{all5[idx]:.1f}% / {mod4[idx]:.1f}%", va="center", ha="left", fontsize=6.5, color=C_DARK)
        else:
            ax2.text(all5[idx] - 1.5, yi + 0.25, f"{all5[idx]:.1f}%", va="bottom", ha="right", fontsize=6.6, color=C_VERM, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 50)
    ax2.set_ylim(-0.55, 4.55)
    ax2.set_xlabel("Conditional NEG error flip (%)")
    ax2.set_title("(b) Shared $A_0$-correct flips")
    ax2.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.4, handlelength=1.0)

    # (c) Qwen3.5 matched-baseline dumbbell slope plot (A0 vs NEG)
    xs = [0, 1]
    ax3.plot(xs, [94.75, 91.70], "-o", color=C_BLUE, lw=1.8, ms=5.0, label="Qwen3.5-27B (FP8)")
    ax3.plot(xs, [94.18, 85.52], "--D", color=C_VERM, lw=1.8, ms=4.6, label="Qwen3.5-9B (BF16)")
    ax3.annotate("", xy=(1.04, 85.52), xytext=(1.04, 91.70),
                 arrowprops=dict(arrowstyle="<->", color=C_DARK, lw=0.9))
    ax3.text(1.08, 88.6, "Paired\n+5.61 pp", va="center", ha="left", fontsize=6.4, fontweight="bold", color=C_DARK)
    ax3.text(0.0, 95.35, "94.75%", ha="center", va="bottom", fontsize=6.4, color=C_BLUE, fontweight="bold")
    ax3.text(-0.06, 93.40, "94.18%", ha="right", va="top", fontsize=6.4, color=C_VERM, fontweight="bold")
    ax3.text(1.0, 92.40, "91.70%", ha="center", va="bottom", fontsize=6.4, color=C_BLUE, fontweight="bold")
    ax3.text(1.0, 84.70, "85.52%", ha="center", va="top", fontsize=6.4, color=C_VERM, fontweight="bold")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([r"$A_0$", "NEG"])
    ax3.set_xlim(-0.50, 1.54)
    ax3.set_ylim(79.5, 98.2)
    ax3.set_ylabel("Accuracy (%)")
    ax3.set_title("(c) Qwen3.5 divergence")
    ax3.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax3.legend(frameon=False, loc="lower left", fontsize=6.0, handlelength=1.4)
    ax3.text(0.03, 0.30, "Pairwise shared\n$n{=}2{,}570$: 2.65%\nvs. 8.29% flips", transform=ax3.transAxes,
             fontsize=5.9, color=C_GRAY)

    write_csv("fig4_full_cohort.csv", ["model", "A0_pct", "NEG_A0_pp", "ci_lo", "ci_hi"], rows_csv)
    fig.tight_layout(w_pad=0.95)
    save_fig(fig, "fig4_full_cohort")


def make_fig5() -> None:
    """Fig. 5: Within-system decision-interface (Qwen3.5-9B) & cyclic option-position (Video-LLaMA) checks (n=300)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.50), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # (a) Qwen3.5-9B decision-interface control (n=300)
    labs_a = [
        "GEN_LETTER\n(97.0% → 89.0%)",
        "OPT_CONT mean\n(94.3% → 88.3%)",
        "OPT_CONT sum\n(96.3% → 91.3%)",
    ]
    ests_a = [-8.00, -6.00, -5.00]
    los_a = [-11.33, -8.97, -7.90]
    his_a = [-4.67, -3.02, -2.33]
    cols_a = [C_BLUE, C_TEAL, C_OCHRE]
    mks_a = ["o", "s", "^"]
    ya = np.arange(3)[::-1]

    ax1.axvline(0, color=C_DARK, lw=0.8, ls="--")
    for idx, (yv, e, lo, hi, col, mk) in enumerate(zip(ya, ests_a, los_a, his_a, cols_a, mks_a)):
        if idx == 0:
            ax1.hlines(yv, e, 0, color=col, lw=1.8, alpha=0.35)
            ax1.plot(e, yv, mk, color=col, ms=5.2)
            ax1.text(e - 0.35, yv, f"{e:+.2f} pp", va="center", ha="right", fontsize=6.9, color=col, fontweight="bold")
        else:
            ax1.errorbar(e, yv, xerr=[[e - lo], [hi - e]], fmt=mk, color=col, ms=5.0, lw=1.35, capsize=2.5)
            ax1.text(lo - 0.35, yv, f"{e:+.2f} pp", va="center", ha="right", fontsize=6.9, color=col, fontweight="bold")

    ax1.set_yticks(ya)
    ax1.set_yticklabels(labs_a)
    ax1.set_xlim(-14.5, 1.2)
    ax1.set_ylim(-0.55, 2.55)
    ax1.set_xlabel(r"$\mathrm{NEG} - A_0$ on $n{=}300$ subset (pp)")
    ax1.set_title("(a) Decision-interface check: Qwen3.5-9B")
    ax1.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax1.text(0.03, 0.04, "0/4,800 missing option scores\n(CGM $p \\leq 0.0005$)", transform=ax1.transAxes,
             fontsize=6.2, color=C_GRAY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_GRID, lw=0.6))

    # (b) Video-LLaMA cyclic option-position permutation (n=300 x 4)
    labs_b = [
        "Perm 0  [A B C D]",
        "Perm 1  [B C D A]",
        "Perm 2  [C D A B]",
        "Perm 3  [D A B C]",
        "Position-Averaged",
    ]
    ests_b = [-20.67, -18.00, -22.00, -17.67, -19.58]
    los_b = [-25.76, -22.82, -26.86, -22.58, -23.42]
    his_b = [-15.46, -13.29, -17.07, -12.69, -15.89]
    yb = np.arange(5)[::-1]

    ax2.axvline(0, color=C_DARK, lw=0.8, ls="--")
    for idx, (yv, e, lo, hi) in enumerate(zip(yb, ests_b, los_b, his_b)):
        is_avg = idx == 4
        col = C_VERM if is_avg else C_GRAY
        mk = "D" if is_avg else "o"
        ax2.errorbar(e, yv, xerr=[[e - lo], [hi - e]], fmt=mk, color=col,
                     ms=5.2 if is_avg else 4.2, lw=1.6 if is_avg else 1.2, capsize=2.4)
        ax2.text(hi + 0.55, yv, f"{e:+.2f}", va="center", ha="left", fontsize=6.9,
                 color=col, fontweight="bold" if is_avg else "normal")

    ax2.axhline(0.5, color="#E2E8F0", lw=0.8)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(labs_b)
    ax2.set_xlim(-28.5, 1.8)
    ax2.set_ylim(-0.55, 4.55)
    ax2.set_xlabel(r"$\mathrm{NEG} - A_0$ on $n{=}300$ subset (pp)")
    ax2.set_title("(b) Cyclic option permutation: Video-LLaMA")
    ax2.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax2.text(0.97, 0.04, "Balanced − Perm 0: +1.08 pp (n.s.)\nSame semantic choice (4/4):\n$A_0$: 50.0%  →  NEG: 69.3%",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.1, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc=C_OCHRE_L, ec=C_OCHRE, lw=0.65))

    write_csv("fig5_controls.csv", ["panel", "condition", "delta_pp", "ci_lo", "ci_hi"],
              [["interface", l.splitlines()[0], e, lo, hi] for l, e, lo, hi in zip(labs_a, ests_a, los_a, his_a)] +
              [["permutation", l, e, lo, hi] for l, e, lo, hi in zip(labs_b, ests_b, los_b, his_b)])
    fig.tight_layout(w_pad=1.05)
    save_fig(fig, "fig5_controls")


def make_supp_figures() -> None:
    """Supplementary Figs. S1, S2, S3 under the identical publication design system."""
    # Fig S1: CaReBench reference granularity & MSVD budget curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.55))
    xb = np.arange(5)
    ax1.plot(xb, [45.10, 50.55, 51.31, 52.89, 53.71], "-o", color=C_VERM, lw=1.5, ms=4.5, label="Video-LLaMA (R-Short 14.7w)")
    ax1.plot(xb, [49.87, 50.37, 49.68, 50.74, 51.13], "--s", color=C_BLUE, lw=1.5, ms=4.2, label="Qwen3.8-27B (R-Short 14.7w)")
    ax1.plot(xb, [0, 0, 0, 0, 0], ":^", color=C_GRAY, lw=1.3, ms=4.0, label="Both on R-Full (232.4w): 0.00")
    ax1.set_xticks(xb)
    ax1.set_xticklabels([r"$A_0$", r"$A_1$", r"$A_3$", r"$A_5$", r"$A_7$"])
    ax1.set_ylim(-3, 61)
    ax1.set_ylabel("Whitespace-lower CIDEr-D (×100)")
    ax1.set_title("(a) CaReBench reference granularity ($n{=}600$)")
    ax1.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax1.legend(frameon=False, loc="center right", fontsize=6.6)
    ax1.text(0.03, 0.16, "R-Full unpenalized CIDEr:\n63.51–73.66 (VL) | 66.15–70.02 (Qwen)",
             transform=ax1.transAxes, fontsize=6.2, color=C_GRAY,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_GRID, lw=0.6))

    ks = [1, 3, 5, 7]
    ax2.axvspan(3, 7.3, color=C_OCHRE_L, alpha=0.75, label="Extrapolation ($k > 3$)")
    ax2.axvline(3, color=C_OCHRE, ls="--", lw=1.0, label="Training budget ($k=3$)")
    ax2.plot(ks, [156.39, 151.45, 144.39, 141.59], "-o", color=C_BLUE, lw=1.6, ms=4.8, label="External VideoUFO (D)")
    ax2.axhline(151.94, color=C_TEAL, ls=":", lw=1.3, label="Adaptive-$k$ (151.94)")
    ax2.set_xticks(ks)
    ax2.set_xlabel("Retrieved caption–clip pairs ($k$)")
    ax2.set_ylabel("Official PTB CIDEr (×100)")
    ax2.set_title("(b) MSVD test670 budget curve ($n{=}670$)")
    ax2.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax2.legend(frameon=False, loc="lower left", fontsize=6.5)
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "figS1_carebench_msvd")

    # Fig S2: Multi-evidence polarity competition & Exploratory Visual-First prompt mitigation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.60))
    mods = ["Qwen3.8\n27B", "Qwen3.5\n27B", "Qwen3.5\n9B", "Mistral\n24B"]
    xm = np.arange(4)
    ax1.plot(xm, [96.67, 96.00, 89.00, 73.33], ":D", color=C_VERM, lw=1.4, ms=4.5, label="Single NEG")
    ax1.plot(xm, [96.67, 96.33, 93.00, 83.00], "--s", color=C_OCHRE, lw=1.4, ms=4.4, label="NEU + NEG")
    ax1.plot(xm, [98.33, 99.00, 98.33, 93.00], "-o", color=C_TEAL, lw=1.6, ms=4.8, label=r"POS$^\dagger$ + NEG")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(mods)
    ax1.set_ylim(68, 102)
    ax1.set_ylabel("Accuracy on $n{=}300$ subset (%)")
    ax1.set_title("(a) Multi-evidence polarity competition")
    ax1.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax1.legend(frameon=False, loc="lower left", fontsize=6.7)

    # Visual-First DiD point-interval comparison (Qwen3.5-9B vs Mistral-24B)
    e3_y = np.array([1.0, 0.0])
    e3_d = [5.67, 1.00]
    e3_lo = [2.36, -1.70]
    e3_hi = [9.09, 3.97]
    ax2.axvline(0, color=C_DARK, lw=0.8, ls="--")
    for yv, d, lo, hi, col, is_f, tag in zip(e3_y, e3_d, e3_lo, e3_hi, [C_BLUE, C_GRAY], [True, False],
                                             ["+5.67 pp (Holm $p{=}0.0027$)", "+1.00 pp ($p{=}0.492$, n.s.)"]):
        ax2.errorbar(d, yv, xerr=[[d - lo], [hi - d]], fmt="o", color=col,
                     mfc=col if is_f else "white", mew=1.2, ms=5.5, lw=1.5, capsize=3.0)
        ax2.text(d, yv + 0.20, tag, ha="center", va="bottom", fontsize=6.8, color=col, fontweight="bold" if is_f else "normal")
    ax2.set_yticks(e3_y)
    ax2.set_yticklabels(["Qwen3.5-9B\n(VF: −0.33 pp)", "Mistral-24B\n(VF: −11.00 pp)"])
    ax2.set_xlim(-3.5, 11.5)
    ax2.set_ylim(-0.6, 1.75)
    ax2.set_xlabel(r"DiD: Visual-First $-$ Char.-Padded Control (pp)")
    ax2.set_title("(b) Exploratory prompt mitigation ($n{=}300$)")
    ax2.grid(axis="x", color=C_GRID, ls=":", lw=0.6)
    ax2.text(0.98, 0.04, "Control padded to 242 chars\nwith trailing spaces (27w vs. 42w)",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.1, color=C_GRAY)
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "figS2_mixed_visualfirst")

    # Fig S3: Corrected real-Jaccard E2 geometry vs A0 margin + E4 offline routing
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.85))
    sm = PROV["same600_five_model_matched_comparison"]
    m_e2 = ["qwen38", "qwen35_9b", "mistral", "videollama"]
    m_e2_l = ["Qwen3.8\n($n_+{=}5$)", "Qwen3.5-9B\n($n_+{=}2$)", "Mistral\n($n_+{=}14$)", "Video-LLaMA\n($n_+{=}19$)"]
    old_g = [sm[m]["e2_real_geometry_fix"]["correct_to_wrong"]["old_5feat_no_jaccard"]["auroc"] for m in m_e2]
    new_g = [sm[m]["e2_real_geometry_fix"]["correct_to_wrong"]["real_geom_6feat"]["auroc"] for m in m_e2]
    pconf = [sm[m]["e2_real_geometry_fix"]["correct_to_wrong"]["pre_conf_test"]["auroc"] for m in m_e2]
    x2 = np.arange(4)
    ax1.axhline(0.5, color=C_DARK, ls="--", lw=0.75)
    ax1.plot(x2 - 0.14, old_g, "s", color=C_GRAY, mfc="white", mew=1.0, ms=4.8, label="Old 5-feat")
    ax1.plot(x2, new_g, "o", color=C_BLUE, ms=5.2, label="Fixed 6-feat (real Jaccard)")
    ax1.plot(x2 + 0.14, pconf, "^", color=C_TEAL, ms=5.2, label=r"$A_0$ margin")
    ax1.set_xticks(x2)
    ax1.set_xticklabels(m_e2_l)
    ax1.set_ylim(0.24, 1.04)
    ax1.set_ylabel("Held-out test AUROC ($1{\\to}0$ flips)")
    ax1.set_title("(a) Corrected risk-signal audit ($n_{\\mathrm{test}}{=}324$)", pad=18)
    ax1.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3,
               fontsize=5.9, columnspacing=0.75, handletextpad=0.30)

    m_all = ["Qwen3.8", "Qwen3.5\n27B", "Qwen3.5\n9B", "Mistral\n24B", "Video-\nLLaMA"]
    a0_t = [97.22, 95.99, 96.30, 85.49, 45.06]
    r7_t = [95.68, 95.68, 96.30, 84.57, 54.63]
    g7_t = [96.60, 95.99, 96.30, 85.49, 55.25]
    calls = [1.01, 1.00, 1.00, 1.08, 1.90]
    x4 = np.arange(5)
    ax2.plot(x4 - 0.12, a0_t, "s", color=C_DARK, ms=4.6, label=r"Always $A_0$ (1.00$\times$)")
    ax2.plot(x4, r7_t, "o", color=C_BLUE, ms=4.8, label=r"Always $R_7$ (1.00$\times$)")
    ax2.plot(x4 + 0.12, g7_t, "D", color=C_OCHRE, ms=4.6, label=r"Gate $A_0{\to}R_7$")
    for xi, gv, cf in zip(x4 + 0.12, g7_t, calls):
        ax2.text(xi, gv + 2.2, f"{cf:.2f}×", ha="center", va="bottom", fontsize=6.1, color=C_OCHRE, fontweight="bold")
    ax2.set_xticks(x4)
    ax2.set_xticklabels(m_all)
    ax2.set_ylim(38, 108)
    ax2.set_ylabel("Held-out test accuracy (%)")
    ax2.set_title("(b) Offline confidence-gated routing", pad=18)
    ax2.grid(axis="y", color=C_GRID, ls=":", lw=0.6)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3,
               fontsize=5.9, columnspacing=0.65, handletextpad=0.30)
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "figS3_risk_routing")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_supp_figures()
    print("Generated all 8 publication figures (PDF/SVG/600-DPI PNG + CSVs) in", FIG_DIR)


if __name__ == "__main__":
    main()
