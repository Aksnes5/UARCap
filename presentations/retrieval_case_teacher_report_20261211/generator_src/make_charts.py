import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
RCA = BASE / "source_repo" / "research" / "uarcap_v3_live_status" / "retrieval_case_analysis"
CHART_DIR = BASE / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

dist = json.loads((RCA / "RETRIEVAL_DISTRIBUTION_STATS.json").read_text(encoding="utf-8"))
cdata = json.loads((BASE / "scripts" / "chart_data.json").read_text(encoding="utf-8"))

# Global academic styling
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linewidth"] = 0.8

C_MSR = "#1D4ED8"      # Cobalt blue
C_MSR_L = "#93C5FD"
C_VUFO = "#EA580C"     # Warm orange
C_VUFO_L = "#FDBA74"
C_GREEN = "#15803D"
C_RED = "#DC2626"
C_SLATE = "#334155"
C_MUTED = "#64748B"
C_NAVY = "#0F2942"

def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=C_SLATE, labelsize=10.5)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.75, zorder=0)
        ax.set_axisbelow(True)


# ==============================================================================
# CHART 1: Slide 5 — test2690 CIDEr x100 across k=1,3,5,7
# ==============================================================================
def make_chart_s5():
    ks = [1, 3, 5, 7]
    agg = dist["aggregate_test2690_verified_metrics"]
    msr = [agg["msrvtt"][f"k{k}"]["CIDEr_x100"] for k in ks]
    vufo = [agg["videoufo"][f"k{k}"]["CIDEr_x100"] for k in ks]

    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=300)
    style_ax(ax, "y")

    ax.plot(ks, msr, marker="o", markersize=8.5, linewidth=2.8, color=C_MSR,
            label="MSR-VTT 原库（Text-only Original）", zorder=4)
    ax.plot(ks, vufo, marker="s", markersize=8.5, linewidth=2.8, color=C_VUFO,
            label="VideoUFO FULL 百万库（Text-only Original）", zorder=4)

    # Shaded gap
    ax.fill_between(ks, vufo, msr, color="#FED7AA", alpha=0.28, zorder=2)

    # Value labels + delta annotations
    for i, k in enumerate(ks):
        ax.annotate(f"{msr[i]:.3f}", (k, msr[i]), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=10.5, fontweight="bold", color=C_MSR)
        y_off = -19 if k != 3 else -20
        ax.annotate(f"{vufo[i]:.3f}", (k, vufo[i]), textcoords="offset points",
                    xytext=(0, y_off), ha="center", fontsize=10.5, fontweight="bold", color=C_VUFO)
        # Mid-gap delta pill
        mid_y = (msr[i] + vufo[i]) / 2.0
        d = vufo[i] - msr[i]
        if k == 3:
            # Place slightly to right so it doesn't touch closely spaced lines
            ax.annotate(f"Δ={d:.2f}", (k, mid_y), textcoords="offset points",
                        xytext=(34, 0), ha="center", va="center", fontsize=9.2,
                        fontweight="bold", color="#9A3412",
                        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#FDBA74", lw=0.8))
        else:
            ax.annotate(f"Δ={d:.2f}", (k, mid_y), textcoords="offset points",
                        xytext=(0, 0), ha="center", va="center", fontsize=9.2,
                        fontweight="bold", color="#9A3412",
                        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#FDBA74", lw=0.8))

    # Highlight k=5 -> k=7 drop on VideoUFO
    ax.annotate("k=5→7 跌幅 -1.20\n(MSR-VTT 仅 -0.07)",
                xy=(6.05, 69.92), xytext=(4.45, 68.45),
                fontsize=9.3, color=C_RED, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FECACA", lw=0.9),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3, connectionstyle="arc3,rad=0.15"))

    ax.set_xticks(ks)
    ax.set_xticklabels([f"k = {k}" for k in ks], fontsize=11, fontweight="bold")
    ax.set_xlim(0.45, 7.65)
    ax.set_ylim(67.8, 72.75)
    ax.set_xlabel("输入模型的重排序检索字幕条数（k）", fontsize=11, fontweight="bold", color=C_NAVY, labelpad=6)
    ax.set_ylabel("语料级 CIDEr × 100（test2690, N=2,690）", fontsize=11, fontweight="bold", color=C_NAVY, labelpad=6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8)
    plt.tight_layout()
    fig.savefig(CHART_DIR / "chart_s5_cider_by_k.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# CHART 2: Slide 6 — Sample-level ΔCIDEr distribution (real 2,690 samples, k=5)
# ==============================================================================
def make_chart_s6():
    deltas = np.array(cdata["deltas_k5"], dtype=float)
    nonzero = deltas[np.abs(deltas) > 1e-12]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.85), dpi=300,
                                   gridspec_kw={"height_ratios": [1.0, 3.1], "hspace": 0.42})

    # Top panel: 100% stacked horizontal outcome bar
    n_pos = int((deltas > 1e-12).sum())   # 629
    n_zero = int((np.abs(deltas) <= 1e-12).sum())  # 1414
    n_neg = int((deltas < -1e-12).sum())  # 647
    tot = len(deltas)
    p_pos, p_zero, p_neg = n_pos / tot * 100, n_zero / tot * 100, n_neg / tot * 100

    ax1.barh([0], [p_pos], color=C_GREEN, height=0.58, edgecolor="white", linewidth=1.2)
    ax1.barh([0], [p_zero], left=[p_pos], color="#94A3B8", height=0.58, edgecolor="white", linewidth=1.2)
    ax1.barh([0], [p_neg], left=[p_pos + p_zero], color=C_RED, height=0.58, edgecolor="white", linewidth=1.2)

    ax1.text(p_pos / 2, 0, f"VideoUFO 变好\n{n_pos} 条 ({p_pos:.1f}%)",
             ha="center", va="center", color="white", fontsize=9.6, fontweight="bold")
    ax1.text(p_pos + p_zero / 2, 0, f"无差异（Δ=0）\n{n_zero} 条 ({p_zero:.1f}%)",
             ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
    ax1.text(p_pos + p_zero + p_neg / 2, 0, f"VideoUFO 变差\n{n_neg} 条 ({p_neg:.1f}%)",
             ha="center", va="center", color="white", fontsize=9.6, fontweight="bold")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.45, 0.55)
    ax1.set_yticks([])
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_title("test2690 全部 2,690 条视频在 k=5 下的胜负与持平比例（Δ = VideoUFO − MSR-VTT）",
                  fontsize=10.8, fontweight="bold", color=C_NAVY, pad=6)
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)
    ax1.spines["bottom"].set_color("#CBD5E1")
    ax1.tick_params(axis="x", labelsize=9.2, colors=C_MUTED)

    # Bottom panel: Real distribution of non-zero ΔCIDEr (clipped display to [-2.0, +2.0] with extreme callouts)
    style_ax(ax2, "y")
    bins = np.linspace(-2.0, 2.0, 49)  # width ~0.0833
    neg_nz = np.clip(nonzero[nonzero < 0], -2.0, 0)
    pos_nz = np.clip(nonzero[nonzero > 0], 0, 2.0)

    n_l, _, _ = ax2.hist(neg_nz, bins=bins[bins <= 0.001], color=C_RED, alpha=0.80, edgecolor="white", linewidth=0.5,
                         label=f"负收益样本（n={n_neg}，最小 -3.23）")
    n_r, _, _ = ax2.hist(pos_nz, bins=bins[bins >= -0.001], color=C_GREEN, alpha=0.80, edgecolor="white", linewidth=0.5,
                         label=f"正收益样本（n={n_pos}，最大 +2.66）")
    peak_h = max(float(n_l.max()), float(n_r.max()))
    ymax = max(peak_h * 1.38, 260)

    ax2.axvline(0.0, color="#334155", linestyle="--", linewidth=1.3, zorder=5)
    ax2.axvline(-0.4261, color="#991B1B", linestyle=":", linewidth=1.3, zorder=5)
    ax2.axvline(0.3527, color="#166534", linestyle=":", linewidth=1.3, zorder=5)

    # Center zero-mass badge placed cleanly above bars
    ax2.annotate("中心零值尖峰：1,414 条 (52.6%) 位于 Δ=0\n（下图展示其余 1,276 条非零样本分布）",
                 xy=(0.0, peak_h + 2), xytext=(-1.98, ymax * 0.94),
                 ha="left", va="top", fontsize=8.4, color=C_NAVY, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#F1F5F9", ec="#94A3B8", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1, connectionstyle="arc3,rad=-0.12"))

    ax2.text(-0.46, ymax * 0.56, "p5 = -0.426", ha="right", va="center", fontsize=8.6, color="#991B1B", fontweight="bold")
    ax2.text(0.39, ymax * 0.56, "p95 = +0.353", ha="left", va="center", fontsize=8.6, color="#166534", fontweight="bold")

    # Extreme tail annotations
    ax2.annotate("负尾更长：\nvideo9141 (-3.23)\nvideo9422 (-1.97)",
                 xy=(-1.88, 6), xytext=(-1.98, ymax * 0.36), fontsize=8.3, color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FECACA", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0))
    ax2.annotate("正尾同样显著：\nvideo9145 (+2.66)\nvideo7361 (+1.89)",
                 xy=(1.88, 6), xytext=(1.15, ymax * 0.36), fontsize=8.3, color="#166534",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec="#BBF7D0", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#166534", lw=1.0))

    ax2.set_xlim(-2.05, 2.05)
    ax2.set_ylim(0, ymax)
    ax2.set_xlabel("非零样本级 ΔCIDEr（原始量纲 ×1，超过 ±2.0 的极值并入两端柱）", fontsize=10.2, fontweight="bold", color=C_NAVY)
    ax2.set_ylabel("视频数量", fontsize=10.2, fontweight="bold", color=C_NAVY)
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.12, hspace=0.38)
    fig.savefig(CHART_DIR / "chart_s6_delta_dist.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# CHART 3: Slide 20 — Evidence Length (Word Count) across k=1,3,5,7
# ==============================================================================
def make_chart_s20():
    ks = [1, 3, 5, 7]
    msr_tot = [dist["msrvtt"][f"k{k}"]["retrieval_features"]["total_words"]["mean"] for k in ks]
    vufo_tot = [dist["videoufo"][f"k{k}"]["retrieval_features"]["total_words"]["mean"] for k in ks]
    msr_mean = [dist["msrvtt"][f"k{k}"]["retrieval_features"]["mean_words"]["mean"] for k in ks]
    vufo_mean = [dist["videoufo"][f"k{k}"]["retrieval_features"]["mean_words"]["mean"] for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 4.4), dpi=300, gridspec_kw={"wspace": 0.28})
    x = np.arange(len(ks))
    w = 0.36

    # Left: Total words
    style_ax(ax1, "y")
    b1 = ax1.bar(x - w/2, msr_tot, width=w, color=C_MSR, label="MSR-VTT", zorder=3)
    b2 = ax1.bar(x + w/2, vufo_tot, width=w, color=C_VUFO, label="VideoUFO FULL", zorder=3)
    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width()/2 - 0.03, h + 1.5, f"{h:.1f}", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold", color=C_MSR)
    for idx, rect in enumerate(b2):
        h = rect.get_height()
        pct = (vufo_tot[idx] - msr_tot[idx]) / msr_tot[idx] * 100
        ax1.text(rect.get_x() + rect.get_width()/2 + 0.02, h + 1.5, f"{h:.1f}\n(+{pct:.0f}%)",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_VUFO)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"k={k}" for k in ks], fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 96)
    ax1.set_ylabel("输入证据总词数（Word Count）", fontsize=10.3, fontweight="bold", color=C_NAVY)
    ax1.set_title("各预算 k 下的总证据词数均值", fontsize=11, fontweight="bold", color=C_NAVY, pad=8)
    ax1.legend(loc="upper left", fontsize=9.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Right: Mean words per caption
    style_ax(ax2, "y")
    ax2.plot(ks, msr_mean, marker="o", markersize=8, linewidth=2.6, color=C_MSR, label="MSR-VTT 单句均长")
    ax2.plot(ks, vufo_mean, marker="s", markersize=8, linewidth=2.6, color=C_VUFO, label="VideoUFO 单句均长")
    for i, k in enumerate(ks):
        ax2.annotate(f"{msr_mean[i]:.2f}", (k, msr_mean[i]), textcoords="offset points",
                     xytext=(0, -16), ha="center", fontsize=9.5, fontweight="bold", color=C_MSR)
        ax2.annotate(f"{vufo_mean[i]:.2f}", (k, vufo_mean[i]), textcoords="offset points",
                     xytext=(0, 9), ha="center", fontsize=9.5, fontweight="bold", color=C_VUFO)
    ax2.set_xticks(ks)
    ax2.set_xticklabels([f"k={k}" for k in ks], fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0.4, 7.6)
    ax2.set_ylim(4.5, 12.8)
    ax2.set_ylabel("单条检索字幕平均词数", fontsize=10.3, fontweight="bold", color=C_NAVY)
    ax2.set_title("单条证据字幕均长随 k 变化", fontsize=11, fontweight="bold", color=C_NAVY, pad=8)
    ax2.legend(loc="center right", fontsize=9.0, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    plt.tight_layout()
    fig.savefig(CHART_DIR / "chart_s20_evidence_length.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# CHART 4: Slide 21 — Redundancy & GT Lexical Alignment (k=5)
# ==============================================================================
def make_chart_s21():
    m5 = dist["msrvtt"]["k5"]["retrieval_features"]
    v5 = dist["videoufo"]["k5"]["retrieval_features"]
    metrics = [
        ("句间内容词\nJaccard 重叠", "mean_pairwise_jaccard"),
        ("近重复句对率\n(Jaccard≥0.85)", "near_duplicate_pair_rate"),
        ("证据-参考\nGT 词召回率", "gt_word_recall"),
        ("证据-参考\nGT 词精确率", "gt_word_precision"),
        ("证据-参考\n最大 ROUGE-L", "gt_rougeL_max"),
    ]
    labels = [x[0] for x in metrics]
    msr_vals = [m5[x[1]]["mean"] for x in metrics]
    vufo_vals = [v5[x[1]]["mean"] for x in metrics]

    fig, ax = plt.subplots(figsize=(7.5, 4.45), dpi=300)
    style_ax(ax, "y")
    x = np.arange(len(labels))
    w = 0.35

    b1 = ax.bar(x - w/2, msr_vals, width=w, color=C_MSR, label="MSR-VTT (k=5)", zorder=3)
    b2 = ax.bar(x + w/2, vufo_vals, width=w, color=C_VUFO, label="VideoUFO FULL (k=5)", zorder=3)

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + 0.009, f"{h:.4f}" if h < 0.1 else f"{h:.3f}",
                ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=C_MSR)
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + 0.009, f"{h:.4f}" if h < 0.1 else f"{h:.3f}",
                ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=C_VUFO)

    # Visual divider between redundancy metrics and GT alignment metrics
    ax.axvline(1.5, color="#94A3B8", linestyle="-.", linewidth=1.1, zorder=2)
    ax.text(0.5, 0.435, "证据内部冗余特征", ha="center", va="center", fontsize=9.8, fontweight="bold",
            color=C_NAVY, bbox=dict(boxstyle="round,pad=0.25", fc="#F1F5F9", ec="#CBD5E1"))
    ax.text(3.0, 0.435, "证据与官方参考字幕（GT）词面匹配", ha="center", va="center", fontsize=9.8, fontweight="bold",
            color=C_NAVY, bbox=dict(boxstyle="round,pad=0.25", fc="#F1F5F9", ec="#CBD5E1"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.6, fontweight="bold")
    ax.set_ylim(0, 0.475)
    ax.set_ylabel("全测试集均值（test2690, N=2,690）", fontsize=10.3, fontweight="bold", color=C_NAVY)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=9.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    plt.tight_layout()
    fig.savefig(CHART_DIR / "chart_s21_redundancy_gt_match.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# CHART 5: Slide 22 — Final Generated Caption Shifts (k=1,3,5,7)
# ==============================================================================
def make_chart_s22():
    ks = [1, 3, 5, 7]
    msr_len = [dist["msrvtt"][f"k{k}"]["generated_caption_features"]["final_words"]["mean"] for k in ks]
    vufo_len = [dist["videoufo"][f"k{k}"]["generated_caption_features"]["final_words"]["mean"] for k in ks]
    msr_prec = [dist["msrvtt"][f"k{k}"]["generated_caption_features"]["final_precision_vs_gt"]["mean"] * 100 for k in ks]
    vufo_prec = [dist["videoufo"][f"k{k}"]["generated_caption_features"]["final_precision_vs_gt"]["mean"] * 100 for k in ks]
    msr_nov = [dist["msrvtt"][f"k{k}"]["generated_caption_features"]["final_evidence_only_novel_rate"]["mean"] * 100 for k in ks]
    vufo_nov = [dist["videoufo"][f"k{k}"]["generated_caption_features"]["final_evidence_only_novel_rate"]["mean"] * 100 for k in ks]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.65), dpi=300, gridspec_kw={"wspace": 0.28})

    # Panel A: Generated length
    ax = axes[0]
    style_ax(ax, "y")
    ax.plot(ks, msr_len, "o-", lw=2.5, ms=7, color=C_MSR, label="MSR-VTT")
    ax.plot(ks, vufo_len, "s-", lw=2.5, ms=7, color=C_VUFO, label="VideoUFO")
    for i, k in enumerate(ks):
        ax.annotate(f"{msr_len[i]:.2f}", (k, msr_len[i]), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=8.8, fontweight="bold", color=C_MSR)
        ax.annotate(f"{vufo_len[i]:.2f}", (k, vufo_len[i]), textcoords="offset points", xytext=(-4 if k == 5 else 0, 10),
                    ha="center", fontsize=8.8, fontweight="bold", color=C_VUFO)
    ax.set_xticks(ks); ax.set_xticklabels([f"k={k}" for k in ks], fontsize=9.8, fontweight="bold")
    ax.set_ylim(6.7, 8.95); ax.set_xlim(0.4, 7.6)
    ax.set_title("① 生成字幕平均词数", fontsize=10.8, fontweight="bold", color=C_NAVY)
    ax.set_ylabel("词数（Words）", fontsize=9.8, color=C_NAVY)
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel B: Precision vs GT
    ax = axes[1]
    style_ax(ax, "y")
    ax.plot(ks, msr_prec, "o-", lw=2.5, ms=7, color=C_MSR, label="MSR-VTT")
    ax.plot(ks, vufo_prec, "s-", lw=2.5, ms=7, color=C_VUFO, label="VideoUFO")
    for i, k in enumerate(ks):
        ax.annotate(f"{msr_prec[i]:.1f}%", (k, msr_prec[i]), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8.8, fontweight="bold", color=C_MSR)
        ax.annotate(f"{vufo_prec[i]:.1f}%", (k, vufo_prec[i]), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=8.8, fontweight="bold", color=C_VUFO)
    ax.set_xticks(ks); ax.set_xticklabels([f"k={k}" for k in ks], fontsize=9.8, fontweight="bold")
    ax.set_ylim(78.5, 84.5); ax.set_xlim(0.4, 7.6)
    ax.set_title("② 生成内容词对参考字幕精确率", fontsize=10.8, fontweight="bold", color=C_NAVY)
    ax.set_ylabel("精确率（%）", fontsize=9.8, color=C_NAVY)

    # Panel C: Out-of-GT-in-evidence novel word rate
    ax = axes[2]
    style_ax(ax, "y")
    ax.plot(ks, msr_nov, "o-", lw=2.5, ms=7, color=C_MSR, label="MSR-VTT")
    ax.plot(ks, vufo_nov, "s-", lw=2.5, ms=7, color=C_RED, label="VideoUFO（显著升高）")
    for i, k in enumerate(ks):
        ax.annotate(f"{msr_nov[i]:.1f}%", (k, msr_nov[i]), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=8.8, fontweight="bold", color=C_MSR)
        ax.annotate(f"{vufo_nov[i]:.1f}%", (k, vufo_nov[i]), textcoords="offset points", xytext=(-6 if k in (3, 5) else 0, 10),
                    ha="center", fontsize=8.8, fontweight="bold", color=C_RED)
    ax.set_xticks(ks); ax.set_xticklabels([f"k={k}" for k in ks], fontsize=9.8, fontweight="bold")
    ax.set_ylim(1.0, 21.5); ax.set_xlim(0.4, 7.6)
    ax.set_title("③ 仅源于证据的参考外新词率", fontsize=10.8, fontweight="bold", color=C_NAVY)
    ax.set_ylabel("比例（%）", fontsize=9.8, color=C_NAVY)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.14, wspace=0.28)
    fig.savefig(CHART_DIR / "chart_s22_generated_caption_shift.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# CHART 6: Slide 23 — Spearman rho with ΔCIDEr (k=5)
# ==============================================================================
def make_chart_s23():
    rf = dist["cross_database"]["k5"]["feature_difference_vs_delta_cider"]
    gf = dist["cross_database"]["k5"]["generated_difference_vs_delta_cider"]

    items = [
        # Retrieval-side features (top block)
        ("检索：证据总词数差", rf["total_words"]["spearman"]["rho"], "ret"),
        ("检索：句间 Jaccard 重叠差", rf["mean_pairwise_jaccard"]["spearman"]["rho"], "ret"),
        ("检索：Top-1 重排序分数差", rf["top1_rerank_score"]["spearman"]["rho"], "ret"),
        ("检索：Raw/Rerank 重合度差", rf["raw_rerank_overlap"]["spearman"]["rho"], "ret"),
        ("检索：证据 GT 词召回差", rf["gt_word_recall"]["spearman"]["rho"], "ret"),
        ("检索：证据 GT ROUGE-L 差", rf["gt_rougeL_max"]["spearman"]["rho"], "ret"),
        ("检索：证据 GT 词精确率差", rf["gt_word_precision"]["spearman"]["rho"], "ret"),
        # Generated-caption-side features (bottom block)
        ("生成：证据独有参考外新词率差", gf["final_evidence_only_novel_rate"]["spearman"]["rho"], "gen_neg"),
        ("生成：参考外新词数差", gf["final_novel_term_count"]["spearman"]["rho"], "gen_neg"),
        ("生成：最终字幕 GT 词召回差", gf["final_gt_word_recall"]["spearman"]["rho"], "gen_pos"),
        ("生成：最终字幕 GT 词精确率差", gf["final_precision_vs_gt"]["spearman"]["rho"], "gen_pos"),
    ]
    items_rev = list(reversed(items))
    labels = [x[0] for x in items_rev]
    vals = [x[1] for x in items_rev]
    kinds = [x[2] for x in items_rev]

    colors = []
    for knd in kinds:
        if knd == "ret":
            colors.append("#94A3B8")
        elif knd == "gen_pos":
            colors.append(C_GREEN)
        else:
            colors.append(C_RED)

    fig, ax = plt.subplots(figsize=(7.7, 4.75), dpi=300)
    style_ax(ax, "x")
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.64, color=colors, edgecolor="white", linewidth=0.6, zorder=3)

    ax.axvline(0, color="#334155", linewidth=1.2, zorder=4)
    # Weak band [-0.1, +0.1]
    ax.axvspan(-0.1, 0.1, color="#F1F5F9", alpha=0.85, zorder=1)
    # Separator between generated (0..3) and retrieval (4..10)
    ax.axhline(3.5, color="#475569", linestyle="--", linewidth=1.1, zorder=4)

    for rect, v, knd in zip(bars, vals, kinds):
        txt = f"{v:+.3f}"
        if v >= 0:
            ax.text(v + 0.012, rect.get_y() + rect.get_height()/2, txt,
                    va="center", ha="left", fontsize=9.3,
                    fontweight="bold" if knd != "ret" else "normal",
                    color=C_GREEN if knd == "gen_pos" else C_SLATE)
        else:
            ax.text(v - 0.012, rect.get_y() + rect.get_height()/2, txt,
                    va="center", ha="right", fontsize=9.3,
                    fontweight="bold" if knd != "ret" else "normal",
                    color=C_RED if knd == "gen_neg" else C_SLATE)

    ax.text(0.495, 7.2, "检索端单特征\n均弱相关 (|ρ| < 0.1)", ha="right", va="center",
            fontsize=9.2, color=C_MUTED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))
    ax.text(0.495, 2.2, "最终生成端特征\n强相关（非独立因果）", ha="right", va="center",
            fontsize=9.2, color=C_NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#FDBA74"))

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.4, fontweight="bold")
    ax.set_xlim(-0.54, 0.56)
    ax.set_xlabel("与样本级 ΔCIDEr (k=5) 的 Spearman 等级相关系数 ρ（N=2,690）",
                  fontsize=10.2, fontweight="bold", color=C_NAVY)
    plt.tight_layout()
    fig.savefig(CHART_DIR / "chart_s23_spearman_correlations.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# CHART 7: Appendix A5 — P0 7-scale scaling curve (test2690)
# ==============================================================================
def make_chart_app_p0():
    p0 = cdata["p0_table"]
    scales = ["videoufo_10k", "videoufo_50k", "videoufo_100k", "videoufo_250k", "videoufo_500k", "videoufo_full"]
    scale_labels = ["10K", "50K", "100K", "250K", "500K", "FULL\n(1.09M)"]
    lookup = {(r["database"], r["k"]): r["test2690"]["CIDEr"] * 100 for r in p0}

    fig, ax = plt.subplots(figsize=(7.6, 4.1), dpi=300)
    style_ax(ax, "y")
    x = np.arange(len(scales))

    # Plot VideoUFO curves for k=5 and k=7
    y_k5 = [lookup[(s, 5)] for s in scales]
    y_k7 = [lookup[(s, 7)] for s in scales]
    ax.plot(x, y_k5, "s-", lw=2.5, ms=7.5, color=C_VUFO, label="VideoUFO 各规模 (k=5)")
    ax.plot(x, y_k7, "^--", lw=2.3, ms=7.5, color=C_RED, label="VideoUFO 各规模 (k=7)")

    # Horizontal reference lines for MSR-VTT k=5 & k=7
    msr5 = lookup[("msrvtt_orig", 5)]
    msr7 = lookup[("msrvtt_orig", 7)]
    ax.axhline(msr5, color=C_MSR, linestyle="-", lw=2.0, label=f"MSR-VTT 原库 k=5 ({msr5:.3f})")
    ax.axhline(msr7, color=C_MSR_L, linestyle=":", lw=2.0, label=f"MSR-VTT 原库 k=7 ({msr7:.3f})")

    for i in range(len(scales)):
        ax.annotate(f"{y_k5[i]:.2f}", (x[i], y_k5[i]), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.8, fontweight="bold", color=C_VUFO)
        ax.annotate(f"{y_k7[i]:.2f}", (x[i], y_k7[i]), textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=8.8, fontweight="bold", color=C_RED)

    ax.set_xticks(x)
    ax.set_xticklabels(scale_labels, fontsize=9.8, fontweight="bold")
    ax.set_ylim(67.2, 72.55)
    ax.set_xlabel("VideoUFO 嵌套数据库规模（均采用原论文 Original 重排序）", fontsize=10.2, fontweight="bold", color=C_NAVY)
    ax.set_ylabel("CIDEr × 100（test2690）", fontsize=10.2, fontweight="bold", color=C_NAVY)
    ax.legend(loc="lower right", ncol=2, fontsize=8.7, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    plt.tight_layout()
    fig.savefig(CHART_DIR / "chart_app_p0_scaling.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_chart_s5()
    make_chart_s6()
    make_chart_s20()
    make_chart_s21()
    make_chart_s22()
    make_chart_s23()
    make_chart_app_p0()
    print("Generated all 7 charts in", CHART_DIR)
    for p in sorted(CHART_DIR.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size:,} bytes)")
