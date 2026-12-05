"""Generate the updated overview and five new figures from the verified master."""
import json

from build_master_verified_data import ARMS, J1, MASTER, MODELS, ROOT, TB1, read_json
from generate_v3_0_figures import (
    C_BG_BLUE, C_BG_GRAY, C_BG_OCHRE, C_BG_TEAL, C_BG_VERM, C_BLUE, C_DARK,
    C_GRAY, C_GRID, C_OCHRE, C_SKY, C_TEAL, C_VERM, FigureBuilder, W_DOUBLE,
    patches, plt, sha256_file,
)

COLORS = [C_GRAY, C_VERM, C_SKY, C_BLUE, C_TEAL]
SHORT = ["S1", "R", "C", "X", "RD"]


def rectangle(ax, x, y, width, height, title, description, color, fill, size=7.6):
    ax.add_patch(patches.FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.008", edgecolor=color,
        facecolor=fill, linewidth=0.9,
    ))
    ax.text(x + width / 2, y + height * 0.66, title, ha="center", va="center",
            weight="bold", color=color, fontsize=size + 0.5)
    ax.text(x + width / 2, y + height * 0.29, description, ha="center", va="center",
            color=C_DARK, fontsize=size, linespacing=1.12)


def arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": C_GRAY, "lw": 0.85})


def overview(builder):
    fig, ax = plt.subplots(figsize=(W_DOUBLE, 2.30))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    stages = [
        ("1  Index scale", "Nested VideoUFO\nFixed-budget CIDEr"),
        ("2  Input budgets", "Fixed index\nText × visual (G1)"),
        ("3  Action conflict", "Neutral vs. wrong cue\nWith and without context"),
        ("4  Exchange", "Same-size packets\nWhole vs. slot-wise"),
        ("5  Diversity", "Same-query Top-20\nSimilarity and length"),
    ]
    palettes = [(C_BLUE, C_BG_BLUE), (C_BLUE, C_BG_BLUE), (C_VERM, C_BG_VERM),
                (C_OCHRE, C_BG_OCHRE), (C_TEAL, C_BG_TEAL)]
    for i, ((title, body), (color, fill)) in enumerate(zip(stages, palettes)):
        x = .009 + .201 * i
        rectangle(ax, x, .38, .178, .40, title, body, color, fill)
        if i < len(stages) - 1:
            arrow(ax, (x + .182, .58), (x + .197, .58))
    ax.text(.5, .93, "Frozen video–language pipelines  |  VideoUFO retrieval with X-CLIP",
            ha="center", va="center", weight="bold", color=C_DARK, fontsize=9.1)
    ax.text(.5, .19, "Captioning: MSR-VTT, PTB CIDEr     •     Action QA: VidHalluc ACH, accuracy",
            ha="center", va="center", color=C_DARK, fontsize=8.2)
    ax.text(.5, .06, "Paired outcomes and item-level turnover throughout",
            ha="center", va="center", color=C_GRAY)
    builder.save_fig(fig, "fig1_research_progression", {"stages": stages})


def method(builder):
    fig, (left, right) = plt.subplots(1, 2, figsize=(W_DOUBLE, 3.60))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99, wspace=.12)
    for ax in (left, right):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
    left.text(0, .965, "(a) What changes in the six-caption background", weight="bold", fontsize=8.1)
    regimes = [
        ("SINGLE", "No background", C_GRAY, C_BG_GRAY),
        ("REAL", "Historical six from the target query", C_VERM, C_BG_VERM),
        ("SWAP-COH", "One donor query, six slots kept together", C_SKY, C_BG_BLUE),
        ("SWAP-DISP", "Six donor queries, one per corresponding slot", C_BLUE, C_BG_BLUE),
        ("REAL-DISP", "Six reselected from the target query's Top-20", C_TEAL, C_BG_TEAL),
    ]
    for i, (title, description, color, fill) in enumerate(regimes):
        rectangle(left, .03, .77 - i * .156, .94, .126, title, description, color, fill)
    left.text(.50, .041, "Fixed caption anchor or QA cue; unchanged query video", ha="center", color=C_GRAY)
    right.text(0, .965, "(b) How REAL-DISP selects a background", weight="bold", fontsize=8.1)
    steps = [
        ("Frozen Top-20", "Exclude source collisions and the captioning anchor"),
        ("Enumerate six-caption subsets", "Filter by similarity and proxy tokens in tier order"),
        ("Rank eligible subsets", "Jaccard + TF-IDF + caption-anchor overlap + penalties"),
        ("Verify actual token count", "Visit up to 64; keep first match or least-excess fallback"),
        ("Freeze the selected packet", "Sort by descending X-CLIP score, then original order"),
    ]
    for i, (title, description) in enumerate(steps):
        y = .77 - i * .165
        rectangle(right, .03, y, .94, .116, title, description, C_TEAL, C_BG_TEAL, size=7.2)
        if i < len(steps) - 1:
            arrow(right, (.50, y - .002), (.50, y - .042))
    builder.save_fig(fig, "fig5_evidence_composition", {"regimes": [r[:2] for r in regimes], "steps": steps})


def forest_point(ax, y, row, color):
    x = row["estimate"]
    low, high = row["ci"]
    ax.errorbar(x, y, xerr=[[x - low], [high - x]], fmt="o", color=color,
                markersize=4, capsize=2, linewidth=1.05)


def caption_results(builder, caption):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.50),
                               gridspec_kw={"width_ratios": [0.83, 1.17]})
    fig.subplots_adjust(left=.09, right=.98, bottom=.17, top=.87, wspace=.65)
    a.set_title("(a) Mean caption score", loc="left")
    for i, (name, value) in enumerate(caption["means_cider"].items()):
        a.scatter(value, 4 - i, color=COLORS[i], s=25, zorder=3)
        a.annotate(f"{value:.2f}", (value, 4 - i), xytext=(6, 0),
                   textcoords="offset points", va="center")
    a.set(yticks=range(5), yticklabels=list(ARMS)[::-1], ylim=(-.55, 4.55),
          xlim=(67.5, 72.5), xlabel="PTB CIDEr (×100)")
    a.grid(axis="x", color=C_GRID, lw=.55)
    b.set_title("(b) Paired contrasts", loc="left")
    b.axvline(0, color=C_GRAY, linewidth=.75)
    labels = ["REAL − SWAP-COH", "SWAP-COH − SWAP-DISP", "SWAP-DISP − SINGLE",
              "REAL-DISP − REAL", "Exploratory interaction"]
    for i, row in enumerate(list(caption["contrasts_cider"].values())[:5]):
        forest_point(b, 4-i, row, C_TEAL if i == 3 else C_BLUE)
        b.text(2.42, 4-i, f"{row['p_holm']:.4f}", va="center", ha="left")
    b.text(2.42, 4.62, "Holm p", weight="bold", ha="left")
    b.set(yticks=range(5), yticklabels=labels[::-1], ylim=(-.55, 4.88),
          xlim=(-3.05, 3.35), xticks=[-3, -2, -1, 0, 1, 2],
          xlabel="CIDEr difference (95% CI)")
    builder.save_fig(fig, "fig6_caption_composition", caption)


def qa_accuracy(builder, accuracy, gaps):
    fig, axes = plt.subplots(2, 5, figsize=(W_DOUBLE, 3.38), sharex=True)
    fig.subplots_adjust(left=.09, right=.99, bottom=.14, top=.88, wspace=.44, hspace=.33)
    for col, (model, name) in enumerate(MODELS.items()):
        top, bottom = axes[:, col]
        top.set_title(name)
        values = list(accuracy[model].values())
        losses = list(gaps[model].values())
        for polarity, color, marker in (("NEU", C_BLUE, "o"), ("NEG", C_VERM, "s")):
            top.plot(range(5), [row[polarity] for row in values], color=color,
                     marker=marker, ms=3, lw=.8)
        top.set(ylim=(15, 102), yticks=[20, 40, 60, 80, 100])
        bottom.axhline(0, linewidth=.65, color=C_GRAY)
        bottom.bar(range(5), losses, color=COLORS, width=.63)
        bottom.set(ylim=(-21, 1), yticks=[-20, -10, 0], xticks=range(5), xticklabels=SHORT)
        for ax in (top, bottom):
            ax.grid(axis="y", linewidth=.45, color=C_GRID)
            ax.set_axisbelow(True)
            if col:
                ax.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylabel("NEG − NEU (pp)")
    fig.legend(axes[0, 0].lines, ["NEU", "NEG"], loc="upper center", ncol=2, frameon=False)
    fig.text(.53, .025, "S1  SINGLE     R  REAL     C  SWAP-COH     X  SWAP-DISP     RD  REAL-DISP",
             ha="center", color=C_DARK)
    builder.save_fig(fig, "fig7_qa_composition_accuracy", {"accuracy_pct": accuracy, "conflict_gap_pp": gaps})


def qa_forest(builder, qa):
    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.50), sharey=True)
    fig.subplots_adjust(left=.14, right=.99, bottom=.19, top=.86, wspace=.20)
    for i, (ax, title) in enumerate(zip(axes, ("(a) REAL − SWAP-COH (J1)", "(b) REAL-DISP − REAL"))):
        ax.set_title(title, loc="left")
        ax.axvspan(-2, 2, color=C_BG_GRAY, zorder=0)
        ax.axvline(0, color=C_GRAY, linewidth=.75)
        for j, model in enumerate(MODELS):
            row = (qa["e1_sensitivity5"][model][J1] if i == 0
                   else qa["e2"]["all5_unified_sensitivity_holm"][model][TB1])
            color = C_TEAL if row["p_holm"] < .05 else C_BLUE
            forest_point(ax, 4-j, row, color)
            ax.text(4.75, 4-j, f"{row['p_holm']:.4f}", ha="left", va="center", color=color)
        ax.text(4.75, 4.66, "Holm p", ha="left", weight="bold")
        ax.set(yticks=range(5), ylim=(-.5, 4.91), xticks=[-4, -2, 0, 2, 4],
               xlim=(-4.12, 6.4), xlabel="Change in NEG − NEU (pp; 95% CI)")
    axes[0].set_yticklabels(list(MODELS.values())[::-1])
    builder.save_fig(fig, "fig8_qa_composition_forest", {
        "J1_E1_unified": {m: qa["e1_sensitivity5"][m][J1] for m in MODELS},
        "TB1_E2_unified": {m: qa["e2"]["all5_unified_sensitivity_holm"][m][TB1] for m in MODELS},
    })


def controls(builder, matching):
    track_a = matching["track_a_four_condition_comparison_test2690"]
    track_b = matching["track_b_four_condition_comparison_shared600"]
    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE, 2.42))
    fig.subplots_adjust(left=.07, right=.99, bottom=.22, top=.83, wspace=.38)
    for i, (label, track, token_key, color) in enumerate((
        ("Captioning", track_a, "abs_tok_diff_vs_real", C_BLUE),
        ("Action QA", track_b, "abs_tok_diff_max3d", C_TEAL),
    )):
        shift = (i - .5) * .29
        re, rd = track["REAL"], track["REAL_DISP"]
        axes[0].plot([0, 1], [re["mean_xclip_sim"], rd["mean_xclip_sim"]], color=color,
                     marker="o", lw=1.05, label=label)
        ts = rd[token_key]
        axes[1].bar([shift, 1 + shift], [ts["p95"], ts["max"]], width=.26, color=color)
        for x, key in enumerate(("pairwise_jaccard", "pairwise_tfidf_cosine")):
            axes[2].bar([2*x + shift, 2*x + 1 + shift],
                        [re[key]["mean"], rd[key]["mean"]], width=.26, color=color)
    for ax in axes:
        ax.grid(axis="y", color=C_GRID, linewidth=.5)
        ax.set_axisbelow(True)
    axes[0].set(title="(a) Mean X-CLIP similarity", xticks=[0, 1], xticklabels=["REAL", "REAL-DISP"],
                xlim=(-.25, 1.25), ylim=(.25, .30))
    axes[1].set(title="(b) |Token difference|", ylabel="Tokens", xticks=[0, 1], xticklabels=["95th pct.", "Maximum"])
    axes[2].set(title="(c) Mean lexical overlap", xticks=range(4),
                xticklabels=["REAL\nJaccard", "RD\nJaccard", "REAL\nTF-IDF", "RD\nTF-IDF"])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    builder.save_fig(fig, "figS4_real_disp_controls", {"captioning": track_a, "action_qa": track_b})


if __name__ == "__main__":
    master = read_json(MASTER)["direction_d_v3_1_0"]
    builder = FigureBuilder(ROOT)
    builder.provenance["schema"] = "UARCAP_V3_1_0_FIGURE_DATA_PROVENANCE"
    builder.provenance["input_hashes"][MASTER.name] = sha256_file(MASTER)
    overview(builder)
    method(builder)
    caption_results(builder, master["caption"])
    qa_accuracy(builder, master["qa"]["accuracy_pct"], master["qa"]["conflict_gap_pp"])
    qa_forest(builder, master["qa"])
    controls(builder, master["matching"])
    for paper_pdf in builder.fig_dir.glob("*.pdf"):
        (builder.latex_fig_dir / paper_pdf.name).write_bytes(paper_pdf.read_bytes())
    (ROOT / "audit" / "V3_1_0_FIGURE_DATA_PROVENANCE.json").write_text(
        json.dumps(builder.provenance, indent=2) + "\n", encoding="utf-8",
    )
