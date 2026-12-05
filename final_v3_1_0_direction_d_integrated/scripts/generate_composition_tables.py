"""Render supplement tables from the verified master and the pinned formal analyses."""
from build_master_verified_data import (
    ARMS, INPUTS, J1, J2, J3, MASTER, MODELS, NEG, NEU, ROOT, SOURCE_PATHS, TB1, TB2, read_json,
)

ROW_END = r" \\"


def table(caption, label, columns, headers, rows):
    return "\n".join([
        r"\begin{table}[!ht]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\tblfont", r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.18}",
        rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule",
        " & ".join(headers) + ROW_END, r"\midrule",
        *(" & ".join(row) + ROW_END for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ])


def signed(n):
    return f"{n:+.3f}" if n else "0.000"


def interval(contrast):
    return f"$[{signed(contrast['ci'][0])}, {signed(contrast['ci'][1])}]$"


def p_value(p):
    if p is None:
        return "--"
    if p < 0.0001:
        coefficient, exponent = f"{p:.2e}".split("e")
        return rf"\({coefficient}\times 10^{{{int(exponent)}}}\)"
    return f"{p:.6f}"


def cell(contrast):
    return rf"\shortstack{{\({signed(contrast['estimate'])}\)\\{interval(contrast)}\\{p_value(contrast['p_holm'])}}}"


def qa_scope(title, label, scope):
    return table(
        title + " Each cell gives the change in pp, 95\\% block-$t$ CI, and Holm-adjusted $p$.",
        label, "lccccc", ["Model", "J1", "J2", "J3", r"$\Delta$NEU (J1)", r"$\Delta$NEG (J1)"],
        [[MODELS[model], *(cell(scope[model][key]) for key in (J1, J2, J3, NEU, NEG))]
         for model in MODELS if model in scope],
    )


def e2_scope(qa):
    orig = qa["e2"]["orig3_extension_holm"]
    joint = qa["e2"]["all5_unified_sensitivity_holm"]
    rows = []
    for model, name in MODELS.items():
        for key, contrast_label in ((TB1, "REAL-DISP minus REAL"), (TB2, "Interaction")):
            contrast = joint[model][key]
            original_p = orig[model][key]["p_holm"] if model in orig else None
            rows.append([name if key == TB1 else "", contrast_label,
                         rf"\({signed(contrast['estimate'])}\)", interval(contrast),
                         p_value(original_p), p_value(contrast["p_holm"]), contrast["status"]])
    return table(
        "E2 action QA. Each endpoint has separate original-three and all-five Holm families. "
        "Status uses the five-model adjusted $p$ and the prespecified $\\pm2$ pp interval bound.",
        "tab:supp-e2-qa", "llrcrrl",
        ["Model", "Contrast", "pp", "95\\% CI", "Holm-3 $p$", "Holm-5 $p$", "Five-model status"], rows,
    )


def main():
    data = read_json(MASTER)["direction_d_v3_1_0"]
    caption, qa = data["caption"], data["qa"]
    here = ROOT / "latex"
    labels = {
        "C1": "REAL minus SWAP-COH", "C2": "SWAP-COH minus SWAP-DISP",
        "C3": "SWAP-DISP minus SINGLE", "E2 gain": "REAL-DISP minus REAL",
        "E2 interaction": "E2 exploratory interaction",
        "REAL-DISP minus SINGLE": "REAL-DISP minus SINGLE",
    }
    d_a = read_json(INPUTS / SOURCE_PATHS["d_caption"])
    e_a = read_json(INPUTS / SOURCE_PATHS["e2_caption"])
    raw_caption = {
        "REAL minus SINGLE": d_a["auxiliary_contrasts"]["total_A7_REAL_minus_A1"],
        "REAL minus SWAP-DISP": d_a["auxiliary_contrasts"]["A7_REAL_minus_A7_SWAP_DISP"],
        "REAL-DISP minus SWAP-COH": e_a["supplementary_descriptive_contrasts"]["REAL_DISP_minus_SWAP_COH"],
        "REAL-DISP minus SWAP-DISP": e_a["supplementary_descriptive_contrasts"]["REAL_DISP_minus_SWAP_DISP"],
    }
    caption_rows = [[labels[key], rf"\({signed(row['estimate'])}\)", interval(row), p_value(row["p_raw"]),
                     p_value(row["p_holm"]), row["status"] if row["p_holm"] is not None else "--"]
                    for key, row in caption["contrasts_cider"].items()]
    caption_rows.extend([label, rf"\({signed(row['estimate'])}\)", interval({"ci": row["ci95_block_t"]}),
                         p_value(row["p_float"]), "--", "--"] for label, row in raw_caption.items())
    (here / "table_caption_composition.tex").write_text(table(
        "Paired caption score contrasts on MSR-VTT test2690. The first three rows comprise the "
        "original Holm-3 family and the next two the E2 Holm-2 family. "
        "Other comparisons are descriptive; their raw $p$-values are shown for traceability.",
        "tab:supp-caption-effects", "lrcrrl",
        ["Contrast", "CIDEr", "95\\% CI", "Raw $p$", "Holm $p$", "Status"], caption_rows,
    ), encoding="utf-8")
    qa_rows = []
    for model, rates in qa["accuracy_pct"].items():
        rates_cells = [rf"\shortstack{{{values['NEU']:.3f} / {values['NEG']:.3f}\\"
                       rf"\(D={signed(qa['conflict_gap_pp'][model][arm])}\)}}"
                       for arm, values in rates.items()]
        qa_rows.append([MODELS[model], *rates_cells])
    (here / "table_qa_composition_means.tex").write_text(table(
        r"NEU / NEG mean accuracy (\%) and signed conflict gap $D$ (pp) in each condition on the "
        r"same 600 questions. Counts recovered from the three-decimal source means give gaps "
        r"before rounding. Populated-background conditions average the two cue positions.",
        "tab:supp-qa-means", "lccccc", ["Model", *ARMS], qa_rows,
    ), encoding="utf-8")
    for key, title, label in (
        ("direction_d_original3", "Original Direction D (Holm-3 / Holm-6 / Holm-6).", "d-qa"),
        ("e1_extension2", "E1 two-model extension (Holm-2 / Holm-4 / Holm-4).", "e1-qa"),
        ("e1_sensitivity5", "E1 five-model sensitivity (Holm-5 / Holm-10 / Holm-10).", "e1-qa-five"),
    ):
        (here / f"table_{key}.tex").write_text(
            qa_scope(title, f"tab:supp-{label}", qa[key]), encoding="utf-8",
        )
    (here / "table_e2_qa.tex").write_text(e2_scope(qa), encoding="utf-8")


if __name__ == "__main__":
    main()
