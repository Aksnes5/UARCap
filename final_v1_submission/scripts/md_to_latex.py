"""Convert UARCap Markdown manuscript into a clean, compilable IEEE/Elsevier-style LaTeX project."""
from __future__ import annotations

import re
import sys
from pathlib import Path


def _escape_tex(text: str) -> str:
    # Protect inline math $...$ first
    math_chunks: list[str] = []
    def _save_math(m: re.Match[str]) -> str:
        math_chunks.append(m.group(0))
        return f"@@MATH{len(math_chunks)-1}@@"
    s = re.sub(r"\$[^$]+\$", _save_math, text)

    # Protect bold / italic / code
    repls = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("−", r"$-$"),
        ("×", r"$\times$"),
        ("±", r"$\pm$"),
        ("≤", r"$\le$"),
        ("≥", r"$\ge$"),
        ("≈", r"$\approx$"),
        ("→", r"$\rightarrow$"),
        ("ρ", r"$\rho$"),
        ("α", r"$\alpha$"),
        ("τ", r"$\tau$"),
        ("Δ", r"$\Delta$"),
        ("†", r"$^{\dagger}$"),
        ("—", "---"),
        ("–", "--"),
        ("“", "``"),
        ("”", "''"),
        ("’", "'"),
    ]
    for k, v in repls:
        s = s.replace(k, v)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\\textit{\1}", s)
    s = re.sub(r"`([^`]+)`", r"\\texttt{\1}", s)

    for idx, mc in enumerate(math_chunks):
        s = s.replace(f"@@MATH{idx}@@", mc)
    return s


def convert_md_to_tex(md_path: Path, out_tex: Path, bib_name: str = "REFERENCES_VERIFIED") -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    title = "UARCap Manuscript"
    body: list[str] = []
    i = 0
    in_ul = False
    in_ol = False
    in_refs = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            body.append(r"\end{itemize}")
            in_ul = False
        if in_ol:
            body.append(r"\end{enumerate}")
            in_ol = False

    while i < len(lines):
        st = lines[i].strip()
        if not st or st == "---":
            close_lists()
            i += 1
            continue

        if st.startswith("# ") and title == "UARCap Manuscript":
            title = _escape_tex(st[2:].strip())
            i += 1
            continue

        # Image
        m_img = re.match(r"^!\[(.*?)\]\((.+?)\)$", st)
        if m_img:
            close_lists()
            cap = _escape_tex(m_img.group(1))
            rel = m_img.group(2)
            # Prefer PDF vector figure if available next to PNG
            p_pdf = (md_path.parent / rel).with_suffix(".pdf")
            fig_ref = Path(rel).with_suffix(".pdf").as_posix() if p_pdf.is_file() else Path(rel).as_posix()
            body.append(r"\begin{figure}[t]")
            body.append(r"\centering")
            body.append(rf"\includegraphics[width=0.98\linewidth]{{{fig_ref}}}")
            body.append(rf"\caption{{{cap}}}")
            body.append(r"\end{figure}")
            i += 1
            continue

        # Headings
        m_h = re.match(r"^(#{2,4})\s+(.*)$", st)
        if m_h:
            close_lists()
            lvl = len(m_h.group(1))
            htxt = m_h.group(2).strip()
            if htxt.lower().startswith("references") or re.match(r"^\d+\.\s+references", htxt.lower()):
                in_refs = True
                body.append(rf"\bibliographystyle{{plainnat}}")
                body.append(rf"\bibliography{{{bib_name}}}")
                i += 1
                continue
            in_refs = False
            clean_h = re.sub(r"^\d+(\.\d+)*\.?\s+", "", htxt)
            esc_h = _escape_tex(clean_h)
            if lvl == 2:
                if clean_h.lower() == "abstract":
                    body.append(r"\section*{Abstract}")
                else:
                    body.append(rf"\section{{{esc_h}}}")
            elif lvl == 3:
                body.append(rf"\subsection{{{esc_h}}}")
            else:
                body.append(rf"\subsubsection{{{esc_h}}}")
            i += 1
            continue

        if in_refs:
            i += 1
            continue

        # Table
        if st.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            close_lists()
            headers = [c.strip() for c in st.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            ncols = len(headers)
            col_spec = "l" + "r" * (ncols - 1) if ncols > 1 else "l"
            body.append(r"\begin{table}[t]")
            body.append(r"\centering")
            body.append(r"\scriptsize")
            body.append(r"\resizebox{\linewidth}{!}{%")
            body.append(rf"\begin{{tabular}}{{{col_spec}}}")
            body.append(r"\toprule")
            body.append(" & ".join(_escape_tex(h) for h in headers) + r" \\")
            body.append(r"\midrule")
            for r in rows:
                padded = (r + [""] * ncols)[:ncols]
                body.append(" & ".join(_escape_tex(c) for c in padded) + r" \\")
            body.append(r"\bottomrule")
            body.append(r"\end{tabular}}")
            body.append(r"\end{table}")
            continue

        if re.match(r"^[-*]\s+", st):
            if in_ol:
                body.append(r"\end{enumerate}")
                in_ol = False
            if not in_ul:
                body.append(r"\begin{itemize}")
                in_ul = True
            body.append(r"\item " + _escape_tex(re.sub(r"^[-*]\s+", "", st)))
            i += 1
            continue

        if re.match(r"^\d+\.\s+", st):
            if in_ul:
                body.append(r"\end{itemize}")
                in_ul = False
            if not in_ol:
                body.append(r"\begin{enumerate}")
                in_ol = True
            body.append(r"\item " + _escape_tex(re.sub(r"^\d+\.\s+", "", st)))
            i += 1
            continue

        if st.startswith("> "):
            close_lists()
            body.append(r"\begin{quote}" + _escape_tex(st[2:]) + r"\end{quote}")
            i += 1
            continue

        # Paragraph
        close_lists()
        para = [st]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("> ")
                or nxt.startswith("![")
                or nxt == "---"
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para.append(nxt)
            i += 1
        body.append(_escape_tex(" ".join(para)) + "\n")

    close_lists()

    tex = "\n".join([
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{times}",
        r"\usepackage[margin=22mm]{geometry}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage[numbers,sort&compress]{natbib}",
        r"\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}",
        r"\usepackage{microtype}",
        r"",
        rf"\title{{{title}}}",
        r"\author{[Author Name(s) To Be Inserted]\\ \small [Department / Institution, City, Country]\\ \small \texttt{[corresponding.author@institution.edu]}}",
        r"\date{December 2026}",
        r"",
        r"\begin{document}",
        r"\maketitle",
        r"",
        *body,
        r"",
        r"\end{document}",
    ])
    out_tex.write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    convert_md_to_tex(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Wrote {sys.argv[2]}")
