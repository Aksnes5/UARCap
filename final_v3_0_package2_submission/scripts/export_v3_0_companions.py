#!/usr/bin/env python3
"""
Authoritative companion exporter for UARCap v2.3 B+.
Reads ONLY from latex/UARCap_Manuscript_v2.3_BPLUS.tex + compiled .bbl,
and generates:
  1. UARCap_Manuscript_v2.3_BPLUS.md  (non-empty Abstract, clean $...$/$$...$$ math, tables, figures, refs)
  2. UARCap_Manuscript_v2.3_BPLUS.docx (non-empty Abstract, native Word OMML <m:oMath>/<m:oMathPara> equations,
                                        tables, high-DPI figures, footnotes, numbered references)

Hard-fails if Abstract is missing, empty, or duplicated.
Zero statistical recomputation; zero modifications to frozen evidence.
"""
from __future__ import annotations

import argparse
import pathlib
import re
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree

MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = f"{{{MATH_NS}}}"
W = f"{{{WORD_NS}}}"

# ---------------------------------------------------------------------------
# 1. Macro expansion & LaTeX symbol maps
# ---------------------------------------------------------------------------
TEX_MACROS = [
    (r"\\Aznat\b", r"A_0^{\\mathrm{nat}}"),
    (r"\\Azctrl\b", r"A_0^{\\mathrm{ctrl}}"),
    (r"\\Az\b", r"A_0"),
    (r"\\Dnat\b", r"\\Delta_{\\mathrm{nat}}"),
    (r"\\Dconf\b", r"\\Delta_{\\mathrm{conf}}"),
    (r"\\Dgap\b", r"\\Delta_{\\mathrm{gap}}"),
    (r"\\Dtext\b", r"\\Delta_{\\mathrm{text}}"),
    (r"\\Dvis\b", r"\\Delta_{\\mathrm{vis}}"),
    (r"\\Dint\b", r"\\Delta_{\\mathrm{int}}"),
    (r"\\Dpack\b", r"\\Delta_{\\mathrm{pack}}"),
    (r"\\Dreg\b", r"\\Delta_{\\mathrm{reg}}"),
    (r"\\Dpos\b", r"\\Delta_{\\mathrm{pos}}"),
    (r"\\Acc\b", r"\\mathrm{Acc}"),
    (r"\\CIDEr\b", r"\\mathrm{CIDEr}"),
]

GREEK_AND_SYMBOLS: dict[str, str] = {
    "Delta": "\u0394",
    "Sigma": "\u03a3",
    "alpha": "\u03b1",
    "beta": "\u03b2",
    "gamma": "\u03b3",
    "delta": "\u03b4",
    "epsilon": "\u03b5",
    "rho": "\u03c1",
    "sigma": "\u03c3",
    "chi": "\u03c7",
    "times": "\u00d7",
    "cdot": "\u00b7",
    "pm": "\u00b1",
    "to": "\u2192",
    "rightarrow": "\u2192",
    "le": "\u2264",
    "leq": "\u2264",
    "ge": "\u2265",
    "geq": "\u2265",
    "neq": "\u2260",
    "in": "\u2208",
    "subseteq": "\u2286",
    "emptyset": "\u2205",
    "dots": "\u2026",
    "ldots": "\u2026",
    "top": "\u22a4",
    "dagger": "\u2020",
    "ast": "*",
    "max": "max",
    "min": "min",
    "log": "log",
    "sum": "\u2211",
    "quad": "\u2001",
    "qquad": "\u2001\u2001",
    ",": "\u2009",
    ";": "\u2005",
    ":": "\u2005",
    "!": "",
    " ": " ",
    "{": "{",
    "}": "}",
    "%": "%",
    "_": "_",
    "&": "&",
}


def expand_macros(s: str) -> str:
    for pat, repl in TEX_MACROS:
        s = re.sub(pat, repl, s)
    return s


# ---------------------------------------------------------------------------
# 2. Native Word OMML builder (recursive descent over LaTeX math subset)
# ---------------------------------------------------------------------------
def _m_el(tag: str, **attrs: str) -> etree._Element:
    el = etree.Element(f"{M}{tag}")
    for k, v in attrs.items():
        el.set(f"{M}{k}", v)
    return el


def _m_run(text: str, style: str | None = None) -> etree._Element:
    r = _m_el("r")
    if style in ("p", "b", "bi", "i"):
        rPr = _m_el("rPr")
        rPr.append(_m_el("sty", val=style))
        r.append(rPr)
    w_rPr = etree.Element(f"{W}rPr")
    rFonts = etree.Element(f"{W}rFonts")
    rFonts.set(f"{W}ascii", "Cambria Math")
    rFonts.set(f"{W}hAnsi", "Cambria Math")
    w_rPr.append(rFonts)
    r.append(w_rPr)
    t = _m_el("t")
    t.text = text
    if text.startswith(" ") or text.endswith(" "):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    r.append(t)
    return r


def _tokenize_math(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "\\":
            if i + 1 < n and not expr[i + 1].isalpha():
                tokens.append(("CMD", expr[i + 1]))
                i += 2
            else:
                j = i + 1
                while j < n and expr[j].isalpha():
                    j += 1
                tokens.append(("CMD", expr[i + 1 : j]))
                i = j
        elif ch in "{}^_&":
            tokens.append((ch, ch))
            i += 1
        elif ch == "-":
            tokens.append(("OP", "\u2212"))
            i += 1
        elif ch in "+=<>()[],.;:/|":
            tokens.append(("OP", ch))
            i += 1
        elif ch.isdigit():
            j = i + 1
            while j < n and (expr[j].isdigit() or expr[j] == "."):
                j += 1
            tokens.append(("NUM", expr[i:j]))
            i = j
        else:
            tokens.append(("CHAR", ch))
            i += 1
    return tokens


class MathParser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def pop(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_seq(self, stop_tokens: set[str] | None = None, style: str | None = None) -> list[etree._Element]:
        out: list[etree._Element] = []
        while True:
            tok = self.peek()
            if tok is None:
                break
            if stop_tokens and tok[0] in stop_tokens:
                break
            if stop_tokens and tok[0] == "CMD" and f"\\{tok[1]}" in stop_tokens:
                break
            out.append(self.parse_atom_with_scripts(style=style))
        return out

    def _read_group_raw_text(self) -> str:
        """Read a braced group into plain text (for \\mathrm, \\text, etc.)."""
        tok = self.peek()
        if tok is None:
            return ""
        if tok[0] != "{":
            t = self.pop()
            if t[0] == "CMD":
                return GREEK_AND_SYMBOLS.get(t[1], t[1])
            return t[1]
        self.pop()  # '{'
        depth = 1
        parts: list[str] = []
        while self.peek() is not None and depth > 0:
            t = self.pop()
            if t[0] == "{":
                depth += 1
            elif t[0] == "}":
                depth -= 1
            elif t[0] == "CMD":
                parts.append(GREEK_AND_SYMBOLS.get(t[1], t[1]))
            else:
                parts.append(t[1])
        return "".join(parts)

    def _parse_group_nodes(self, style: str | None = None) -> list[etree._Element]:
        tok = self.peek()
        if tok is None:
            return [_m_run("", style=style)]
        if tok[0] == "{":
            self.pop()
            nodes = self.parse_seq(stop_tokens={"}"}, style=style)
            if self.peek() and self.peek()[0] == "}":
                self.pop()
            return nodes if nodes else [_m_run("", style=style)]
        return [self.parse_base_atom(style=style)]

    def parse_atom_with_scripts(self, style: str | None = None) -> etree._Element:
        # Special case: \sum_{sub}^{sup} -> <m:nary>
        tok = self.peek()
        if tok and tok[0] == "CMD" and tok[1] == "sum":
            self.pop()
            sub_nodes: list[etree._Element] = []
            sup_nodes: list[etree._Element] = []
            while self.peek() and self.peek()[0] in ("_", "^"):
                kind = self.pop()[0]
                if kind == "_":
                    sub_nodes = self._parse_group_nodes()
                else:
                    sup_nodes = self._parse_group_nodes()
            nary = _m_el("nary")
            naryPr = _m_el("naryPr")
            naryPr.append(_m_el("chr", val="\u2211"))
            naryPr.append(_m_el("limLoc", val="undOvr"))
            if not sub_nodes:
                naryPr.append(_m_el("subHide", val="1"))
            if not sup_nodes:
                naryPr.append(_m_el("supHide", val="1"))
            nary.append(naryPr)
            sub_el = _m_el("sub")
            for n in sub_nodes:
                sub_el.append(n)
            nary.append(sub_el)
            sup_el = _m_el("sup")
            for n in sup_nodes:
                sup_el.append(n)
            nary.append(sup_el)
            e_el = _m_el("e")
            # Attach next atom as n-ary body if present
            if self.peek() and self.peek()[0] not in ("}", "&"):
                e_el.append(self.parse_atom_with_scripts(style=style))
            nary.append(e_el)
            return nary

        base = self.parse_base_atom(style=style)
        sub_nodes = None
        sup_nodes = None
        while self.peek() and self.peek()[0] in ("_", "^"):
            kind = self.pop()[0]
            if kind == "_":
                sub_nodes = self._parse_group_nodes()
            else:
                sup_nodes = self._parse_group_nodes()

        if sub_nodes is not None and sup_nodes is not None:
            el = _m_el("sSubSup")
            e = _m_el("e")
            e.append(base)
            sub = _m_el("sub")
            for n in sub_nodes:
                sub.append(n)
            sup = _m_el("sup")
            for n in sup_nodes:
                sup.append(n)
            el.extend([e, sub, sup])
            return el
        if sub_nodes is not None:
            el = _m_el("sSub")
            e = _m_el("e")
            e.append(base)
            sub = _m_el("sub")
            for n in sub_nodes:
                sub.append(n)
            el.extend([e, sub])
            return el
        if sup_nodes is not None:
            el = _m_el("sSup")
            e = _m_el("e")
            e.append(base)
            sup = _m_el("sup")
            for n in sup_nodes:
                sup.append(n)
            el.extend([e, sup])
            return el
        return base

    def parse_base_atom(self, style: str | None = None) -> etree._Element:
        tok = self.pop()
        kind, val = tok
        if kind == "{":
            nodes = self.parse_seq(stop_tokens={"}"}, style=style)
            if self.peek() and self.peek()[0] == "}":
                self.pop()
            if len(nodes) == 1:
                return nodes[0]
            # Wrap group inside an OMML invisible container or box
            box = _m_el("box")
            e = _m_el("e")
            for n in nodes:
                e.append(n)
            box.append(e)
            return box

        if kind == "CMD":
            if val == "frac":
                num_nodes = self._parse_group_nodes()
                den_nodes = self._parse_group_nodes()
                f = _m_el("f")
                num = _m_el("num")
                for n in num_nodes:
                    num.append(n)
                den = _m_el("den")
                for n in den_nodes:
                    den.append(n)
                f.extend([num, den])
                return f

            if val in ("mathrm", "text", "operatorname"):
                txt = self._read_group_raw_text()
                return _m_run(txt, style="p")

            if val in ("mathbf", "boldsymbol"):
                txt = self._read_group_raw_text()
                return _m_run(txt, style="b")

            if val == "mathbb":
                txt = self._read_group_raw_text()
                bb_map = {"I": "\U0001d540", "R": "\u211d", "E": "\U0001d53c"}
                return _m_run(bb_map.get(txt, txt), style="p")

            if val == "mathcal":
                txt = self._read_group_raw_text()
                cal_map = {"D": "\U0001d49f"}
                return _m_run(cal_map.get(txt, txt), style="p")

            if val in ("hat", "widehat", "bar"):
                acc_char = "\u0302" if "hat" in val else "\u0304"
                inner = self._parse_group_nodes(style=style)
                acc = _m_el("acc")
                accPr = _m_el("accPr")
                accPr.append(_m_el("chr", val=acc_char))
                acc.append(accPr)
                e = _m_el("e")
                for n in inner:
                    e.append(n)
                acc.append(e)
                return acc

            if val == "left":
                beg = "("
                if self.peek():
                    bt = self.pop()
                    beg = GREEK_AND_SYMBOLS.get(bt[1], bt[1]) if bt[0] == "CMD" else bt[1]
                inner = self.parse_seq(stop_tokens={"\\right"}, style=style)
                end = ")"
                if self.peek() and self.peek()[0] == "CMD" and self.peek()[1] == "right":
                    self.pop()
                    if self.peek():
                        et = self.pop()
                        end = GREEK_AND_SYMBOLS.get(et[1], et[1]) if et[0] == "CMD" else et[1]
                d = _m_el("d")
                dPr = _m_el("dPr")
                dPr.append(_m_el("begChr", val="" if beg == "." else beg))
                dPr.append(_m_el("endChr", val="" if end == "." else end))
                d.append(dPr)
                e = _m_el("e")
                for n in inner:
                    e.append(n)
                d.append(e)
                return d

            if val in ("max", "min", "log"):
                return _m_run(val, style="p")

            sym = GREEK_AND_SYMBOLS.get(val, val)
            return _m_run(sym, style="p" if style == "p" else None)

        if kind == "NUM":
            return _m_run(val, style="p")
        if kind == "OP":
            return _m_run(val, style="p")
        if kind == "&":
            return _m_run("", style="p")
        return _m_run(val, style=style)


def latex_math_to_omml(expr: str, *, is_display: bool = False) -> etree._Element:
    cleaned = expand_macros(expr).strip()
    # Replace LaTeX thousands comma in math like 2{,}000 -> 2,000
    cleaned = cleaned.replace("{,}", ",")
    # Replace \sim with unicode tilde operator
    cleaned = cleaned.replace(r"\sim", "\u223c")
    tokens = _tokenize_math(cleaned)
    parser = MathParser(tokens)
    nodes = parser.parse_seq()
    oMath = _m_el("oMath")
    for n in nodes:
        oMath.append(n)
    if is_display:
        oMathPara = _m_el("oMathPara")
        oMathPara.append(oMath)
        return oMathPara
    return oMath


# ---------------------------------------------------------------------------
# 3. Parse compiled .bbl for exact numbered references
# ---------------------------------------------------------------------------
def clean_bbl_text(raw: str) -> str:
    s = raw.replace("\n", " ")
    s = re.sub(r"\\newblock\s*", " ", s)
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\href\{([^}]*)\}\{([^}]*)\}", r"\2 (\1)", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace(r"{\`i}", "\u00ec").replace(r"\`{i}", "\u00ec").replace(r"{\`{i}}", "\u00ec")
    s = s.replace(r'{\"O}', "\u00d6").replace(r'\"{O}', "\u00d6")
    s = s.replace(r"{\i}", "\u0131")
    s = s.replace(r"\&", "&").replace(r"\_", "_").replace("~", " ").replace("--", "\u2013")
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_bbl(bbl_path: pathlib.Path) -> tuple[dict[str, int], list[tuple[int, str, str]]]:
    txt = bbl_path.read_text(encoding="utf-8")
    # Split on \bibitem
    parts = re.split(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", txt)
    key_to_num: dict[str, int] = {}
    refs: list[tuple[int, str, str]] = []
    idx = 0
    for i in range(1, len(parts), 2):
        key = parts[i].strip()
        body = parts[i + 1]
        body = body.split(r"\end{thebibliography}")[0]
        idx += 1
        key_to_num[key] = idx
        refs.append((idx, key, clean_bbl_text(body)))
    return key_to_num, refs


# ---------------------------------------------------------------------------
# 4. Inline LaTeX cleanup & citation formatting
# ---------------------------------------------------------------------------
def format_cite_numbers(keys_csv: str, key_to_num: dict[str, int]) -> str:
    nums = []
    for k in keys_csv.split(","):
        k = k.strip()
        if k not in key_to_num:
            raise KeyError(f"Unresolved citation key '{k}' not found in compiled .bbl")
        nums.append(key_to_num[k])
    nums = sorted(set(nums))
    # Compress consecutive ranges (sort&compress like natbib)
    ranges: list[str] = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}\u2013{prev}" if prev - start >= 2 else (f"{start}, {prev}" if prev > start else str(start)))
            start = prev = n
    ranges.append(f"{start}\u2013{prev}" if prev - start >= 2 else (f"{start}, {prev}" if prev > start else str(start)))
    return "[" + ", ".join(ranges) + "]"


def preprocess_inline_tex(text: str, key_to_num: dict[str, int]) -> str:
    s = text.replace("\r\n", "\n")
    s = re.sub(r"(?m)^\s*%.*$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\\cite\{([^}]+)\}", lambda m: format_cite_numbers(m.group(1), key_to_num), s)
    s = re.sub(r"\\hyperref\[[^\]]+\]\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\url\{([^}]+)\}", r"\1", s)
    s = s.replace(r"\textsuperscript{*}", "*")
    s = s.replace(r"\textsuperscript{2}", "\u00b2")
    s = s.replace(r"\textsuperscript{a,*}", "a,*").replace(r"\textsuperscript{a}", "a")
    s = s.replace(r"\`{i}", "\u00ec").replace(r"{\`i}", "\u00ec")
    s = s.replace(r"\&", "&").replace(r"\%", "%")
    s = s.replace(r"\ldots", "\u2026").replace(r"\,", "\u2009").replace(r"\ ", " ")
    s = s.replace("~", " ").replace("---", "\u2014").replace("--", "\u2013")
    s = s.replace(r"\!", "")
    # Replace \_ with _ only OUTSIDE math segments ($...$) so KaTeX/OMML keep literal underscores inside math
    out_parts: list[str] = []
    pos = 0
    for m in re.finditer(r"\$([^$]+)\$", s):
        out_parts.append(s[pos : m.start()].replace(r"\_", "_"))
        out_parts.append(m.group(0))
        pos = m.end()
    out_parts.append(s[pos:].replace(r"\_", "_"))
    return "".join(out_parts)


def _replace_tex_style_cmd(s: str, cmd: str, prefix: str, suffix: str) -> str:
    token = f"\\{cmd}{{"
    while True:
        idx = s.find(token)
        if idx < 0:
            break
        inner, end_idx = extract_braced_arg(s, idx + len(token) - 1)
        s = s[:idx] + prefix + inner + suffix + s[end_idx:]
    return s


def tex_to_markdown_inline(text: str, key_to_num: dict[str, int]) -> str:
    s = preprocess_inline_tex(text, key_to_num)
    # Expand macros inside math segments
    def _expand_m(m: re.Match[str]) -> str:
        inner = expand_macros(m.group(1)).replace("{,}", ",")
        return f"${inner}$"
    s = re.sub(r"\$([^$]+)\$", _expand_m, s)
    s = _replace_tex_style_cmd(s, "textbf", "**", "**")
    s = _replace_tex_style_cmd(s, "textit", "*", "*")
    s = _replace_tex_style_cmd(s, "texttt", "`", "`")
    return s


def add_rich_runs_to_docx_para(
    para: Any,
    tex_str: str,
    key_to_num: dict[str, int],
    *,
    base_italic: bool = False,
    base_bold: bool = False,
    font_size: float = 10.0,
) -> None:
    """Emit plain text, nested bold/italic/monospace, and native OMML <m:oMath> into a python-docx paragraph."""
    s = preprocess_inline_tex(tex_str, key_to_num)
    _emit_recursive_docx(para, s, bold=base_bold, italic=base_italic, mono=False, font_size=font_size)


def _emit_recursive_docx(
    para: Any,
    s: str,
    *,
    bold: bool,
    italic: bool,
    mono: bool,
    font_size: float,
) -> None:
    i = 0
    n = len(s)
    buf: list[str] = []

    def flush() -> None:
        if buf:
            txt = "".join(buf)
            buf.clear()
            r = para.add_run(txt)
            r.bold = bold
            r.italic = italic
            r.font.name = "Consolas" if mono else "Times New Roman"
            r.font.size = Pt(font_size - 0.5 if mono else font_size)

    while i < n:
        if s[i] == "$":
            j = s.find("$", i + 1)
            if j > i:
                flush()
                omml = latex_math_to_omml(s[i + 1 : j], is_display=False)
                para._p.append(omml)
                i = j + 1
                continue
        matched_cmd = None
        for cmd in ("textbf", "textit", "texttt"):
            tok = f"\\{cmd}{{"
            if s.startswith(tok, i):
                matched_cmd = cmd
                break
        if matched_cmd:
            flush()
            inner, end_idx = extract_braced_arg(s, i + len(matched_cmd) + 1)
            _emit_recursive_docx(
                para,
                inner,
                bold=bold or (matched_cmd == "textbf"),
                italic=italic or (matched_cmd == "textit"),
                mono=mono or (matched_cmd == "texttt"),
                font_size=font_size,
            )
            i = end_idx
            continue
        buf.append(s[i])
        i += 1
    flush()


# ---------------------------------------------------------------------------
# 5. Parse structured manuscript blocks from LaTeX
# ---------------------------------------------------------------------------
def extract_braced_arg(s: str, start_idx: int) -> tuple[str, int]:
    assert s[start_idx] == "{"
    depth = 0
    i = start_idx
    while i < len(s):
        if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return s[start_idx + 1 : i], i + 1
        i += 1
    raise ValueError("Unmatched brace in LaTeX")


def parse_table_env(env_body: str, key_to_num: dict[str, int]) -> dict[str, Any]:
    cap_m = re.search(r"\\caption\{", env_body)
    caption = ""
    if cap_m:
        caption, _ = extract_braced_arg(env_body, cap_m.end() - 1)
    # Extract tabular rows between \toprule and \bottomrule
    tab_m = re.search(r"\\toprule(.*?)\\bottomrule", env_body, re.S)
    rows: list[list[str]] = []
    if tab_m:
        raw_tab = tab_m.group(1)
        raw_tab = re.sub(r"\\midrule|\\addlinespace\[[^\]]*\]", "", raw_tab)
        for line in raw_tab.split(r"\\"):
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            cells = [c.strip() for c in re.split(r"(?<!\\)&", line)]
            if len(cells) >= 2:
                rows.append(cells)
    # Optional notes after \end{tabular*} or \end{tabularx}
    notes = ""
    nm = re.search(r"\\textit\{Notes:\}\s*(.*?)(?:\\end\{table\*?\}|$)", env_body, re.S)
    if nm:
        note_text = re.sub(r"\\par\s*$", "", nm.group(1).strip()).strip()
        notes = "Notes: " + note_text
    return {"caption": caption, "rows": rows, "notes": notes}


def parse_figure_env(env_body: str) -> dict[str, Any]:
    inc_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", env_body)
    img_rel = inc_m.group(1).strip() if inc_m else ""
    cap_m = re.search(r"\\caption\{", env_body)
    caption = ""
    if cap_m:
        caption, _ = extract_braced_arg(env_body, cap_m.end() - 1)
    return {"image_rel": img_rel, "caption": caption}


def parse_manuscript(tex_path: pathlib.Path, bbl_path: pathlib.Path) -> dict[str, Any]:
    raw = tex_path.read_text(encoding="utf-8")
    key_to_num, refs = parse_bbl(bbl_path)

    # 1. Title
    tm = re.search(r"\\fontsize\{[0-9.]+\}\{[0-9.]+\}\\selectfont\\bfseries\\raggedright\s*(.*?)\\par\}", raw, re.S)
    if not tm:
        raise RuntimeError("Could not extract manuscript title from LaTeX frontmatter.")
    title = preprocess_inline_tex(tm.group(1), key_to_num)

    # 2. Abstract (STRICT single non-empty block between BEGIN_ABSTRACT / END_ABSTRACT)
    abs_matches = re.findall(r"%\s*BEGIN_ABSTRACT\s*(.*?)\s*%\s*END_ABSTRACT", raw, re.S)
    if len(abs_matches) != 1:
        raise RuntimeError(f"Expected exactly 1 BEGIN_ABSTRACT/END_ABSTRACT block; found {len(abs_matches)}.")
    abstract_tex = abs_matches[0].strip()
    if len(abstract_tex) < 100:
        raise RuntimeError("Extracted Abstract is unexpectedly empty or too short.")

    # 3. Keywords
    kw_m = re.search(r"\\textit\{Keywords:\}\\\\\s*(.*?)\}", raw, re.S)
    keywords = [k.strip() for k in kw_m.group(1).split(r"\\") if k.strip()] if kw_m else []

    # 4. Body after \thispagestyle{firstpage} up to \bibliographystyle
    body_start = raw.find(r"\section{")
    body_end = raw.find(r"\bibliographystyle{")
    if body_start < 0 or body_end < 0:
        raise RuntimeError("Could not locate manuscript body boundaries.")
    body = raw[body_start:body_end]

    # Parse body into ordered blocks
    blocks: list[dict[str, Any]] = []
    # Tokenize environments & section headers sequentially
    env_pat = re.compile(
        r"(\\section\*?\{[^}]*\}|\\subsection\*?\{[^}]*\}|"
        r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}|"
        r"\\begin\{table\*?\}.*?\\end\{table\*?\}|"
        r"\\begin\{align\}.*?\\end\{align\}|"
        r"\\begin\{equation\}.*?\\end\{equation\}|"
        r"\\begin\{enumerate\}(?:\[[^\]]*\])?.*?\\end\{enumerate\}|"
        r"\\begin\{itemize\}(?:\[[^\]]*\])?.*?\\end\{itemize\})",
        re.S,
    )

    sec_num = 0
    sub_num = 0
    eq_num = 0
    fig_num = 0
    tab_num = 0

    pos = 0
    for m in env_pat.finditer(body):
        before = body[pos : m.start()]
        for para_raw in re.split(r"\n\s*\n", before):
            p_clean = re.sub(r"(?m)^\s*%.*$", "", para_raw).strip()
            if p_clean:
                blocks.append({"type": "paragraph", "tex": p_clean})

        chunk = m.group(1)
        if chunk.startswith(r"\section*"):
            txt = re.search(r"\\section\*\{([^}]*)\}", chunk).group(1)
            blocks.append({"type": "section_unnumbered", "title": txt})
        elif chunk.startswith(r"\section"):
            sec_num += 1
            sub_num = 0
            txt = re.search(r"\\section\{([^}]*)\}", chunk).group(1)
            blocks.append({"type": "section", "num": sec_num, "title": txt})
        elif chunk.startswith(r"\subsection"):
            sub_num += 1
            txt = re.search(r"\\subsection\{([^}]*)\}", chunk).group(1)
            blocks.append({"type": "subsection", "num": f"{sec_num}.{sub_num}", "title": txt})
        elif chunk.startswith(r"\begin{figure"):
            fig_num += 1
            info = parse_figure_env(chunk)
            blocks.append({"type": "figure", "num": fig_num, **info})
        elif chunk.startswith(r"\begin{table"):
            tab_num += 1
            info = parse_table_env(chunk, key_to_num)
            blocks.append({"type": "table", "num": tab_num, **info})
        elif chunk.startswith(r"\begin{equation}"):
            eq_num += 1
            inner = re.sub(r"\\begin\{equation\}|\\end\{equation\}|\\label\{[^}]*\}", "", chunk).strip()
            blocks.append({"type": "equation", "num": eq_num, "tex": inner})
        elif chunk.startswith(r"\begin{align}"):
            inner = re.sub(r"\\begin\{align\}|\\end\{align\}", "", chunk).strip()
            for line in re.split(r"\\\\", inner):
                has_nonum = (r"\nonumber" in line) or (r"\notag" in line)
                line = re.sub(r"\\label\{[^}]*\}|\\nonumber|\\notag", "", line).strip()
                if line:
                    if not has_nonum:
                        eq_num += 1
                    blocks.append({"type": "equation", "num": None if has_nonum else eq_num, "tex": line.replace("&=", "=").replace("&", "")})
        elif chunk.startswith(r"\begin{enumerate}") or chunk.startswith(r"\begin{itemize}"):
            ordered = chunk.startswith(r"\begin{enumerate}")
            items = [it.strip() for it in re.split(r"\\item\s+", chunk)[1:]]
            cleaned_items = [re.sub(r"\\end\{(?:enumerate|itemize)\}\s*$", "", it).strip() for it in items]
            blocks.append({"type": "list", "ordered": ordered, "items": cleaned_items})
        pos = m.end()

    after = body[pos:]
    for para_raw in re.split(r"\n\s*\n", after):
        p_clean = re.sub(r"(?m)^\s*%.*$", "", para_raw).strip()
        if p_clean and not p_clean.startswith(r"\label"):
            blocks.append({"type": "paragraph", "tex": p_clean})

    # Strip lone \label{...} lines that might slip in as paragraphs
    filtered_blocks = []
    for b in blocks:
        if b["type"] == "paragraph":
            stripped = re.sub(r"\\label\{[^}]*\}", "", b["tex"]).strip()
            if not stripped:
                continue
            b["tex"] = stripped
        filtered_blocks.append(b)

    return {
        "title": title,
        "author": "Anonymous Authors",
        "affiliation": "Affiliation withheld for anonymous peer review",
        "correspondence": "Manuscript prepared for anonymous peer review; author identities, affiliations, and correspondence details are withheld.",
        "keywords": keywords,
        "abstract_tex": abstract_tex,
        "blocks": filtered_blocks,
        "key_to_num": key_to_num,
        "refs": refs,
    }


# ---------------------------------------------------------------------------
# 6. Markdown writer
# ---------------------------------------------------------------------------
def write_markdown(doc_data: dict[str, Any], out_md: pathlib.Path) -> None:
    k2n = doc_data["key_to_num"]
    lines: list[str] = []
    lines.append(f"# {doc_data['title']}")
    lines.append("")
    lines.append(f"**{doc_data['author']}**  ")
    lines.append(f"*{doc_data['affiliation']}*  ")
    lines.append(f"*{doc_data['correspondence']}*")
    lines.append("")
    lines.append(f"**Keywords:** {'; '.join(doc_data['keywords'])}")
    lines.append("")
    lines.append("## Abstract")
    lines.append("")
    lines.append(tex_to_markdown_inline(doc_data["abstract_tex"], k2n))
    lines.append("")

    for b in doc_data["blocks"]:
        t = b["type"]
        if t == "section":
            lines.append(f"## {b['num']}. {tex_to_markdown_inline(b['title'], k2n)}")
            lines.append("")
        elif t == "section_unnumbered":
            lines.append(f"## {tex_to_markdown_inline(b['title'], k2n)}")
            lines.append("")
        elif t == "subsection":
            lines.append(f"### {b['num']}. {tex_to_markdown_inline(b['title'], k2n)}")
            lines.append("")
        elif t == "paragraph":
            lines.append(tex_to_markdown_inline(b["tex"], k2n))
            lines.append("")
        elif t == "list":
            for idx, it in enumerate(b["items"], 1):
                prefix = f"{idx}. " if b["ordered"] else "- "
                lines.append(prefix + tex_to_markdown_inline(it, k2n))
            lines.append("")
        elif t == "equation":
            eq_tex = expand_macros(b["tex"]).replace("{,}", ",")
            tag_str = f" \\tag{{{b['num']}}}" if b["num"] is not None else ""
            lines.append(f"$$\n{eq_tex}{tag_str}\n$$")
            lines.append("")
        elif t == "figure":
            png_rel = b["image_rel"].replace(".pdf", ".png")
            cap = tex_to_markdown_inline(b["caption"], k2n)
            lines.append(f"![Fig. {b['num']}]({png_rel})")
            lines.append("")
            lines.append(f"**Fig. {b['num']}.** {cap}")
            lines.append("")
        elif t == "table":
            cap = tex_to_markdown_inline(b["caption"], k2n)
            lines.append(f"**Table {b['num']}.** {cap}")
            lines.append("")
            if b["rows"]:
                header = [tex_to_markdown_inline(c, k2n) for c in b["rows"][0]]
                lines.append("| " + " | ".join(header) + " |")
                lines.append("| " + " | ".join(["---"] * len(header)) + " |")
                for row in b["rows"][1:]:
                    cells = [tex_to_markdown_inline(c, k2n) for c in row]
                    while len(cells) < len(header):
                        cells.append("")
                    lines.append("| " + " | ".join(cells[: len(header)]) + " |")
                lines.append("")
            if b["notes"]:
                lines.append(f"*{tex_to_markdown_inline(b['notes'], k2n)}*")
                lines.append("")

    lines.append("## References")
    lines.append("")
    for num, _key, text in doc_data["refs"]:
        lines.append(f"[{num}] {text}")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. Word DOCX writer (native OMML + academic styling)
# ---------------------------------------------------------------------------
def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_table_borders(table: Any) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="333333"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="333333"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def write_docx(doc_data: dict[str, Any], root: pathlib.Path, out_docx: pathlib.Path) -> None:
    k2n = doc_data["key_to_num"]
    doc = Document()

    # Page margins (academic standard)
    for sec in doc.sections:
        sec.page_width = Inches(8.27)
        sec.page_height = Inches(11.02)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        sec.top_margin = Inches(0.80)
        sec.bottom_margin = Inches(0.80)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.12

    # Title
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(6)
    rt = p_title.add_run(doc_data["title"])
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(15)
    rt.font.color.rgb = RGBColor(0x11, 0x11, 0x11)

    # Author & affiliation
    p_auth = doc.add_paragraph()
    p_auth.paragraph_format.space_after = Pt(2)
    ra = p_auth.add_run(doc_data["author"])
    ra.font.size = Pt(10.5)
    p_aff = doc.add_paragraph()
    p_aff.paragraph_format.space_after = Pt(2)
    rf = p_aff.add_run(doc_data["affiliation"])
    rf.italic = True
    rf.font.size = Pt(9)
    p_corr = doc.add_paragraph()
    p_corr.paragraph_format.space_after = Pt(6)
    rc = p_corr.add_run(doc_data["correspondence"])
    rc.italic = True
    rc.font.size = Pt(8.5)

    # Keywords
    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.space_after = Pt(6)
    rkl = p_kw.add_run("Keywords: ")
    rkl.bold = True
    rkl.italic = True
    rkl.font.size = Pt(9.5)
    rkv = p_kw.add_run("; ".join(doc_data["keywords"]))
    rkv.font.size = Pt(9.5)

    # Abstract (MANDATORY non-empty block!)
    p_abs_h = doc.add_paragraph()
    p_abs_h.paragraph_format.space_before = Pt(4)
    p_abs_h.paragraph_format.space_after = Pt(3)
    rah = p_abs_h.add_run("Abstract")
    rah.bold = True
    rah.font.size = Pt(11.5)
    rah.font.color.rgb = RGBColor(0x00, 0x5A, 0x8D)

    p_abs = doc.add_paragraph()
    p_abs.paragraph_format.space_after = Pt(8)
    add_rich_runs_to_docx_para(p_abs, doc_data["abstract_tex"], k2n, font_size=9.5)

    # Body blocks
    for b in doc_data["blocks"]:
        t = b["type"]
        if t == "section":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(f"{b['num']}. ")
            r.bold = True
            r.font.size = Pt(11.5)
            r.font.color.rgb = RGBColor(0x00, 0x5A, 0x8D)
            add_rich_runs_to_docx_para(p, b["title"], k2n, font_size=11.5)
            for run in p.runs:
                run.bold = True
                run.font.color.rgb = RGBColor(0x00, 0x5A, 0x8D)
        elif t == "section_unnumbered":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(preprocess_inline_tex(b["title"], k2n))
            r.bold = True
            r.font.size = Pt(11.5)
            r.font.color.rgb = RGBColor(0x00, 0x5A, 0x8D)
        elif t == "subsection":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(f"{b['num']}. ")
            r.italic = True
            r.bold = True
            r.font.size = Pt(10.5)
            add_rich_runs_to_docx_para(p, b["title"], k2n, base_italic=True, font_size=10.5)
            for run in p.runs:
                run.bold = True
        elif t == "paragraph":
            p = doc.add_paragraph()
            add_rich_runs_to_docx_para(p, b["tex"], k2n, font_size=10.0)
        elif t == "list":
            for idx, it in enumerate(b["items"], 1):
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.25)
                p.paragraph_format.space_after = Pt(2.5)
                prefix = f"{idx}. " if b["ordered"] else "\u2022 "
                rp = p.add_run(prefix)
                rp.bold = b["ordered"]
                rp.font.size = Pt(10.0)
                add_rich_runs_to_docx_para(p, it, k2n, font_size=10.0)
        elif t == "equation":
            # OOXML-compliant numbered display equation: borderless 1x3 layout table
            # so <m:oMathPara> is the SOLE math-block child of its <w:p> (zero sibling <w:r> runs).
            eq_tbl = doc.add_table(rows=1, cols=3)
            eq_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            eq_tbl.autofit = False
            tblPr = eq_tbl._tbl.tblPr
            tblPr.append(parse_xml(
                f'<w:tblBorders {nsdecls("w")}>'
                '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
                '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
                "</w:tblBorders>"
            ))
            tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
            col_widths = [Inches(0.60), Inches(5.37), Inches(0.60)]
            for ci, cw in enumerate(col_widths):
                cell = eq_tbl.cell(0, ci)
                cell.width = cw
                tcPr = cell._tc.get_or_add_tcPr()
                tcPr.append(parse_xml(f'<w:vAlign {nsdecls("w")} w:val="center"/>'))
                tcPr.append(parse_xml(
                    f'<w:tcMar {nsdecls("w")}>'
                    '<w:top w:w="25" w:type="dxa"/><w:bottom w:w="25" w:type="dxa"/>'
                    '<w:left w:w="20" w:type="dxa"/><w:right w:w="20" w:type="dxa"/>'
                    "</w:tcMar>"
                ))
            p_eq = eq_tbl.cell(0, 1).paragraphs[0]
            p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_eq.paragraph_format.space_before = Pt(2)
            p_eq.paragraph_format.space_after = Pt(2)
            omml_para = latex_math_to_omml(b["tex"], is_display=True)
            p_eq._p.append(omml_para)

            p_num = eq_tbl.cell(0, 2).paragraphs[0]
            p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p_num.paragraph_format.space_before = Pt(2)
            p_num.paragraph_format.space_after = Pt(2)
            if b["num"] is not None:
                r_num = p_num.add_run(f"({b['num']})")
                r_num.font.name = "Times New Roman"
                r_num.font.size = Pt(9.5)
        elif t == "figure":
            png_path = root / b["image_rel"].replace(".pdf", ".png")
            if not png_path.exists():
                raise FileNotFoundError(f"Missing figure PNG for DOCX embed: {png_path}")
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.paragraph_format.space_after = Pt(3)
            p_img.paragraph_format.keep_with_next = True
            p_img.add_run().add_picture(str(png_path), width=Inches(6.4))

            p_cap = doc.add_paragraph()
            p_cap.paragraph_format.space_after = Pt(8)
            rl = p_cap.add_run(f"Fig. {b['num']}. ")
            rl.bold = True
            rl.font.size = Pt(8.5)
            add_rich_runs_to_docx_para(p_cap, b["caption"], k2n, font_size=8.5)
        elif t == "table":
            p_cap = doc.add_paragraph()
            p_cap.paragraph_format.space_before = Pt(6)
            p_cap.paragraph_format.space_after = Pt(3)
            p_cap.paragraph_format.keep_with_next = True
            rl = p_cap.add_run(f"Table {b['num']}. ")
            rl.bold = True
            rl.font.size = Pt(8.8)
            add_rich_runs_to_docx_para(p_cap, b["caption"], k2n, font_size=8.8)

            if b["rows"]:
                ncols = len(b["rows"][0])
                tbl = doc.add_table(rows=len(b["rows"]), cols=ncols)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                _set_table_borders(tbl)
                for r_idx, row in enumerate(b["rows"]):
                    for c_idx in range(ncols):
                        cell = tbl.cell(r_idx, c_idx)
                        if r_idx == 0:
                            _set_cell_shading(cell, "EDF3F7")
                        cp = cell.paragraphs[0]
                        cp.paragraph_format.space_before = Pt(2)
                        cp.paragraph_format.space_after = Pt(2)
                        txt = row[c_idx] if c_idx < len(row) else ""
                        add_rich_runs_to_docx_para(cp, txt, k2n, font_size=8.0)
                        if r_idx == 0:
                            for run in cp.runs:
                                run.bold = True
            if b["notes"]:
                p_n = doc.add_paragraph()
                p_n.paragraph_format.space_before = Pt(2)
                p_n.paragraph_format.space_after = Pt(6)
                add_rich_runs_to_docx_para(p_n, b["notes"], k2n, base_italic=True, font_size=8.0)

    # References
    p_ref_h = doc.add_paragraph()
    p_ref_h.paragraph_format.space_before = Pt(10)
    p_ref_h.paragraph_format.space_after = Pt(4)
    rrh = p_ref_h.add_run("References")
    rrh.bold = True
    rrh.font.size = Pt(11.5)
    rrh.font.color.rgb = RGBColor(0x00, 0x5A, 0x8D)

    for num, _key, text in doc_data["refs"]:
        p_r = doc.add_paragraph()
        p_r.paragraph_format.left_indent = Inches(0.28)
        p_r.paragraph_format.first_line_indent = Inches(-0.28)
        p_r.paragraph_format.space_after = Pt(2)
        rr = p_r.add_run(f"[{num}] {text}")
        rr.font.size = Pt(8.5)

    doc.save(str(out_docx))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export UARCap v2.3.1 B+ Markdown and OOXML-compliant OMML DOCX from authoritative LaTeX.")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    root = args.root.resolve()
    tex_path = root / "latex" / "UARCap_Manuscript_v3.0_Package2.tex"
    bbl_path = root / "latex" / "UARCap_Manuscript_v3.0_Package2.bbl"
    out_md = root / "UARCap_Manuscript_v3.0_Package2.md"
    out_docx = root / "UARCap_Manuscript_v3.0_Package2.docx"

    doc_data = parse_manuscript(tex_path, bbl_path)
    write_markdown(doc_data, out_md)
    write_docx(doc_data, root, out_docx)
    print(f"Exported synchronized v3.0 companions: {out_md.name}, {out_docx.name} ({len(doc_data['refs'])} refs)")


if __name__ == "__main__":
    main()
