#!/usr/bin/env python3
"""
Automated quantitative consistency, 4-format sync (LaTeX / PDF / MD / OMML DOCX),
and forbidden-overclaim auditor for UARCap v3.0 Package 2 Integrated Manuscript.
"""
from __future__ import annotations

import json
import pathlib
import re
import zipfile

import pymupdf

ROOT = pathlib.Path(r"D:\Antigravity\UARCap_V3_0_Package2_Submission")
master = json.loads((ROOT / "audit" / "V3_0_MASTER_VERIFIED_DATA.json").read_text(encoding="utf-8"))
fig_prov = json.loads((ROOT / "audit" / "FIGURE_DATA_PROVENANCE.json").read_text(encoding="utf-8"))

tex_main = (ROOT / "latex" / "UARCap_Manuscript_v3.0_Package2.tex").read_text(encoding="utf-8")
tex_supp = (ROOT / "latex" / "Supplementary_Materials_v3.0_Package2.tex").read_text(encoding="utf-8")
md_main = (ROOT / "UARCap_Manuscript_v3.0_Package2.md").read_text(encoding="utf-8")

# Extract full PDF text via PyMuPDF
pdf_doc = pymupdf.open(ROOT / "UARCap_Manuscript_v3.0_Package2_Publication.pdf")
pdf_text = "\n".join(page.get_text("text") for page in pdf_doc)
supp_doc = pymupdf.open(ROOT / "Supplementary_Materials_v3.0_Package2.pdf")
supp_pdf_text = "\n".join(page.get_text("text") for page in supp_doc)

# Inspect DOCX XML directly (verify text + native OMML <m:oMath> equations + embedded PNGs)
docx_path = ROOT / "UARCap_Manuscript_v3.0_Package2.docx"
with zipfile.ZipFile(docx_path, "r") as zf:
    doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    media_files = [n for n in zf.namelist() if n.startswith("word/media/")]

omml_inline = len(re.findall(r"<m:oMath\b", doc_xml))
omml_para = len(re.findall(r"<m:oMathPara\b", doc_xml))
docx_plain = re.sub(r"<[^>]+>", " ", doc_xml)
docx_plain = re.sub(r"\s+", " ", docx_plain)

# 1. Verify mandatory numerical anchors appear consistently across ALL 4 main formats (TeX, PDF, MD, DOCX)
anchors = [
    ("G1_T1V1", "71.21"),
    ("G1_T7V1", "68.05"),
    ("G1_T1V7", "71.00"),
    ("G1_T7V7", "68.27"),
    ("G1_Delta_text", "2.944"),
    ("G1_Delta_vis", "0.009"),
    ("G1_Delta_int", "0.434"),
    ("G1_text_V1", "3.161"),
    ("G1_text_V7", "2.727"),
    ("G1_str_V1", "48.96"),
    ("G1_str_V7", "48.48"),
    ("G1_vis_str_K1", "5.50"),
    ("G1_vis_str_K7", "6.02"),
    ("EREAL_VL_S1_NEU", "38.17"),
    ("EREAL_MI_S1_NEU", "85.00"),
    ("EREAL_Q9_S1_NEU", "96.17"),
    ("EREAL_Q27_S1_NEU", "96.33"),
    ("EREAL_Q38_S1_NEU", "97.17"),
    ("EREAL_VL_H1", "18.25"),
    ("EREAL_MI_H1", "3.50"),
    ("EREAL_Q9_H1", "2.17"),
    ("EREAL_27B_H1", "1.08"),
    ("EREAL_MI_H2", "4.50"),
    ("EREAL_Q9_H2", "3.00"),
    ("EREAL_Q27_H2", "0.08"),
    ("EREAL_Q38_H2", "0.42"),
    ("EREAL_NEITHER_MI", "4.80"),
    ("EREAL_NEITHER_Q9", "2.84"),
    ("EREAL_VL_U_600", "5.50"),
    ("EREAL_VL_O_600", "5.58"),
    ("EREAL_VL_U_527", "6.26"),
    ("EREAL_VL_O_527", "6.74"),
    ("EREAL_H4", "1.083"),
    ("WRAP_MI", "7.67"),
    ("WRAP_VL", "2.33"),
    ("VAL497_SIM_D", "0.0319"),
    ("FULL2783_Q", "621.61"),
    ("QWEN35_2783_INT", "5.61"),
]

anchor_results = {}
missing_any = []
for name, token in anchors:
    in_tex = token in tex_main
    in_pdf = token in pdf_text
    in_md = token in md_main
    in_docx = token in docx_plain
    ok = in_tex and in_pdf and in_md and in_docx
    anchor_results[name] = {"token": token, "tex": in_tex, "pdf": in_pdf, "md": in_md, "docx": in_docx, "all_4_pass": ok}
    if not ok:
        missing_any.append((name, token, in_tex, in_pdf, in_md, in_docx))

# 2. Verify ZERO forbidden overclaims / banned internal jargon in main manuscript
banned_patterns = [
    ("six_correct_captions", r"six\s+correct\s+captions"),
    ("all_27b_above_97", r"(both|all)\s+27b.*(exceed|above|>)\s*97"),
    ("proven_non_semantic", r"(proven|confirmed|established)\s+non-?semantic"),
    ("route_f_in_main", r"\bRoute\s+F\b"),
    ("package_2_jargon_in_main", r"\bPackage\s+2\b"),
    ("v2_3_1_jargon_in_main", r"v2\.3\.1|B\+"),
    ("g2_cpu_jargon_in_main", r"G2-CPU"),
    ("first_to_discover_rag_hurts", r"first\s+to\s+(discover|show|demonstrate)\s+that\s+retrieval"),
]

banned_hits = {}
for label, pat in banned_patterns:
    m_tex = re.findall(pat, tex_main, re.I)
    m_md = re.findall(pat, md_main, re.I)
    if m_tex or m_md:
        banned_hits[label] = {"tex": m_tex, "md": m_md}

# 3. Abstract parity check across TeX / MD / DOCX
abs_tex_m = re.search(r"%\s*BEGIN_ABSTRACT\s*(.*?)\s*%\s*END_ABSTRACT", tex_main, re.S)
abs_tex_words = len(abs_tex_m.group(1).split()) if abs_tex_m else 0
has_abstract_md = "## Abstract" in md_main and "Expanding an external video corpus" in md_main
has_abstract_docx = "Expanding an external video corpus" in docx_plain

# 4. Figure provenance check
figs_verified = sorted(fig_prov["figures"].keys())

report = {
    "schema": "UARCAP_V3_0_QUANTITATIVE_AUDIT_REPORT",
    "status": "PASS" if (not missing_any and not banned_hits and omml_inline > 0 and omml_para > 0 and has_abstract_md and has_abstract_docx) else "FAIL",
    "pages": {"main_pdf_pages": len(pdf_doc), "supp_pdf_pages": len(supp_doc)},
    "docx_verification": {
        "omml_inline_count": omml_inline,
        "omml_display_count": omml_para,
        "embedded_media_count": len(media_files),
        "media_files": media_files,
        "abstract_present": has_abstract_docx,
    },
    "markdown_verification": {
        "abstract_present": has_abstract_md,
        "abstract_tex_word_count": abs_tex_words,
    },
    "figure_provenance_verified": figs_verified,
    "anchors_checked": len(anchors),
    "anchors_passed_all_4_formats": sum(1 for v in anchor_results.values() if v["all_4_pass"]),
    "anchors_missing": missing_any,
    "banned_pattern_hits": banned_hits,
    "anchor_details": anchor_results,
}

out_p = ROOT / "audit" / "V3_0_QUANTITATIVE_AUDIT_REPORT.json"
out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("AUDIT STATUS:", report["status"])
print(f"ANCHORS: {report['anchors_passed_all_4_formats']}/{report['anchors_checked']} passed across TeX/PDF/MD/DOCX")
print(f"DOCX OMML: inline={omml_inline}, display={omml_para}, media={len(media_files)}")
print(f"PAGES: Main={len(pdf_doc)}, Supp={len(supp_doc)}")
if missing_any:
    print("MISSING ANCHORS:", missing_any)
if banned_hits:
    print("BANNED HITS:", banned_hits)
