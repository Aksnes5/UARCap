#!/usr/bin/env python3
"""
Automated final v3.0.2 manuscript auditor:
  1. Verifies 4-format numerical parity (LaTeX / PDF / MD / native-OMML DOCX) incl. new Section 6.1 decomposition anchors
  2. Verifies zero banned overclaims / invented buzzwords (e.g., 'double-masking', 'strong correlation')
  3. Verifies Abstract word count (<= 255 words, crisp), 63/63 BibTeX citations, 0 LaTeX warnings on Main & Supplement
  4. Verifies exact 5-model x 4-group H2 identity residuals (< 1e-12)
  5. Renders all Main & Supplement pages to PNG + builds contact sheet
"""
from __future__ import annotations

import json
import pathlib
import re
import zipfile

import pymupdf
from PIL import Image

ROOT = pathlib.Path(r"D:\Antigravity\UARCap_V3_0_2_Final_Submission")
tex_main = (ROOT / "latex" / "UARCap_Manuscript_v3.0.2.tex").read_text(encoding="utf-8")
tex_supp = (ROOT / "latex" / "Supplementary_Materials_v3.0.2.tex").read_text(encoding="utf-8")
md_main = (ROOT / "UARCap_Manuscript_v3.0.2.md").read_text(encoding="utf-8")
bib_txt = (ROOT / "latex" / "REFERENCES_VERIFIED_v3.0.2.bib").read_text(encoding="utf-8")
dec = json.loads((ROOT / "audit" / "EREAL_EXPLORATORY_PAIRED_DECOMPOSITION.json").read_text(encoding="utf-8"))

# 1. PDF extraction + page rendering
prev = ROOT / "preview_pages"
for p in prev.glob("*.png"):
    p.unlink()
pdf_doc = pymupdf.open(ROOT / "UARCap_Manuscript_v3.0.2_Publication.pdf")
pdf_text = "\n".join(page.get_text("text") for page in pdf_doc)
supp_doc = pymupdf.open(ROOT / "Supplementary_Materials_v3.0.2.pdf")
supp_pdf_text = "\n".join(page.get_text("text") for page in supp_doc)

thumbs = []
for i, page in enumerate(pdf_doc, 1):
    out = prev / f"main_p{i:02d}.png"
    page.get_pixmap(dpi=180).save(str(out))
    thumbs.append(Image.open(out).resize((520, 693)))
for i, page in enumerate(supp_doc, 1):
    page.get_pixmap(dpi=180).save(str(prev / f"supp_p{i:02d}.png"))

cols = 4
rows = (len(thumbs) + cols - 1) // cols
sheet = Image.new("RGB", (cols * 540 + 20, rows * 713 + 20), (242, 244, 246))
for idx, im in enumerate(thumbs):
    r, c = divmod(idx, cols)
    sheet.paste(im, (20 + c * 540, 20 + r * 713))
sheet.save(ROOT / "PAPER_PREVIEW_CONTACT_SHEET_v3.0.2.png")

# 2. DOCX inspection
docx_path = ROOT / "UARCap_Manuscript_v3.0.2.docx"
with zipfile.ZipFile(docx_path, "r") as zf:
    doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
omml_inline = len(re.findall(r"<m:oMath\b", doc_xml))
omml_para = len(re.findall(r"<m:oMathPara\b", doc_xml))
docx_plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", doc_xml))

# 3. Abstract word count
ab_m = re.search(r"%\s*BEGIN_ABSTRACT\s*(.*?)\s*%\s*END_ABSTRACT", tex_main, re.S)
ab_words = len(ab_m.group(1).strip().split())

# 4. BibTeX completeness
bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
cited_keys = {k.strip() for cm in re.finditer(r"\\cite[a-z]*\{([^}]+)\}", tex_main) for k in cm.group(1).split(",")}

# 5. LaTeX log check
log_warnings = {}
for nm in ["UARCap_Manuscript_v3.0.2", "Supplementary_Materials_v3.0.2"]:
    lg = (ROOT / "latex" / f"{nm}.log").read_text(encoding="latin-1", errors="ignore")
    log_warnings[nm] = [l for l in lg.splitlines() if any(k in l for k in ["Undefined", "Citation", "Overfull \\hbox", "Multiply defined", "Warning: Reference"])]

# 6. Core + v3.0.2 decomposition numerical anchors (49 anchors across all 4 formats!)
anchors = [
    ("G1_T1V1", "71.21"), ("G1_T7V1", "68.05"), ("G1_T1V7", "71.00"), ("G1_T7V7", "68.27"),
    ("G1_Delta_text", "2.944"), ("G1_Delta_vis", "0.009"), ("G1_Delta_int", "0.434"),
    ("G1_text_V1", "3.161"), ("G1_text_V7", "2.727"),
    ("G1_str_V1", "48.96"), ("G1_str_V7", "48.48"), ("G1_vis_str_K1", "5.50"), ("G1_vis_str_K7", "6.02"),
    ("EREAL_VL_S1_NEU", "38.17"), ("EREAL_MI_S1_NEU", "85.00"), ("EREAL_Q9_S1_NEU", "96.17"),
    ("EREAL_Q27_S1_NEU", "96.33"), ("EREAL_Q38_S1_NEU", "97.17"),
    ("EREAL_VL_H1", "18.25"), ("EREAL_MI_H1", "3.50"), ("EREAL_Q9_H1", "2.17"), ("EREAL_27B_H1", "1.08"),
    ("EREAL_MI_H2", "4.50"), ("EREAL_Q9_H2", "3.00"), ("EREAL_Q27_H2", "0.08"), ("EREAL_Q38_H2", "0.42"),
    ("EREAL_NEITHER_MI", "4.80"), ("EREAL_NEITHER_Q9", "2.84"),
    ("EREAL_VL_U_600", "5.50"), ("EREAL_VL_O_600", "5.58"), ("EREAL_VL_U_527", "6.26"), ("EREAL_VL_O_527", "6.74"),
    ("EREAL_H4", "1.083"), ("EREAL_H4_SERVER_HI", "2.389"),
    ("WRAP_MI", "7.67"), ("WRAP_VL", "2.33"),
    ("VAL497_SIM_D", "0.0319"), ("FULL2783_Q", "621.61"), ("QWEN35_2783_INT", "5.61"),
    # New v3.0.2 Section 6.1 decomposition anchors
    ("DEC_VL_GNEU", "10.583"), ("DEC_VL_GNEG", "10.500"),
    ("DEC_VL_VICTIM_REC", "34.03"), ("DEC_VL_VICTIM_H2", "9.583"),
    ("DEC_VL_BOTHWRONG_NEU", "21.88"), ("DEC_VL_BOTHWRONG_NEG", "10.25"), ("DEC_VL_BOTHWRONG_H2", "7.000"),
    ("DEC_Q9_GNEG", "1.917"), ("DEC_Q9_SHARE_NEG", "63.9"), ("DEC_Q9_SHARE_NEU", "36.1"),
]
missing_any = []
for name, tok in anchors:
    if not (tok in tex_main and tok in pdf_text and tok in md_main and tok in docx_plain):
        missing_any.append((name, tok, tok in tex_main, tok in pdf_text, tok in md_main, tok in docx_plain))

# 7. Banned overclaims, invented buzzwords, & stale numbers
banned = [
    ("double_masking_buzzword", r"double[- ]masking"),
    ("strong_correlation_misclaim", r"strong\s+(positive\s+)?(paired\s+)?correlation"),
    ("stale_h4_2425", r"2\.425"),
    ("entire_loss", r"entire\s+loss"),
    ("strictly_localized_text", r"strictly\s+to\s+external\s+text"),
    ("primary_h1_h2_h3", r"Primary\s+\$H_1\$,\s+\$H_2\$,\s+and\s+\$H_3\$\s+families"),
    ("six_correct_captions", r"six\s+correct\s+captions"),
    ("all_27b_above_97", r"(both|all)\s+27b.*(exceed|above|>)\s*97"),
    ("proven_non_semantic", r"(proven|confirmed|established)\s+non-?semantic"),
    ("route_f_in_main", r"\bRoute\s+F\b"),
    ("package_2_jargon", r"\bPackage\s+2\b"),
    ("v2_3_1_jargon", r"v2\.3\.1|B\+"),
    ("g2_cpu_jargon", r"G2-CPU"),
]
banned_hits = {}
for lbl, pat in banned:
    ht = re.findall(pat, tex_main, re.I)
    hm = re.findall(pat, md_main, re.I)
    if ht or hm:
        banned_hits[lbl] = {"tex": ht, "md": hm}

max_resid = max(md["identity_residuals_pp"]["H2_sum_minus_exact_mean"] for md in dec["models"].values())

passed = (
    not missing_any
    and not banned_hits
    and not (cited_keys - bib_keys)
    and not (bib_keys - cited_keys)
    and 200 <= ab_words <= 255
    and len(log_warnings["UARCap_Manuscript_v3.0.2"]) == 0
    and len(log_warnings["Supplementary_Materials_v3.0.2"]) == 0
    and omml_inline > 0 and omml_para > 0
    and max_resid < 1e-12
)

report = {
    "schema": "UARCAP_V3_0_2_FINAL_AUDIT_REPORT",
    "status": "PASS" if passed else "CHECK",
    "pages": {"main_pdf": len(pdf_doc), "supp_pdf": len(supp_doc)},
    "abstract_word_count": ab_words,
    "bibtex": {"total": len(bib_keys), "cited": len(cited_keys), "missing": sorted(cited_keys - bib_keys), "uncited": sorted(bib_keys - cited_keys)},
    "latex_warnings": log_warnings,
    "docx": {"omml_inline": omml_inline, "omml_display": omml_para, "media_count": len(media_files)},
    "anchors": {"checked": len(anchors), "passed": len(anchors) - len(missing_any), "missing": missing_any},
    "banned_hits": banned_hits,
    "max_decomposition_identity_residual_pp": max_resid,
}

(ROOT / "audit" / "V3_0_2_FINAL_AUDIT_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("AUDIT STATUS:", report["status"])
print(f"PAGES: Main={len(pdf_doc)}, Supp={len(supp_doc)} | ABSTRACT={ab_words} words")
print(f"BIBTEX: {len(cited_keys)}/{len(bib_keys)} cited (missing={len(cited_keys-bib_keys)}, uncited={len(bib_keys-cited_keys)})")
print(f"LATEX WARNINGS: Main={len(log_warnings['UARCap_Manuscript_v3.0.2'])}, Supp={len(log_warnings['Supplementary_Materials_v3.0.2'])}")
print(f"DOCX OMML: inline={omml_inline}, display={omml_para}, media={len(media_files)}")
print(f"ANCHORS: {len(anchors)-len(missing_any)}/{len(anchors)} | BANNED: {banned_hits} | MAX_RESID={max_resid:.2e}")
if missing_any:
    print("MISSING ANCHORS:", missing_any)
if log_warnings["UARCap_Manuscript_v3.0.2"] or log_warnings["Supplementary_Materials_v3.0.2"]:
    print("LATEX WARNS:", log_warnings)
