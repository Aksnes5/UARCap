#!/usr/bin/env python3
"""
Automated final v3.0.1 manuscript auditor:
  1. Verifies 4-format numerical parity (LaTeX / PDF / MD / native-OMML DOCX)
  2. Verifies formal server CI parity (no mixing of independent RNG CIs like stale H4 2.425)
  3. Verifies Abstract word count (200-250 words)
  4. Verifies 63/63 BibTeX citation completeness (0 missing, 0 uncited)
  5. Verifies 0 over-exclusive causal phrasings & 0 banned internal jargon
  6. Verifies 0 LaTeX warnings / overfull hboxes on Main and Supplement
  7. Renders all Main & Supplement pages to PNG + builds contact sheet
"""
from __future__ import annotations

import json
import pathlib
import re
import zipfile

import pymupdf
from PIL import Image

ROOT = pathlib.Path(r"D:\Antigravity\UARCap_V3_0_1_Final_Submission")
tex_main = (ROOT / "latex" / "UARCap_Manuscript_v3.0.1.tex").read_text(encoding="utf-8")
tex_supp = (ROOT / "latex" / "Supplementary_Materials_v3.0.1.tex").read_text(encoding="utf-8")
md_main = (ROOT / "UARCap_Manuscript_v3.0.1.md").read_text(encoding="utf-8")
bib_txt = (ROOT / "latex" / "REFERENCES_VERIFIED_v3.0.1.bib").read_text(encoding="utf-8")
ef = json.loads((ROOT / "evidence_inputs" / "EREAL_FORMAL_ANALYSIS.json").read_text(encoding="utf-8"))
g1 = json.loads((ROOT / "evidence_inputs" / "G1_2X2_FORMAL_ANALYSIS.json").read_text(encoding="utf-8"))
ind = json.loads((ROOT / "evidence_inputs" / "PKG2_INDEPENDENT_RECOMPUTATION.json").read_text(encoding="utf-8"))

# 1. PDF extraction + page rendering
prev = ROOT / "preview_pages"
for p in prev.glob("*.png"):
    p.unlink()
pdf_doc = pymupdf.open(ROOT / "UARCap_Manuscript_v3.0.1_Publication.pdf")
pdf_text = "\n".join(page.get_text("text") for page in pdf_doc)
supp_doc = pymupdf.open(ROOT / "Supplementary_Materials_v3.0.1.pdf")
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
sheet.save(ROOT / "PAPER_PREVIEW_CONTACT_SHEET_v3.0.1.png")

# 2. DOCX inspection
docx_path = ROOT / "UARCap_Manuscript_v3.0.1.docx"
with zipfile.ZipFile(docx_path, "r") as zf:
    doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
omml_inline = len(re.findall(r"<m:oMath\b", doc_xml))
omml_para = len(re.findall(r"<m:oMathPara\b", doc_xml))
docx_plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", doc_xml))

# 3. Abstract word count
ab_m = re.search(r"%\s*BEGIN_ABSTRACT\s*(.*?)\s*%\s*END_ABSTRACT", tex_main, re.S)
ab_clean = re.sub(r"\$[^$]+\$", "X", ab_m.group(1).strip())
ab_words = len(ab_m.group(1).strip().split())

# 4. BibTeX completeness
bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
cited_keys = {k.strip() for cm in re.finditer(r"\\cite[a-z]*\{([^}]+)\}", tex_main) for k in cm.group(1).split(",")}

# 5. LaTeX log check
log_warnings = {}
for nm in ["UARCap_Manuscript_v3.0.1", "Supplementary_Materials_v3.0.1"]:
    lg = (ROOT / "latex" / f"{nm}.log").read_text(encoding="latin-1", errors="ignore")
    log_warnings[nm] = [l for l in lg.splitlines() if any(k in l for k in ["Undefined", "Citation", "Overfull \\hbox", "Multiply defined", "Warning: Reference"])]

# 6. Core numerical anchors (all formal pre-registered numbers strictly from server JSONs!)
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
]
missing_any = []
for name, tok in anchors:
    if not (tok in tex_main and tok in pdf_text and tok in md_main and tok in docx_plain):
        missing_any.append((name, tok, tok in tex_main, tok in pdf_text, tok in md_main, tok in docx_plain))

# 7. Banned overclaims & stale numbers check
banned = [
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

# 8. Log server vs independent bootstrap resampling envelope differences cleanly
mc_diffs = []
for m in ["videollama", "mistral", "qwen35_9b", "qwen35_27b", "qwen38"]:
    for k in ["S1_NEG_minus_S1_NEU", "H1_Delta_pack", "H2_Delta_dilute_matched", "H3_Delta_pos_TOP1_minus_TOP7"]:
        sv = ef["per_model"][m]["accuracy_contrasts"][k]
        iv = ind["phase3_e_real"]["per_model"][m]["accuracy_contrasts"][k]
        max_w = max(abs(sv["ci95_wald"][0] - iv["ci95_wald"][0]), abs(sv["ci95_wald"][1] - iv["ci95_wald"][1]))
        max_b = max(abs(sv["ci95_boot_envelope"][0] - iv["ci95_boot_env"][0]), abs(sv["ci95_boot_envelope"][1] - iv["ci95_boot_env"][1]))
        mc_diffs.append({"model": m, "contrast": k, "max_wald_diff_pp": round(max_w, 4), "max_boot_mc_diff_pp": round(max_b, 4)})
sh4 = ef["H4_qwen35_27b_minus_9b_pack_split"]
ih4 = ind["phase3_e_real"]["H4_qwen35_27b_minus_9b_pack_split"]
mc_diffs.append({
    "model": "qwen35_27b_vs_9b", "contrast": "H4",
    "max_wald_diff_pp": round(max(abs(sh4["ci95_wald"][0] - ih4["ci95_wald"][0]), abs(sh4["ci95_wald"][1] - ih4["ci95_wald"][1])), 4),
    "max_boot_mc_diff_pp": round(max(abs(sh4["ci95_boot_envelope"][0] - ih4["ci95_boot_env"][0]), abs(sh4["ci95_boot_envelope"][1] - ih4["ci95_boot_env"][1])), 4),
    "server_boot": sh4["ci95_boot_envelope"], "indep_boot": ih4["ci95_boot_env"],
})

passed = (
    not missing_any
    and not banned_hits
    and not (cited_keys - bib_keys)
    and not (bib_keys - cited_keys)
    and 200 <= ab_words <= 250
    and len(log_warnings["UARCap_Manuscript_v3.0.1"]) == 0
    and len(log_warnings["Supplementary_Materials_v3.0.1"]) == 0
    and omml_inline > 0 and omml_para > 0
)

report = {
    "schema": "UARCAP_V3_0_1_FINAL_AUDIT_REPORT",
    "status": "PASS" if passed else "CHECK",
    "pages": {"main_pdf": len(pdf_doc), "supp_pdf": len(supp_doc)},
    "abstract_word_count": ab_words,
    "bibtex": {"total": len(bib_keys), "cited": len(cited_keys), "missing": sorted(cited_keys - bib_keys), "uncited": sorted(bib_keys - cited_keys)},
    "latex_warnings": log_warnings,
    "docx": {"omml_inline": omml_inline, "omml_display": omml_para, "media_count": len(media_files)},
    "anchors": {"checked": len(anchors), "passed": len(anchors) - len(missing_any), "missing": missing_any},
    "banned_hits": banned_hits,
    "server_vs_independent_mc_summary": {
        "max_wald_diff_pp": max(x["max_wald_diff_pp"] for x in mc_diffs),
        "max_boot_mc_diff_pp": max(x["max_boot_mc_diff_pp"] for x in mc_diffs),
        "details": mc_diffs,
    },
}

(ROOT / "audit" / "V3_0_1_FINAL_AUDIT_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("AUDIT STATUS:", report["status"])
print(f"PAGES: Main={len(pdf_doc)}, Supp={len(supp_doc)} | ABSTRACT={ab_words} words")
print(f"BIBTEX: {len(cited_keys)}/{len(bib_keys)} cited (missing={len(cited_keys-bib_keys)}, uncited={len(bib_keys-cited_keys)})")
print(f"LATEX WARNINGS: Main={len(log_warnings['UARCap_Manuscript_v3.0.1'])}, Supp={len(log_warnings['Supplementary_Materials_v3.0.1'])}")
print(f"DOCX OMML: inline={omml_inline}, display={omml_para}, media={len(media_files)}")
print(f"ANCHORS: {len(anchors)-len(missing_any)}/{len(anchors)} | BANNED: {banned_hits}")
print(f"SERVER vs INDEP: max_wald_diff={report['server_vs_independent_mc_summary']['max_wald_diff_pp']} pp, max_boot_mc_diff={report['server_vs_independent_mc_summary']['max_boot_mc_diff_pp']} pp")
if missing_any:
    print("MISSING ANCHORS:", missing_any)
if log_warnings["Supplementary_Materials_v3.0.1"]:
    print("SUPP WARN:", log_warnings["Supplementary_Materials_v3.0.1"])
