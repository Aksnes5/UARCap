"""Comprehensive OOXML + PyMuPDF link-target audit + high-res PNG render for UARCap V3.0."""

from __future__ import annotations

import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import pymupdf

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
DELIVERY = BASE / "delivery_v3.0"
SCRIPTS = BASE / "scripts"
RENDER_DIR = BASE / "rendered_slides_v30"
RENDER_DIR.mkdir(parents=True, exist_ok=True)

AUDIT = json.loads((SCRIPTS / "v30_audit.json").read_text(encoding="utf-8"))

MAIN_PPTX = DELIVERY / "UARCap_姜老师专题汇报_V3.0_主讲版.pptx"
FULL_PPTX = DELIVERY / "UARCap_姜老师专题汇报_V3.0_完整含备用页版.pptx"
MAIN_PDF  = DELIVERY / "UARCap_姜老师专题汇报_V3.0_主讲版.pdf"
FULL_PDF  = DELIVERY / "UARCap_姜老师专题汇报_V3.0_完整含备用页版.pdf"

EXPECTED_TOTAL = 50
EXPECTED_MAIN_PDF_PAGES = 40
EXPECTED_LINKS = 54
EXPECTED_HIDDEN = [7, 10, 13, 15, 16, 18, 19, 20, 27, 28]


def audit_pptx_ooxml(path: Path, expect_hidden: list[int], label: str):
    print(f"\n=== OOXML AUDIT: {label} ({path.name}) ===")
    with zipfile.ZipFile(path, "r") as z:
        pres = ET.fromstring(z.read("ppt/presentation.xml"))
        rels = ET.fromstring(z.read("ppt/_rels/presentation.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        sld_ids = [el for el in pres.iter() if el.tag.endswith("sldId")]
        assert len(sld_ids) == EXPECTED_TOTAL, f"Expected {EXPECTED_TOTAL} slides, got {len(sld_ids)}"

        sequential_ok = True
        hidden_found = []
        link_count = 0
        highlight_count = 0
        tooltip_count = 0
        bad_text = []

        for pos, el in enumerate(sld_ids, 1):
            rid = el.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rmap[rid]
            expected_target = f"slides/slide{pos}.xml"
            if target != expected_target:
                sequential_ok = False
                print(f"  [NON-SEQ] pos {pos}: {target} (expected {expected_target})")

            sroot = ET.fromstring(z.read(f"ppt/{target}"))
            if sroot.attrib.get("show") == "0":
                hidden_found.append(pos)

            text_blob = "".join(t.text or "" for t in sroot.iter() if t.tag.endswith("}t"))
            for pat in ("答疑使用", "向姜老师", "Watchdog", "预算账本"):
                if pat in text_blob:
                    bad_text.append((pos, pat))

            for hl in sroot.iter():
                if hl.tag.endswith("}hlinkClick"):
                    link_count += 1
                    if hl.attrib.get("highlightClick") == "1":
                        highlight_count += 1
                    if hl.attrib.get("tooltip"):
                        tooltip_count += 1

        print(f"  Sequential slide1..slide{EXPECTED_TOTAL} XML order: {sequential_ok}")
        print(f"  Hidden slides ({len(hidden_found)}): {hidden_found} (expected {expect_hidden})")
        print(f"  hlinkClick total={link_count} | highlightClick=1: {highlight_count} | tooltip: {tooltip_count}")
        print(f"  Forbidden text hits: {bad_text}")
        assert sequential_ok, f"{label}: slide XML numbering not sequential!"
        assert hidden_found == expect_hidden, f"{label}: hidden mismatch {hidden_found} vs {expect_hidden}"
        assert link_count == EXPECTED_LINKS, f"{label}: expected {EXPECTED_LINKS} links, got {link_count}"
        assert not bad_text, f"{label}: forbidden text hits: {bad_text}"


def audit_pdfs():
    print(f"\n=== PDF AUDIT: {MAIN_PDF.name} ===")
    doc_m = pymupdf.open(str(MAIN_PDF))
    assert len(doc_m) == EXPECTED_MAIN_PDF_PAGES, f"Main PDF expected {EXPECTED_MAIN_PDF_PAGES} pages, got {len(doc_m)}"
    m_links = sum(len(pg.get_links()) for pg in doc_m)
    m_text = "\n".join(pg.get_text("text") for pg in doc_m)
    assert m_links == 0, f"Main PDF should have 0 dead links, got {m_links}"
    m_compact = "".join(m_text.split())
    for must_have in (
        "面向大规模外部知识库的视频字幕检索增强方法研究",
        "五条扩库链验证",
        "从单条相关性转向集合效用",
        "Scale-QDPP",
        "从视觉相似度监督转向真实字幕生成效用监督",
        "二、下一步验证重点与向老师请教",
        "详见完整版P7·C1", "详见完整版P27·B6", "详见完整版P28·B7",
        "完整版P7", "完整版P28",
    ):
        assert must_have in m_compact, f"Main PDF missing expected text: {must_have}"
    for must_not in ("答疑使用", "向姜老师", "完整检索证据→C1", "查看C1→", "查看B7→"):
        assert must_not not in m_compact, f"Main PDF still contains unwanted string: {must_not}"
    print(f"  Main PDF PASS: pages={EXPECTED_MAIN_PDF_PAGES}, dead_links=0, all static Full-PDF page badges & V3.0 content verified!")

    # Render ALL key Main PDF pages (every new/modified slide + static-badge pages + new appendices!)
    mat = pymupdf.Matrix(2.0, 2.0)
    # Main PDF page mapping:
    # 1..23 = S01..S23; 24 = A1; 36 = A13; 37 = A14; 38 = A15; 39 = A16; 40 = A17
    render_main_pages = [1, 5, 8, 11, 13, 17, 18, 19, 20, 21, 22, 23, 24, 36, 37, 38, 39, 40]
    for pno in render_main_pages:
        doc_m[pno - 1].get_pixmap(matrix=mat, alpha=False).save(str(RENDER_DIR / f"main_pdf_p{pno:02d}.png"))
    doc_m.close()

    print(f"\n=== PDF AUDIT: {FULL_PDF.name} ===")
    doc_f = pymupdf.open(str(FULL_PDF))
    assert len(doc_f) == EXPECTED_TOTAL, f"Full PDF expected {EXPECTED_TOTAL} pages, got {len(doc_f)}"

    exp_by_page = {}
    for lnk in AUDIT["links"]:
        exp_by_page.setdefault(int(lnk["src_phys"]), []).append(int(lnk["dst_phys"]))

    tot_f_links = 0
    for pno in range(1, EXPECTED_TOTAL + 1):
        pg = doc_f[pno - 1]
        got_dsts = sorted(lnk["page"] + 1 for lnk in pg.get_links() if "page" in lnk)
        exp_dsts = sorted(exp_by_page.get(pno, []))
        tot_f_links += len(got_dsts)
        assert got_dsts == exp_dsts, f"Full PDF page {pno}: got link targets {got_dsts}, expected {exp_dsts}"
        txt = pg.get_text("text")
        for pat in ("答疑使用", "向姜老师"):
            assert pat not in txt, f"Full PDF page {pno} still contains {pat}"

    assert tot_f_links == EXPECTED_LINKS, f"Full PDF expected {EXPECTED_LINKS} internal links, got {tot_f_links}"
    print(f"  Full PDF PASS: pages={EXPECTED_TOTAL}, internal_links={EXPECTED_LINKS}/{EXPECTED_LINKS} exact page-target match!")

    # Render key Full PDF pages (S18 w/ pills, hidden B6/B7, A1 w/ pills)
    for pno in (26, 27, 28, 34):
        doc_f[pno - 1].get_pixmap(matrix=mat, alpha=False).save(str(RENDER_DIR / f"full_pdf_p{pno:02d}.png"))
    doc_f.close()
    print(f"Rendered {len(render_main_pages) + 4} high-res 2x inspection PNGs to {RENDER_DIR}")


if __name__ == "__main__":
    audit_pptx_ooxml(MAIN_PPTX, EXPECTED_HIDDEN, "MAIN_HIDDEN_PPTX")
    audit_pptx_ooxml(FULL_PPTX, [], "FULL_UNHIDDEN_PPTX")
    audit_pdfs()
    print("\nALL V3.0 OOXML + PDF AUDITS PASSED 100%!")
