"""Build UARCap V3.0 PPTX = 23 Main Slides + 10 Adjacent Hidden Backup Slides (C1-C3, B1-B7) + 17 Appendix Slides = 50 slides.
- Strictly inherits V2.5 visual system (16:9 white canvas, add_chrome_v21, NAVY/BLUE/ORANGE/GREEN/TEAL, flat geometry, zero shadows)
- Preserves V2.5 S02-S17 background, real cases, full statistics & framework (TOTAL_MAIN=23)
- Updates S01 Cover to V3.0 method-oriented title & subtitle
- Compresses V2.5 S18-S23 QFES exploration into 1 summary slide (S18) + moves full charts & case diagnostics to Appendix A13-A14 (plus hidden B6/B7 right after S18)
- Adds 4 new V3.0 slides (S19 5-chain scaling, S20 P8A set complementarity, S21 Scale-QDPP, S22 real-generation feedback learning) + rewritten S23 dual-column summary
- Adds 3 new V3.0 Appendix tables (A15 5-chain full table, A16 P8A small-DB/test2990 + P8B/P6, A17 GitHub provenance & live server status)
- Wires ALL 54 bidirectional internal PowerPoint slide-jump hyperlinks (ppaction://hlinksldjump) strictly topmost
- Produces staged hidden PPTX (`_tmp_v30_built.pptx`), static-badge Main-PDF source (`_tmp_v30_main_pdf_source.pptx`), and `v30_audit.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from ppt_helpers_v2 import (
    NAVY, BLUE, BLUE_DARK, ORANGE, ORANGE_DK, ORANGE_TN,
    GREEN, GREEN_TN, RED, RED_DK, RED_TN, TEAL, TEAL_TN,
    WHITE, new_presentation,
)
from ppt_nav_helpers import (
    add_nav_pill, attach_slide_jump, convert_nav_pill_to_static_pdf_badge,
)
from v24_speech_and_notes import get_v24_snapshot_meta
from codex_audit_loader import load_codex_audit_bundle
from v30_speech_and_notes import build_v30_script_entries, get_v30_extra_backup_specs
import build_v24_main_part1 as m1
from build_v30_main_part2 import build_v30_main_part2
from v24_backup_evidence_data import get_v24_backup_specs
from build_v24_backup_slides import build_v24_backup_slide
from build_v25_extra_backups import build_v25_backup_b6, build_v25_backup_b7
from build_v30_appendix import build_v30_appendix

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
LIVE_ORIG = BASE / "source_repo" / "research" / "uarcap_v3_live_status"
RCA = LIVE_ORIG / "retrieval_case_analysis"
DELIVERY_V30 = BASE / "delivery_v3.0"
DELIVERY_V30.mkdir(parents=True, exist_ok=True)

STAGED_PPTX = SCRIPT_DIR / "_tmp_v30_built.pptx"
TMP_MAIN_PDF_PPTX = SCRIPT_DIR / "_tmp_v30_main_pdf_source.pptx"
OUT_AUDIT = SCRIPT_DIR / "v30_audit.json"

TOTAL_SLIDES = 50
TOTAL_MAIN = 23

# Exact physical 1-based slide indices in the 50-slide deck
BACKUP_PHYS_MAP = {
    "C1": 7,
    "C2": 10,
    "C3": 13,
    "B1": 15,
    "B2": 16,
    "B3": 18,
    "B4": 19,
    "B5": 20,
    "B6": 27,
    "B7": 28,
}

MAIN_SPEECH_BACKUP_HINTS = {
    5:  "【现场查证提示】如果老师询问机器人案例的完整 Top-5 检索原文，可点击右上角“完整检索证据 → C1”进入备用页 C1。",
    6:  "【现场查证提示】如果老师询问机器人案例的完整 Top-5 检索原文与 k=1/5/7 对比，可点击右上角“完整检索证据 → C1”进入备用页 C1。",
    7:  "【现场查证提示】如果老师询问骆驼案例的完整 Top-5 原文及 Raw#1→R7 重排序细节，可点击右上角“完整检索证据 → C2”进入备用页 C2。",
    8:  "【现场查证提示】如果老师追问骆驼案例 k=7 第 7 条具体内容或全部 Top-5 原文，可点击右上角“完整检索证据 → C2”进入备用页 C2。",
    9:  "【现场查证提示】如果老师询问排球案例的完整 Top-5 与 k=7 被动句原形，可点击右上角“完整检索证据 → C3”进入备用页 C3。",
    10: "【现场查证提示】如果老师询问排球案例两库完整 Top-5 原文及 k=7 补充证据，可点击右上角“完整检索证据 → C3”进入备用页 C3。",
    11: "【现场查证提示】如果老师询问具体检索内容：奥巴马演讲点击左卡进入备用页 B1，颜料罐广告点击左卡进入备用页 B2，骆驼案例点击左卡进入备用页 C2。",
    12: "【现场查证提示】如果老师询问具体检索内容：拳击沙袋点击该行进入备用页 B3，手工折纸剑点击进入备用页 B4，心理学访谈点击进入备用页 B5。",
    18: "【现场深挖提示】本页右上角提供直达按钮，可随时跳转“标准化机制 → B6”或“配对区间详情 → B7”；完整 QFES 图表与案例轨迹已归档至附录 A13–A14。",
}


def _reorder_slides(prs, new_zero_based_order: list[int]):
    sldIdLst = prs.slides._sldIdLst
    elems = list(sldIdLst)
    assert len(elems) == len(new_zero_based_order), f"Order len mismatch: {len(elems)} vs {len(new_zero_based_order)}"
    assert sorted(new_zero_based_order) == list(range(len(elems))), "Order must be a permutation"
    for el in elems:
        sldIdLst.remove(el)
    for idx in new_zero_based_order:
        sldIdLst.append(elems[idx])


def _append_note(slide, hint: str):
    cur = slide.notes_slide.notes_text_frame.text.strip()
    if hint not in cur:
        slide.notes_slide.notes_text_frame.text = cur + "\n\n" + hint


def _patch_inherited_part1(sl_s01, sl_s08, sl_s11):
    """Surgical updates on inherited S01 (V3.0 cover), S08 (Camel k=1 polish), and S11 (V3.0 D/CF transition)."""
    # 1. Update S01 Cover cleanly while keeping 100% identical V2.5 geometry, fonts & colors
    repl_s01 = {
        "大规模外部检索库为何未能\n提升视频字幕生成性能？": "面向大规模外部知识库的\n视频字幕检索增强方法研究",
        "真实案例拆解、全测试集统计与 VideoUFO FULL 句内筛选（QFES）完整正式实验": "扩库收益验证、知识集合互补性与生成反馈驱动的检索学习",
        "检索库从 MSR-VTT（6.5K）扩至 VideoUFO（109 万）后，同模型字幕评分反而偏低。": "将外部知识库扩至百万级后，常规检索未能稳定转化为字幕提升，亟需面向扩库场景的原创检索方法。",
        "结合案例与全量统计剖析成因，重点汇报 VideoUFO FULL（k=5、k=7）完整 QFES 对照与新认识。": "保留案例统计并压缩 QFES 总结，重点汇报五链扩库、集合互补、Scale-QDPP 与生成反馈学习。",
        "40 例": "5 条扩库链",
        "结构化抽样对比案例": "10K→500K 重复验证全正",
        "160 张": "+1.20 / +1.53",
        "原视频真实抽帧画面": "百万级低冗余组合收益 (k5/k7)",
        "k=5 & k=7 完整": "Scale-QDPP",
        "VideoUFO FULL 正式对照全部完成": "下一代方法代码就绪 · 待 GPU 实测",
    }
    for sh in sl_s01.shapes:
        if not sh.has_text_frame:
            continue
        full_txt = sh.text_frame.text
        if full_txt in repl_s01:
            # Preserve exact run formatting on first paragraph/run
            p0 = sh.text_frame.paragraphs[0]
            if p0.runs:
                new_t = repl_s01[full_txt]
                if "\n" in new_t and len(sh.text_frame.paragraphs) == 2:
                    parts = new_t.split("\n", 1)
                    sh.text_frame.paragraphs[0].runs[0].text = parts[0]
                    for extra_r in sh.text_frame.paragraphs[0].runs[1:]:
                        extra_r.text = ""
                    sh.text_frame.paragraphs[1].runs[0].text = parts[1]
                    for extra_r in sh.text_frame.paragraphs[1].runs[1:]:
                        extra_r.text = ""
                else:
                    p0.runs[0].text = new_t
                    for extra_r in p0.runs[1:]:
                        extra_r.text = ""
            continue
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                if r.text in repl_s01:
                    r.text = repl_s01[r.text]

    # 2. S08 Camel k=1 polish (inherited from V2.5)
    for sh in sl_s08.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if "VideoUFO 则是 Top-5 全部覆盖 camel（2.27）。" in r.text:
                        r.text = r.text.replace(
                            "VideoUFO 则是 Top-5 全部覆盖 camel（2.27）。",
                            "VideoUFO 则是 Top-5 全覆盖 camel（2.27）；另 MSR k=1 亦曾生成 camel。",
                        )

    # 3. S11 optional D/CF note transition polish for V3.0
    for sh in sl_s11.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if "本次汇报按计划聚焦 QFES 句内筛选，暂不展开 D/CF。" in r.text:
                        r.text = r.text.replace(
                            "本次汇报按计划聚焦 QFES 句内筛选，暂不展开 D/CF。",
                            "本次汇报聚焦扩库验证与下一代集合检索方法，暂不展开 D/CF。",
                        )


def main():
    dist = json.loads((RCA / "RETRIEVAL_DISTRIBUTION_STATS.json").read_text(encoding="utf-8"))
    all_cases = json.loads((RCA / "ALL_CASES.json").read_text(encoding="utf-8"))["cases"]
    ev_manifest = json.loads((RCA / "EVIDENCE_MANIFEST.json").read_text(encoding="utf-8"))
    chart_data = json.loads((SCRIPT_DIR / "chart_data.json").read_text(encoding="utf-8"))
    v30_data = json.loads((SCRIPT_DIR / "v30_verified_data.json").read_text(encoding="utf-8"))
    snap = get_v24_snapshot_meta()
    bundle = load_codex_audit_bundle()
    script_entries = build_v30_script_entries(snap, bundle, v30_data)
    case_backup_specs = get_v24_backup_specs()
    extra_backup_specs = get_v30_extra_backup_specs(bundle)

    data = {
        "dist": dist,
        "all_cases": all_cases,
        "cases_by_id": {c["video_id"]: c for c in all_cases},
        "ev_manifest": ev_manifest,
        "chart_data": chart_data,
        "v30_data": v30_data,
        "snap": snap,
        "bundle": bundle,
        "script_entries": script_entries,
        "kf_dir": RCA / "keyframes",
        "chart_dir": BASE / "charts_v2",
        "chart_v21_s19": BASE / "charts_v21" / "v21_chart_s19_qfes_dev300.png",
        "chart_v22_dir": BASE / "charts_v22",
        "chart_v24_dir": BASE / "charts_v24",
        "chart_v25_dir": BASE / "charts_v25",
        "chart_v30_dir": BASE / "charts_v30",
        "p0_chart_path": BASE / "charts" / "chart_app_p0_scaling.png",
    }

    prs = new_presentation()

    # ------------------------------------------------------------------
    # Step 1: Build 23 Main Slides (indices 0..22)
    # ------------------------------------------------------------------
    m1.TOTAL_MAIN = TOTAL_MAIN
    m1.build_v24_main_part1(prs, data)
    _patch_inherited_part1(prs.slides[0], prs.slides[7], prs.slides[10])
    build_v30_main_part2(prs, data)
    assert len(prs.slides) == TOTAL_MAIN, f"Expected {TOTAL_MAIN} main slides, got {len(prs.slides)}"
    main_slides = {i + 1: prs.slides[i] for i in range(TOTAL_MAIN)}

    # ------------------------------------------------------------------
    # Step 2: Build 10 Hidden Backup Slides (indices 23..32)
    # ------------------------------------------------------------------
    backup_slides = {}
    backup_btns = {}
    backup_orig_idx = {}

    for sp in case_backup_specs:
        code = sp["code"]
        orig_i = len(prs.slides)
        sl, btns = build_v24_backup_slide(
            prs, sp, data["cases_by_id"][sp["video_id"]],
            data["kf_dir"], phys_idx=BACKUP_PHYS_MAP[code], total_phys=TOTAL_SLIDES,
            include_qa_tag=False,
        )
        backup_slides[code] = sl
        backup_btns[code] = btns
        backup_orig_idx[code] = orig_i

    b6_spec, b7_spec = extra_backup_specs
    backup_orig_idx["B6"] = len(prs.slides)
    sl_b6, btns_b6 = build_v25_backup_b6(
        prs, b6_spec, data["chart_v25_dir"], phys_idx=BACKUP_PHYS_MAP["B6"], total_phys=TOTAL_SLIDES
    )
    backup_slides["B6"] = sl_b6; backup_btns["B6"] = btns_b6

    backup_orig_idx["B7"] = len(prs.slides)
    sl_b7, btns_b7 = build_v25_backup_b7(
        prs, b7_spec, data["chart_v25_dir"], phys_idx=BACKUP_PHYS_MAP["B7"], total_phys=TOTAL_SLIDES
    )
    backup_slides["B7"] = sl_b7; backup_btns["B7"] = btns_b7

    # ------------------------------------------------------------------
    # Step 3: Build V3.0 Appendix A1-A17 (indices 33..49)
    # ------------------------------------------------------------------
    sl_a1, a1_jump_btns = build_v30_appendix(prs, data, case_backup_specs, BACKUP_PHYS_MAP)
    assert len(prs.slides) == TOTAL_SLIDES, f"Expected {TOTAL_SLIDES} total slides, got {len(prs.slides)}"

    # ------------------------------------------------------------------
    # Step 4: Reorder slides into exact 50-slide adjacent physical order:
    #   S1..S6(1..6), C1(7), S7..S8(8..9), C2(10), S9..S10(11..12), C3(13),
    #   S11(14), B1(15), B2(16), S12(17), B3(18), B4(19), B5(20),
    #   S13..S18(21..26), B6(27), B7(28), S19..S23(29..33), A1..A17(34..50)
    # ------------------------------------------------------------------
    new_order = (
        list(range(0, 6))                                   # S01..S06 (phys 1..6)
        + [backup_orig_idx["C1"]]                           # C1       (phys 7)
        + list(range(6, 8))                                 # S07..S08 (phys 8..9)
        + [backup_orig_idx["C2"]]                           # C2       (phys 10)
        + list(range(8, 10))                                # S09..S10 (phys 11..12)
        + [backup_orig_idx["C3"]]                           # C3       (phys 13)
        + [10]                                              # S11      (phys 14)
        + [backup_orig_idx["B1"], backup_orig_idx["B2"]]    # B1, B2   (phys 15..16)
        + [11]                                              # S12      (phys 17)
        + [backup_orig_idx["B3"], backup_orig_idx["B4"], backup_orig_idx["B5"]]  # B3..B5 (phys 18..20)
        + list(range(12, 18))                               # S13..S18 (phys 21..26)
        + [backup_orig_idx["B6"], backup_orig_idx["B7"]]    # B6, B7   (phys 27..28)
        + list(range(18, 23))                               # S19..S23 (phys 29..33)
        + list(range(33, 50))                               # A1..A17  (phys 34..50)
    )
    _reorder_slides(prs, new_order)

    slide_to_phys = {id(sl): idx for idx, sl in enumerate(prs.slides, 1)}
    for code, expected_phys in BACKUP_PHYS_MAP.items():
        actual_phys = slide_to_phys[id(backup_slides[code])]
        assert actual_phys == expected_phys, f"Backup {code} expected phys {expected_phys}, got {actual_phys}"
    assert slide_to_phys[id(sl_a1)] == 34, f"A1 expected phys 34, got {slide_to_phys[id(sl_a1)]}"

    # ------------------------------------------------------------------
    # Step 5: Add clickable nav pills on main slides + sync notes (54 links total!)
    # ------------------------------------------------------------------
    link_registry = []
    main_pdf_static_targets = []

    def _add_main_btn(main_num, left, top, w, h, label, target_code, fill, tc, border, static_label):
        src = main_slides[main_num]
        tgt = backup_slides[target_code]
        dst_p = slide_to_phys[id(tgt)]
        tip = f"放映模式点击跳转至 {target_code}（完整版第 {dst_p} 页）"
        sh = add_nav_pill(
            src, left, top, w, h, label=label, target_slide=tgt,
            fill=fill, text_color=tc, border=border, border_pt=0.9, font_size=9.2,
            tooltip=tip,
        )
        main_pdf_static_targets.append((sh, static_label))
        link_registry.append({
            "src_label": f"S{main_num:02d}",
            "src_phys": slide_to_phys[id(src)],
            "btn_text": label,
            "dst_label": target_code,
            "dst_phys": dst_p,
        })

    # S05..S12 -> C1..C3, B1..B5 (12 links)
    for m in (5, 6):
        _add_main_btn(m, 10.90, 0.10, 1.93, 0.29, "完整检索证据 → C1", "C1", RED_TN, RED_DK, RED,
                      f"详见完整版 P{BACKUP_PHYS_MAP['C1']} · C1")
    for m in (7, 8):
        _add_main_btn(m, 10.90, 0.10, 1.93, 0.29, "完整检索证据 → C2", "C2", GREEN_TN, GREEN, GREEN,
                      f"详见完整版 P{BACKUP_PHYS_MAP['C2']} · C2")
    for m in (9, 10):
        _add_main_btn(m, 10.90, 0.10, 1.93, 0.29, "完整检索证据 → C3", "C3", TEAL_TN, TEAL, TEAL,
                      f"详见完整版 P{BACKUP_PHYS_MAP['C3']} · C3")
    _add_main_btn(11, 4.52, 1.54, 1.62, 0.28, "颜料罐证据 B2 →", "B2", WHITE, RED_DK, RED,
                  f"完整版 P{BACKUP_PHYS_MAP['B2']} · B2")
    _add_main_btn(11, 4.52, 3.48, 1.62, 0.28, "奥巴马证据 B1 →", "B1", WHITE, ORANGE_DK, ORANGE,
                  f"完整版 P{BACKUP_PHYS_MAP['B1']} · B1")
    _add_main_btn(11, 4.52, 5.20, 1.62, 0.28, "骆驼证据 C2 →", "C2", WHITE, GREEN, GREEN,
                  f"完整版 P{BACKUP_PHYS_MAP['C2']} · C2")
    _add_main_btn(12, 7.46, 1.16, 1.66, 0.28, "完整检索证据 → B3", "B3", WHITE, GREEN, GREEN,
                  f"完整版 P{BACKUP_PHYS_MAP['B3']} · B3")
    _add_main_btn(12, 7.46, 2.84, 1.66, 0.28, "完整检索证据 → B4", "B4", WHITE, BLUE_DARK, BLUE,
                  f"完整版 P{BACKUP_PHYS_MAP['B4']} · B4")
    _add_main_btn(12, 7.46, 4.52, 1.66, 0.28, "完整检索证据 → B5", "B5", WHITE, NAVY, NAVY,
                  f"完整版 P{BACKUP_PHYS_MAP['B5']} · B5")

    # S18 (compressed QFES summary) -> B6 & B7 (2 links)
    _add_main_btn(18, 8.85,  0.10, 1.93, 0.29, "标准化机制 → B6", "B6", ORANGE_TN, ORANGE_DK, ORANGE,
                  f"详见完整版 P{BACKUP_PHYS_MAP['B6']} · B6")
    _add_main_btn(18, 10.90, 0.10, 1.93, 0.29, "配对区间详情 → B7", "B7", TEAL_TN, TEAL, TEAL,
                  f"详见完整版 P{BACKUP_PHYS_MAP['B7']} · B7")

    for m_num, hint in MAIN_SPEECH_BACKUP_HINTS.items():
        _append_note(main_slides[m_num], hint)

    # ------------------------------------------------------------------
    # Step 6: Wire ALL 10 Backup Slides (30 links) + Appendix A1 (10 links) = 54 total!
    # ------------------------------------------------------------------
    all_backup_specs = case_backup_specs + extra_backup_specs
    for sp in all_backup_specs:
        code = sp["code"]
        src = backup_slides[code]
        btns = backup_btns[code]

        tgt_ret = main_slides[sp["return_main"]]
        ret_p = slide_to_phys[id(tgt_ret)]
        attach_slide_jump(src, btns["return_btn"], tgt_ret,
                          tooltip=f"返回主讲页 S{sp['return_main']:02d}（完整版第 {ret_p} 页）")
        link_registry.append({
            "src_label": code, "src_phys": slide_to_phys[id(src)],
            "btn_text": btns["return_btn"].text_frame.text,
            "dst_label": f"S{sp['return_main']:02d}", "dst_phys": ret_p,
        })

        nxt_code = sp["next_backup"]
        tgt_nxt = sl_a1 if nxt_code == "A1" else backup_slides[nxt_code]
        nxt_p = slide_to_phys[id(tgt_nxt)]
        attach_slide_jump(src, btns["next_btn"], tgt_nxt,
                          tooltip=f"跳转至 {nxt_code}（完整版第 {nxt_p} 页）")
        link_registry.append({
            "src_label": code, "src_phys": slide_to_phys[id(src)],
            "btn_text": btns["next_btn"].text_frame.text,
            "dst_label": nxt_code, "dst_phys": nxt_p,
        })

        tgt_cont = main_slides[sp["continue_main"]]
        cont_p = slide_to_phys[id(tgt_cont)]
        attach_slide_jump(src, btns["continue_btn"], tgt_cont,
                          tooltip=f"继续正常汇报 S{sp['continue_main']:02d}（完整版第 {cont_p} 页）")
        link_registry.append({
            "src_label": code, "src_phys": slide_to_phys[id(src)],
            "btn_text": btns["continue_btn"].text_frame.text,
            "dst_label": f"S{sp['continue_main']:02d}", "dst_phys": cont_p,
        })

    for code, btn in a1_jump_btns.items():
        tgt = backup_slides[code]
        dst_p = slide_to_phys[id(tgt)]
        attach_slide_jump(sl_a1, btn, tgt,
                          tooltip=f"放映模式点击跳转至 {code}（完整版第 {dst_p} 页）")
        main_pdf_static_targets.append((btn, f"完整版 P{dst_p}"))
        link_registry.append({
            "src_label": "A1", "src_phys": slide_to_phys[id(sl_a1)],
            "btn_text": btn.text_frame.text,
            "dst_label": code, "dst_phys": dst_p,
        })

    # Save staged hidden PPTX
    prs.save(str(STAGED_PPTX))
    print(f"SUCCESS: Saved staged {STAGED_PPTX} ({STAGED_PPTX.stat().st_size:,} bytes)")
    print(f"Total slides: {len(prs.slides)} ({TOTAL_MAIN} Main + 10 Hidden Backup + 17 Appendix)")

    # ------------------------------------------------------------------
    # Step 7: Automated Redline, Integrity & Hygiene Audit
    # ------------------------------------------------------------------
    hidden_phys = [i for i, sl in enumerate(prs.slides, 1) if sl._element.get("show") == "0"]
    missing_notes = [
        i for i, sl in enumerate(prs.slides, 1)
        if not (sl.has_notes_slide and sl.notes_slide.notes_text_frame.text.strip())
    ]

    forbidden = [
        "能观察到什么", "还不能证明什么", "未证明", "不作必然因果归因",
        "口径边界", "严格实验纪律", "绝不声称", "三个不能等同",
        "不能证明", "未经验证", "视觉过滤机制", "核心机制",
        "零接触", "完全未观察", "从未使用的",
        "k=7 全组完结", "4 条广告", "四条广告",
        "总 29 词", "总 58 词", "（58 词）",
        "引发漂移", "引发", "印证", "导致",
        "57 项", "57个",
        "答疑使用", "向姜老师",
        "Watchdog", "预算账本",
    ]
    redline_hits = {k: [] for k in forbidden}
    main_slide_phys = sorted(slide_to_phys[id(sl)] for sl in main_slides.values())
    main_only_forbidden = ["S3a", "S3b", "S4 阶段"]
    for k in main_only_forbidden:
        redline_hits[f"[MAIN_ONLY]{k}"] = []

    for i, sl in enumerate(prs.slides, 1):
        texts = []
        for sh in sl.shapes:
            if sh.has_text_frame:
                texts.append(sh.text_frame.text)
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        texts.append(cell.text_frame.text)
        if sl.has_notes_slide:
            texts.append(sl.notes_slide.notes_text_frame.text)
        blob = " ".join(texts)
        for pat in forbidden:
            if pat in blob:
                redline_hits[pat].append(f"PhysSlide {i}")
        if i in main_slide_phys:
            for pat in main_only_forbidden:
                if pat in blob:
                    redline_hits[f"[MAIN_ONLY]{pat}"].append(f"PhysSlide {i}")

    print(f"Hidden slides ({len(hidden_phys)}): {hidden_phys} (Expected: {sorted(BACKUP_PHYS_MAP.values())})")
    assert hidden_phys == sorted(BACKUP_PHYS_MAP.values()), "Hidden slide indices mismatch!"
    print(f"Missing speaker notes: {missing_notes}")
    assert not missing_notes, "Some slides are missing notes!"
    print(f"Total internal slide-jump hyperlinks wired: {len(link_registry)}")
    assert len(link_registry) == 54, f"Expected 54 hyperlinks, got {len(link_registry)}"

    bad_hits = {k: v for k, v in redline_hits.items() if v}
    if bad_hits:
        print("REDLINE HITS:", bad_hits)
        raise SystemExit(f"Redline audit failed with hits: {bad_hits}")
    else:
        print(f"ALL {len(forbidden) + len(main_only_forbidden)} V3.0 REDLINE & HYGIENE PATTERNS HAVE ZERO HITS ACROSS ALL {TOTAL_SLIDES} SLIDES + NOTES!")

    audit_obj = {
        "staged_pptx_path": str(STAGED_PPTX),
        "pptx_bytes": STAGED_PPTX.stat().st_size,
        "total_slides": len(prs.slides),
        "main_slides": TOTAL_MAIN,
        "appendix_slides": 17,
        "visible_slides": len(prs.slides) - len(hidden_phys),
        "hidden_backup_slides": hidden_phys,
        "backup_phys_map": BACKUP_PHYS_MAP,
        "a1_phys_index": slide_to_phys[id(sl_a1)],
        "total_links": len(link_registry),
        "links": link_registry,
        "redline_hits": bad_hits,
        "v30_commits": v30_data["commits"],
    }
    OUT_AUDIT.write_text(json.dumps(audit_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved audit to {OUT_AUDIT}")

    # ------------------------------------------------------------------
    # Step 8: Build clean Main-PDF-only source PPTX (static Full-PDF page badges,
    # ZERO dead clickable-looking jump buttons in the 40-page Main PDF!)
    # ------------------------------------------------------------------
    for sh, static_lbl in main_pdf_static_targets:
        convert_nav_pill_to_static_pdf_badge(sh, static_lbl, font_size=8.6)
    for sh in sl_a1.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if "放映模式点击一键直达" in r.text:
                        r.text = r.text.replace("放映模式点击一键直达", "页码对应完整含备用页版 PDF")
                    elif "放映模式点击按钮可一键直达" in r.text:
                        r.text = "主讲版 PDF 已跳过 10 张隐藏备用页（无内部跳转）；如需查阅完整 Top-5 原文或 B6/B7 深挖页，请打开《完整含备用页版.pdf》对应页码。"
                    elif r.text.strip() == "直达案例页":
                        r.text = "完整版页码"
        if sh.has_table:
            hdr_cell = sh.table.cell(0, 5)
            for p in hdr_cell.text_frame.paragraphs:
                for r in p.runs:
                    if "点右侧直达" in r.text:
                        r.text = r.text.replace("点右侧直达", "页码见右侧")
    prs.save(str(TMP_MAIN_PDF_PPTX))
    print(f"SUCCESS: Saved Main-PDF static-badge source {TMP_MAIN_PDF_PPTX} ({TMP_MAIN_PDF_PPTX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
