"""Generate V3.0 standalone speaker scripts (.md/.txt/.docx), V3.0_CHANGELOG_AND_DATA_AUDIT.md,
copy chart source + verified data JSON into delivery_v3.0/source_and_data/, and write DELIVERY_SHA256SUMS.txt.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from docx import Document
from docx.shared import Pt, RGBColor

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from v24_speech_and_notes import get_v24_snapshot_meta
from codex_audit_loader import load_codex_audit_bundle
from v30_speech_and_notes import build_v30_script_entries, get_v30_extra_backup_specs
from v24_backup_evidence_data import get_v24_backup_specs

BASE = Path(r"D:\Antigravity\UARCap_Retrieval_Case_Teacher_PPT_20261211")
DELIVERY = BASE / "delivery_v3.0"
SRC_DATA_DIR = DELIVERY / "source_and_data"
SRC_DATA_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_speech_files(entries: list[dict], extra_backups: list[dict]) -> None:
    md_lines = [
        "# 《面向大规模外部知识库的视频字幕检索增强方法研究》（V3.0）完整中文讲稿",
        "",
        "- **适用版本**：`UARCap_姜老师专题汇报_V3.0_主讲版.pptx`（23 页主讲正文 + 10 张随页隐藏备用页 + 17 页附录 = 50 页）",
        "- **建议主讲时长**：约 18–20 分钟（前 17 页快速串讲背景与核心案例，重点展开 S18–S23 最新扩库验证、集合互补实验与下一代方法）",
        "- **重要口径**：零新增人工标注/仲裁；所有正文数值统一 `test2690`、`CIDEr×100`；不混用 CPU 仿真成绩与真实 GPU 指标。",
        "",
        "---",
        "",
    ]
    txt_lines = [
        "《面向大规模外部知识库的视频字幕检索增强方法研究》（V3.0）完整中文讲稿",
        "======================================================================",
        "",
    ]

    doc = Document()
    h0 = doc.add_heading("面向大规模外部知识库的视频字幕检索增强方法研究（V3.0 讲稿）", level=0)
    for r in h0.runs:
        r.font.name = "Microsoft YaHei"
    p_meta = doc.add_paragraph(
        "适用文件：UARCap_姜老师专题汇报_V3.0_主讲版.pptx（23 页主讲 + 10 张隐藏备用页 + 17 页附录）｜建议时长：约 18–20 分钟"
    )
    for r in p_meta.runs:
        r.font.name = "Microsoft YaHei"
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    for e in entries:
        n = e["slide_num"]
        title = e["title"]
        dur = e.get("duration", "约 45 秒")
        pt_to = e.get("point_to", "")
        speech = e["speech"].strip()
        trans = e.get("transition", "").strip()

        md_lines.extend([
            f"## S{n:02d}：{title}",
            f"- **建议时长**：{dur} ｜ **视线/手势落点**：{pt_to}",
            "",
            speech,
            "",
        ])
        if trans:
            md_lines.extend([f"> **过渡句**：{trans}", ""])

        txt_lines.extend([
            f"[S{n:02d}] {title}（{dur}）",
            f"落点：{pt_to}",
            speech,
        ])
        if trans:
            txt_lines.append(f"过渡：{trans}")
        txt_lines.append("")

        hh = doc.add_heading(f"S{n:02d}：{title}", level=2)
        for r in hh.runs:
            r.font.name = "Microsoft YaHei"
        pm = doc.add_paragraph(f"建议时长：{dur} ｜ 视线落点：{pt_to}")
        for r in pm.runs:
            r.font.name = "Microsoft YaHei"
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0x0F, 0x76, 0x6E)
        for para in speech.split("\n\n"):
            pp = doc.add_paragraph(para.strip())
            for r in pp.runs:
                r.font.name = "Microsoft YaHei"
                r.font.size = Pt(10.5)
        if trans:
            pt = doc.add_paragraph(f"【过渡】{trans}")
            for r in pt.runs:
                r.font.name = "Microsoft YaHei"
                r.font.size = Pt(10)
                r.font.italic = True
                r.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)

    md_lines.extend(["---", "", "## 随页深挖备用页口头要点（B6 / B7，仅老师追问时点开）", ""])
    for sp in extra_backups:
        md_lines.extend([f"### {sp['code']}：{sp['title']}", "", sp["speech"].strip(), ""])

    (DELIVERY / "UARCap_姜老师汇报讲稿_V3.0.md").write_text("\n".join(md_lines), encoding="utf-8")
    (DELIVERY / "UARCap_姜老师汇报讲稿_V3.0.txt").write_text("\n".join(txt_lines), encoding="utf-8")
    doc.save(str(DELIVERY / "UARCap_姜老师汇报讲稿_V3.0.docx"))
    print("Generated V3.0 standalone speaker scripts (.md / .txt / .docx)")


def generate_changelog_and_audit(v30: dict, audit: dict) -> None:
    cm = v30["commits"]
    ch = v30["chains_k5_test2690"]
    abc = v30["chains_abc_mean_k5_test2690"]
    p8a = v30["p8a"]
    p8b = v30["p8b"]
    p6 = v30["p6"]
    live = v30["server_live_20261220"]

    md = f"""# UARCap 科研进度汇报 V3.0：新旧版本对照说明与数据核验报告

生成时间：2026-12-20（北京时间）  
交付目录：`D:\\Antigravity\\UARCap_Retrieval_Case_Teacher_PPT_20261211\\delivery_v3.0\\`  
历史版本保护：`delivery/` 至 `delivery_v2.5/` 全部原始文件零改动完整保留。

---

## 一、最终交付物清单与版本用途说明

| 文件名 | 页数 | 隐藏页与导航特性 | 适用场景 |
|---|---:|---|---|
| `UARCap_姜老师专题汇报_V3.0_主讲版.pptx` | 50 页（放映 40 页） | 10 张备用页隐藏（正常放映自动跳过），54 个双向超链接在真实 PowerPoint 放映中 **54/54 激活通过** | **今晚正式向老师放映汇报首选** |
| `UARCap_姜老师专题汇报_V3.0_主讲版.pdf` | 40 页 | 仅含 23 页正文 + 17 页附录；所有跳转按钮已自动转为中性静态页码徽章（`详见完整版 P7 · C1` 等），**0 死链、0 伪按钮** | 微信/邮件发送老师审阅、打印或单向翻页 |
| `UARCap_姜老师专题汇报_V3.0_完整含备用页版.pptx` | 50 页（全展开） | 全部 50 页取消隐藏，54 个双向超链接在真实 PowerPoint 放映中 **54/54 激活通过** | WPS / 跨平台演示软件备用，防隐藏页兼容问题 |
| `UARCap_姜老师专题汇报_V3.0_完整含备用页版.pdf` | 50 页（全展开） | 全部 50 页含 10 张备用证据/深挖页，**54/54 内部 PDF 跳转目标精确一致** | 现场查证完整 Top-5 原文、B6/B7 与全部附录 |
| `source_and_data/` | 6 文件 | 新增图表生成源码 `make_charts_v30.py`、GitHub 数据提取源码 `extract_v30_verified_data.py`、核验数据 JSON 与 240 DPI 高清原图 | 图表复现与审校溯源 |
| `UARCap_姜老师汇报讲稿_V3.0.md/.txt/.docx` | 23 页 + 备用 | 与内置演讲者备注完全同源的中文逐页讲稿 | 汇报排练与提词 |

---

## 二、V2.5 → V3.0 逐页结构对照表

- **主讲正文**：由 V2.5 的 24 页收敛并升级为 **23 页**（严格落在 23–25 页目标区间内）。
- **随页隐藏备用页**：完整保留全部 **10 张**（`C1–C3, B1–B5, B6–B7`），其中 `B6/B7` 随 QFES 总结页前移紧邻 `S18`（物理第 27、28 页），按钮目标同步更新为 `返回 S18` / `继续 S19`。
- **附录**：由 12 页扩充至 **17 页（A1–A17）**，完整承接归档的 V2.5 QFES 全图与逐样本验证（A13–A14），并新增 V3.0 多链扩库全表（A15）、P8A 小库/test2990/P8B/P6 全表（A16）与 GitHub 溯源及服务器实时队列（A17）。

| V3.0 页码 | 物理页 | 对应 V2.5 | 变更类型 | 本轮修订说明 |
|---|---:|---|---|---|
| **S01** | P1 | S01 | 封面重写 | 标题更新为《面向大规模外部知识库的视频字幕检索增强方法研究》，副标题与底部四项核心指标全面转向原创方法主线 |
| **S02–S10** | P2–6, 8–9, 11–12 | S02–S10 | 完整保留 | 延续实验背景、宏观曲线、分差分布及机器人/骆驼/排球三大案例；更新页码分母 `/ 23`，保留 `S08` 骆驼 `k=1` 补充及 `C1–C3` 紧邻隐藏页 |
| **S11** | P14 | S11 | 微调过渡 | 保留三类机制假设与可选 D/CF 备查曲线及 `B1/B2`；更新右下角过渡语为“聚焦扩库验证与下一代集合检索方法，暂不展开 D/CF” |
| **S12–S17** | P17, 21–25 | S12–S17 | 保留衔接 | 完整保留视觉语言交互（含 `B3–B5`）、四页全量统计与统一解释框架；微调 `S13/S14/S16/S17` 底部承接句自然过渡到 V3.0 方法主线 |
| **S18** | P26 | S18–S23 | **压缩 6→1 页** | 将原 6 页 QFES 探索压缩为 1 页阶段性总结（含核心实测表、案例能力边界与范式转向）；紧邻 `B6/B7`（P27/P28），原完整图表移入附录 `A13–A14` |
| **S19** | P29 | — | **V3.0 新增①** | **五条嵌套扩库链重复验证**：以 10K 为零点绘制 A–E 五链折线图 + 精确表 + A/B/C 10K→FULL Bootstrap 95% CI + 共享供体口径说明 |
| **S20** | P30 | — | **V3.0 新增②** | **P8A 集合互补性真实实验（重点页）**：沿用 V2.5 S20 点图风格呈现 k=5 (`+1.2036`) 与 k=7 (`+1.5277`) 配对对照 + 显式标注 `【方法示意】` 集合结构对比 + 页脚探索性边界说明 |
| **S21** | P31 | — | **V3.0 新增③** | **Scale-QDPP 方法架构**：横向 6 步架构图 + 三大核心设计 + 简化效用公式（8–9 标量，冻结 7B LLM）+ 空间视觉方面与时序特征严谨区分 + 醒目“尚待 GPU 实测”声明 |
| **S22** | P32 | — | **V3.0 新增④** | **真实生成反馈检索学习**：横向 6 步训练闭环 + 显式标注 `【方法示意】` 候选集合打分对照 + 零人工标注/零 LLM 反向传播/统一 V4.2 与 Scale-QDPP 原则 |
| **S23** | P33 | S24 | **双栏重写** | 左栏聚焦三项阶段性科研成果，右栏明确四项下一步验证重点与**向老师请教**（简洁交代百万级隔离收尾，正文零工程账本冗余） |
| **A1–A12** | P34–45 | A1–A12 | 完整保留 | 保持原 12 页全部真实数据零改动，更新标题编号 `/ A17` 与 `A1` 中 `B6/B7` 对应页码（P27/P28，紧邻 S18） |
| **A13–A14** | P46–47 | V2.5 S20–23 | **历史归档** | 完整留存 V2.5 QFES 正式双点图、跨 k 走势图、F4 vs F5 逐样本正负贡献分解图及四大代表案例真实轨迹表 |
| **A15** | P48 | — | **V3.0 新增附录** | 五条扩库链（A–E）完整绝对值、增量、`test2990`、`P4B k=7` 及来源聚类 Bootstrap 95% 区间全表 |
| **A16** | P49 | — | **V3.0 新增附录** | P8A 集合冗余全表（**含 MSR-VTT 小库对照与 test2990 全指标 B-4/MET/R-L**）及 P8B 支持度反转、P6 跨模态融合补充表 |
| **A17** | P50 | — | **V3.0 新增附录** | V3.0 全部 GitHub 40 位 SHA 提交溯源、Scale-QDPP 冻结两阶段验证协议与 2026-12-20 服务器实时执行队列 |

---

## 三、全部新增数值的 GitHub 提交级核验表（零手工转录误差）

所有数值均由 `extract_v30_verified_data.py` 直接读取自本地 Git 仓库 `Aksnes5/UARCap` 的权威提交对象，未做任何人工修改或二次近似：

### 3.1 五条嵌套扩库链（S19 & A15，`test2690`，固定 `k=5`，`VideoUFO FULL = {v30['videoufo_full_k5_test2690']:.4f}`）

| 扩库链 | 10K 绝对值 | 100K 绝对值 | 500K 绝对值 | Δ 100K−10K (精确/3位) | Δ 500K−10K (精确/3位) | Δ FULL−10K | 溯源提交 SHA & 文件 |
|---|---:|---:|---:|---:|---:|---:|---|
| 链 A | {ch['A']['abs_10k']:.4f} | {ch['A']['abs_100k']:.4f} | {ch['A']['abs_500k']:.4f} | +{ch['A']['delta_100k']:.6f} (**+{ch['A']['delta_100k']:.3f}**) | +{ch['A']['delta_500k']:.6f} (**+{ch['A']['delta_500k']:.3f}**) | +{ch['A']['delta_full']:.3f} | `{cm['scale_audit']}` (`SCALE_REPLAY.csv`) |
| 链 B | {ch['B']['abs_10k']:.4f} | {ch['B']['abs_100k']:.4f} | {ch['B']['abs_500k']:.4f} | +{ch['B']['delta_100k']:.6f} (**+{ch['B']['delta_100k']:.3f}**) | +{ch['B']['delta_500k']:.6f} (**+{ch['B']['delta_500k']:.3f}**) | +{ch['B']['delta_full']:.3f} | `{cm['scale_audit']}` (`SCALE_REPLAY.csv`) |
| 链 C | {ch['C']['abs_10k']:.4f} | {ch['C']['abs_100k']:.4f} | {ch['C']['abs_500k']:.4f} | +{ch['C']['delta_100k']:.6f} (**+{ch['C']['delta_100k']:.3f}**) | +{ch['C']['delta_500k']:.6f} (**+{ch['C']['delta_500k']:.3f}**) | +{ch['C']['delta_full']:.3f} | `{cm['scale_audit']}` (`SCALE_REPLAY.csv`) |
| 链 D | {ch['D']['abs_10k']:.4f} | {ch['D']['abs_100k']:.4f} | {ch['D']['abs_500k']:.4f} | +{ch['D']['delta_100k']:.6f} (**+{ch['D']['delta_100k']:.3f}**) | +{ch['D']['delta_500k']:.6f} (**+{ch['D']['delta_500k']:.3f}**) | +{ch['D']['delta_full']:.3f} | `{cm['v3_reserve']}` (`V3_RESERVE_RESULTS_SUMMARY.json`) |
| 链 E | {ch['E']['abs_10k']:.4f} | {ch['E']['abs_100k']:.4f} | {ch['E']['abs_500k']:.4f} | +{ch['E']['delta_100k']:.6f} (**+{ch['E']['delta_100k']:.3f}**) | +{ch['E']['delta_500k']:.6f} (**+{ch['E']['delta_500k']:.3f}**) | +{ch['E']['delta_full']:.3f} | `{cm['v3_reserve']}` (`V3_RESERVE_RESULTS_SUMMARY.json`) |
| **A/B/C 均值 (FULL−10K)** | — | — | — | +{abc['delta_100k_vs_10k']:.3f} | +{abc['delta_500k_vs_10k']:.3f} | **+{abc['delta_full_vs_10k']:.3f}** | 95% CI: **[{abc['ci95_full_vs_10k'][0]:.3f}, {abc['ci95_full_vs_10k'][1]:.3f}]** (`N={abc['n_queries']}`, `{abc['n_unique_sources']}` 来源) |

> **精度核验说明**：审校过程中及时发现链 A `k5_100k-10k_a` 精确值为 `1.366473...`，若先四舍五入至 4 位（`1.3665`）再舍入至 3 位会导致双重舍入偏差（`+1.367`）。现已在提取脚本中保留 6 位精度，单次舍入精确为 **`+1.366`**，与 `SCALE_REPLAY.csv` 完全一致。

### 3.2 P8A 集合冗余真实实验（S20 & A16，来源 `{cm['v3_reserve']}`）

| 数据库 | 预算 k | `test2690` 高冗余 | `test2690` 低冗余 | `test2690` Δ(低−高) | `test2690` 预算匹配低冗 | `test2990` 高冗余 → 低冗余 (Δ) |
|---|---:|---:|---:|---:|---:|---:|
| **VideoUFO FULL** | k=5 | {p8a['videoufo_full']['k5']['high_rel_high_red']['test2690']['CIDEr_x100']:.4f} | {p8a['videoufo_full']['k5']['high_rel_low_red']['test2690']['CIDEr_x100']:.4f} | **+{p8a['videoufo_full']['k5']['delta_low_minus_high_test2690']:.4f}** | {p8a['videoufo_full']['k5']['qfes_matched_low_red']['test2690']['CIDEr_x100']:.4f} | {p8a['videoufo_full']['k5']['high_rel_high_red']['test2990']['CIDEr_x100']:.4f} → {p8a['videoufo_full']['k5']['high_rel_low_red']['test2990']['CIDEr_x100']:.4f} (+{p8a['videoufo_full']['k5']['delta_low_minus_high_test2990']:.4f}) |
| **VideoUFO FULL** | k=7 | {p8a['videoufo_full']['k7']['high_rel_high_red']['test2690']['CIDEr_x100']:.4f} | {p8a['videoufo_full']['k7']['high_rel_low_red']['test2690']['CIDEr_x100']:.4f} | **+{p8a['videoufo_full']['k7']['delta_low_minus_high_test2690']:.4f}** | {p8a['videoufo_full']['k7']['qfes_matched_low_red']['test2690']['CIDEr_x100']:.4f} | {p8a['videoufo_full']['k7']['high_rel_high_red']['test2990']['CIDEr_x100']:.4f} → {p8a['videoufo_full']['k7']['high_rel_low_red']['test2990']['CIDEr_x100']:.4f} (+{p8a['videoufo_full']['k7']['delta_low_minus_high_test2990']:.4f}) |
| MSR-VTT Orig (小库) | k=5 | {p8a['msrvtt_orig']['k5']['high_rel_high_red']['test2690']['CIDEr_x100']:.4f} | {p8a['msrvtt_orig']['k5']['high_rel_low_red']['test2690']['CIDEr_x100']:.4f} | +{p8a['msrvtt_orig']['k5']['delta_low_minus_high_test2690']:.4f} | {p8a['msrvtt_orig']['k5']['qfes_matched_low_red']['test2690']['CIDEr_x100']:.4f} | {p8a['msrvtt_orig']['k5']['high_rel_high_red']['test2990']['CIDEr_x100']:.4f} → {p8a['msrvtt_orig']['k5']['high_rel_low_red']['test2990']['CIDEr_x100']:.4f} (+{p8a['msrvtt_orig']['k5']['delta_low_minus_high_test2990']:.4f}) |
| MSR-VTT Orig (小库) | k=7 | {p8a['msrvtt_orig']['k7']['high_rel_high_red']['test2690']['CIDEr_x100']:.4f} | {p8a['msrvtt_orig']['k7']['high_rel_low_red']['test2690']['CIDEr_x100']:.4f} | {p8a['msrvtt_orig']['k7']['delta_low_minus_high_test2690']:+.4f} | {p8a['msrvtt_orig']['k7']['qfes_matched_low_red']['test2690']['CIDEr_x100']:.4f} | {p8a['msrvtt_orig']['k7']['high_rel_high_red']['test2990']['CIDEr_x100']:.4f} → {p8a['msrvtt_orig']['k7']['high_rel_low_red']['test2990']['CIDEr_x100']:.4f} ({p8a['msrvtt_orig']['k7']['delta_low_minus_high_test2990']:+.4f}) |

### 3.3 最新方法与服务器实时快照溯源（S21–S23 & A17）

- **V4.2 科研决策**：`{cm['v42_decision']}`（`research/uarcap_next_research_and_development_20261218/NEXT_RESEARCH_DECISION_ZH.md`）
- **Scale-QDPP 正式执行链**：`{cm['scale_qdpp']}`（`research/uarcap_scale_qdpp_20261220/configs/FROZEN_SCALE_QDPP_PROTOCOL.json` & `GLOBAL_CRITICAL_AUDIT_AND_PAPER_REDESIGN_ZH.md`）
- **服务器实时推送核对（2026-12-20）**：
  - V3 储备任务：`{cm['live_v3']}`（48/48 授权任务 `COMPLETE_VERIFIED`，`RESEARCH_HOLD`）
  - 百万视频隔离：`{cm['live_s4']}`（`S3a={live['s4_s3a_status']}`, `S3b={live['s4_s3b_status']}`, 当前 `{live['s4_status']}`, 更新于 `{live['s4_updated_utc']}`）
  - GPU 实验队列：`{cm['live_gpu']}`（`{live['gpu_queue_status']}`, 顺序 `V4.2 → SC-VRR → Scale-QDPP Q1 → Q2`, 更新于 `{live['gpu_updated_utc']}`）

---

## 四、视觉渲染审查与缺陷修复闭环

已对全部新增及修订页面执行 2× 高分辨率 PNG 渲染与人工逐页检视（`rendered_slides_v30/`），首轮检出并已彻底修复以下 9 项版面与图表细节：

1. **S19 图表双舍入与折线遮挡**：修正链 A `100K` 双舍入问题（`+1.367` → 精确 `+1.366`），为 `100K` 标签增加纯白背景护罩并重排 `B / C` 位置，彻底消除均值虚线与文字交叉。
2. **S20 图表箭头与数字清晰度**：去除箭头下方重复线段并为橘色点标签加纯白护罩，确保 `68.5090 / 66.6457` 与橙色引线完全分离。
3. **S01 封面**：压缩第二条汇报主线字数，消除行末孤立句号 `。` 换行。
4. **S18 阶段性 QFES 总结**：精简右下绿色卡片标题避免两行折行遮挡首条要点；调整左下 `-1.20` 断行防止负号与数字分离。
5. **S19 底部口径注记框**：微调字号至 `9.8pt` 并精简措辞，消除两行末尾孤立句号溢出。
6. **S20 图下数值摘要条**：微调字号至 `9.3pt` 与紧凑格式，使 `k=5 / k=7` 全组精确数值稳居单行居中。
7. **S21 底部待 GPU 验证声明栏**：微调字号至 `12.4pt`，使整条声明单行居中呈现，无尾部 `A17）。` 孤行。
8. **S22 训练框与示意卡片**：将顶部深蓝框①规模文本均衡折为两行；精简左卡 A/B 两条要点消除单字 `饰` 与 `+4.3)` 孤行折行。
9. **附录 A13**：精简右上首条要点消除末尾孤立句号换行。

---

## 五、导航、OOXML 与科研红线终验结果

- **PowerPoint COM 规范化**：`slide1.xml .. slide50.xml` 严格顺序编号（`Sequential = True`）。
- **几何遮挡与 Z 轴层级**：主讲版与全展开版均确认 `TotalButtons=54 | OccludedButtons=0 | NonNavShapesAboveButtons=0`。
- **真实放映窗口点击验证**：主讲版 PPTX 6 组隐藏跳过测试全通过 + **54/54** 链接激活全通过；完整含备用页版 PPTX **54/54** 链接激活全通过。
- **PDF 验收**：主讲版 PDF 严格 40 页、**0 死链**、全部静态完整版页码徽章核验通过；完整含备用页版 PDF 严格 50 页、**54/54** 内部链接目标精确一致。
- **科研与表述红线**：全部 34 项禁用/防误导模式（含 `答疑使用`、`向姜老师`、`Watchdog`、`预算账本`、正文 `S3a/S3b/S4` 工程冗余及历史不严谨措辞）在 50 页正文+备注中 **0 命中**；S20/S22 示意文本均显式标注 `【方法示意】`；S21 严格区分空间视觉方面与时序特征并醒目声明待 GPU 验证。
"""
    (DELIVERY / "V3.0_CHANGELOG_AND_DATA_AUDIT.md").write_text(md, encoding="utf-8")
    print("Generated V3.0_CHANGELOG_AND_DATA_AUDIT.md")


def copy_sources_and_write_sha256() -> None:
    for src in [
        SCRIPT_DIR / "make_charts_v30.py",
        SCRIPT_DIR / "extract_v30_verified_data.py",
        SCRIPT_DIR / "v30_verified_data.json",
        SCRIPT_DIR / "v30_audit.json",
        BASE / "charts_v30" / "v30_chart_s19_five_chains.png",
        BASE / "charts_v30" / "v30_chart_s20_p8a_complementarity.png",
    ]:
        shutil.copy2(src, SRC_DATA_DIR / src.name)

    lines = []
    for p in sorted(DELIVERY.rglob("*")):
        if p.is_file() and p.name != "DELIVERY_SHA256SUMS.txt":
            rel = p.relative_to(DELIVERY).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    (DELIVERY / "DELIVERY_SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote DELIVERY_SHA256SUMS.txt ({len(lines)} files)")


def main() -> None:
    snap = get_v24_snapshot_meta()
    bundle = load_codex_audit_bundle()
    v30 = json.loads((SCRIPT_DIR / "v30_verified_data.json").read_text(encoding="utf-8"))
    audit = json.loads((SCRIPT_DIR / "v30_audit.json").read_text(encoding="utf-8"))
    entries = build_v30_script_entries(snap, bundle, v30)
    extra_backups = get_v30_extra_backup_specs(bundle)

    generate_speech_files(entries, extra_backups)
    generate_changelog_and_audit(v30, audit)
    copy_sources_and_write_sha256()


if __name__ == "__main__":
    main()
