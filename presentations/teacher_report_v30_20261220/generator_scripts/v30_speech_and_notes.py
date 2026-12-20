"""Single Source of Truth for UARCap V3.0 (23 Main Slides + 10 Hidden Backup Slides + 17 Appendix = 50 slides):
- Preserves V2.5 S02-S17 background, real cases, full statistics, and unified framework
- Updates S01 Cover to V3.0 method-oriented title & subtitle
- Compresses V2.5 S18-S23 QFES exploration into 1 crisp summary slide (S18), archiving full charts & case verification in Appendix A13-A14 (plus hidden B6/B7 right after S18)
- Adds 4 new V3.0 core research slides:
    S19: Five nested scaling chains replication (test2690, k=5, A-E + A/B/C 10K->FULL Bootstrap CI)
    S20: P8A set complementarity real experiment (VideoUFO FULL k=5 +1.2036, k=7 +1.5277) + labeled schematic
    S21: Scale-QDPP quality-weighted set selection architecture & simplified objective
    S22: Real-generation feedback retrieval learning (unifying V4.2 cross-scale pairing & Scale-QDPP set preference)
- Rewrites S23 final dual-column summary & next-step advisor discussion ("向老师请教").
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from v24_speech_and_notes import get_v24_snapshot_meta, format_v24_speaker_notes
from v25_speech_and_notes import build_v25_script_entries, get_v25_extra_backup_specs
from codex_audit_loader import load_codex_audit_bundle


def build_v30_script_entries(snap: dict, bundle: dict, v30_data: dict) -> list[dict]:
    """Build 23 main-slide entries inheriting V2.5 S02-S17 cleanly and upgrading S01 + S18-S23."""
    v25 = build_v25_script_entries(snap, bundle)
    # Inherit S01..S17 (indices 0..16)
    entries = [dict(e) for e in v25[:17]]

    # Update S01 Cover speech to V3.0 narrative
    entries[0]["title"] = "面向大规模外部知识库的视频字幕检索增强方法研究"
    entries[0]["duration"] = "约 40 秒"
    entries[0]["point_to"] = "封面标题、副标题与底部四项核心进展指标"
    entries[0]["speech"] = (
        "老师您好，今晚向您汇报我们最近一阶段的最新科研进展。此前我们围绕“百万级大库为何反而拉低字幕评分”做了大量案例拆解与全量统计；"
        "本轮我们的核心重心已经明确转向具有原创方法潜力的新一代检索增强视频字幕生成方法。\n\n"
        "今晚的汇报保持原有脉络，前面第 2 到 17 页的背景、典型案例与统计规律我已经浓缩保留、重点快速带过；"
        "此前汇报过的 QFES 句内筛选探索压缩成一页阶段性总结，完整图表全部保留在附录中。"
        "后半段重点汇报四项全新进展：五条嵌套扩库链的重复验证、知识集合互补性的真实实验、Scale-QDPP 质量加权集合选择方法，以及基于真实生成反馈的检索学习方案。"
    )
    entries[0]["transition"] = "下面我们快速回顾一下受控对照设定，并重点切入本轮的新实验发现与新方法设计。"

    # Patch S11 speech & S17 transition cleanly for V3.0 continuity
    entries[10]["speech"] = entries[10]["speech"].replace(
        "聚焦 QFES 句内筛选", "聚焦扩库收益验证与集合级检索方法"
    )
    entries[16]["transition"] = (
        "基于这套认识，我们先用一页总结上一阶段 QFES 句内筛选探索的得失，再重点汇报本轮在多链扩库验证、集合互补实验与下一代检索学习方法上的核心推进。"
    )

    vr = bundle["vufo_rows"]
    f2_7 = 0.5 * (vr["F2A"]["test2690_k7"] + vr["F2B"]["test2690_k7"])

    # S18: Compressed 1-page Stage-1 QFES Exploration Summary
    s18 = {
        "slide_num": 18,
        "title": "阶段性方法探索总结：QFES 句内筛选的收益边界与范式转向",
        "duration": "约 1 分 05 秒",
        "point_to": "左侧 QFES 核心结果对比表（k=5 vs k=7）、右上案例能力边界与底部转向结论",
        "speech": (
            f"在进入本轮新实验之前，我先用一页收束上一阶段汇报过的 QFES 句内细粒度筛选探索，完整的正式点图、跨 k 走势、逐样本分解与四大案例回看全部保留在附录 A13、A14 以及紧邻的隐藏备用页 B6、B7 中。\n\n"
            f"回顾 VideoUFO FULL 的全部 12 组正式对照（test2690）：在 k=7 下，完整 QFES F5 达到 {vr['F5']['test2690_k7']:.2f}，高于原论文 {vr['Original']['test2690_k7']:.2f}（+1.43），也高于随机删减均值 {f2_7:.2f}；"
            f"但在 k=5 下，只有纯视觉 F4（{vr['F4']['test2690_k5']:.2f}）略高于原句 {vr['Original']['test2690_k5']:.2f}，F5（{vr['F5']['test2690_k5']:.2f}）反而低于 F4 半分。"
            "而且拆开绝对分数会发现，k=7 随机删减的相对优势很大一部分来自原始基线自身大幅下跌 1.20 分。\n\n"
            "更关键的是，句内删修饰虽能缓解颜料罐这类局部干扰，但在机器人案例中因核心主语受保护仍会保留错误的 robotic arm，无法在检索阶段替换整条噪声证据。"
            "因此，我们不再停留在检索后的手工删词修补，而是转向两个更根本的问题：第一，扩大知识库本身究竟有没有可转化的新增知识？第二，检索选出的知识集合结构如何影响生成质量？"
        ),
        "transition": "首先，我们通过五条嵌套扩库链，正面检验了第一个问题：扩大外部知识库到底有没有真实可用的新增知识。",
    }

    # S19: NEW Slide 1 — Five Nested Scaling Chains Replication
    abc = v30_data["chains_abc_mean_k5_test2690"]
    s19 = {
        "slide_num": 19,
        "title": "五条扩库链验证：大规模知识库具有可转化为字幕质量的新增知识",
        "duration": "约 1 分 15 秒",
        "point_to": "左图五条扩库链相对 10K 的折线趋势（A–E 全正）及右侧 A/B/C 扩至 FULL 的 Bootstrap 95% 区间",
        "speech": (
            "这一页展示的是我们在 test2690、固定 k=5、完全相同冻结生成模型下完成的五条嵌套扩库链重复验证。"
            "相比此前附录 A7 的单链曲线，本轮新增的核心贡献是在原有 A 链基础上补充了 B、C、D、E 四条独立抽样构建的嵌套链，并统一以各链 10K 的 CIDEr 作为零点绘制净增益。\n\n"
            "从左图可以非常清楚地看到，从 10K 扩到 100K 再扩到 500K，全部五条链都取得了正向净收益：500K 相对 10K 的提升分布在 +0.677（链 B）到 +1.712（链 A）之间，新增的 D、E 两条链也分别达到 +1.651 和 +1.171，五链平均提升从 +1.070 增至 +1.248。"
            f"在独立统计复核中，A、B、C 三链由 10K 扩至 109 万 FULL 的平均净提升达到 +{abc['delta_full_vs_10k']:.3f} CIDEr，按 2,004 个独立视频来源聚类的 Bootstrap 95% 置信区间为 [{abc['ci95_full_vs_10k'][0]:.3f}, {abc['ci95_full_vs_10k'][1]:.3f}]，稳稳落在零以上。\n\n"
            "这里说明一点严谨口径：五条链共享相同的测试查询视频和 109 万供体池，不能把它们说成五个完全独立的测试集，但它们证明了扩库收益不是某一次偶然子集抽样的巧合。"
            "同时也要看到，100K 到 500K 之后常规检索的边际增益明显放缓——扩库确有真实价值，但要释放超大规模知识库的后续潜力，必须依靠更有效的检索方法。"
        ),
        "transition": "既然扩库确实带来了新增有效知识，下一个问题就是：在百万级大库里，到底什么样的知识组合更有利于生成模型？下一页的真实实验给出了非常直接的线索。",
    }

    # S20: NEW Slide 2 — P8A Set Complementarity Real Experiment
    p8a_v = v30_data["p8a"]["videoufo_full"]
    s20 = {
        "slide_num": 20,
        "title": "从单条相关性转向集合效用：低冗余知识组合带来实际收益",
        "duration": "约 1 分 25 秒",
        "point_to": "左图 VideoUFO FULL 在 k=5/k=7 的配对点图（+1.2036 与 +1.5277）及右侧高冗余 vs 低冗余集合示意",
        "speech": (
            "老师，这一页是我们本轮最重要的新增真实实验结果，来自 P8A 在百万级 VideoUFO FULL、test2690 上的受控集合构造对比。\n\n"
            "看左图的两组配对对照，我们沿用了您熟悉的点图风格：在同样要求检索条目保持高相关、同样固定知识条数 k 的前提下，仅改变选入集合的内部冗余度。"
            f"结果在 k=5 时，高相关低冗余组合从高冗余组的 {p8a_v['k5']['high_rel_high_red']['test2690']['CIDEr_x100']:.4f} 提升到 {p8a_v['k5']['high_rel_low_red']['test2690']['CIDEr_x100']:.4f}，净增 +{p8a_v['k5']['delta_low_minus_high_test2690']:.4f} CIDEr；"
            f"在 k=7 时，差距进一步拉大，从 {p8a_v['k7']['high_rel_high_red']['test2690']['CIDEr_x100']:.4f} 提升到 {p8a_v['k7']['high_rel_low_red']['test2690']['CIDEr_x100']:.4f}，净增 +{p8a_v['k7']['delta_low_minus_high_test2690']:.4f} CIDEr。\n\n"
            "右侧用人工构造的方法示意直观展示二者的区别：高冗余集合里，三条相似描述都在反复重复同一个动作片段；而低冗余集合里，每条高相关描述分别补充主体、工具与场景等互补细节，让有限提示词槽位承载更多有效信息。\n\n"
            "同时也必须向您交代清楚左图虚线和页脚的严谨边界：当前结果属于受控集合构造的探索性均值差，还缺少新增的逐视频配对区间以及实际相关性、长度平衡审计；"
            "并且从虚线可以看到，当前手工构造的低冗余臂还没有超过同 k 下的原始检索基线（70.57 / 69.36）。"
            "但它非常清晰地说明：固定 k 下知识怎么组合会实质影响字幕表现，检索不能只看单条相似度，必须兼顾单条相关性与集合内部互补性。这也直接构成了下一代集合选择方法的实验动机。"
        ),
        "transition": "围绕“规模感知的质量校准”和“集合互补选择”，我们设计并实现了下一代核心方法 Scale-QDPP。",
    }

    # S21: NEW Slide 3 — Scale-QDPP Method
    s21 = {
        "slide_num": 21,
        "title": "Scale-QDPP：规模感知的质量加权知识集合选择",
        "duration": "约 1 分 25 秒",
        "point_to": "顶部横向方法流程、中间三项核心设计卡片、简化集合效用公式及底部待 GPU 验证声明",
        "speech": (
            "这一页介绍我们针对大规模扩库场景设计的下一代方法：Scale-QDPP，即规模感知的质量加权知识集合选择。\n\n"
            "看顶部横向架构图：输入查询视频后，先由冻结 X-CLIP 召回候选池，随后依次经过跨规模质量校准、互补知识集合选择和自适应停止三个轻量模块，最后将选出的知识集合送入完全冻结的 EVCap 生成最终字幕。\n\n"
            "具体包含三个核心设计：第一是质量加权，不仅看视频与候选文本的相似度，还综合枢纽集中度（hubness / 局部密度）和文本长度，避免像传统纯多样性重排那样为了凑不同而拉入低质量无关描述；"
            "第二是集合互补性建模，先在候选文本空间做语料几何中心化（消除大库表征锥形坍缩），再通过质量加权行列式点过程（QDPP）联合挑选高质且彼此互补的文本子集；"
            "第三是自适应知识数量控制，逐条权衡新增知识的边际效用与上下文长度代价，一旦边际净收益转负就提前停止，而不是硬凑固定条数。\n\n"
            "整个集合效用目标可以简化为三项：质量加权多样性收益 + 视觉方面覆盖收益 − 上下文成本。核心模型只包含 8 到 9 个可学习标量参数，完全不改动冻结的 7B 大语言模型。"
            "在视觉覆盖这一项上，我们特别区分了输入特征性质：当前 X-CLIP 编码得到的是经时序均值池化的空间图块特征，对应的是多视角空间视觉方面覆盖，我们不将其误称为时序事件特征。\n\n"
            "需要特别说明的是：目前 Scale-QDPP 的数学性质与本地执行代码已经全部完成并通过测试，真实字幕性能尚待服务器上 GPU 正式实验检验。"
        ),
        "transition": "既然模型结构精简到只有 8 到 9 个关键参数，那么这些参数应该用什么监督信号来学习呢？下一页介绍我们的真实生成反馈学习方案。",
    }

    # S22: NEW Slide 4 — Real-Generation Feedback Retrieval Learning
    s22 = {
        "slide_num": 22,
        "title": "从视觉相似度监督转向真实字幕生成效用监督",
        "duration": "约 1 分 20 秒",
        "point_to": "顶部训练闭环流程图、左侧候选集合打分示意与右侧五项核心训练设计原则",
        "speech": (
            "传统检索器通常只围绕图文相似度做优化，但在大规模知识库上，相似度排在最前面的组合并不一定能帮生成模型写出更好的字幕。"
            "这一页展示我们从“相似度监督”转向“真实字幕生成效用监督”的训练闭环。\n\n"
            "看顶部流程：针对同一训练视频，我们在不同规模的嵌套知识库上构造多组结构化候选知识集合（包含原始 Top-k、跨规模竞争候选和低冗余候选），"
            "全部送入完全冻结的 EVCap 做真实自由解码，再用官方 CIDEr 评分作为效用反馈，直接构造集合级偏好对，反向更新轻量检索选择参数。\n\n"
            "左下角的方法示意说明了核心直觉：组合 A 虽然平均检索相似度最高，但多条内容重复且混入无关细节，最终生成分数只有 68.1；"
            "组合 B 相似度略低一点，却提供了互补实体线索，最终真实生成分数升至 72.4。训练的目标就是让检索选择器直接学会偏爱组合 B 这样的高效用集合。\n\n"
            "这套学习框架坚持五项原则：直接以真实自由生成质量作为反馈、零新增人工标注与人工仲裁、对 7B LLM 保持零反向传播；"
            "并且把此前 V4.2 的“跨规模竞争配对”思想与 Scale-QDPP 的“集合级选择”自然统一起来——核心检验标准非常明确：当知识库从 10K 扩到 100K、500K 直至百万级 FULL 时，学习后的检索器能否真正比传统固定 Top-k 稳定释放更多新增知识。"
            "同样严谨声明，目前本页仅呈现训练机制与示意，不把任何本地 CPU 仿真数值混入真实 GPU 对比表。"
        ),
        "transition": "最后，我用一页收束现阶段的科研成果，并汇报下一步的真实 GPU 验证重点，向老师请教。",
    }

    # S23: Rewritten Final Summary & Advisor Discussion
    s23 = {
        "slide_num": 23,
        "title": "阶段性科研成果与下一步验证重点",
        "duration": "约 1 分 15 秒",
        "point_to": "左栏三项阶段性科研成果与右栏四项下一步验证重点及请教方向",
        "speech": (
            "老师，总结到今晚为止的阶段性科研成果，主要落在左栏这三条：\n\n"
            "第一，通过五条嵌套扩库链（A–E）与来源聚类统计复核，我们确认百万级大规模知识库确实包含能够转化为字幕质量的新增有效知识，并非扩库本身无效；\n"
            "第二，通过 P8A 百万级真实受控实验，我们观察到固定 k 下低冗余知识组合相对高冗余组合在 k=5 和 k=7 分别高出 +1.20 和 +1.53 CIDEr，说明知识集合结构与互补性会实质影响生成质量；\n"
            "第三，我们完成了面向扩库场景的质量加权集合选择（Scale-QDPP）与真实生成反馈学习（统一 V4.2 跨规模竞争思想）的全部源码、冻结验证协议与本地回归测试。\n\n"
            "右栏是接下来最关键的四步验证重点：首先，服务器正在收尾百万级视频的媒体来源与近重复隔离（目前百万视频指纹提取已完成，正在进行最终近重复隔离，预计完成后立即解锁严格无泄漏的训练与评估链）；"
            "第二，第一时间开展 V4.2 与 Scale-QDPP 的真实 GPU 正式实验，检验真实字幕收益；"
            "第三，在严格同预算、同候选池下对比原始 X-CLIP、传统多样性重排（MMR 等）及多种强基线；"
            "第四，系统检验新方法能否在 10K、100K、500K、FULL 全尺度保持单调收益，并进一步扩展到跨数据集（如 MSVD）验证泛化性。\n\n"
            "汇报到此结束，请老师指导并指正我们下一步的验证优先级和论文方法主线！"
        ),
        "transition": "感谢老师指导！如需查阅任意案例完整 Top-5 原文、QFES 完整图表与统计，或最新 P4B / P8A / P8B / P6 全表，均可直接查看备用页或附录。",
    }

    entries.extend([s18, s19, s20, s21, s22, s23])
    assert len(entries) == 23, f"Expected 23 V3.0 main entries, got {len(entries)}"
    return entries


def get_v30_extra_backup_specs(bundle: dict) -> list[dict]:
    """Return B6 & B7 backup specs updated to sit right after V3.0 S18 (return=18, continue=19)."""
    specs = get_v25_extra_backup_specs(bundle)
    out = []
    for sp in specs:
        d = dict(sp)
        d["return_main"] = 18
        d["continue_main"] = 19
        out.append(d)
    return out


def format_v30_speaker_notes(entry: dict) -> str:
    return format_v24_speaker_notes(entry)


if __name__ == "__main__":
    snap = get_v24_snapshot_meta()
    bundle = load_codex_audit_bundle()
    v30_data = json.loads((SCRIPT_DIR / "v30_verified_data.json").read_text(encoding="utf-8"))
    entries = build_v30_script_entries(snap, bundle, v30_data)
    cn = sum(len(re.findall(r"[\u4e00-\u9fff]", e["speech"] + e["transition"])) for e in entries)
    en = sum(len(re.findall(r"[A-Za-z0-9]+", e["speech"] + e["transition"])) for e in entries)
    est = round(cn / 255.0 + en / 160.0, 1)
    print(f"V3.0 main entries: {len(entries)} | CN={cn}, EN={en}, est={est} min")
