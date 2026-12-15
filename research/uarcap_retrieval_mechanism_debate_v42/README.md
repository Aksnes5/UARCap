# UARCap V4.2　扩库竞争如何进入检索学习

[先读最终判断](FINAL_METHOD_POSITION_V42_ZH.md) · [逐条回应](RESPONSE_TO_CHATGPT_V42_ZH.md) · [唯一先导，未执行](REVISED_DISCRIMINATING_PILOT.json)

- [目标与 Pareto 反例](OBJECTIVE_FUNCTION_ANALYSIS.md)
- [扩库配对、推导和等成本反例](EXPANSION_COMPETITION_LEARNING_DESIGN.md)
- [学习位置、源码与梯度](RETRIEVAL_ARCHITECTURE_COMPARISON.md)
- [局部与整组收益、U0 预算复算](LOCAL_VS_SET_UTILITY_ANALYSIS.md)
- [定向查新](NOVELTY_BOUNDARY_REVIEW.md)
- [来源](SOURCE_PROVENANCE.json) · [文件校验和](SHA256SUMS.txt)

## CPU 验证

在 Python 3.11 标准库下，把 [U0 完整目录](https://github.com/Aksnes5/UARCap/tree/e3173ec2752f9f7c73b83aa7a92f2bab9029dadc/research/uarcap_u0_evidence_recovery_20261215) 放在环境变量 UARCAP_AUDIT_DATA 指向目录下的 `u015/research/uarcap_u0_evidence_recovery_20261215`，保留文件原始字节。在本目录运行 `python -B audit_evidence.py`，会重新写入 [EVIDENCE_CHECK.json](EVIDENCE_CHECK.json)。

[复核脚本](audit_evidence.py) 校验 U0 清单，从已恢复的动作和池表核对候选与 token，汇总已存在的收益，未重新解码或重新分词。另计算分层抽样漏检概率，并以四项合成列表穷举核对概率加权、有限差分和方差界。合成例没有使用真实模型，不能充当新方法正结果。跨平台浮点差异可按 1e−8 复核，计数须完全一致。

本目录不含训练代码、执行器、服务器资产或调度配置。
