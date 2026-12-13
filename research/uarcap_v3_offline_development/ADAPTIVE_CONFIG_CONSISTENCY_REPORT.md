# S02 自适应预算开发网格一致性与历史溯源报告

## 1. 历史事实完整保留（不篡改历史 JSON）
- 历史冻结配置文件 `configs/adaptive_budget_config.json` 保持原样未修改。
- 历史线上 `prep__p5_adaptive_assets` 完成时间（UTC）：`2026-12-10T02:50:15.816812+00:00`，获选参数：`{"a1_abstain_sim": 0.22, "a1_rel_drop_ratio": 0.9, "a2_novel_gain_min": 0.45, "a3_joint_stop": 0.3}`，开发集 CIDEr：`64.4657`。
- 对比表明：**四个获选值（`0.22 / 0.90 / 0.45 / 0.30`）全部精确对应 `29ec97d` `server_runner.py` 硬编码三点网格的第 3 行，但全部不在 `adaptive_budget_config.json` 声明的三点候选列表中**（见 `P5_CALIBRATION_PROVENANCE.json`）。该矛盾自冻结基线 `29ec97d` 即已存在，不能推断为事后偷看测试集改参。

| 参数 | JSON 声明候选 | `29ec97d` 代码实际三行 | 线上回执获选 | 是否在 JSON 候选内 |
|---|---|---|---|---|
| `a1_abstain_sim` | `0.16 / 0.20 / 0.24` | `0.18 / 0.20 / 0.22` | `0.22` | 否 |
| `a1_rel_drop_ratio` | `0.75 / 0.85 / 0.92` | `0.85 / 0.85 / 0.90` | `0.90` | 否 |
| `a2_novel_gain_min` | `0.25 / 0.40 / 0.55` | `0.35 / 0.40 / 0.45` | `0.45` | 否 |
| `a3_joint_stop` | `0.00 / 0.25 / 0.50` | `0.20 / 0.25 / 0.30` | `0.30` | 否 |

## 2. 实际评分策略与 A2 继承关系核查
- `prep__p5_adaptive_assets` 于 `2026-12-10T02:50:15.816812+00:00` 完成，早于 `prep__p2_qfes_formal_assets` 启动时间（`2026-12-11T12:51:58.952996+00:00`）超过 34 小时。
- 按代码逻辑（存在 `videoufo_full__f5_cap_utility__k7.json` 则评 `A3`，否则评 `A1`），历史 `64.4657` 对应 **`A1` 策略**；**`A2` 从未单独在 dev300 上评分**，仅继承获选第 3 行的 `0.45`。
- 论文与汇报中绝不得将 `a2_novel_gain_min=0.45` 写成 A2 独立搜索获得的最优参数。

## 3. 工程整改（单一配置来源 + 一致性校验）
- 在 `adaptive_budget.py` 新增 `load_single_source_calibration_grid` 与 `validate_calibration_grid_consistency`，并在 `server_runner.py` 移除重复硬编码 `cand_grid`，统一写入 `calibration_policy_used`、`a2_parameter_inheritance_only=True`、`executed_calibration_grid` 与 `grid_consistency` 到 `P5_DEV300_CALIBRATION_RECEIPT.json`。
- 若未来需要改跑 JSON 网格，须单独立项并审批，不覆盖历史结果。
