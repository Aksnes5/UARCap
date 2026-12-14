# 部署时动态状态基线协议（DEPLOYMENT_BASELINE_STATE_PROTOCOL）

## 1. 为什么不能写死历史 122+17+110 快照

服务器在轻薄本开发与审查期间仍在持续运行旧任务（快照已从 `40d0be6` 推进至 `580fab4`，P4A 最后一项已达 `2385/2990`）。实际部署时刻，除原 122 项外，可能已有 P4A 尾项、`milestone__M9_P4A_INDEP_12` 或其他任务已完成。

## 2. `DEPLOYMENT_BASELINE_STATE.json` 生成规则（P0-7）

`deploy_selective_policy.py --apply` 在取得独占双锁后，重新读取生产实时 `TASK_DAG_LIVE.json`，原子生成 `<runtime_root>/DEPLOYMENT_BASELINE_STATE.json`，将全部 249 项任务按部署瞬时真实状态划分为四类：

- **`PRE_DEPLOY_COMPLETED`**：部署前已处于 `COMPLETE_VERIFIED` 或 `SKIPPED_VALIDATED` 的全部任务（含原 122 项及部署前自然新增完成的任何任务）。
- **`PRE_DEPLOY_IN_FLIGHT`**：部署边界时仍处于 `RUNNING` 的任务（部署绝不强制重置已有落盘输出的 `RUNNING` 任务）。
- **`AUTHORIZED_POST_DEPLOY`**：17 项授权清单中尚未完成的子集（自动缩减，绝不扩大未来授权范围）。
- **`DEFERRED_POST_DEPLOY`**：110 项暂缓清单中部署前尚未完成的子集。

## 3. 阶段验收口径

`run_selective_stage_and_verify.py` 读取 `DEPLOYMENT_BASELINE_STATE.json`：
- 仅当 `DEFERRED_POST_DEPLOY` 中任务在部署后变为 `RUNNING`/`COMPLETE_VERIFIED`/`SKIPPED_VALIDATED` 时，才记为 `UNAUTHORIZED_POST_DEPLOY` 违规；
- 部署前已完成的任何任务均归入 `PRE_DEPLOY_COMPLETED`，绝不误报为新调度泄漏。
