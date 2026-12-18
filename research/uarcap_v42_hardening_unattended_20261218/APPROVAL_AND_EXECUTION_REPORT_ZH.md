# UARCap V4.2 Hardening 批准执行与修复部署记录

- **批准范围**：S3a 4h、S3b 72h、S4 72h，整体 168h 无人值守窗口；科学验收通过后自动接续全量指纹提取与隔离闭包；每 6 小时自动推送真实进度与结果；旧 V3 仅继续原 48 项授权任务并封存；GPU 正式先导待数据隔离通过后独立批准。
- **修复交付分支（轻薄本合入）**：`bn/uarcap-v42-hardening-server-fixes-20261218`，commit `85e5b357e06ce42d47e93f4d70ab2e0252095b96`（基线 `e4a9d8cb…`）
  - PyAV 11 `VideoFrame` 无 `.duration` 兼容回退；
  - 新增 `n_decode_errors` / `all_decodes_failed` 统计；
  - 全部尝试片段均无有效指纹时状态改为 `FAILED_NO_VALID_FINGERPRINTS`（不再 `COMPLETE` / 不再 `production_eligible` / CLI exit 2）；
  - 新增回归测试 `tests/test_hardening_server_fixes.py`；更新 `SHA256SUMS.txt` 76 文件。
- **Linux ffmpeg/ffprobe 环境**：`/home/bn/uarcap_v42_tools/bin` 加入 ffmpeg 4.2.2-static（含 crop/hflip/scale/fps/setpts、libx264/aac）与 ffprobe 6.1.1；修复版本全量测试 **74 passed**，8 个真实变换通过；修复版 S1 `RELEASE_VERIFIED`（76 files, PDQ goldens 5/5）。
- **1024 测速分片核验与复用**：因新增 ffmpeg 导致 toolchain 元数据摘要从 `a17199db…` 变为 `d91e8fc6…`，在同环境下对相同 1024 片段重新提取并与原分片逐字段/逐数组比对：**1024/1024 完全一致，0 mismatch，1014 OK 均一致**；已验证分片已提升为活动缓存（原分片与本轮原活动分片均本地归档），S3b 将直接跳过这 1024 个片段，不重复解码。
- **无人值守**：`unattended_v42_pipeline.py` 顺序执行 S3a→S3b→S4，门禁失败/额度超限/不可恢复错误立即停止并记录；`unattended_live_pusher.py` 每 6 小时及阶段事件自动推送小体积真实回执/进度/摘要到本分支；GPU 保持 0 工时，旧 V3 只读监控、绝不抢占。
