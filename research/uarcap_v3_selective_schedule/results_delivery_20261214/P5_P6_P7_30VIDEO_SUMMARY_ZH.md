# UARCap V3 精选科研执行结果摘要（2026-12-14）

- 最终 DAG 判定：`AUTHORIZED_WORK_COMPLETE`；严格终验：`FINAL_ACCEPTANCE_PASS`
- 15/15 授权 DAG 任务 COMPLETE_VERIFIED；109 项暂缓任务零执行/零泄漏；M10 未伪造（DEFERRED_NOT_COMPLETE）
- 授权任务实际 GPU：7.5522 GPU-h；DAG 总有效 GPU 161.0397 h（部署前快照 152.800 h，增量 8.2397 h）；30 视频独立回放 666.7 s

## P5 A3（test2990，官方评分 CIDEr×100）
| 数据库 | CIDEr×100 | BLEU-4 | METEOR | ROUGE-L |
|---|---:|---:|---:|---:|
| msrvtt_orig | 70.6504 | 0.498584 | 0.323144 | 0.664231 |
| videoufo_100k | 68.8563 | 0.480643 | 0.323296 | 0.656114 |
| videoufo_full | 68.6940 | 0.481393 | 0.323370 | 0.657078 |

## P6 Gate（最小一致性 Gate）
COMPLETE_VERIFIED：真实 CUDA fused_external 视觉张量非零加载；decoupled 一致性通过；本地 Vicuna tokenizer 解析自 `server_paths.original_assets.vicuna_tokenizer_dir`（tokenizer.model SHA256 `9e556afd...`）。P6 正式 12 组保持暂缓，未自动释放。

## P7 六组 Original 基线（MSVD test670，CIDEr×100）
| 数据库 | k=1 | k=3 | k=5 |
|---|---:|---:|---:|
| msvd_orig | 157.1885 | 156.2894 | 154.5910 |
| videoufo_full | 154.1500 | 155.5125 | 147.1326 |
M10_P7_MSVD_14 保持 DEFERRED_NOT_COMPLETE；未用 test670 调参；逐样本预测按隔离策略不公开。

## 独立 30 视频 eval-mode 复现
- 30 视频 × 3 模式 × 2 重复（共 180 次推理，666.7 s）
- 各模式内重复一致率 30/30（100%），CIDEr 差 0
- C_full_model_eval 与 B_video_qformer_eval_only 完全一致 30/30（Δ=0）
- B/C 相对 A_faithful：25/30 完全一致，5 条变化，平均 ΔCIDEr×100 = +0.0482，最大 0.9667
- 未解析非确定性告警：0；独立目录输出，未混入正式结果

## 暂缓与阻塞
- 109 项暂缓任务（P4B、P6 正式 12 组、P7 剩余 8 组、P8A/P8B、P9、P10 剩余、完整 249 终交付）均未执行，状态保留。
- P9 VidHalluc 仍缺 5 项资产（BLOCKED_BY_ASSET）；P7 暂缓的 4 项 f2a 保持 FAILED（非授权）。
- RESEARCH_HOLD 生效；Watchdog 返回 `RESEARCH_HOLD_NO_RESTART`；Worker 已退出；GPU 锁无持有者、GPU 空闲。
