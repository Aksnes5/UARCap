# UARCap V3 生产服务器零 Token 只读核验摘要

- **生成时间（UTC）**：`2026-12-13T09:55:08.937089+00:00`
- **总耗时**：`17.7408 s`（GPU 设备：`DISABLED`）
- **S01 判定结论**：`REVIEW_REQUIRED` / 场景 `B_REVIEW_REQUIRED` / 受影响视频数 `0` / 重跑建议 `HOLD_DO_NOT_RERUN_COMPLETE_MISSING_VERIFICATION_FIRST`
- **P5 历史校准状态**：`VERIFIED_EXACT_DEV300`
- **F4/F5 实际输入核查状态**：`OK`（tokenizer=`LOCAL_CPU_VICUNA_TOKENIZER`，span_trace=`UNKNOWN_NOT_SAVED`）
- **跨划分 4 对媒体核查状态**：`OK`
- **P7/P9 资产核查状态**：`REVIEW_REQUIRED`（P9 缺失文件数=`5`）
- **M4/M5 恢复就绪核查状态**：`OK`
- **当前 Worker 运行状态**：`pid=2210664`, `alive=True`

## 各模块状态

| 模块 | 状态 | 耗时 (s) |
|---|---|---:|
| `A_S01_VIDEO` | `REVIEW_REQUIRED` | `14.0515` |
| `B_P5_CALIBRATION` | `VERIFIED_EXACT_DEV300` | `0.0032` |
| `C_F4_F5_INPUT` | `OK` | `3.6362` |
| `D_RUNTIME_IDENTITY` | `OK` | `0.0142` |
| `E_CROSS_SPLIT_MEDIA` | `OK` | `0.0336` |
| `F_P7_P9_ASSETS` | `REVIEW_REQUIRED` | `0.0001` |
| `G_M4_M5_READINESS` | `OK` | `0.0001` |
