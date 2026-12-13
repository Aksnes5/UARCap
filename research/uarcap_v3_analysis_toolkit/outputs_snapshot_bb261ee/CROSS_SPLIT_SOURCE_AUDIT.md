# 跨开发集（dev300）与测试集（test2690）参考重合与源视频审计

## 1. 跨划分文本重合实测（独立复算，冻结 test2990 59,800 条参考）

在 `test2690` 与 `dev300` 之间共检出 **4 对**视频共享至少 5 条去标点小写规范化后的不同参考字幕：

| 测试视频 (`test2690`) | 开发视频 (`dev300`) | 共享不同参考条数 | 仅在此对出现的独享条数 | 共享参考示例 |
|---|---|---:|---:|---|
| `datasets/MSRVTT-v2/videos/video7351.mp4` | `datasets/MSRVTT-v2/videos/video9859.mp4` | 9 | 6 | `a guy is dancing on stage` |
| `datasets/MSRVTT-v2/videos/video7101.mp4` | `datasets/MSRVTT-v2/videos/video7919.mp4` | 6 | 0 | `a person is playing a video game` |
| `datasets/MSRVTT-v2/videos/video8010.mp4` | `datasets/MSRVTT-v2/videos/video7919.mp4` | 5 | 0 | `a person is playing a video game` |
| `datasets/MSRVTT-v2/videos/video9586.mp4` | `datasets/MSRVTT-v2/videos/video8459.mp4` | 5 | 3 | `a person is playing a mario video game` |

## 2. 独立探索性排除敏感性（不删除任何正式测试样本）

保持冻结原 IDF 与官方正式分数不变，仅作独立探索性敏感性检查（临时排除上述重合测试视频）：

| 条件 | 全量 test2690 (`F5 − Original`) | 排除重合对后 (`F5 − Original`) | 临时排除数 |
|---|---:|---:|---:|
| `videoufo_full__k5` | `-0.1799` | `-0.1478` | 4 |
| `videoufo_full__k7` | `+1.4278` | `+1.4299` | 4 |
| `msrvtt_orig__k5` | `-0.1610` | `-0.1613` | 4 |
| `msrvtt_orig__k7` | `-0.6791` | `-0.6801` | 4 |

## 3. 结论边界与服务器媒体元数据核验接口

- **尚不能证明视频泄漏**：字幕重合可能源于相同或高度相似的通用日常画面（如多人说话、做饭、唱歌等模板化标注），也可能源于同源 YouTube 视频的邻近切片；仅凭参考文本重合**绝不直接删除测试样本**。
- **已实现的服务器只读复核接口**：`uarcap_v3_analysis_toolkit.supplementary_p2_p3_ref_audit.cross_split_near_duplicate_audit(...)` 支持直接接入服务器 `test_videodatainfo.json`（官方 YouTube `url`、`start time`、`end time`）、视频内容 SHA-256 及 `msrvtt_test_video_xclip_faithful_v2_video_fp16.npy` 余弦近重复核查，留待服务器只读采集后最终定性。
