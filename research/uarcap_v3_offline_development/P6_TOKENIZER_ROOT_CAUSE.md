# P6 `gate__p6_fusion_decoupled_invariance` Tokenizer 阻塞根因与修复报告

## 1. 失败现场与阻塞范围

- **失败任务**：`gate__p6_fusion_decoupled_invariance`（`SP08_P6_FUSION_DECOUPLED_VISUAL_INVARIANCE`）
- **真实报错**：`OSError: Can't load tokenizer for 'vicuna-7b-v1.3'.`
- **级联阻塞**：全部 **12 组** P6 正式评估任务（`p6__{msrvtt_orig,videoufo_full}__{original,f5_qfes_joint,f2a_random_span_seedA}__k{5,7}`）均处于 `BLOCKED_BY_DEPENDENCY`。

## 2. 精确源码调用链与根因定位

真实调用链：
1. `server_runner.py` (`ttype == "fusion_gate"`) → `run_p6_fusion_invariance_probe_server(...)`
2. `eval_adapter.py:run_p6_fusion_invariance_probe_server` → `load_fusion_or_msvd_evcap_faithful(deploy_dir="/home/bn/videoufo_research/evcap_external", ...)`
3. `load_fusion_or_msvd_evcap_faithful` 执行 `os.chdir("/home/bn/videoufo_research/evcap_external")` 后，**硬编码传入相对名称 `llama_model="vicuna-7b-v1.3"`**（第 1149 行 MSVD 分支、第 1186 行 MSR-VTT Fusion 分支；以及 `load_textonly_evcap_faithful` 第 1074 行）。
4. 原论文 `evcap_fix_video_llama_xclip_msrvtt_smallcap_quality_fusion_gate_prompt5.py` 第 149 行调用 `LlamaTokenizer.from_pretrained(llama_model, use_fast=False, repo_type='lmsys')`。

**为何 Text-only 成功而 P6 Fusion 失败？**
- Text-only 运行目录为 `legacy_baseline_deploy = /home/bn/uarcap_original_baseline_deploy`，其下碰巧存在本地 `./vicuna-7b-v1.3` 目录/符号链接；
- P6 Fusion / P7 MSVD 运行目录切换为 `fusion_deploy_dir = /home/bn/videoufo_research/evcap_external`，其下**没有** `./vicuna-7b-v1.3`；同时离线环境强制 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` 禁止在线拉取，于是立刻抛出 `OSError`。
- 实际上，服务器经认证的绝对本地目录早已登记在 `configs/server_paths.json`（`original_assets.vicuna_tokenizer_dir`）并在 `F4_F5_REAL_INPUT_EVIDENCE.json` 中实测加载通过：
  `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/repro_evcap/models/vicuna-7b-v1.3`

## 3. 最小工程修复（严禁关闭科学一致性 Gate、严禁在线下载）

- 在 `eval_adapter.py` 新增 `resolve_local_vicuna_model_dir(server_paths, deploy_dir, require_exists=True)`：
  1. 优先读取 `server_paths["original_assets"]["vicuna_tokenizer_dir"]` 的绝对本地路径；仅在缺省时回退 `Path(deploy_dir) / "vicuna-7b-v1.3"`；
  2. 本地目录不存在时直接抛出 `FileNotFoundError`（绝不联网下载）；
  3. 保持路径包含 `'7b'` 子串，确保 EVCap 第 218 行 `if '7b' in llama_model: load_from_pretrained('download/videollama/baseline_2_7B_Pretrained.pth')` 语义完全不变；
  4. 将 `llama_model_dir` 统一传入 `load_fusion_or_msvd_evcap_faithful`（同时修复 P6 Gate、P6 12 组正式评估与 P7 MSVD 评估！）与 `load_textonly_evcap_faithful`，并在 `load_audit` 记录 `llama_model_provenance` 与 `tokenizer_model_sha256`。
- 完整保留 `SP08_P6_FUSION_DECOUPLED_VISUAL_INVARIANCE` 真实 CUDA 张量不变性 Gate（绝不绕过或关闭）。
