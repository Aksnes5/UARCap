# P2 工程故障根因报告：`tokenize() got an unexpected keyword argument 'truncate'`

- 生成时间（UTC）：2026-12-11
- 失败任务：`p2__dev300_qfes_gate_and_freeze`
- 失败位置：`research/uarcap_query_guided_selection/src/uarcap_qfes/eval_adapter.py:503`（冻结版本）
- 冻结代码 SHA：`29ec97deb49b3c355c80f11ad2577b68957b7358`
- 运行环境：`/home/bn/uarcap_v3_runtime/venv_preflight`，Python 3.10.8，torch 2.2.0+cu121
- Worker：PID 2911202，`python -m uarcap_qfes.server_runner`（3 天 15 小时持续运行）

---

## 1. 结论（先给答案）

**报错原因不是"模型不支持 truncate"，而是代码调用了一个并不存在的关键字参数。**

`eval_adapter.py` 从 **X-CLIP 仓库自带的 `clip` 包**导入 tokenizer，并把它当成 OpenAI CLIP 的 `tokenize` 使用：

```python
sys.path.insert(0, str(xclip_dir))   # xclip_dir = .../EvcapProject/X-CLIP
import clip
...
self._clip_tokenize = clip.tokenize
...
toks = self._clip_tokenize(chunk, truncate=True)   # ← 503 行
```

但该 `clip.tokenize` 的真实签名是：

```python
def tokenize(texts, context_length: int = 77, cut: bool = False) -> torch.LongTensor
```

它**没有 `truncate` 参数**，只有 `cut`。所以抛出：

```text
TypeError: tokenize() got an unexpected keyword argument 'truncate'
```

这是**工程接口不兼容**，不是科研假设失败，也不是模型/数据问题。

---

## 2. 逐项核实（按任务要求）

### 2.1 `self._clip_tokenize` 到底来自哪个包、模块、函数？

| 项目 | 实际值 |
|---|---|
| 包 | `clip`（X-CLIP 仓库自带，**不是** PyPI 的 `clip`/OpenAI CLIP） |
| 包目录 | `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/Display/EvcapProject/X-CLIP/clip/` |
| `__init__.py` | `from .clip import *` |
| 真实函数 | `clip/clip.py::tokenize`（第 168 行） |
| `clip/clip.py` SHA256 | `61c25bdf7fcb6e54296687a00314f79dd0d8954c33547627a5f14ddb851d0975` |
| `clip/simple_tokenizer.py` SHA256 | `d1b09f10ed3d1e2c343619cb98cbfacb92363dd8607526a43aa7fe2d60d15bad` |
| 导入方式 | `eval_adapter.ServerXClipSpanScorer.__init__`：`sys.path.insert(0, xclip_dir)` + `os.chdir(xclip_dir)` + `import clip`；`xclip_dir` 来自 `configs/server_paths.json` 的 `original_assets.xclip_repo_dir` |

### 2.2 当前 CLIP 实现及版本

- 这是作者仓库里的 **X-CLIP fork**，`clip/clip.py` 顶部直接 `from models.xclip import build_model`，并与 `X-CLIP/models/xclip_all.py` 配套。
- 该文件没有版本号；以文件 SHA256（见上）作为唯一版本标识。
- 不是 OpenAI `clip`，也不是 `open_clip`；环境中也未安装独立的 `clip` 包（`importlib.util.find_spec("clip")` 在 X-CLIP 目录之外为 `None`）。

### 2.3 当前 Tokenizer 真实函数签名

```python
# X-CLIP/clip/clip.py:168
def tokenize(texts: Union[str, List[str]], context_length: int = 77, cut: bool = False) -> torch.LongTensor:
```

- 只有 `cut`，没有 `truncate`。
- `cut=False` 时，超长输入直接 `raise RuntimeError("Input ... is too long for context length 77")`。
- `cut=True` 时，执行 `tokens = tokens[:context_length]`，**不会补回 `<|endoftext|>`**。

### 2.4 模型要求的 context_length

- X-CLIP checkpoint：`.../X-CLIP/modelpth/k600_16_16.pth`（744 MB，SHA256 `0025fe390df1f9b3262717c32d9134e828db53418abc097d1b73b378bfd6154c`）。
- `state_dict["positional_embedding"].shape[0] = 77`；`token_embedding.weight.shape[0] = 49408`。
- 因此 `context_length = 77`，与 `clip.tokenize` 的默认值一致。
- 修复后的代码从 checkpoint 读取该值（`self._clip_context_length`），并显式传入 tokenizer，避免硬编码漂移。

### 2.5 BOS/EOS、padding 与 attention mask 行为

- `SimpleTokenizer` 的特殊 token：`<|startoftext|>` = **49406**，`<|endoftext|>` = **49407**（EOT 是词表最大 id）。
- `tokenize` 输出形状 `[N, 77]`，`dtype=torch.long`；每条序列为 `[SOT] + BPE(text) + [EOT] + 0...0`，**用 0 右填充，没有 attention mask**。
- `XCLIP.encode_text`（`models/xclip_all.py:91`）用 **`eos_indx = text.argmax(dim=-1)`** 选择池化位置，注释明确写着 "eot_token is the highest number in each sequence"。

### 2.6 原始设计中 `truncate=True` 的真实语义

调用点写的是 OpenAI CLIP 风格的 `truncate=True`。OpenAI CLIP 的语义是：

```python
if len(tokens) > context_length:
    if truncate:
        tokens = tokens[:context_length]
        tokens[-1] = eot_token      # ← 保留/强制 EOT
    else:
        raise RuntimeError(...)
```

即：**截断到 77 个 token，并把最后一个位置强制设为 `<|endoftext|>`**，保证池化发生在序列末尾。

### 2.7 为什么不能简单删掉 `truncate=True` 或改成 `cut=True`？

我们做了实际验证（CPU，使用真实 tokenizer）：

```text
long_text = " ".join(["cat"] * 200)
clip.tokenize([long_text], context_length=77, cut=True)
  → EOT 不存在于输出中
  → token ids 的 argmax = 0（即 SOT，49406）
```

也就是说，若只把 `truncate=True` 改成 `cut=True`，一旦出现超长文本，`XCLIP.encode_text` 会**把 SOT（序列开头）当作池化位置**，而不是序列末尾。这会静默改变文本向量的语义，且不会报错。**这正是"不能简单删参数"的原因。**

因此修复采用：**`truncate=True` → `cut=True` 截断 + 在前 77 个位置中恢复 `<|endoftext|>`**，与 OpenAI CLIP 的 `truncate=True` 完全一致。

### 2.8 是否还有其他位置存在相同兼容性问题？

- 全包检索 `clip.tokenize` / `_clip_tokenize`：**只有 `eval_adapter.py` 一个调用点**。
- `ServerXClipSpanScorer` 被 P2 / P3 / P7 / P9 共用；修复对它们同时生效。
- P9 的 VidHalluc 查询资产（`vidhalluc_shared600_xclip_*.npy`）当前缺失，这是**独立于 tokenizer 的资产阻塞**；tokenizer 修复不会自动解除 P9。
- 其他 tokenizer（`PTBTokenizer` v1.3/v1.4、Vicuna `LlamaTokenizer`）签名正常，无同类问题。

---

## 3. 修复内容（最小工程改动）

修改文件：`research/uarcap_query_guided_selection/src/uarcap_qfes/eval_adapter.py`

1. 新增 `make_clip_tokenize_compat(tokenize_fn)`：
   - 若底层函数原生支持 `truncate`，直接透传；
   - 否则要求支持 `cut`，并把 `truncate=True` 映射为 `cut=True` + 恢复 EOT；
   - 逐条探测未截断长度（超长会触发底层 `RuntimeError`），只对真正超长的行设置 `out[i, -1] = eot_id`；
   - `truncate=False` 保持底层 `cut=False` 的"超长即报错"语义。
2. `ServerXClipSpanScorer.__init__`：
   - `self._clip_tokenize = make_clip_tokenize_compat(clip.tokenize)`；
   - 从 checkpoint 读取 `self._clip_context_length = int(sd["positional_embedding"].shape[0])`（在 `build_model` 删除该 key 之前）。
3. 调用点：
   - `self._clip_tokenize(chunk, context_length=self._clip_context_length, truncate=True)`。

**没有修改**：QFES 公式、证据选择逻辑、实验矩阵、模型权重、评分协议、统计标准、科学验证门槛。**没有新增人工标注/仲裁。**

---

## 4. CPU 验证结果（17/17 通过）

报告：`P2_COMPATIBILITY_TEST_REPORT.json`；测试：`tests/test_p2_tokenizer_compat.py`。

覆盖：
- 普通短文本；空文本/空白；`None`/非字符串异常输入；
- 精确边界（75/76/77/78 total tokens）；
- 超长英文（100/200/500 词）与中文长文本；
- 批量混合输入；
- 中文、英文、特殊字符；
- BOS/EOS/padding 一致性；
- 输出 shape `[N, 77]`、`dtype=torch.int64`、CPU 设备兼容；
- 与原生 `cut=True`（短文本）逐位相同；
- 与独立 OpenAI-CLIP oracle（含截断）逐位相同；
- `truncate=False` 超长仍报错；
- 截断行 `argmax == 76`（EOT），而非 naive `cut=True` 的 `argmax == 0`（SOT）；
- 文本→向量缓存一一对应（顺序、去重键、重复文本复用）；
- 真实 QFES 证据片段：
  - 规则分解器：300 个 dev300 query，5078 条唯一文本，最大 27 tokens，0 条超 77；
  - **生产 spaCy 分解器**（`en_core_web_lg`）：5456 条唯一文本，最大 27 tokens，0 条超 77，p99=21；
  - 因此 dev300 的真实证据全部走"短文本"路径，**与原生 `cut=True` 逐位相同**，修复不改变任何 dev300 证据向量；
  - 截断分支由构造的 >77 token 用例单独覆盖。
- checkpoint `positional_embedding.shape[0] == 77`、词表 49408；
- 生产 `ServerXClipSpanScorer(device="cpu")` 初始化后确实使用兼容包装器。

> 说明：CPU 上完整运行 `prompts_generator` 路径会因 `torch.cuda.amp.autocast()` 在无 CUDA 时被禁用、而缓存向量为 fp16 而触发 LayerNorm(Half) 不支持的报错。该路径在 GPU + CUDA autocast 下是既有的、未被本次修改触及的行为；本次未改动它，以免改变 GPU 数值路径。本报告只声明 tokenizer 层面的 CPU 验证结论。

---

## 5. 保留与可追溯性

| 项目 | 值 |
|---|---|
| 冻结代码 SHA | `29ec97deb49b3c355c80f11ad2577b68957b7358` |
| 修复分支 | `fix/uarcap-v3-p2-tokenizer-compat-20261211` |
| 修复提交 1 | `dde3682349badf0196af42076217136017b4a62b`（兼容层 + 16 项测试） |
| 修复提交 2 | `ac3bd52818f05a0385189dba1e0f7bc2a8c99591`（spaCy 真实证据子集测试） |
| 完整 diff | `P2_COMPATIBILITY_FIX.diff` |
| 测试报告 | `P2_COMPATIBILITY_TEST_REPORT.json`（17/17 PASS） |
| 原始 FAILED 事件 | 保留于 `DAG_EVENTS.jsonl`（未被修改） |
| 原始日志 | 保留于 systemd journal 与运行目录（未被删除） |

> P2 的 dev300 科学门槛复验、下游阻塞重算与 Worker 交接尚未执行；对应回执中明确标记为 `PENDING`，不会伪造 `COMPLETE_VERIFIED`。
