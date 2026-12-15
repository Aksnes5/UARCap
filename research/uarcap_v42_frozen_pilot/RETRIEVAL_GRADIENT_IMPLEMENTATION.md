# UARCap V4.2 可微 X-CLIP 与全库精确 Plackett-Luce 梯度实现说明

- **实现模块**：`src/uarcap_v42_pilot/xclip_differentiable.py`、`src/uarcap_v42_pilot/exact_pl_gradient.py`
- **当前状态**：
  - 已完成开发：`IMPLEMENTED_LOCAL`
  - 已通过本地测试：`LOCAL_TEST_PASS`（见 `EXACT_GRADIENT_TEST_REPORT.json` 与 `tests/test_v42_exact_math.py`、`tests/test_v42_model_interface.py`）
  - 需要 GPU 验收：`GPU_ACCEPTANCE_REQUIRED`（真实 A6000 上加载 `k600_16_16.pth`、FP32 基准与 `TorchXCLIPConditionedWrapper` 实测）

## 1. 真实 X-CLIP 低秩接入与 11 步严格前向顺序

依据 `XCLIP_REAL_ARCHITECTURE.md`（提交 `992a6f90`），真实模块路径为 `model.prompts_generator.decoder[-1].cross_attn.v_proj`（类 `MulitHeadAttention`，`nn.Linear(512, 512, bias=False)`，8 头 × 64 维，scale = 0.125）：

- **冻结初始化**（`init_frozen_low_rank_factors`）：$W = W_0 + UV^T$，$U=0 \in \mathbb{R}^{512\times 8}$，$V$ 由 `PCG64(421220)` 生成标准正态矩阵经 FP64 薄 QR 正交化并固定 $R$ 对角非负（实测 $\|V^TV - I\|_\infty = 4.44 \times 10^{-16}$）。
- **严格 11 步前向顺序**（保留于 `TinyNumpyXCLIPConditioner` 与生产 `TorchXCLIPConditionedWrapper`）：
  1. `M = pg.norm(I)`（视觉 LayerNorm）
  2. `x = decoder[0](E, M)`（冻结首层提示）
  3. `q_in = decoder[-1].norm1(x)`
  4. `cross = cross_attn(q_in, M, M)`（`v_proj` 注入 $W_0 + UV^T$，显式避开含 `no_grad` 的 `cache_text`）
  5. `x_res = x + cross`（含 `proj.bias` 一次，即初始 $h_0$）
  6. `mlp_out = decoder[-1].mlp(decoder[-1].norm3(x_res))`
  7. `x_out = x_res + mlp_out`
  8. `prompt_out = pg.alpha * x_out`
  9. `cond = E + prompt_out`
  10. `z = cond / ||cond||_2`
  11. `s = z @ q_norm`
- 生产代码 `/media/bn/.../X-CLIP/` 原样保留，零修改。

## 2. 全库精确 Plackett-Luce 与共享尾部 VJP

- **全库分母零截断**：`exact_pl_log_prob_and_prefix_logz()` 与 `sample_pl_without_replacement()` 在完整合规去重文本库 $D$ 上采用 FP64 稳定逐前缀 `logsumexp`，禁止 Top-256 截断分母，禁止分块分别 softmax 拼接。
- **共享尾部 + 并集 $J$ 精确 VJP**（`compute_shared_tail_exact_gradients`）：
  - 对同视频四条列表 $\pi, T\pi, U\pi, \pi_2$ 构造并集 $J$（$|J| \le 20$）与共享尾部 $B = D \setminus J$；
  - 仅执行 **1 次**全库共享尾部 VJP（$g_B = \sum_{i\in B} p_{B,i} \nabla x_i$）+ 至多 **20 次**单行精确 VJP（$g_i = \nabla x_i, i \in J$），零物化百万行雅可比，精确恢复全部四条列表的 $\log p(\pi_l)$ 与 $\nabla \log p(\pi_l)$；
  - 完整复现 `EXACT_FULL_CORPUS_GRADIENT_PLAN.md` §5（37 行 6 列表）：与直接求导最大逐坐标误差 **`1.11e-15`**，与步长 `1e-5` 中心有限差分最大误差 **`2.97e-10`**，零和系数误差 **`1.26e-15`**。

## 3. $h_0 / C_h$ 优化验证与严格缓存失效规则

- 定义 $h_0 = x + \mathrm{Proj}(\mathrm{concat}_h A_h M W_{0,h}^T) + b_{\mathrm{proj}}$（含 `proj.bias` 一次）与 $C_h = A_h (M V) \in \mathbb{R}^{N \times 8 \times 8}$（每文本仅 64 个数）。
- 低秩增量仅通过 `proj` 的**线性部分**加入 $h_0$（绝不重复加偏置），随后完整执行 `norm3 -> MLP -> residual -> alpha -> +E -> L2 norm -> dot q`。
- **关键失效边界**：由于初始化时 $V$ 已经非零，代码通过 `v_fingerprint` 哈希比对与 `need_grad_v` 开关双重校验：
  - 初始 $U=0$ 且 `need_grad_v=False` 时，经参考实现验证前向误差 `0.0`、`grad_U` 误差 **`1.41e-18`**、`grad_V` 严格为 `0.0`；
  - 一旦 $V$ 改变或需要 `need_grad_v=True`（未来双因子更新），立即抛出 `H0_C_CACHE_INVALIDATED` 并强制使用直接重放路径，绝不静默切断 $V$ 梯度。

## 4. $T$、$U$ 对合表与 $q$ 解析对照

- $T$（真实 100K→500K 前五进出互换）与 $U$（同端点全错排 + `421218` 抽样 2048 候选表按冻结容差筛选后 `421219` 前 20 均匀抽选）严格在采样 $\pi$ 前冻结，满足 $T^2 = U^2 = \mathrm{id}$。
- $q$ 适配对照（`compute_q_adapter_analytical_gradients`）复用同一 4 条列表、分数、概率和奖励（0 额外解码），与中心有限差分最大误差 **`1.95e-09`**，仅报告位置内相对效率。
