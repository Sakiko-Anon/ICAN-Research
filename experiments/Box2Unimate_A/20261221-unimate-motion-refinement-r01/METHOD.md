# 方法说明：Flow Matching 插值引导修正（`METHOD.md`）

## 1. 源码核实的 UniMate 流匹配路径

经检查 `unimate/models/flow/path.py`（`ICPlan`，第 34–46、113–120 行）、`transport.py`（`check_interval`，第 183–211 行）与 `outputs/unimate_uniml3d_f60_v3/config.json`：

- `diff_model = "flow"`，`path_type = PathType.LINEAR`（`ICPlan`），`model_type = ModelType.VELOCITY`
- **时间定义**：`t = 0` 为纯高斯噪声 $x_0 = \varepsilon \sim \mathcal{N}(0, I)$，`t = 1` 为归一化干净运动数据 $x_1$。
- **线性插值路径**：
  $$x_t = t \cdot x_1 + (1 - t) \cdot \varepsilon$$
- **速度预测目标**：模型预测恒定方向速度场 $v_\theta(x_t, t, \text{cond}) \approx x_1 - \varepsilon$。
- **官方 `inbetween_sample_ode`**：从 `t0 = 0` 纯噪声出发，用 50 步固定步长 Euler 积分至 `t1 = 1`，每步后对 `keep_mask == True` 的位置硬替换为 $t \cdot x_{\text{known}} + (1 - t) \cdot \varepsilon$。

## 2. 为什么不能直接套用 DDPM SDEdit？

传统 DDPM 的 SDEdit 依赖 $\sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \varepsilon$ 的方差保持噪声日程并反向采样；而 UniMate 使用的是 **线性最优传输路径 `ICPlan`**（系数为 $t$ 和 $1 - t$，且预测速度 $v$ 而非噪声 $\varepsilon$）。直接套用 DDPM 系数会让模型看到超出训练分布的 $x_t$ 方差与偏移速度。

## 3. 插值引导的 Flow Matching 局部修正（`R3` / `R4`）

 strictly **零数据泄露**：构造插值初值 $x_{\text{init}}$ 时，**仅允许访问被观测的帧或关节**，隐藏区间的一切位置、旋转、根节点轨迹和速度全部屏蔽（单元测试自动验证篡改隐藏帧不影响 `x_init`、`x1_known` 与 `keep_mask`）。

1. **生成无泄露初始动画**：
   - `R0` / `R3`：仅用已观测帧/关节的局部四元数最短路径 SLERP + 根节点线性插值（边界外常值保持）。
   - `R1` / `R4`：仅用已观测帧/关节的解包裹旋转向量 `PchipInterpolator` + 根节点 PCHIP。
2. **编码至 UniMate 12 维特征空间并归一化**：
   - 经已验证的 `compute_unimate_motion_feats` + `apply_normalization` 得到归一化初值张量 $x_{\text{init}}$（`(1, J_pad, 12, 60)`）。
3. **沿 `ICPlan` 线性路径部分加噪**：
   - 采样 $\varepsilon \sim \mathcal{N}(0, I)$，构造起始状态：
     $$x_{t_{\text{start}}} = t_{\text{start}} \cdot x_{\text{init}} + (1 - t_{\text{start}}) \cdot \varepsilon$$
   - 注意强度极性（因为 `t = 1` 是干净数据）：
     - **低强度（`t_start = 0.75`）**：75% 插值 + 25% 噪声，仅积分 `[0.75, 1.0]`（13 步，与原 50 步保持同量级步长 `dt ≈ 0.019`）。
     - **中强度（`t_start = 0.50`）**：50% 插值 + 50% 噪声，积分 `[0.50, 1.0]`（25 步）。
     - **高强度（`t_start = 0.25`）**：25% 插值 + 75% 噪声，积分 `[0.25, 1.0]`（38 步）。
     - **纯噪声基线（`R2`, `t_start = 0.00`）**：100% 噪声，积分 `[0.0, 1.0]`（50 步）。
4. **受约束 Euler ODE 积分**：
   - 在每一步 $t_i \to t_{i+1}$ 后，仅对 `keep_mask == True`（已观测帧/关节的精确 HML 子槽位，含 `Hips` 3 子节点与必要的多分支父节点副本）执行解析路径替换：
     $$x_{t_{i+1}} \leftarrow \text{where}(\text{mask},\; t_{i+1} x_{\text{known}} + (1 - t_{i+1}) \varepsilon,\; x_{t_i} + \Delta t \cdot v_\theta(x_{t_i}, t_i, \text{cond}))$$

## 4. `R5`：运动学一致性校正（单独保存，不覆盖原始生成结果）

在保留原始生成输出 `raw_outputs.npz` 不变的前提下，`R5` 执行轻量化、无泄露的边界平滑与运动学一致性后处理：
1. 在未知区间与已知边界处使用局部余弦过渡权重（`blend_k = 3` 帧），消除关键帧/遮挡边界 1 帧硬切跳变；**已知帧严格保持 `0.0000` 偏差**。
2. 对未知区间的局部旋转执行轻度 Savitzky-Golay / 四元数球面平滑（窗口 5 帧），同时严格保持 `X-Bot 52` 固定骨长（通过 FK 重新计算全局关节位置，骨长误差 `< 1e-14 BU`）。
3. 接地约束：仅用已知支撑帧最低点或保持原地面 `y=0` 基准（不读取隐藏帧高度）。
