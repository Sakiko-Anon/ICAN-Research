# 官方插帧行为与本轮最小 wrapper

## 官方本地代码实际行为

核查文件均位于 `unimate/UniMate_Local/UniMate`：

- `unimate/inference/sample.py:880-906`：`--inbetween` 从被固定 clip 构造整条 `gt_motion`，以 `x1_known` 传入；`build_keep_mask` 生成时间掩码。
- `unimate/inference/motion_inbetweening.py:63-111`：掩码形状是 `(B,1,1,T)`。索引按生成窗口 `max_T` 解析，负数从窗口末尾计数，越界钳到 `[0,max_T-1]`，重复索引去重。`0,-1` 在 60 帧配置下精确解析为 `[0,59]`，不是首尾大片范围。
- 同文件 `:93-95` 及 `:180-197`：官方接收完整 `x1_known`，但每步只用 `torch.where(mask, (1-t)*eps+t*x1_known, x_t)` 替换选中槽；按这段算术，未选槽的值应被忽略。官方本身没有把未选槽清零，也没有逐调用安全断言。
- `sample.py:898-905`：短于 60 特征帧的 clip 会把真实最后特征复制到末尾保留槽；本实验输入均为 60 个有效特征槽，不经过此短 clip 复制分支。
- `motion_inbetweening.py:163-199`：50 步固定 Euler，端点在每一步都替换；本实验 wrapper 的 raw 模式保留相同算术。

因此，**官方原样已经能精确只夹两个时间特征槽**。本轮 wrapper 不是为了扩大或缩小官方 mask，而是为了把“非端点参考不会影响输出”从代码推断提升为显式清零、逐调用断言和同种子反事实验证。

另一个入口细节来自 `unimate/dataset/mixture/dataset.py:646-648`：`ground_motion_height=true` 时，加载器会减去整条 clip 的全局最低 Y。这意味着即便稍后在 sampler 清零非端点，端点高度仍可能在加载阶段被隐藏中段间接改变。本轮第一次指标重算实际发现了约 `0.0028328` 的这种端点根高度偏差。最终 wrapper 因此**不采用加载器给出的任何 GT 姿态值**，而是从独立保存的两端点特征文件重建 mask 中的观察槽；旧输出完整保留在 `superseded/grounding_v1_outputs`，最终模型全部重跑。

根投影的另一个现场修正是 facing 帧号：曾误用源帧 facing，独立端点检查在 jump seed 43 检出约 `7.64e-4` 根位置误差。该批 aligned 输出保留在 `superseded/root_frame_v1_outputs`；最终版本按官方特征/解码约定改用目标帧 facing，并重跑全部 aligned 与反事实单元。

## 特征帧、实际输出帧与速度

- `data_process/utils/motion_features.py` 和 `unimate/utils/motion_utils.py:154-179`：61 个原始姿态帧产生 60 个特征帧。每关节 12 维为 `RIFKE位置[0:3] + T-pose相对旋转6D[3:9] + 速度[9:12]`。
- 特征槽 `t` 的位置/旋转对应实际输出姿态 `t`；速度对应 `t -> t+1`。模型和解码器输出 60 个实际姿态帧，索引 0–59。槽 59 的出向速度没有第 60 个输出姿态可供影响。
- 若直接沿用完整参考，槽 0 的速度会读取被隐藏的第 1 帧。为避免这条跨帧泄漏，本轮在两个观察端点的物理速度通道全部置零；归一化张量中使用 `-mean/std`，不是把归一化零误当物理零。最后槽的出向速度也置零。
- SLERP/根线性对照只使用两个端点。其内部速度由这条确定性轨迹自身计算；不读取隐藏参考中段。

## 根 absolute / relative 与最后根位置限制

`unimate/utils/motion_utils.py:1-8,323-345` 明确：

- 根高度 Y 是绝对值；根 facing 6D 是每帧绝对朝向表示。
- 根 XZ 不在位置通道中存世界绝对坐标，而是从局部 facing 坐标系速度累计积分恢复。特征 `t` 的根速度使用**目标帧 `t+1` 的 facing**，解码时也在目标槽旋转回世界坐标。其他关节位置为根相对 RIFKE。
- 所以，官方只夹槽 0 和 59 能固定端点根高度、朝向和姿态特征，但**槽 59 的零出向速度不能规定已经积分得到的第 59 帧根 XZ**。

## wrapper 两种输出

### raw：保留原始输出

- 丢弃加载器的 GT 姿态值，从独立两端点文件重建 `x1_known`；清零所有非 mask 和 padding 值。
- 两个观察端点物理速度置零。
- 强制实际 mask 索引严格为 `[0,59]`，并检查条件字典不含 motion/GT。
- 每个固定步检查端点替换路径，记录 50 次实际去噪调用。
- 不做根轨迹投影；用于展示官方两槽替换在原根特征表示下的真实限制。

### aligned：ODE 内根端点净位移对齐版

在 raw 的基础上，仅增加一项：每次 Euler 更新后的 replacement 阶段，根据**两个端点世界根位置的 XZ 差**，对未观察的根速度槽 1–58 施加均匀世界位移修正，使当前根 facing 下积分得到的净位移等于端点差。槽 0 和 59 保持物理速度零。

- 不读取任何中间 GT root 位置、速度或轨迹。
- 在 50 步 ODE 内逐步施加，不是生成后硬写首尾，也不是输出后的 endpoint 覆盖。
- 原始 raw 输出单独保留，aligned 不冒充官方原样结果。
- `security_audit.json` 记录目标净位移、调用次数和最终投影误差；最终根位置误差另从解码后的实际输出独立重算。

## 无隐藏轨迹泄漏验证

每例额外构造一个端点完全相同、隐藏中段不同的 clip，以相同 seed 42 实际运行 aligned 模式。两例输出均要求逐位一致；结果见 `metrics.json` 的 `counterfactual_hidden_interior_controls`。观察张量、mask、逐步日志和审计 JSON 随各输出保存。
