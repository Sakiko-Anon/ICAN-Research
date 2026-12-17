# 实验任务书：Box2UniMate_A 动作保真度与误差来源诊断

**实验编号：** `20261210-video01-fidelity-diagnosis-r01`

**工作区：** `D:\Projects\SSH\ican`

**实验对象：** video_01 实拍木偶 → X-Bot → UniMate

**核心目标：** 查明生成骨骼动画与实拍木偶动作不匹配的原因，区分 MoCap 输入、坐标映射、骨架适配、运动学恢复和 UniMate 生成条件各自造成的误差，建立可信的确定性 IK 对照基线。

---

## 一、实验背景与核心问题

上一轮 UniMate 长序列拼接实验已经部分解决窗口硬切问题，但生成动画仍然存在明显的动作保真度问题：

1. 实拍主要是木偶解剖左臂运动，生成结果却出现另一侧手臂运动、双臂交叉等现象。
2. 手臂抬举方向、幅度与实拍不一致。
3. 动作峰值出现时间与实拍不一致。
4. 非目标手臂、躯干和双腿出现不必要的动作。
5. 结束时未能稳定恢复实拍初始姿态。
6. UniMate 特征空间中的腕部位置约束正确，但固定骨长 FK 恢复后的实际腕部位置仍有明显偏差。

本轮不预设问题一定来自 UniMate，也不预设左右手映射一定错误。

需要通过对照实验回答：

- MoCap 是否正确识别了木偶的解剖左臂？
- 图像坐标、三维坐标和 X-Bot 骨架坐标是否正确转换？
- 当前腕部代理和肘部 IK 是否准确描述了真实手臂？
- 如果直接使用确定性 IK，能否比 UniMate 更准确地还原实拍动作？
- UniMate 是否在生成过程中偏离了已经提供的运动条件？
- 是否存在 RIC、局部旋转和 FK 恢复之间的不一致？

## 二、输入冻结与实验限制

### 2.1 固定输入

源视频：

`D:\Projects\SSH\ican\dancingbox\results_5090\camera_tests\video_01\input\processed_h264.mp4`

数据规格：

- 371 帧。
- 30 FPS。
- 1080×1920。
- MoCap 原始采样为 186 帧、15 FPS。
- 原始 BBox 形状 `(186,2,8,3)`。
- 原始帧映射 `S=2M`。
- 370 个运动特征帧对应 371 个姿态帧。

正式 MoCap 对象：

- 对象 0：躯干。
- 对象 1：木偶整条解剖左臂。
- BBox 0 对应躯干。
- BBox 1 对应左臂。
- 不将此前上下臂分割的 r03 结果替换为本轮主输入。

输入数据从已有实验 manifest 中定位，重点检查：

- `bbox/bboxs_raw.npy`
- `bbox/bboxs_clean.npy`
- `bbox/bbox_validity.csv`
- `clean_flags.json`
- `inputs/frame_mapping.csv`
- `comparison/keyframes/source_labels.csv`

如果实际路径或文件名不同，以 manifest 中记录的真实路径为准，并在报告中说明。

### 2.2 冻结历史实验

复用以下实验：

- `experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/`
- `experiments/Box2Unimate_A/20261210-video01-unimate-stitch-r01/`

复用已有：

- 全帧固定骨长 IK。
- Sparse Linear IK。
- UniMate Dense-42、Dense-43。
- UniMate Sparse-42、Sparse-43。
- 原始硬切动画。
- Cosine/SLERP 融合动画。
- 条件式滑动窗口动画。
- 原始模型输出、特征、keep mask、FK 结果及审计数据。
- 已审核的源视频关键帧标注。

### 2.3 禁止事项

1. 禁止重新运行 Pi3、SAM2、CoTracker3。
2. 禁止重新制作或替换原始 MoCap 数据。
3. 禁止自动交换左右手来追求视觉效果。
4. 禁止擅自修改 BBox 定义、骨长、尺度和骨架拓扑。
5. 禁止修改 UniMate 官方权重。
6. 禁止使用 Mannequin22，统一使用 X-Bot。
7. 禁止全序列强平滑掩盖原始错误。
8. 禁止覆盖历史实验及其视频、模型输出和报告。
9. 禁止将推断出来的肘部、腕部代理描述为真实观测关节。
10. 禁止将未经标定的二维图像误差称为三维 MPJPE。

所有新实验在独立目录完成。

---

## 三、第一阶段：MoCap 输入和坐标映射审计

**这是本轮最优先的工作。未完成这一阶段，不得开始新的模型采样。**

### 3.1 验证左右手映射

从源视频中提取已有人工审核的关键帧。

建立完整映射表：

| 层级 | 对应对象 |
|---|---|
| 实拍 | 木偶解剖左臂 |
| MoCap | BBox 1 |
| 三维代理 | Clean 左臂框 |
| 腕部目标 | 左臂框中心代理 |
| X-Bot | `mixamorig:LeftHand` |
| 肘部 | Two-Bone IK 推断 |
| 肩部 | 躯干与骨架锚点 |

重点检查：

- 视频是否经过水平镜像。
- 相机坐标的 X/Y/Z 方向。
- 图像 Y 轴向下与三维 Y 轴向上的转换。
- 相机坐标至世界坐标的旋转和反射。
- 世界坐标至 X-Bot 根节点坐标的转换。
- X-Bot 左右手骨骼命名。
- Mixamo BFS 顺序与实际骨骼名称的映射。
- Root facing 是否引起左右视觉方向反转。

输出完整坐标变换矩阵、关节名称映射表和左右侧验证截图。

**不得仅凭渲染画面判断左右手是否交换，必须追溯原始输入坐标。**

### 3.2 检查首帧姿态

重点检查 S0。

实拍木偶初始状态为双臂自然下垂，但此前确定性 IK 的左臂初始姿态存在近水平的异常。

需要检查：

1. 原始 BBox 的初始位置。
2. Clean BBox 的初始位置。
3. 肩部锚点。
4. 腕部代理。
5. 二骨 IK 求解结果。
6. X-Bot 首帧实际 FK 姿态。

同时检查 S369、S370 的结束状态。

特别注意：S370 是最后一个姿态帧，不是一个额外独立采样的运动特征锚点。必须按原有时间映射处理。

### 3.3 输出

- `source_audit/coordinate_audit.md`
- `source_audit/joint_mapping.csv`
- `source_audit/transform_matrices.json`
- `source_audit/keyframe_overlay.png`
- `source_audit/keyframe_comparison.mp4`

如果发现映射问题，只记录问题和修正方案，不得直接修改冻结输入。

---

## 四、第二阶段：腕部代理与 IK 质量诊断

### 4.1 检查当前代理定义

当前定义：

- 肩部：由躯干和骨架锚点确定。
- 腕部：Clean 整条左臂 BBox 的中心。
- 肘部：Two-Bone IK 推断。
- 手臂长度：使用冻结的 X-Bot 目标骨长。
- 右臂及双腿：保持 T-pose 先验。

需要明确：

左臂 BBox 包含木掌，因此 BBox 中心不是真实解剖腕点。

不能直接将其当作真实腕部三维位置。

### 4.2 检查数据质量

逐帧统计：

- 原始观测。
- 插值。
- Clean 补值。
- 无效观测。
- BBox 异常跳变。
- 腕部代理速度。
- 肩腕距离。
- IK 可达性。
- 超出可达范围的程度。

重新核对历史记录中的：

- 186 个 MoCap 样本。
- 134 个有观测支撑的左臂框。
- 52 个 Clean 填补样本。
- 82/371 个略超可达域的姿态帧。
- 最大可达误差约 0.0514 BU。

必须区分 15 FPS 样本统计和 30 FPS 重采样后的帧统计，不能混用分母。

### 4.3 代理语义对照

利用现有源视频关键帧标注，检查：

- 左臂框中心与实际腕部可见位置的偏差。
- 肘部 IK 位置与可见肘关节的偏差。
- 肩部锚点与实拍肩关节的偏差。
- 手臂框旋转和骨骼手臂方向是否一致。

可以提出替代腕部代理定义，但必须作为独立实验分支，保留原始代理。

不能用新的代理定义覆盖历史结果。

### 4.4 输出

- `input_quality/observation_statistics.csv`
- `input_quality/reachability.csv`
- `input_quality/proxy_error.csv`
- `input_quality/proxy_semantics.md`
- `input_quality/arm_chain_visualization.mp4`

---

## 五、第三阶段：建立可信的确定性 IK 基线

本阶段不使用生成模型。

目标是回答：仅凭当前 MoCap 输入，能否正确还原实拍木偶的手臂运动？

### 实验 A：全帧固定骨长 IK

复用已有全帧 IK，必要时从冻结输入重新计算。

要求：

- 固定 X-Bot 骨长。
- 固定肩部锚点。
- 使用当前腕部代理。
- 使用 Two-Bone IK 求解肘部。
- 记录不可达帧。
- 不允许通过任意缩短骨骼消除不可达问题。

输出：

- 371 帧完整动画。
- FBX、GLB。
- 每帧肩肘腕世界坐标。
- 左上臂、前臂方向。
- 骨长误差。
- IK 残差。

### 实验 B：Sparse Linear + IK

复用现有 Sparse Linear IK。

检查：

- 关键帧是否正确保持。
- 中间帧插值是否连续。
- 抬臂和落臂时间是否正确。
- 是否产生明显滑动。
- 是否能够恢复初始姿态。

这是本轮的重要比较基线。

### 实验 C：人工关键帧校正对照

优先使用已有的：

`comparison/keyframes/source_labels.csv`

复核已有标注，不得擅自改变其含义。

如果现有标注不足以判断肩、肘、腕的位置：

1. 生成关键帧标注图。
2. 附带原始视频帧和现有骨架叠加。
3. 创建人工标注 CSV/JSON 模板。
4. 等待用户审核后再使用新增标注。

不得自行编造三维真值。

完成后，分别测试人工校正关键帧驱动的确定性 IK 与现有输入 IK。

---

## 六、第四阶段：UniMate 生成质量诊断

复用历史生成结果，不要一开始就重新采样。

### 6.1 首先审计模型真实输入

检查：

- 实际 `joint_names`。
- X-Bot 骨骼顺序。
- 特征张量形状。
- 模型实际有效关节数量。
- 零填充关节槽位。
- Graph adjacency。
- 位置、旋转和速度通道。
- keep mask。
- 根节点坐标。
- 所有尺度转换。

特别核对历史报告中不同阶段的关节数量口径，不能仅凭导出骨架有 52 个关节，就认定模型实际使用了 52 个有效关节。

### 6.2 检查现有约束定义

重点审计当前条件：

- `Root_M`：躯干高度与 facing。
- `Wrist_L`：腕部代理的 RIC 位置。
- 肘部：未直接锁定。
- 局部旋转：大部分未锁定。
- 速度通道：未锁定。
- 根节点水平运动：由速度等通道决定。

核对这些条件是否与实际输入和 sampler 执行一致。

### 6.3 RIC 与 FK 差异诊断

这是本阶段最重要的任务。

对每帧计算：

1. 模型输出的腕部 RIC 位置。
2. 由局部旋转恢复的腕部 FK 位置。
3. 原始腕部代理位置。
4. RIC 与 FK 的三维差向量。
5. 肩、肘、腕局部旋转。
6. 根节点平移和朝向。
7. 固定骨长 FK 的实际腕部位置。

特别关注：

为什么 keep mask 中的腕部位置误差接近零，而恢复后的骨骼腕部却与目标相差约 0.75 BU。

必须找到具体涉及的特征通道、坐标变换、局部旋转和 FK 计算环节。

不能简单归因于模型训练不足。

### 6.4 对照已有生成结果

至少比较：

| 方法 | 数据 |
|---|---|
| 全帧 IK | 确定性基线 |
| Sparse Linear + IK | 确定性插值 |
| UniMate Dense-42 | 原始生成 |
| UniMate Dense-43 | 原始生成 |
| UniMate Sparse-42 | 原始生成 |
| UniMate Sparse-43 | 原始生成 |
| Cosine/SLERP | 拼接修复 |
| 条件式滑窗 | 长序列生成 |

所有方法统一：

- 371 姿态帧。
- 30 FPS。
- 同一源帧映射。
- 同一 X-Bot 骨架。
- 同一相机视角。
- 同一评价区间。

---

## 七、第五阶段：受控条件消融

完成前三、四阶段后，如果确认坐标和输入映射没有问题，再进行少量新模型采样。

不需要重新跑完整 8 窗口。

先选择 Dense-42，做三个独立的 60 帧实验：

| 方案 | 条件 |
|---|---|
| C0 | 当前 Wrist_L RIC 位置条件 |
| C1 | C0 + IK 推断肘部位置条件 |
| C2 | C1 + IK 推断的左臂关节旋转条件 |

要求：

- 使用同一 checkpoint。
- 使用相同 seed。
- 使用相同噪声初始化。
- 使用相同文本提示词。
- 只改变 keep mask 中指定的条件。
- 保存完整条件张量和采样结果。

新实验提示词使用明确对象类型：

`A wooden articulated artist mannequin raises and lowers its anatomical left arm while keeping its torso, right arm and legs still.`

注意：

C1、C2 使用的肘部及旋转来自 IK 推断，不是独立真实观测。因此这组实验只能判断模型对增加运动学条件的响应能力，不能作为真实动作精度的证明。

如果前面的坐标映射或关键帧审核未通过，则不执行本阶段，先报告阻塞原因。

---

## 八、评价指标与验收标准

所有指标必须分层，不得只报告一个综合 RMS。

### 8.1 输入质量

- 原始观测覆盖率。
- 插值与补值比例。
- BBox 异常率。
- IK 可达率。
- 坐标映射正确性。

### 8.2 动作保真度

- 肩部位置和方向。
- 肘部位置和弯曲角度。
- 腕部代理位置。
- 上臂、前臂方向误差。
- 抬举峰值及出现时间。
- 动作开始和结束时间。
- 首尾姿态差异。

有人工二维标注的帧，计算图像平面误差，并以躯干高度归一化。

没有相机标定和独立三维真值的部分，只报告二维误差或代理误差，不报告三维真实关节误差。

### 8.3 非目标部位运动

检查：

- 右臂是否保持静止。
- 双腿是否保持静止。
- 躯干是否出现不必要的旋转或位移。
- 是否产生输入中不存在的双臂交叉等动作。

### 8.4 RIC/FK 一致性

分别报告：

- RIC 位置误差。
- FK 实际位置误差。
- RIC-FK 差异。
- 局部旋转变化。
- 骨长误差。

### 8.5 连续性

继续保留：

- 最大步长。
- 非接缝 P95。
- 最大加速度。
- 最大 Jerk。
- 接缝前后速度差。

但连续性不得替代动作保真度。

### 8.6 通过条件

分开判定：

**输入映射 PASS：**

- 左右侧及坐标系得到明确验证。
- 原始帧与 MoCap 帧映射无错误。
- 关节名称和骨架映射一致。

**IK 基线 PASS：**

- 可达帧的固定骨长求解正确。
- 骨长残差不超过 1e-6 BU。
- 不可达帧独立记录。
- 可视化与已审核源帧方向一致。

**MoGen 保真 PASS：**

- 有效观测帧上的实际 FK 误差不劣于 Sparse Linear + IK 基线。
- 抬臂和落臂时序与实拍相符。
- 不产生明显的非目标肢体动作。
- 首尾姿态与实拍相符。

如果只通过特征空间约束保持，不得判定 MoGen 保真通过。

---

## 九、产物目录与交付要求

实验根目录：

`experiments/Box2Unimate_A/20261210-video01-fidelity-diagnosis-r01/`

如果仓库中已有同名父目录，沿用现有大小写和命名规范。

目录结构：

```text
20261210-video01-fidelity-diagnosis-r01/
├── README.md
├── TASK.md
├── REPORT_zh.md
├── FAILURE_ANALYSIS.md
├── COMMANDS.md
├── manifest.json
├── SHA256SUMS.txt
│
├── source_audit/
│   ├── coordinate_audit.md
│   ├── joint_mapping.csv
│   ├── transform_matrices.json
│   ├── keyframe_overlay.png
│   └── keyframe_comparison.mp4
│
├── input_quality/
│   ├── observation_statistics.csv
│   ├── reachability.csv
│   ├── proxy_error.csv
│   └── proxy_semantics.md
│
├── baselines/
│   ├── full_frame_ik/
│   └── sparse_linear_ik/
│
├── unimate_audit/
│   ├── model_input_audit.json
│   ├── condition_audit.json
│   ├── ric_fk_gap.csv
│   └── joint_mapping_audit.csv
│
├── ablations/
│   ├── C0/
│   ├── C1/
│   └── C2/
│
├── comparison/
│   ├── fidelity_overview.mp4
│   ├── keyframe_comparison.png
│   ├── joint_angle_curves.png
│   ├── action_timing.csv
│   ├── limb_drift.csv
│   └── fidelity_metrics.csv
│
├── artifacts/
│   ├── IK/
│   ├── Linear/
│   └── UniMate/
│
└── logs/
```

不适用的阶段可以保留目录并写明 BLOCKED / NOT RUN，不得伪造结果。

### 必须交付的动画

- 全帧 IK：GLB、FBX、MP4。
- Sparse Linear IK：GLB、FBX、MP4。
- UniMate 对照：复用历史产物或生成新的独立版本。
- 同步对比视频：实拍、MoCap 叠加、IK、Linear、UniMate。

视频要求：

- 全部同步至同一帧索引。
- 标注当前源帧 S。
- 保留原始实拍画面。
- 采用统一的 X-Bot 视角和缩放。
- 不能通过不同视角、不同缩放制造视觉优势。

---

## 十、最终报告必须回答的问题

报告开头先给出结论表：

| 问题 | 结论 |
|---|---|
| MoCap 左右手映射是否正确？ | |
| 坐标系转换是否正确？ | |
| 初始姿态是否正确？ | |
| 腕部代理是否合理？ | |
| 肘部 IK 是否可靠？ | |
| 全帧 IK 能否还原实拍？ | |
| Sparse Linear 是否可靠？ | |
| UniMate 是否保持腕部位置？ | |
| RIC-FK 偏差来源是什么？ | |
| UniMate 是否产生非目标动作？ | |
| 是否值得继续优化 UniMate？ | |

每项标记：

- CONFIRMED：已有证据确认。
- LIKELY：有证据支持，但因果未完全确认。
- UNRESOLVED：证据不足。
- PASS / FAIL：对应验收项目结果。

最终必须给出三个决策：

1. 当前 MoCap 输入能否作为可靠的实物动作驱动输入？
2. UniMate 当前版本能否作为项目的主要 MoGen？
3. 下一轮应该修复 MoCap、代理定义、坐标映射、条件输入，还是 FK 解码？

**本轮不以生成更多动画为目标，而以查清现有动画为什么不匹配为目标。**

先完成输入审计、确定性 IK 对照和历史 UniMate 结果复核，再决定是否进行受控采样。

最终向用户交付报告、完整产物位置、复现命令、验收视频及明确的技术决策。不得只提交一份总结性 Markdown 报告。