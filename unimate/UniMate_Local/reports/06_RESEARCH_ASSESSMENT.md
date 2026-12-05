# 06_RESEARCH_ASSESSMENT — 科研适用性评估

> 目标研究方向：**实体关节人偶通过摄像头提供稀疏姿态输入，驱动人形、鸟类、走兽及其他非人形角色的三维动画生成**。
> 评估基准：commit `b78c780` 源码实证分析。明确区分三级能力：
> ✅ 已验证（代码读过且设计好了实测路径）｜🔧 源码支持但未实测｜💡 研究设想（需自行开发）。

## 1. UniMate 现成能力盘点

| 能力 | 级别 | 依据 |
|---|---|---|
| 任意拓扑骨架的文本驱动动画 | ✅（待服务器实测） | `unimate/inference/sample.py` + 三示例资产 |
| 同一 checkpoint 跨骨架泛化（鸟/四足/鱼） | ✅（设计 T4 实验） | 三示例拓扑差异大（51/18/16 关节） |
| 自定义 rigged 资产接入（GLB/glTF/FBX） | 🔧 | `data_process/rig_preprocess`（导出→标注→review→特征→烘焙） |
| Motion In-Betweening（首尾帧钉住生成中间） | 🔧 | `motion_inbetweening.py`：replacement-style flow |
| Motion Editing（按关节钉住重生成） | 🔧 | `motion_editing.py` |
| Motion Expansion（长动作链式生成） | 🔧 | `motion_expansion.py` |
| 网格驱动导出 GLB/FBX | ✅（待实测） | `mesh_animation/animate_motion.py` |

## 2. 实体姿态数据 → UniMate 输入的转换路径

摄像头/人偶给出的是**世界系稀疏关节点（或 2D/3D pose）**。UniMate 需要的是 `(T, J, 12)` 归一化前特征或等价的 `global_positions + local_rotations + root_facing_quat`（见 `data_process/utils/motion_features.py` 的 save_clip 约定）。转换需要：

1. **骨骼化**：把人偶关节映射到目标角色的骨架拓扑（人形→鸟/兽是跨拓扑映射，最难）；
2. **朝向估计**：得 root facing quat（`realign_unimate_clip` 假设 frame-0 朝 +Z）；
3. **局部化**：全局位置 → 相对 root 的 RIFKE 局部坐标、相邻帧速度；
4. **旋转求逆**：由目标骨架 rest-pose offsets + 期望关节位置反解局部旋转（FK 的逆问题，可用 `Motion` 库的 IK 或解析 two-bone IK）；
5. **归一化**：按 cond 的 `scale_factor` / `dataset_stats` 缩放。

**捷径**：若只要求“稀疏关键帧约束”，不必构造完整 12 维特征——in-betweening 只需要 `x1_known` 在**模型归一化空间**的 `(J,12,T)` 张量，被钉帧逐帧替换即可（见下节）。

## 3. 人形实体人偶 → 非人形骨架的映射难题

| 难题 | 说明 |
|---|---|
| 拓扑错位 | 人偶 20–30 关节 vs 目标 16–51 关节，无天然对应；需要 learnable retarget 或手工关节对（`rig_preprocess` 的 label 词表 `clean_joint_names` 提供了共享解剖语义层，可直接复用做映射桥梁） |
| 朝向定义不同 | 人形用左右髋定义 facing；蛇/鱼用头尾轴（`face_joint_idxs.body_axis`）。词表层面已支持 |
| 运动学约束 | 鸟翅膀是链式双关节，人偶手臂不能直接搬；需要语义级映射（“扇翅”≠“挥臂”的轨迹复制） |
| 尺度 | 各骨架 `scale_factor` 差异大（实测 Eagle 0.014 / Go2 1.39 / Shark 0.097），跨骨架迁移必须重新归一化 |

## 4. Motion In-Betweening 接口可直接复用的部分

源码级结论（`motion_inbetweening.py` + `sample.py`）：

1. clip 格式：数据集特征 NPZ（global_positions / local_rotations / root_facing_quat + cond 引用），或采样器输出的 12 维 npy；
2. 关键帧约束：`--keep_frames "0,15,-1"` 有符号索引（负数从生成窗口末尾倒数，`-1`=末帧）；
3. **支持任意时间位置的稀疏帧**（任意整数索引子集）；
4. 精确性机制：线性插值路径下被钉帧每步被替换为 `(1-t)·ε + t·x1_known`，t=1 时被钉帧**严格等于**输入（replacement-style，无需 RePaint 式循环）；
5. 约束保证是构造性的（不是 loss 软约束），所以“指定帧满足原约束”是数学保证，可做定量验证（钉帧误差应≈0）；
6. **不支持跨骨架关键帧迁移**：`x1_known` 必须与生成目标同一骨架的 cond 绑定（J 必须一致）。

**对研究方向的直接意义**：摄像头采到的稀疏姿态可以先转成同一骨架的 12 维特征帧，再作为 keep_frames 钉住，让模型生成平滑中间运动——这是“稀疏输入→完整动画”的最短路径，且**不需要训练或微调**。

## 5. 摄像头输入的可行性判断

- 不能直接喂相机原始 pose：`build_keep_mask`/`x1_known` 需要模型空间的 12 维特征（B, J, 12, T）并经过与训练一致的归一化；🎯 需要第 2 节的转换管线；
- 可行拆分：先做**人形骨架**上的验证（相机 pose → 人形 12 维 → in-betweening），打通后再攻跨拓扑；
- 若摄像头只给 2D pose，需要 lift 到 3D（Depth/多目/学习式 lifting），这超出 UniMate 范围。

## 6. 需要改什么（ generator / 控制模块 / 微调）

| 方案 | 工作量 | 说明 |
|---|---|---|
| 零训练方案：pose→特征转换器 + keep_frames | 小 | 只写数据转换代码，模型不动；推荐第一步 |
| 控制模块：新增 conditioning 通道（如 per-joint 2D/3D 观测 cross-attention） | 中 | 需改 `graph_adaln.py` 的 cond 注入，微调 LoRA 即可不必全量 |
| 全量微调跨骨架迁移 | 大 | UniML3D 已含多拓扑监督，收益存疑 |

## 7. 作为 Baseline 的评价

**优点**：单 checkpoint 覆盖 7 类拓扑；官方 asset 自带（无需数据集即可推理）；in-betweening/editing/expansion 零训练可用；导出链路完整（GLB/FBX）；代码工程化程度高（manifest 校验、rig review 流程）。

**限制**：预训练权重 CC BY-NC 4.0（非商业）；生成上限 60 帧（2 秒@30fps，expansion 可链式延长）；关节预算 70；只生成旋转+root 轨迹（滑动的关节保持静止长度）；姿态质量无定量保障（需自建评估）；“任意骨架”依赖标注质量，review 步骤不可省。

## 8. 有独立研究价值的工作

1. **跨拓扑稀疏姿态约束生成**：把 in-betweening 从“同骨架 GT clip”扩展到“外部位姿观测”，是核心创新点；
2. **人偶→非人形的语义级运动重定向**：利用 `clean_joint_names` 共享词表做可学习的关节对应；
3. **长时序**：expansion 链式的误差累积与漂移校正；
4. **定量基准**：钉帧误差、轨迹一致性、物理合理性（脚滑/穿地）的自动化指标——目前社区缺少；
5. **数据侧**：UniML3D 已发布训练特征，可做领域微调（如人偶操作场景动作）。
