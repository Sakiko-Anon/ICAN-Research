# UniMate Alpaca 模型结构与动作质量诊断

## 结论摘要

- 未重新训练、微调或修改 Checkpoint。A/B 均使用同一 Prompt、Seed=42、同一 Checkpoint、60 帧、Batch=1。
- 原始 43 根骨骼全部进入 `cond.npy` 的 Skeleton Representation、Topology Conditioner 和推理输入；9 根零权重辅助骨并未被 `rig_preprocess` 自动排除。
- Rest Pose、Root Joint、Facing Direction 和共享骨局部/全局 Rest 旋转检查通过。导出器会对骨骼局部轴不同的关节重表达旋转关键帧，不是把旋转未经检查直接套用。
- B 副本保留原 Mesh、7 个材质区和全部非零 Skinning；原始 43 骨文件未修改。严格 B 条件由 A 的 canonical Rest 数据过滤生成，避免二次尺度归一化。
- **发现语义级兼容性障碍**：UniMate 的 HML 旋转布局把父关节旋转保存在子关节槽位，FK 解码时叶关节固定为单位旋转。删除 7 根末端辅助骨后，`FrontLowerLeg.L/R`、`BackLowerLeg.L/R`、`Tail3`、`Ear4.L/R` 成为叶节点，其实际局部旋转全部丢失。B 虽然张量尺寸合法且推理成功，但不是与 A 等价的动作质量对照。已停止进一步过滤或强行修改模型。
- B 的实际解码动作已成功映射回完整 43 骨 Rig；34 个共享关节 FK 位置最大误差为 `7.49e-16`。此操作不会、也没有伪造上述 7 个关节已经丢失的旋转。
- 两组都没有完整满足“自然四足交替前进”：A 前腿交替较明显，但后腿运动弱，Root 主要向 -X 侧移；B 的头部及小腿动作更弱。不能把单次 Seed 的所有差异都归因于辅助骨过滤。

## 1. 实验输入与固定条件

| 项目 | A | B |
|---|---|---|
| 资产 | `Alpaca` | `AlpacaFiltered` |
| 关节数 | 43 | 34 |
| 输入 | 原始 canonical 43 骨资产 | 独立副本，过滤 9 根零权重叶骨 |
| Prompt | `An alpaca walks forward at a steady pace, alternating its four legs in a natural quadrupedal gait, with a gentle bobbing motion of its head and neck.` | 同 A |
| Seed | 42 | 42 |
| Checkpoint | `checkpoint_step_150000.pt` | 同 A |
| 帧数 / FPS | 60 / 30 | 60 / 30 |
| Batch / Repetitions | 1 / 1 | 1 / 1 |
| CFG scale | 3.0 | 3.0 |
| 推理设备 | NVIDIA GeForce RTX 5060 Laptop GPU | 同 A |

A/B 是独立进程。骨架宽度不同会改变随机数消耗和条件张量，因此相同 Seed 不意味着逐关节数值应相同；本实验是严格控制输入条件的单次诊断，不是统计显著性实验。

当前 `Alpaca.glb` 不含原始 Animation Action、Morph Targets 或外部纹理。原资产 `summary.json` 中的 12 个 clips 来自更早的 FBX 输入，不应误记为当前 GLB 内含 12 段动画。

## 2. `rig_preprocess` 对 43 根骨骼的处理

处理链为：资产导出 → 数据集修正/Rest 处理 → Rig GLB → 关节标签与 Facing Pair 标注 → Stage-4 特征和拓扑构建 → canonical GLB 烘焙 → 交付 `cond.npy`、GLB、Preview 和 Summary。实现入口见 `UniMate_Local/UniMate/data_process/rig_preprocess/pipeline.py:1`。

`build_topology_cond` 直接基于全部输入关节的 `parents`、Rest offsets 和名称生成父子边、图距离、关系码、谱特征和运动链，见 `UniMate_Local/UniMate/data_process/utils/motion_features.py:381`。这里没有按蒙皮权重删除关节的步骤。A 的 `n_joints_export=43`、`n_joints=43`，43 骨均低于模型的 71 关节上限。

注意：标注文件的遍历顺序与 `cond.npy` 推理顺序不同，但按骨名比较后父关系完全一致。下表及 CSV 的 `bone_index` **以实际推理条件 `cond.npy` 为准**；CSV 另保留 `blender_bone_index` 和标注索引说明。

### 完整 Bone Index → Bone Name → Parent → Deform/Helper 表

“Deform”表示实际有非零蒙皮权重；“Helper”表示零权重辅助骨。43 根骨的 Blender `use_deform` 均为 True，因此 Helper 分类依据实际权重，而不是仅看该标志。

| Index | Bone Name | Parent | 类型 | B 中过滤 |
|---:|---|---|---|:---:|
| 0 | Body | — | Deform | 否 |
| 1 | Back | Body | Deform | 否 |
| 2 | PoleTargetBack.L | Body | Helper | 是 |
| 3 | PoleTargetBack.R | Body | Helper | 是 |
| 4 | Torso | Back | Deform | 否 |
| 5 | BackShoulder.L | Back | Deform | 否 |
| 6 | BackShoulder.R | Back | Deform | 否 |
| 7 | Tail1 | Back | Deform | 否 |
| 8 | Torso2 | Torso | Deform | 否 |
| 9 | BackLeg.L | BackShoulder.L | Deform | 否 |
| 10 | BackLeg.R | BackShoulder.R | Deform | 否 |
| 11 | Tail2 | Tail1 | Deform | 否 |
| 12 | Torso3 | Torso2 | Deform | 否 |
| 13 | FrontShoulder.L | Torso2 | Deform | 否 |
| 14 | FrontShoulder.R | Torso2 | Deform | 否 |
| 15 | BackUpperLeg.L | BackLeg.L | Deform | 否 |
| 16 | BackUpperLeg.R | BackLeg.R | Deform | 否 |
| 17 | Tail3 | Tail2 | Deform | 否 |
| 18 | Neck1 | Torso3 | Deform | 否 |
| 19 | FrontUpperLeg.L | FrontShoulder.L | Deform | 否 |
| 20 | FrontUpperLeg.R | FrontShoulder.R | Deform | 否 |
| 21 | BackLowerLeg.L | BackUpperLeg.L | Deform | 否 |
| 22 | BackLowerLeg.R | BackUpperLeg.R | Deform | 否 |
| 23 | Tail3_end | Tail3 | Helper | 是 |
| 24 | Neck2 | Neck1 | Deform | 否 |
| 25 | FrontLowerLeg.L | FrontUpperLeg.L | Deform | 否 |
| 26 | FrontLowerLeg.R | FrontUpperLeg.R | Deform | 否 |
| 27 | BackLowerLeg.L_end | BackLowerLeg.L | Helper | 是 |
| 28 | BackLowerLeg.R_end | BackLowerLeg.R | Helper | 是 |
| 29 | Neck3 | Neck2 | Deform | 否 |
| 30 | FrontLowerLeg.L_end | FrontLowerLeg.L | Helper | 是 |
| 31 | FrontLowerLeg.R_end | FrontLowerLeg.R | Helper | 是 |
| 32 | Head | Neck3 | Deform | 否 |
| 33 | Ear1.L | Head | Deform | 否 |
| 34 | Ear1.R | Head | Deform | 否 |
| 35 | Ear2.L | Ear1.L | Deform | 否 |
| 36 | Ear2.R | Ear1.R | Deform | 否 |
| 37 | Ear3.L | Ear2.L | Deform | 否 |
| 38 | Ear3.R | Ear2.R | Deform | 否 |
| 39 | Ear4.L | Ear3.L | Deform | 否 |
| 40 | Ear4.R | Ear3.R | Deform | 否 |
| 41 | Ear4.L_end | Ear4.L | Helper | 是 |
| 42 | Ear4.R_end | Ear4.R | Helper | 是 |

带权重数值、标签、子节点和三项输入标志的完整 CSV：

`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\ALPACA_BONE_MAPPING.csv`

## 3. 9 根辅助骨是否进入模型输入

9 根辅助骨为：

`Ear4.L_end`、`Ear4.R_end`、`FrontLowerLeg.L_end`、`FrontLowerLeg.R_end`、`BackLowerLeg.L_end`、`BackLowerLeg.R_end`、`Tail3_end`、`PoleTargetBack.L`、`PoleTargetBack.R`。

| 条件数组 | A 形状 | B 形状 | 结论 |
|---|---:|---:|---|
| `offsets` / `tpos_offsets` | 43×3 | 34×3 | 辅助骨占据关节槽位 |
| `tpos_first_frame` | 43×3 | 34×3 | 辅助骨具有 Rest 位置 |
| `tpos_local_rotations` | 43×4 | 34×4 | 辅助骨具有局部 Rest 旋转 |
| `tpos_global_rotations` | 43×4 | 34×4 | 辅助骨具有全局 Rest 旋转 |
| `joint_relations` | 43×43 | 34×34 | 辅助骨参与关系编码 |
| `joint_graph_dists` | 43×43 | 34×34 | 辅助骨参与图距离 |
| `edge_indexs` | 2×84 | 2×66 | A 为 2×(43−1)，B 为 2×(34−1) |
| `spectral_feats` | 43×8 | 34×8 | 辅助骨参与图拉普拉斯谱特征 |
| `joint_depths` / `kinematic_chains` | 43 节点 | 34 节点 | 辅助骨参与深度与运动链 |

推理阶段，43/34 个关节分别被注册并预编码名称：A 日志为 `29 unique / 43 total`，B 为 `21 unique / 34 total`。条件批次还传递 `parents`、`edge_indexs`、Rest、图距离、关系、深度、谱特征和名称嵌入，见 `UniMate_Local/UniMate/unimate/dataset/conditioning.py:174`。

模型实际使用这些输入：图嵌入读取 `edge_indexs`，深度和名称嵌入按关节加入 token，见 `UniMate_Local/UniMate/unimate/models/denoiser/base.py:347`；图注意力读取 `graph_dist` 和 `joint_relations`，谱 RoPE 读取 `spectral_feats`，见 `UniMate_Local/UniMate/unimate/models/denoiser/blocks/graph.py:42` 和 `:128`。

**结论：A 中 9 根辅助骨全部进入 Skeleton Representation、Topology Conditioner 和推理输入；零 Mesh 权重不等于不参与模型。**

## 4. Rest、朝向、Root 与旋转映射检查

| 检查项 | 结果 | 证据 |
|---|---|---|
| Root Joint | 通过 | Index 0 = `Body`，Parent = -1 |
| 骨架拓扑 | 通过 | 单 Root；9 根 Helper 都是叶节点，无需重接子骨 |
| Rest 位置 | 通过 | `cond.npy` 与 Blender Rest 最大位置差 `4.38e-7` |
| A/B 共享 Rest | 通过 | offsets、Rest 位置、局部/全局旋转最大差均为 0 |
| A/B 尺度 | 通过 | 两者 `scale_factor=0.17441787949887128` |
| 左右/Facing Pair | 通过 | Right=`FrontShoulder.R`，Left=`FrontShoulder.L`，两组同名 |
| Forward | 通过 | `up × (right-left)` 得 `[2.41e-7, 0, 1.0]`，即 canonical +Z |
| 直立 Rest | 通过 | A/B Preview 均直立、面向 +Z；无 upside-down 警告 |
| 局部坐标轴映射 | 通过 | 导出日志显示 A 6 根、B 5 根骨轴不同，关键帧被重表达；Rest Skeleton 一致性分别为 `3.3e-7`、`2.5e-7` |
| 回映射轴向 | 通过 | B→43 使用 A 原始轴向，Rest 一致性 `3.3e-7` |

A/B 生成后的 Root 起始高度不同是生成运动通道的结果，不是 Rest 数据被改动；两组共享 Rest 已逐值锁定。

## 5. B 副本与严格对照构建

1. 从原始文件创建独立场景副本，仅在副本中删除 9 根零权重叶骨；不重接子骨，不修改原 Rig。
2. Mesh 检查：Alpaca 顶点 4132→4132，面与材质完全一致；非零权重骨骼集合一致，最大非零权重差为 0。Blender 辅助预览用 Icosphere 也保持不变。
3. 初次标准 `rig_preprocess` 结果保存在 `B/asset_renormalized_target2`，仅作诊断中间件。默认流程按叶到叶直径归一化到 2；删叶骨会改变归一化尺度，故该结果**没有混入正式 A/B**。
4. 正式 B 从 A 的 Rest 条件删除 9 个节点，再调用 UniMate 自身 `build_topology_cond` 重建边、图距离、关系、谱特征和运动链。没有二次直径归一化。
5. B 随后重新烘焙 canonical 副本并更新摘要，以通过资产安全检查，再执行推理和导出。

原始 GLB 与诊断源副本 SHA-256 均为：

`855322bfcfc7e66c3f25f1296dc70a947d5bd0d572f0ca5b463329a875556c00`

## 6. 关键兼容性发现：末端辅助骨也是旋转载体

UniMate 12 维运动特征的旋转通道采用 HML 重排：

`hml[j] = bvh[parent[j]]`（非 Root）；一个关节有多个子节点时，解码器对多个子槽位的旋转矩阵求 chordal mean；**叶节点保持单位旋转**。实现见 `UniMate_Local/UniMate/unimate/utils/motion_utils.py:251` 和 `:372`。

因此，零权重 End Bone 虽然不直接驱动 Mesh，却为其父关节提供旋转槽位。过滤后出现：

| 变为叶节点的关节 | B 实际解码最大局部旋转 |
|---|---:|
| FrontLowerLeg.L / FrontLowerLeg.R | 0° / 0° |
| BackLowerLeg.L / BackLowerLeg.R | 0° / 0° |
| Tail3 | 0° |
| Ear4.L / Ear4.R | 0° / 0° |

这不是张量形状报错，而是 FK 语义不兼容：推理能完成，GLB 也能导出，但上述关节旋转无法从 B 的拓扑中恢复。两根 Pole Target 是 Root 的额外子槽位；删除它们还会改变 Root 多子节点旋转的聚合与图条件。

按任务约束，已记录原因并停止继续删除或强行改模型。当前结果不支持“直接过滤全部零权重骨即可无损简化 UniMate Rig”的做法。

## 7. 动作量化结果

### 7.1 Root Displacement

单位为 UniMate canonical units；预期前进方向为 +Z。

| 指标 | A：43 骨 | B：34 骨 |
|---|---:|---:|
| 起点 XYZ | `[0, 0.088160, 0]` | `[0, 0.030410, 0]` |
| 终点 XYZ | `[-0.027017, 0.088618, -0.001829]` | `[-0.027856, 0.029780, 0.013759]` |
| 净位移 XYZ | `[-0.027017, 0.000457, -0.001829]` | `[-0.027856, -0.000630, 0.013759]` |
| 净位移范数 | 0.027083 | 0.031075 |
| 水平净位移 | 0.027079 | 0.031069 |
| Root 路径长度 | 0.115439 | 0.109952 |
| 水平路径长度 | 0.031372 | 0.035106 |
| 最大单帧 Root 位移 | 0.005217 | 0.004431 |
| Root 高度范围 | 0.010218 | 0.009172 |

A 的前进分量 Z 甚至略为负值，位移主要由 -X 侧移构成；B 有 +Z 分量，但 -X 侧移仍更大。B/A 净位移范数比为 1.147，不能据此声称 B 前进更好。

### 7.2 主要关节旋转范围

指标为相对第 0 帧的四元数角偏差最大值，不是 Euler 单轴 min/max。

| 关节 | A 最大角度 | B 最大角度 |
|---|---:|---:|
| Head | 25.778° | 0.275° |
| Neck3 | 3.463° | 1.578° |
| Neck2 | 1.269° | 0.495° |
| Neck1 | 1.426° | 0.684° |
| FrontUpperLeg.L | 33.858° | 13.368° |
| FrontUpperLeg.R | 39.606° | 22.123° |
| FrontLowerLeg.L | 45.732° | **0°** |
| FrontLowerLeg.R | 58.221° | **0°** |
| BackUpperLeg.L | 2.337° | 0.840° |
| BackUpperLeg.R | 1.163° | 0.844° |
| BackLowerLeg.L | 2.580° | **0°** |
| BackLowerLeg.R | 7.734° | **0°** |

A 的前腿活动明显，后腿大腿活动很小；A 的 Head 约 25.8°，不能简单称为轻微头部点动。B 的四条小腿零旋转是第 6 节的解码拓扑问题，不应解释为模型主动选择“不弯腿”。

### 7.3 脚部运动与交替

脚部取两组共有、最后带权重的四个 LowerLeg 关节；不把零权重 End Bone 当作脚。

| 关节 | A 高度范围 / 路径长度 | B 高度范围 / 路径长度 |
|---|---:|---:|
| FrontLowerLeg.L | 0.057924 / 0.309516 | 0.023164 / 0.197783 |
| FrontLowerLeg.R | 0.057348 / 0.347619 | 0.022034 / 0.218431 |
| BackLowerLeg.L | 0.013047 / 0.159697 | 0.017007 / 0.158685 |
| BackLowerLeg.R | 0.015833 / 0.169852 | 0.007723 / 0.157660 |

高度相关性：A 前左/前右为 `-0.788`，显示较明显交替；A 后左/后右为 `+0.781`，更像小幅同相运动。B 前左/前右为 `-0.408`，后左/后右为 `+0.551`。相关性只描述高度时序，不足以单独判定完整步态相位。

### 7.4 连续性与推理状态

| 指标 | A | B |
|---|---:|---:|
| Motion 形状 | 60×43×12 | 60×34×12 |
| 全部数值有限 | 是 | 是 |
| 最大骨长误差 | `1.11e-16` | `1.11e-16` |
| 平均关节位置单帧步长 | 0.003754 | 0.003378 |
| 最大关节位置单帧步长 | 0.015751 | 0.011337 |
| 最大位置步长位置 | 第 4 帧，Ear4.R_end | 第 55 帧，Ear4.L |
| 平均关节旋转单帧步长 | 0.3506° | 0.1987° |
| 最大关节旋转单帧步长 | 4.9727°，第 28 帧 FrontLowerLeg.R | 2.2925°，第 2 帧 FrontUpperLeg.L |
| 进程内耗时 | 49.947 s | 49.658 s |
| Checkpoint 采样段日志 | 28.765 s | 28.426 s |
| PyTorch 峰值已分配显存 | 441.31 MiB | 441.31 MiB |
| 推理状态 | completed | completed |

两组没有 NaN/Inf、骨长漂移或明显的单帧 Root 跳变。B 的平均旋转步长更低，部分原因是 7 个关节被解码为单位旋转，不能把它直接解释为“更平滑”。

## 8. B 动作映射回完整 43 骨 Rig

回映射步骤：

1. 将 B 的 HML 特征解码为 34 骨 BVH 局部四元数。
2. 按骨名映射到 A 的 43 骨 parent/rest offsets；9 根 Helper 保持单位局部旋转。
3. 用 43 骨拓扑重新构建 HML 旋转槽位和完整运动特征，Root 通道保持 B 的实际值。
4. 使用原始 `Alpaca.glb` 和 A 的 `cond.npy` 导出，不修改源文件。

验证结果：形状 `60×43×12`、全部有限；34 个共享关节的 FK 位置最大误差 `7.494e-16`。最终 GLB 有 43 个旋转通道和 60 个关键帧。该产物准确保留 **B 实际可解码的动作**，但不能找回已丢失的 7 个末端父关节旋转。

## 9. Mesh、材质和 Skinning 最终验证

直接解析源 GLB 和三个输出 GLB，按材质、三维坐标（含重复顶点）、骨骼名称和非零权重比较：

| 产物 | Skinned Mesh | 材质 | Skin Joints | Animation | 结果 |
|---|---:|---:|---:|---:|---|
| A | 1 | 7 | 43 | 43 旋转通道，60 帧 | 通过 |
| B | 1 | 7 | 34 | 34 旋转通道，60 帧 | 通过 |
| B→43 | 1 | 7 | 43 | 43 旋转通道，60 帧 | 通过 |

- 七个材质：`Main`、`Main_Light`、`Hooves`、`Main_Dark`、`Muzzle`、`Eyes_Black`、`Eyes_White`。
- 所有源顶点位置均匹配，最大位置差约 `4.77e-7`；导出造成的少量属性拆分顶点已单独处理。
- 非零权重骨骼名称不匹配顶点数为 0；最大权重差约 `1.20e-7`，最大权重归一化和误差约 `1.03e-7`。
- 无 Morph Targets，无外部 Buffer/Image URI。动画时长为 59/30 = 1.9667 秒；FK MP4 含 60 帧，容器时长 2.0 秒。

## 10. 交付产物绝对路径

根目录：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis`

### 文档、映射和量化

| 产物 | 绝对路径 |
|---|---|
| 本诊断文档 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\ALPACA_RIG_DIAGNOSIS.md` |
| 43 骨完整映射 CSV | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\ALPACA_BONE_MAPPING.csv` |
| A/B 总运动指标 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\AB_MOTION_METRICS.json` |
| 逐关节运动指标 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\AB_JOINT_METRICS.csv` |
| 指标曲线图 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\comparison\motion_metrics.png` |
| 关键帧对比图 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\comparison\AB_keyframes.png` |
| 单帧截图目录 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\comparison\keyframes` |
| 条件输入分析 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\inspection\condition_input_analysis.json` |
| A/B Rest 与拓扑对照 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\inspection\AB_condition_comparison.json` |
| B 过滤完整性报告 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\inspection\B_filter_report.json` |
| B→43 回映射验证 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\inspection\B_to_43_remap_validation.json` |
| GLB Mesh/Skin 验证 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\inspection\GLB_VALIDATION.json` |
| 固定实验参数 | `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\experiment.json` |

### A：43 骨

- GLB：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\A\samples\animated\Alpaca-case_00-rep_0-0.glb`
- FBX：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\A\samples\animated\Alpaca-case_00-rep_0-0.fbx`
- FK MP4：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\A\samples\animations\Alpaca-case_00-rep_0-sample0_fk.mp4`
- Motion NPY：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\A\samples\motions\Alpaca-case_00-rep_0-0.npy`

### B：34 骨

- 独立过滤输入：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\input\AlpacaFiltered.glb`
- 严格条件：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\asset\cond.npy`
- GLB：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\samples\animated\AlpacaFiltered-case_00-rep_0-0.glb`
- FBX：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\samples\animated\AlpacaFiltered-case_00-rep_0-0.fbx`
- FK MP4：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\samples\animations\AlpacaFiltered-case_00-rep_0-sample0_fk.mp4`
- Motion NPY：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\samples\motions\AlpacaFiltered-case_00-rep_0-0.npy`
- 非正式二次归一化中间件：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\asset_renormalized_target2`

### B→完整 43 骨 Rig

- GLB：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\remapped43\samples\animated\AlpacaFiltered_B_remapped43-case_00-rep_0-0.glb`
- FBX：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\remapped43\samples\animated\AlpacaFiltered_B_remapped43-case_00-rep_0-0.fbx`
- 43 骨 Motion NPY：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\B\remapped43\samples\motions\AlpacaFiltered_B_remapped43-case_00-rep_0-0.npy`

### 运行日志

日志目录：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\logs`

- `B_filter.log`：副本过滤与 Mesh/Weight 检查。
- `B_rig_preprocess.log`：初次标准预处理，非正式对照。
- `B_strict_build.log`：正式 34 骨条件构建。
- `B_strict_bake.log`：B canonical 副本重新烘焙。
- `A_sample.log`、`B_sample.log`：固定参数推理、耗时和输出路径。
- `A_export.log`、`B_export.log`：GLB/FBX 导出及局部轴重表达。
- `B_remap43.log`、`B_remap43_export.log`：B→43 回映射与导出。
- `motion_metrics.log`：动作量化。
- `keyframes.log`：视频帧数、FPS 和截图。
- `glb_validation.log`：最终 GLB 结构、材质与权重验证。

以上日志均为该目录下的绝对路径拼接结果，例如：

`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\alpaca_diagnosis\logs\A_sample.log`

## 11. 最终判断与建议

1. 当前 43 骨预处理在输入结构上成立，Rest、Facing 和 Root 设置未发现足以解释动作异常的错误。
2. 不建议删除这些 End Bones。它们在 UniMate 当前 HML/FK 表达中不是纯粹冗余节点，而是父关节旋转的必要载体。
3. 本次 A 是较可用的结果，但仍存在后腿运动弱、Root 侧移和头部动作不够符合 Prompt 的问题；B 受结构性旋转丢失影响，不应作为改进版本。
4. 小 Root Displacement 仍主要表现为此 Checkpoint/Prompt/单 Seed 下的生成结果，不能仅凭本次实验归因于蒙皮权重或导出器。
5. 若未来要支持安全过滤，必须先改变运动表示或解码策略，使终端父关节旋转不再依赖辅助子槽位；这超出“不重新训练、不强行修改模型”的本次范围，因此未实施。
