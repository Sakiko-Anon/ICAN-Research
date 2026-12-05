# UniMate Farm Animal Pack 批量动作生成测试报告

## 1. 测试范围与判定口径

使用现有 `unimate_uniml3d_f60_v3`、Checkpoint `checkpoint_step_150000.pt`，未训练或微调模型。统一 Seed=42、60 帧、Batch=1、Repetitions=1，CFG 使用模型默认值，日志实际为 3.0。先完成 Pig/walk_forward 冒烟，再执行其余 20 条 Prompt。

“预处理成功 / Motion 推理成功 / Mesh 动画导出成功”表示技术链路状态；“动作质量”另按 Prompt 符合度、有效运动、Mesh 变形、扭曲/穿透、漂浮/滑步及动作间差异审查，不以文件导出成功代替质量合格。

统一检阅场景：[`ALL_FARM_ANIMATIONS.blend`](../artifacts/farm_animals/overview/ALL_FARM_ANIMATIONS.blend)；[总览视频](../artifacts/farm_animals/overview/ALL_FARM_ANIMATIONS.mp4)；[首/中/末帧总览](../artifacts/farm_animals/overview/overview_keyframes.png)。场景按 7 行动物×3 列 Prompt 排列，21 个独立骨架共享 0–59 帧时间轴。

## 2. 原始模型骨架结构统计

| 模型 | Mesh顶点 | 骨骼 | 实际加权骨 | 零权重骨 | Root | 权重归一化最大误差 | ≤70 |
|---|---:|---:|---:|---|---|---:|:---:|
| Cow | 400 | 28 | 27 | 1 | root | 1.10e-01 | 是 |
| Horse | 347 | 28 | 24 | 4 | root | 9.89e-01 | 是 |
| Llama | 332 | 24 | 22 | 2 | root | 1.15e-01 | 是 |
| Pig | 283 | 24 | 23 | 1 | root | 1.35e-01 | 是 |
| Pug | 324 | 24 | 23 | 1 | root | 9.41e-01 | 是 |
| Sheep | 307 | 24 | 23 | 1 | root | 1.29e-01 | 是 |
| Zebra | 679 | 28 | 26 | 2 | root | 9.33e-02 | 是 |

所有模型均有 1 个 Armature、有效非零 Vertex Groups 和单 Root，原始 `.blend` 前后 SHA-256 一致。源导出时部分顶点超过 4 个影响骨，glTF 导出器按最高 4 个权重截断并归一化；部分源模型还含 `Mesh Cylinder is not valid` 警告，后续以 canonical 和动画回导入结果验证实际可用性。

## 3. 预处理与兼容性

| 模型 | 源骨数→Canonical | Facing Pair | Scale | 预处理 | 结构备注 |
|---|---:|---|---:|---|---|
| Cow | 28→28 | BackUpLeg.R / BackUpLeg.L | 0.173465 | passed | 未删骨；Root 直挂独立脚节点 |
| Horse | 28→28 | BackUpLeg.R / BackUpLeg.L | 0.172836 | passed | 未删骨；Root 直挂独立脚节点 |
| Llama | 24→24 | BackUpLeg.R / BackUpLeg.L | 0.265122 | passed | 未删骨；Root 直挂独立脚节点 |
| Pig | 24→24 | BackUpLeg.R / BackUpLeg.L | 0.194045 | passed | 未删骨；Root 直挂独立脚节点 |
| Pug | 24→24 | BackUpLeg.R / BackUpLeg.L | 0.201613 | passed | 未删骨；Root 直挂独立脚节点 |
| Sheep | 24→24 | BackUpLeg.R / BackUpLeg.L | 0.278198 | passed | 未删骨；Root 直挂独立脚节点 |
| Zebra | 28→28 | BackUpLeg.R / BackUpLeg.L | 0.172836 | passed | 未删骨；Root 直挂独立脚节点 |

七个模型均为同一套低骨数拓扑：四只带权重 Foot 骨直接位于 Root 下，呈 IK 风格独立脚节点。未重接、删除或伪造骨骼。`Back` 位于尾根，标注为 `Tail`；躯干标为 `Spine`；前腿按肩/上臂/前臂、后腿按髋/大腿/小腿标注；Facing Pair 统一审核为左右 `BackUpLeg`。Canonical Preview 均为直立并面向 +Z。

[七模型 Canonical Preview 汇总](../artifacts/farm_animals/canonical_previews.png)

标准 `rig_preprocess verify` 需要默认流程已经清理的 `dataset/features/general/cond.npy` 中间数据，因此没有将其作为验证结果；实际验证由条件数组检查、GLB/FBX 回导入和求值 Mesh 位移完成。

## 4. 21 条 Prompt 执行状态与性能

| 模型 | 动作 | Prompt | 推理 | 导出 | 推理秒 | 导出秒 | 显存MiB | 回导入 | 动作质量 |
|---|---|---|:---:|:---:|---:|---:|---:|:---:|---|
| Cow | `walk_forward` | A cow walks forward. | completed | completed | 48.27 | 7.59 | 441.2 | completed | 合格 |
| Cow | `turn_around` | A cow turns around. | completed | completed | 49.72 | 6.90 | 441.2 | completed | 有限 |
| Cow | `graze` | A cow lowers its head to graze. | completed | completed | 47.59 | 5.77 | 441.2 | completed | 不合格 |
| Horse | `walk_forward` | A horse walks forward. | completed | completed | 48.84 | 5.89 | 441.2 | completed | 合格 |
| Horse | `trot_forward` | A horse trots forward. | completed | completed | 44.48 | 6.10 | 441.2 | completed | 有限 |
| Horse | `rear_up` | A horse rears up. | completed | completed | 45.45 | 5.87 | 441.2 | completed | 有限 |
| Llama | `walk_forward` | A llama walks forward. | completed | completed | 46.05 | 6.53 | 441.2 | completed | 合格 |
| Llama | `turn_around` | A llama turns around. | completed | completed | 46.19 | 5.80 | 441.2 | completed | 不合格 |
| Llama | `raise_head` | A llama raises its head. | completed | completed | 43.31 | 6.71 | 441.2 | completed | 不合格 |
| Pig | `walk_forward` | A pig walks forward. | completed | completed | 49.90 | 10.65 | 441.2 | completed | 有限 |
| Pig | `turn_around` | A pig turns around. | completed | completed | 41.47 | 5.89 | 441.2 | completed | 不合格 |
| Pig | `sniff_ground` | A pig sniffs the ground. | completed | completed | 41.00 | 5.69 | 441.2 | completed | 不合格 |
| Pug | `walk_forward` | A pug walks forward. | completed | completed | 41.96 | 5.60 | 441.2 | completed | 有限 |
| Pug | `run_forward` | A pug runs forward. | completed | completed | 39.43 | 5.80 | 441.2 | completed | 有限 |
| Pug | `sit_down` | A pug sits down. | completed | completed | 37.53 | 5.67 | 441.2 | completed | 不合格 |
| Sheep | `walk_forward` | A sheep walks forward. | completed | completed | 41.58 | 6.03 | 441.2 | completed | 合格 |
| Sheep | `jump_up` | A sheep jumps up. | completed | completed | 41.81 | 6.89 | 441.2 | completed | 有限 |
| Sheep | `graze` | A sheep lowers its head to graze. | completed | completed | 43.96 | 5.79 | 441.2 | completed | 不合格 |
| Zebra | `walk_forward` | A zebra walks forward. | completed | completed | 41.33 | 5.55 | 441.2 | completed | 合格 |
| Zebra | `trot_forward` | A zebra trots forward. | completed | completed | 39.32 | 6.46 | 441.2 | completed | 有限 |
| Zebra | `turn_around` | A zebra turns around. | completed | completed | 38.41 | 5.84 | 441.2 | completed | 有限 |

汇总：预处理 7/7；Motion 推理 21/21；Mesh 导出 21/21；GLB+FBX 回导入且 Mesh 跟随 21/21。动作质量：不合格 7、合格 5、有限 9。

单条进程内推理耗时：平均 43.70s，范围 37.53–49.90s；21 条合计 917.61s。
单条 GLB+FBX 导出耗时：平均 6.33s，范围 5.55–10.65s。

GPU 为 NVIDIA GeForce RTX 5060 Laptop GPU；各条 PyTorch 峰值已分配显存约 441 MiB（另含模型/文本编码器等进程常驻占用，不能将此数理解为整进程总显存）。

## 5. 动作质量与截图

### Cow

[三动作 Mesh 首/中/末帧对比](../artifacts/farm_animals/Cow/three_action_mesh.png) · [三动作 FK 对比](../artifacts/farm_animals/Cow/three_action_fk.png)

| 动作 | Prompt符合度与运动 | Mesh/地面/连续性 | 动作间差异 | 质量 |
|---|---|---|:---:|---|
| `walk_forward` | Root 向 +Z 前进 0.042，四肢有可见交替摆动，符合简单行走。 | 60帧回导入通过，无明显网格爆裂；脚部升降较小，存在轻微滑步风险。 | 有 | 合格 |
| `turn_around` | 朝向净改变约154°，有明确转身，但伴随躯干姿态和高度变化。 | Root高度范围0.057、净位移含-Z 0.027，存在漂移和接地不稳定。 | 有 | 有限 |
| `graze` | 头部净下降仅0.011，未形成清楚、持续的低头吃草动作。 | 变形有效但主要是躯干和腿部摆动，动作语义与graze不符。 | 有 | 不合格 |

### Horse

[三动作 Mesh 首/中/末帧对比](../artifacts/farm_animals/Horse/three_action_mesh.png) · [三动作 FK 对比](../artifacts/farm_animals/Horse/three_action_fk.png)

| 动作 | Prompt符合度与运动 | Mesh/地面/连续性 | 动作间差异 | 质量 |
|---|---|---|:---:|---|
| `walk_forward` | Root 向 +Z 前进0.054，腿部摆动连续，符合简单行走。 | 60帧回导入通过，无明显爆裂；脚部升降较小，存在轻微滑步。 | 有 | 合格 |
| `trot_forward` | 有0.038的向前位移，但腿部活动弱，未形成明确trot节奏。 | 动作连续且Mesh跟随，表现更接近缓慢移动而非小跑。 | 有 | 有限 |
| `rear_up` | 头部净升高0.226、过程范围0.434，有抬头抬躯反应，但姿态不稳定。 | 最大关节位置步长0.115，动作较突兀，未形成稳定的后腿站立。 | 有 | 有限 |

### Llama

[三动作 Mesh 首/中/末帧对比](../artifacts/farm_animals/Llama/three_action_mesh.png) · [三动作 FK 对比](../artifacts/farm_animals/Llama/three_action_fk.png)

| 动作 | Prompt符合度与运动 | Mesh/地面/连续性 | 动作间差异 | 质量 |
|---|---|---|:---:|---|
| `walk_forward` | Root 向 +Z 前进0.048，腿部活动明显，符合简单前进。 | 60帧回导入通过；足底接触仍有轻微滑动。 | 有 | 合格 |
| `turn_around` | 朝向最大变化仅0.4°，没有实际转身。 | 仅有小幅原位姿态变化，Prompt符合度不足。 | 有 | 不合格 |
| `raise_head` | 头部净高度反而下降0.007，高度范围仅0.011，没有有效抬头。 | Mesh无明显爆裂，但动作与其他样本差异弱。 | 有 | 不合格 |

### Pig

[三动作 Mesh 首/中/末帧对比](../artifacts/farm_animals/Pig/three_action_mesh.png) · [三动作 FK 对比](../artifacts/farm_animals/Pig/three_action_fk.png)

| 动作 | Prompt符合度与运动 | Mesh/地面/连续性 | 动作间差异 | 质量 |
|---|---|---|:---:|---|
| `walk_forward` | Root 向 +Z 前移0.149，但腿部摆动较弱。 | Root平移贡献较大，足部升降小，滑步较明显。 | 有 | 有限 |
| `turn_around` | 朝向最大变化仅0.7°，没有实际转身。 | 主要是轻微腿部动作和位置漂移，不符合turn around。 | 有 | 不合格 |
| `sniff_ground` | 头部净下降仅0.002，未形成明确嗅地姿态。 | 有轻微前倾和摆动，但头部没有持续接近地面。 | 有 | 不合格 |

### Pug

[三动作 Mesh 首/中/末帧对比](../artifacts/farm_animals/Pug/three_action_mesh.png) · [三动作 FK 对比](../artifacts/farm_animals/Pug/three_action_fk.png)

| 动作 | Prompt符合度与运动 | Mesh/地面/连续性 | 动作间差异 | 质量 |
|---|---|---|:---:|---|
| `walk_forward` | Root前移0.117，有腿部动作，但步行节奏偏弱。 | Root平移较明显，足部接触和步幅不够自然。 | 有 | 有限 |
| `run_forward` | Root前移0.139，略快于walk，但缺少明确跑步腾空和节奏。 | 动作与walk有数值差异，视觉仍更接近较快行走。 | 有 | 有限 |
| `sit_down` | Root高度范围仅0.012，未形成持续坐姿。 | 头部过程有摆动但身体未下沉保持，不符合sit down。 | 有 | 不合格 |

### Sheep

[三动作 Mesh 首/中/末帧对比](../artifacts/farm_animals/Sheep/three_action_mesh.png) · [三动作 FK 对比](../artifacts/farm_animals/Sheep/three_action_fk.png)

| 动作 | Prompt符合度与运动 | Mesh/地面/连续性 | 动作间差异 | 质量 |
|---|---|---|:---:|---|
| `walk_forward` | Root向+Z前进0.086，四肢动作连续，符合简单行走。 | 60帧回导入通过，未见明显爆裂；存在轻微滑步。 | 有 | 合格 |
| `jump_up` | Root净上升1.943，跳跃意图非常明确。 | 60帧结束时仍停留在高处，未落地，存在明显悬浮和不完整动作。 | 有 | 有限 |
| `graze` | 头部净升高0.004而非下降，未形成吃草动作。 | 主要是轻微躯干/腿部活动，Prompt符合度不足。 | 有 | 不合格 |

### Zebra

[三动作 Mesh 首/中/末帧对比](../artifacts/farm_animals/Zebra/three_action_mesh.png) · [三动作 FK 对比](../artifacts/farm_animals/Zebra/three_action_fk.png)

| 动作 | Prompt符合度与运动 | Mesh/地面/连续性 | 动作间差异 | 质量 |
|---|---|---|:---:|---|
| `walk_forward` | Root向+Z前进0.056，腿部摆动清楚，符合简单行走。 | 60帧回导入通过，未见明显爆裂；足底有轻微滑动。 | 有 | 合格 |
| `trot_forward` | 有0.038前进位移和腿部活动，但trot特征不明显。 | 动作连续，表现更接近小幅步行而非小跑。 | 有 | 有限 |
| `turn_around` | 朝向净改变约72°，有转向但未完成完整掉头。 | Root侧向位移0.045并伴随姿态变化，接地稳定性有限。 | 有 | 有限 |

## 6. 统一检阅场景验证

场景重新打开检查状态：`passed`；实例 21，Armature 21，Mesh 对象 21，全部实例在共享时间轴有有效骨骼和Mesh位移：`True`。Sheep跳跃上方已增加净距，末帧实例AABB重叠对数：0。

- 场景：`D:\Projects\SSH\ican\unimate\UniMate_Local\artifacts\farm_animals\overview\ALL_FARM_ANIMATIONS.blend`
- 总览视频：`D:\Projects\SSH\ican\unimate\UniMate_Local\artifacts\farm_animals\overview\ALL_FARM_ANIMATIONS.mp4`
- 场景清单：`D:\Projects\SSH\ican\unimate\UniMate_Local\artifacts\farm_animals\overview\scene_manifest.json`
- 场景验证：`D:\Projects\SSH\ican\unimate\UniMate_Local\artifacts\farm_animals\overview\reimport_validation.json`

## 7. 失败、警告与限制

- 21 条技术链路均未出现最终失败；单条失败隔离机制未产生遗留失败项。
- 初次源导出中，Llama/Pig/Pug/Zebra 因 `.blend` 保存时的对象模式导致选择操作上下文失败；仅在内存副本切到 Object Mode 后成功导出，源文件未修改。
- 预处理日志的 Draco library 提示不阻止未压缩 GLB 导出；ALSA 与 Blender 退出时 unfreed memory 信息未造成动画文件或回导入失败。
- 单 Seed、60 帧、每模型每 Prompt 仅一次生成，质量结论代表本次样本，不是模型能力的统计上界。
- Root 直挂脚节点及叶关节旋转槽位限制会影响足部和末端关节表现；本次未为改善画质而擅改 Rig。

## 8. 最终结论

七个农场动物在骨数、Root、蒙皮和 canonical 预处理层面均可被 UniMate 接受，24–28 骨远低于 70 关节限制。技术兼容性不等于动作语义质量：复杂动作（转身、起立、坐下、跳跃、 grazing/sniffing）尤其需要按视频逐项判断，不能因为 NPY/MP4/GLB/FBX 全部生成便判为合格。统一 Blender 场景是本次最终检阅入口，各单组文件和日志仍保留用于追溯。

完整产物根目录：`D:\Projects\SSH\ican\unimate\UniMate_Local\artifacts\farm_animals`。
批处理状态：`D:\Projects\SSH\ican\unimate\UniMate_Local\artifacts\farm_animals\batch_driver_status.tsv`。
量化指标：`D:\Projects\SSH\ican\unimate\UniMate_Local\artifacts\farm_animals\motion_metrics.json`。
