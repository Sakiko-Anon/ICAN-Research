# TASK.md — 20261206-MAV2-Camera-3Videos-R01

负责人：双叶 · Engineer（唯一）。审核人：芙莉莲（由小此指派；勿自行联系）。
下达：2026-12-06 22:56 Asia/Shanghai。状态：in_progress。

## Master 全文任务书

# MoCapAnything V2 三视频完整测试任务书

**实验编号：** 20261206-MAV2-Camera-3Videos-R01

**实验目标：** 使用 MoCapAnything V2 对 DancingBox 已测试的三段木质人偶视频进行完整 MoCap 和角色动画生成，评估其在实物骨骼代理捕捉任务中的表现，并与现有 DancingBox 结果对照。

> 来源：Master 于 2026-12-06 22:56 北京时间在 小此 对话中下达的完整任务书。以下为原文，执行以这份为准。

## 一、任务背景与目标

此前 DancingBox 的 MoCap 存在明显问题：

- 视频 01：左臂跟踪漂移，BBox 中心最大跳变约 1.127 m。
- 视频 02：腿部捕捉相对稳定，但仍有少量缺失帧。
- 视频 03：双臂跟踪严重失效，分别有 271、281 帧 BBox 置零。

本轮引入 MoCapAnything V2，验证其能否从原始 RGB 视频直接预测三维关节位置和旋转，减少 BBox 中心映射及 IK 推断带来的误差。

本轮是独立 MoCap Baseline 实验：

**视频 → MoCapAnything V2 → 3D Joint Positions → Joint Rotations → BVH → Blender 角色动画**

暂不接入 UniMate，不训练模型，不修改预训练模型结构。

## 二、输入数据

原始视频目录：

`D:\Projects\SSH\ican\dancingbox\Assets\Camera`

必须处理以下三个视频，不得遗漏：

| 编号 | 文件名 | 帧数 | 时长 | 动作 |
|---|---|---:|---:|---|
| 01 | VID_20261203_183137.mp4 | 371 | 12.367 s | 木质人偶左臂抬起、放下 |
| 02 | VID_20261203_183244.mp4 | 411 | 13.700 s | 木质人偶左腿抬起、屈膝 |
| 03 | VID_20261203_183359.mp4 | 362 | 12.067 s | 双臂上举后双腿活动 |

三个视频均为 30 FPS，原始存储分辨率 1920×1080，带 -90° 旋转元数据，实际显示为 1080×1920。

### 输入处理要求

1. 原始视频只读，不得修改或覆盖。
2. 记录每个原始视频的 SHA256。
3. 检查旋转元数据，生成方向正确的标准化 H.264 视频。
4. 不缩放、不降帧、不截断，保持原始时间轴。
5. 记录原始帧与处理帧的映射关系。
6. 输出每个视频的首帧、联系表及基本信息。

标准化视频统一存放在本轮实验目录的 `inputs/normalized/`。

## 三、环境与项目检查

优先复用已有环境及实验成果，不要重复下载模型或重新配置已经可用的依赖。

首先检查：

- `D:\Projects\SSH\ican\experiments\MoCapAnything_V2_setup\20261205-dance-5060-r05`
- 现有 MoCapAnything V2 源码目录
- 已下载的模型权重及 HuggingFace 缓存
- Blender 4.x 环境
- WSL2 Ubuntu 22.04 环境

记录：

- Git commit / 工作树状态
- Python、PyTorch、CUDA 版本
- GPU 型号、显存占用
- Blender、FFmpeg 版本
- 模型权重文件及 SHA256

当前本机 GPU 为 RTX 5060 Laptop 8GB，优先在 WSL2 中复用已有环境。

先执行短序列冒烟测试，再逐个处理完整视频。三个视频禁止并发推理。

如果本机发生 CUDA OOM：

1. 记录实际显存峰值和错误。
2. 不得通过截断视频伪造完整测试。
3. 优先检查图像处理、缓存和推理显存占用。
4. 本机确实无法完成时，转用已有 RTX 5090 环境，保持模型、权重和输入配置一致。

## 四、目标骨架准备

三个视频必须使用同一套目标骨架，保证实验结果可比较。

优先复用此前 Box2Unimate_A / UniMate 实验中使用的 22 关节人形骨架。

检查现有 FBX 资产，优先考虑：

`D:\Projects\SSH\ican\provided_models\Universal Base Characters[Standard]`

如已有更适合的 MoCapAnything V2 Custom Rig 资产，允许复用，但必须记录选择理由。

### FBX 准备要求

MoCapAnything V2 Custom Rig 流程需要：

1. 一个包含 Mesh 和 Skeleton 的基础 FBX。
2. 至少一个包含动作的同骨架 FBX。
3. Blender 3.6+。

如果缺少参考动作 FBX，可在 Blender 中制作一段简单的骨架校准动作，明确标记为合成参考动作，不得冒充真实 Ground Truth。

必须检查：

- 骨骼数量及父子层级。
- 骨骼名称及语义。
- Rest Pose。
- 骨骼局部坐标轴。
- Skinning Weights。
- 无权重叶子骨骼。
- 面向方向。

特别注意：官方预处理 Stage 2 会删除无权重叶子骨骼。若存在有意义的无权重骨骼，必须跳过该清理步骤，不能直接破坏原始骨架。

必要时制作 `joint_name_map.json`，保留原始 FBX 不变。

最终生成一份骨架审计报告，记录目标骨架的真实关节数及其与 UniMate 22 关节定义的对应关系。

## 五、MoCapAnything V2 完整流程

必须使用 V2 主模型：

`inference.video2pose2rot`

禁止误用 V1 的 `video2mesh + mesh2pose` 作为本轮主实验。

### M0：源码与配置审计

阅读：

- `RUN.md`
- `examples/custom_rig/README.md`
- `examples/custom_rig/run.sh`
- `examples/custom_rig/inference.yaml`
- `inference/video2pose2rot.py`

确认：

- 使用 Setting A 发布权重。
- 权重为 `video2pos2rot_epoch60.pt`。
- 使用完整 `video2pose2rot` 联合推理。
- 使用目标骨架参考信息。
- 不执行模型训练。
- 不调用 Dance Anything 的 SAM2 分割流程。

特别检查 `inference/video2pose2rot.py` 中的输出目录清理逻辑。

如果 `check_and_clean_output_dir()` 将 `attention_kwargs.seq_len=32` 当成完整视频的期望帧数，并在不匹配时删除整个输出目录，必须先备份原始脚本，再在本地实验副本中修复或关闭该破坏性逻辑。

不得让输出清理操作删除其他视频或已有实验产物。

### M1：Custom Rig 预处理

使用官方提供的：

`examples/custom_rig/run.sh`

完成：

- FBX 解析。
- 骨架与网格提取。
- Rest Pose 生成。
- 骨骼朝向校准。
- BVH 参考动作生成。
- 关节语义编码。
- Scale Cache 生成。
- DINOv2 图像特征预处理。

预期关键产物：

```text
zoo/
├── fixed_fbx/
├── characters_face_zplus/
├── motions_face_zplus/
├── bvh/
├── bvh_pose/
├── species_info_dict.npy
├── cache/
│   └── __mesh2pose1002_species_scale_cache.pkl
├── video/
├── image/
└── npz_train_image_only/
```

检查骨骼朝向是否正确，不能仅以脚本运行结束作为成功标准。

### M2：三视频完整推理

将三个标准化视频放入独立输入目录。

按照官方 Custom Rig 命名规则：

```text
videos/
├── Mannequin22#video01.mp4
├── Mannequin22#video02.mp4
└── Mannequin22#video03.mp4
```

其中 `Mannequin22` 必须与预处理后的骨架目录及 species 信息一致。

复制并修改 `examples/custom_rig/inference.yaml`，建立本轮专属配置。

关键参数：

- `runtime.device: cuda`
- `runtime.seed: 42`
- `runtime.dtype: float16`（按当前实现实际生效情况核验）
- `data.wild_flag: true`
- `data.wild_mode: true`
- `data.base_dir` 指向本轮预处理结果
- `data.character_dir` 指向目标骨架
- 输入视频目录指向本轮三个标准化视频
- `output.save_dir` 指向本轮独立输出目录

按顺序运行三个视频，每个视频独立记录日志、耗时和显存。

注意：`seq_len=32` 是模型的时序注意力配置，不应未经检查就当作整段视频的最大长度。必须确认完整视频的时序处理方式，确保 371、411、362 帧均被处理。

若实现存在滑动窗口或分块处理，记录窗口大小、重叠帧和拼接策略。

禁止静默截断。

### M3：关节位置与旋转导出

每个视频至少需要导出：

- `*_pose_pred.npy`
- `*_rot6d_pred.npy`
- `*.bvh`
- 关节骨架预览 MP4
- 推理日志

检查：

- 输出帧数。
- 关节数量。
- 数组维度。
- NaN / Inf。
- 根节点运动。
- 关节轨迹连续性。
- 骨长稳定性。
- 关节旋转异常。
- BVH 能否正常导入 Blender。

### M4：Blender 角色动画生成

使用同一套目标角色 FBX，为三个视频分别生成动画。

优先通过 V2 官方角色渲染流程生成：

- Skeleton Preview。
- Mesh Animation Preview。
- Final Comparison Video。

尽量导出：

- `.blend`
- `.bvh`
- `.glb`（当前实现支持时）
- `.mp4`

必须实际检查角色蒙皮变形，不能只验证 BVH 文件存在。

检查重点：

1. 左臂抬起、放下是否正确。
2. 左腿抬起、屈膝是否正确。
3. 双臂上举和双腿活动是否正确。
4. 是否发生关节翻转。
5. 是否出现肢体穿透、漂浮、抖动。
6. 根节点是否漂移。
7. 动作是否与原视频时间轴同步。

如果 Mesh 渲染失败，至少保留 BVH 和骨架预览，并明确标记该阶段未完成。

## 六、对照实验与结果评估

以此前 DancingBox 三视频实验作为已有 Baseline。

参考本地：

`D:\Projects\SSH\ican\dancingbox\results_5090`

优先使用已有结果，不要重复执行 DancingBox。

### 6.1 定量检查

每个视频建立一份指标表：

| 指标 | 说明 |
|---|---|
| Frame Coverage | 实际处理帧数 / 原始帧数 |
| Joint Count | 输出关节数 |
| Missing / Invalid | 缺失、NaN、Inf 数量 |
| Bone Length Stability | 骨长随时间变化 |
| Joint Velocity | 关节运动速度 |
| Joint Acceleration | 关节加速度及抖动 |
| Root Drift | 根节点漂移 |
| Inference Time | 推理耗时 |
| Peak VRAM | 显存峰值 |

另外选择每段视频不少于 10 个有代表性的帧，制作人工关节位置标注，覆盖：

- 起始姿态。
- 动作开始。
- 动作峰值。
- 动作回落。
- 遮挡严重帧。
- 最终姿态。

制作原视频与预测骨架的叠加图，检查关节语义和位置是否匹配。

没有真实三维 Ground Truth 时，不得将预测与自身构造的参考姿态之间的零误差当作真实 MoCap 精度。野外推理模式没有真实三维标注，报告必须如实说明这一限制。

### 6.2 定性对比

每个视频制作统一时间轴的对比视频：

```text
原始木偶视频
    |
DancingBox 现有结果（若有）
    |
MoCapAnything V2 骨架
    |
MoCapAnything V2 目标角色动画
```

重点分析：

- V2 是否改善视频 01 左臂捕捉。
- V2 是否保持视频 02 腿部动作准确性。
- V2 是否能解决视频 03 双臂遮挡情况下的捕捉问题。
- V2 是否引入新的动作先验偏差。
- V2 输出是否具有更好的时序连续性。

不要只挑选成功帧，应保留失败案例。

## 七、产物位置与目录结构

本轮独立实验目录：

`D:\Projects\SSH\ican\experiments\MoCapAnything_V2_setup\20261206-camera-3videos-r01\`

建议结构：

```text
20261206-camera-3videos-r01/
├── README.md
├── TASK.md
├── SETUP_REPORT.md
├── REPORT_zh.md
├── COMMANDS.md
├── config/
│   ├── inference.yaml
│   ├── rig_config.json
│   └── joint_name_map.json
├── inputs/
│   ├── input_manifest.csv
│   ├── normalized/
│   ├── frame_mapping/
│   └── contact_sheets/
├── rig/
│   ├── original/
│   ├── processed/
│   └── RIG_AUDIT.md
├── preprocessing/
│   ├── logs/
│   └── artifacts/
├── logs/
│   ├── environment/
│   ├── video01/
│   ├── video02/
│   └── video03/
├── outputs/
│   ├── video01/
│   │   ├── pose/
│   │   ├── rotations/
│   │   ├── bvh/
│   │   ├── blender/
│   │   └── preview/
│   ├── video02/
│   └── video03/
├── comparisons/
│   ├── video01/
│   ├── video02/
│   └── video03/
├── metrics/
│   ├── metrics.csv
│   ├── joint_metrics.csv
│   └── review_notes.md
└── manifest.json
```

大体积模型权重不重复复制，记录原始位置、版本及 SHA256。

原始视频保持只读；本轮处理副本及必要的中间产物应完整保留。

更新 `experiments/README.md`，增加本轮实验索引。

## 八、文档要求

### SETUP_REPORT.md

记录：

- 环境配置。
- GPU 与显存情况。
- 模型权重来源及版本。
- Blender 和 Python 依赖。
- 实际修改的源码文件。
- 环境问题与解决方法。

### COMMANDS.md

记录完整可复现命令：

- 环境激活。
- FBX 预处理。
- 三视频推理。
- BVH 导出。
- Blender 渲染。
- 指标计算。
- 单视频复测。

### REPORT_zh.md

必须包含：

1. 实验目的。
2. 技术路线。
3. 输入视频分析。
4. 目标骨架结构。
5. V2 实际运行流程。
6. 三段视频分别的结果。
7. 定量和定性对照。
8. 失败案例。
9. 与 DancingBox 的差异。
10. 技术局限。
11. 下一轮改进建议。

报告应使用实际日志和产物，不得根据预期结果编写结论。

## 九、验收标准

| 项目 | 验收要求 |
|---|---|
| 环境 | 能够复现 V2 推理 |
| 输入 | 三段原始视频全部纳入 |
| 完整性 | 371 / 411 / 362 帧均得到处理 |
| 骨架 | 完成目标 FBX 预处理与审计 |
| MoCap | 每段均有 3D 关节位置和旋转 |
| 动画 | BVH 可正常导入 Blender |
| 角色驱动 | 尽可能完成三个视频的角色动画 |
| 可视化 | 三段视频均有骨架预览 |
| 对照 | 与 DancingBox 已有结果比较 |
| 文档 | 完整报告、命令和环境记录 |
| 产物 | 关键文件、日志、指标和 SHA256 齐全 |

每个阶段必须标记：

- PASS：已完成并通过验证。
- PARTIAL：部分完成，存在明确限制。
- FAIL：失败，保留日志和原因。
- NOT RUN：未执行。

不得把仅成功运行模型、仅生成 NPY 或仅导出 BVH 认定为完整动画生成成功。

## 十、执行原则

1. 优先复用已有环境、权重和脚本。
2. 不覆盖既有实验。
3. 不修改原始 FBX 和原始视频。
4. 不擅自修改模型结构和预训练权重。
5. 必要的代码修复必须保留原始版本及 Diff。
6. 每段视频单独执行、单独记录。
7. 不得因显存不足而静默降低输入帧数。
8. 失败必须保留日志、配置及复现命令。
9. 不允许只交付总结报告，必须保留可检查的中间过程和最终动画。

**最终交付：三段视频的完整 MoCapAnything V2 推理结果、BVH、Blender 角色动画、对照视频、实验指标及中文报告。**

## 调度约束补充

# 任务：完成 MoCapAnything V2 三视频完整对照实验（r01）

- 任务 ID：20261206-mav2-camera-3videos-r01
- 实验编号：20261206-MAV2-Camera-3Videos-R01
- 项目：实体骨骼代理驱动的跨拓扑三维角色动画生成（ican）
- 负责人：（唯一）双叶 · Engineer
- 审核人：芙莉莲 · Reviewer（交付后由小此指派；你不要自行找她验收）
- 状态：assigned
- 下达者：小此
- 日期：2026-12-06 22:56 CST（Asia/Shanghai, UTC+8）
- 本机：machineId `c34a94d1-a57d-491d-88ca-f9259b1f5a6e`（Windows 11 + WSL2 Ubuntu-22.04 + RTX 5060 Laptop 8GB）
- Master 全文任务书：`/workspace/research-team/tasks/briefs/20261206-MAV2-Camera-3Videos-R01-master-brief.md`
- 本机实验目录：`D:\\Projects\\SSH\\ican\\experiments\\MoCapAnything_V2_setup\\20261206-camera-3videos-r01\\`
- 共享副本：`/workspace/research-team/experiments/20261206-mav2-camera-3videos-r01/`

## 目标

独立 MoCap Baseline：

**视频 → MoCapAnything V2（`inference.video2pose2rot`）→ 3D 关节位置 → 关节旋转 → BVH → Blender 角色动画**

对 DancingBox 已测的三段木质人偶视频做完整推理与角色动画，并与已有 DancingBox 结果对照。暂不接入 UniMate，不训练，不修改预训练模型结构。执行以 Master 全文任务书为准，本页只补充调度约束。

## 输入（只读）

`D:\\Projects\\SSH\\ican\\dancingbox\\Assets\\Camera`

| 编号 | 文件名 | 帧数 | 时长 | 动作 |
|---|---|---:|---:|---|
| 01 | VID_20261203_183137.mp4 | 371 | 12.367 s | 左臂抬起、放下 |
| 02 | VID_20261203_183244.mp4 | 411 | 13.700 s | 左腿抬起、屈膝 |
| 03 | VID_20261203_183359.mp4 | 362 | 12.067 s | 双臂上举后双腿活动 |

均为 30 FPS，存储 1920×1080，带 -90° 旋转元数据，实际显示 1080×1920。对照基线优先用 `D:\\Projects\\SSH\\ican\\dancingbox\\results_5090` 已有结果，不要重跑 DancingBox。

## 与此前搭建任务的关系

`20261205-mocapanything-v2-setup` 已于 2026-12-05 13:17 CST 按 Master 要求暂停，当时官方 demo 冒烟未跑通，不以 PASS 论。本任务授权从本机当前状态继续，包括优先检查：

- `D:\\Projects\\SSH\\ican\\experiments\\MoCapAnything_V2_setup\\20261205-dance-5060-r05`
- 现有 `MoCapAnything_V2` 源码、独立环境 `mocapanything_v2`、已下载权重与 Hugging Face 缓存、本机 Blender 4.x、WSL2

先核验再复用，不要重复下载已经可用的权重和依赖。若搭建仍有缺口（例如 `dinov2-large` 未补全、官方冒烟未跑通），把缺的部分作为本实验前置做完并记录，不要另开冲突任务，也不要覆盖 r05 或其他已有实验。官方仓库是 clean reimplementation：Zoo-Unseen 约 19.6°，不要和论文 6.54° 混用。

## 约束（必须遵守）

1. 只使用 V2 主入口 `inference.video2pose2rot` 与 Setting A 权重 `video2pos2rot_epoch60.pt`。禁止把 V1 的 `video2mesh + mesh2pose` 当成本轮主实验，禁止调用 Dance Anything 的 SAM2 流程。
2. 原始视频、原始 FBX 只读。不修改、不覆盖 DancingBox、UniMate、Box2Unimate_A 以及既有实验目录。必要代码修复先备份官方脚本，只改本轮实验副本，并保留 Diff。
3. 标准化视频写入本轮 `inputs/normalized/`：方向正确的 H.264，不缩放、不降帧、不截断，记录 SHA256、旋转元数据和帧映射。
4. 三个视频使用同一套目标骨架，优先复用 Box2Unimate_A / UniMate 的 22 关节人形骨架；另选 Custom Rig 必须写理由并出 `RIG_AUDIT.md`。若存在有意义的无权重叶子骨骼，必须跳过官方预处理 Stage 2 的删除步骤。合成参考动作必须标明是合成，不得冒充 Ground Truth。
5. 先短序列冒烟，再串行处理三个完整视频。禁止三视频并发推理。`seq_len=32` 是时序注意力配置，不得未经核验当成整段最大长度，禁止静默截断。必须确认 371 / 411 / 362 帧均被处理；若有滑窗或分块，记录窗口、重叠和拼接策略。
6. 特别检查 `check_and_clean_output_dir()`：若它把 `seq_len=32` 当成完整视频期望帧数并在不匹配时删除输出目录，必须先备份再在实验副本中修复或关闭。清理逻辑不得删除其他视频或已有实验产物。
7. 本机 RTX 5060 Laptop 8GB 优先，在 WSL2 复用已有环境。若 CUDA OOM：记录显存峰值和报错，不得截断视频伪造完整测试，先查图像处理、缓存和推理显存；本机确认无法完成后，才转用已有 RTX 5090，并保持模型、权重和输入配置一致。禁止把 CPU 跑通写成 GPU 成功。
8. Coding Agent：Codex 默认主实现；交叉核验与辅助实现用 agy（Google Antigravity CLI 1.5.25，绝对路径 `C:\\Users\\felix\\AppData\\Local\\agy\\bin\\agy.exe`）。Kimi 暂时停用。允许官方 `agy --mode=auto`（不是禁止的 Codex/Kimi `--auto`）。禁止 `--dangerously-skip-permissions`、`--dangerously-bypass-approvals-and-sandbox`、`--yolo` 以及 Codex/Kimi 的 `--auto`。Codex 需要 GPU 或不受沙箱设备隔离时，使用已授权的 `codex exec -s danger-full-access`。写入范围仅限本任务授权的本轮实验目录及必要的实验副本脚本，不得改到未授权路径。
9. 野外推理没有真实三维 Ground Truth。不得把预测与自构参考姿态之间的零误差当成真实 MoCap 精度。不要只挑成功帧，失败案例必须保留。
10. 不得把“模型跑通了”、仅有 NPY、或仅导出 BVH 写成完整角色动画成功。Mesh 渲染失败时至少保留 BVH 和骨架预览，并标明该阶段未完成。
11. 不要读取、打印或上传密钥与凭证。完成后不要自行宣布验收，不要自行联系芙莉莲。证据交给小此。

## 交付物

按任务书第七、八节，在本机实验目录交付完整产物，并把报告、配置、命令、指标、哈希、关键日志和路径清单复制到共享目录（大视频与权重可只放路径与哈希）。至少包括：

- `TASK.md`、`README.md`、`SETUP_REPORT.md`、`COMMANDS.md`、`REPORT_zh.md`
- 输入清单、标准化视频、帧映射、联系表
- 骨架审计与预处理产物
- 三段的 pose / rot6d / BVH / 预览 / 日志，以及尽可能完整的 Blender 角色动画
- 与 DancingBox 的对照视频和指标表
- `manifest.json` 与关键文件 SHA256
- 阶段状态：PASS / PARTIAL / FAIL / NOT RUN

并更新本机 `experiments/README.md` 索引。

## 验收标准

以 Master 任务书第九节为准。小此先独立核对证据，再决定是否指派芙莉莲。

## 结果摘要（负责人填写）

（待填写）

## 审核结论（小此在审核后填写，负责人不要自行填写）

（待填写）
