# 04_INPUT_OUTPUT — 输入输出格式说明

> 以下结论基于对 commit `b78c780` 源码的阅读，以及对仓库自带示例资产
> `assets/examples/{eagle,unitree_go2,shark}/` 中真实文件的本机解析（无 GPU 依赖的部分）。
> 模型生成的 motion `.npy` 格式条款引自 `unimate/utils/visualization.py` 与
> `unimate/inference/sample.py` 的保存逻辑。

## 1. 输入侧

### 1.1 Skeleton Asset（三种合法来源）

| 来源 | 形态 | 说明 |
|---|---|---|
| 官方示例资产 | `assets/examples/<name>/` | 已预处理好的资产目录（cond.npy + canonical GLB + annotation.json + summary.json + preview.png） |
| rig_preprocess 输出 | 任意目录 | `python -m data_process.rig_preprocess run --input x.glb --output_dir <dir>` 的产物，结构同上 |
| 数据集引用 | `<dataset>:<object_type>` | 需要 UniML3D 数据集在 `dataset/` 下（本轮不下载） |

`--asset` 传目录时，采样器只读该目录，不需要任何数据集（README 明确说明）。

### 1.2 cond.npy — Skeleton Condition（实测结构）

`np.load(cond.npy, allow_pickle=True)` 得到 0 维 object ndarray，`.item()` 为 `{资产名: cond_dict}`。

对 `assets/examples/eagle/cond.npy` 的实际解析结果（键 → 类型/形状）：

| 键 | 类型/形状 | 语义 |
|---|---|---|
| `object_type` | str（`'Eagle'`） | 资产名 |
| `parents` | list，长度 J | 父关节索引（-1 为根） |
| `offsets` | (J, 3) float64 | 骨骼静止偏移 |
| `tpos_offsets` / `tpos_first_frame` / `tpos_local_rotations` / `tpos_global_rotations` | (J,3)/(J,3)/(J,4)/(J,4) | canonical T-pose |
| `joint_names` / `clean_joint_names` | list，长度 J | 原始骨骼名 / 映射到共享解剖词表的标准名（如 `Bip01_L_Thigh` → `Left Thigh`） |
| `joint_relations` | (J, J) int16 | 关节对关系（图注意 bias 用） |
| `joint_graph_dists` | (J, J) int16 | 关节间测地距离 |
| `joint_depths` | (J,) int64 | 关节在树中的深度 |
| `edge_indexs` | (2, E) int64 | 骨架图的边 |
| `spectral_feats` | (J, 8) float32 | 图 Laplacian 谱特征（SignNet，max_freqs=8），Spec-RoPE 用 |
| `kinematic_chains` | list of list | 运动链 |
| `scale_factor` | float | 归一化尺度（Eagle: 0.0142；Go2: 1.388；Shark: 0.0973） |
| `face_joint_idxs` | dict | 朝向关节对（右/左或头/尾） |
| `ground_height` / `ground_height_mode` | None / `'per_motion'` | 地面高度模式 |

三个示例骨架的实测关节数：

| 资产 | 关节数 J | profile | 朝向对 |
|---|---|---|---|
| Eagle | 51 | general | 右/左大腿 |
| Unitree Go2 | 18 | general | 见 annotation.json |
| Shark | 16 | general | 见 annotation.json |

**关节预算**：UniML3D 模型训练上限 70 关节、推理最多 71（1 个关节增补增广槽位）；rig_preprocess 的 `summary.json` 会报告 `model_joint_limit.fits`。

### 1.3 Text Prompt

- 普通英文动作描述，如 `"An object flaps its wings."`；
- 训练 caption 参考 `dataset/features/<dataset>/captions*.json`（本轮不下载数据集）；
- 经 spaCy + num2words 归一化后进入 T5。

### 1.4 rig_preprocess 的输出（自定义骨架工作流，阶段五）

```
<output_dir>/
├── cond.npy            # {name: cond}，采样器直接读取
├── <name>.glb          # canonical rest-pose 资产（关节顺序存于文件内）
├── <name>.fbx          # --formats glb,fbx 时
├── preview.png         # 人工核对图
├── motions/            # --save_clips：clip 级特征 NPZ
├── summary.json        # 处理记录与注意事项
└── annotation.json     # 关节标注（人工审核/修正的对象）
```

标注三种来源：`rule`（离线规则，无需 API，本工程采用）、`llm`（默认，需要 DeepSeek/OpenAI key）、`dataset`（复现训练资产）。默认在生成 cond 前停在 review 阶段输出 `REVIEW.md`。

## 2. 输出侧

### 2.1 Motion `.npy`（模型直接产物）

- 保存位置：`<output_dir>/motions/`；文件名 `{case_id}-rep_{r}-{i}.npy`；
- 形状 **(T, J, 12)**，dtype 通常为 float32；T ≤ `max_motion_length`（uniml3d 配置为 60 帧），J 为该骨架关节数；
- 12 维语义（`compute_unimate_motion_feats`，**代码实测**）：

| 通道 | 维度 | 内容 |
|---|---|---|
| 0:3 | 3 | RIFKE 位置（相对 root、随 root 朝向旋转的局部坐标） |
| 3:9 | 6 | 关节旋转的 6D 连续表示（根关节处存 root facing） |
| 9:12 | 3 | 局部速度 |

- 归一化：训练/采样前用 `dataset_stats.npy` 归一化，保存时已经反归一化回物理尺度（米、弧度相关量纲），并由 `realign_unimate_clip` 对齐到 frame-0 朝 +Z；
- **区分**：论文理论表示（RIFKE/6D 语义）→ 模型内部张量 `(B, J, 12, T)`（归一化、padding 到 max_T）→ 写入文件的 `(T, J, 12)`（反归一化、裁剪到有效长度）。三者不是同一个东西，本工程以文件实测为准。

### 2.2 预览渲染

- `animations/{case_id}-rep_{r}-sample{i}_fk.mp4`：FK 恢复的关节点渲染；
- `animations/{object_type}_tpos.png`：T-pose 图；
- `_ric.mp4` 默认不生成（推理端 `save_ric=False`，RIC 与 FK 冗余）。

### 2.3 manifest.json

`format: "unimate-samples/1"`。登记：

- `assets`：每个资产名 → cond 路径、cond 键、关节名列表、canonical GLB、stats 数据集、`frame_digest`（cond 帧摘要）；
- `samples`：每条 motion → 资产、case_id、prompt、kind（`sample` / `gt`）、run 编号；
- `runs`：exp_dir、checkpoint 路径、cfg_scale、seed、mode。

同一资产名若 cond / 关节顺序 / digest 变化，旧条目会被剔除——这是防止「错误骨骼驱动错误网格」的机制。

### 2.4 Animated GLB / FBX

- 位置：`<samples_dir>/animated/<motion_stem>.{glb,fbx}`；
- GLB 为 glTF 2.0 二进制：包含 skin、mesh 与 `animations`（每骨骼 rotation/translation 关键帧）；
- 导出链路：manifest 校验关节顺序 → `animate_motion.py` 在 bpy 4.0 内重建 armature → 计算每骨骼 keyframe（含骨骼轴差异对齐）→ 绑 Action → 导出 GLB+FBX；
- 有效判定（本工程 `verify_outputs.py` 实施）：GLB 头合法、JSON chunk 含非空 `animations` 且 channel 数 > 0。

### 2.5 动作 clip 的两种容器（in-betweening 输入用）

| 格式 | 场景 |
|---|---|
| `motions/*.npy` | 采样器输出，(T, J, 12) |
| `dataset/features/*/*.npz` | 数据集特征（含 global_positions / local_rotations / root_facing_quat 及 cond 引用），需下载 UniML3D；rig_preprocess `--save_clips` 也能产出 |

In-betweening 的关键帧约束数据结构：不是文件，而是采样参数——`KEEP_FRAMES="0,15,-1"`（有符号索引，负数从生成窗口末尾倒数）解析为 `keep_mask (B,1,1,T)` 布尔张量 + `x1_known (B,J,12,T)` 的 GT motion，在 flow ODE 每步把被钉帧替换为解析插值值。详见 `06_RESEARCH_ASSESSMENT.md` 与 `03_EXPERIMENTS.md` 阶段六。
