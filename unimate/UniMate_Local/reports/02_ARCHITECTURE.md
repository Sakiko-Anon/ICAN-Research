# 02_ARCHITECTURE — 项目代码与数据流分析

> 分析基准：UniMate 官方仓库，`git commit b78c7807df7cf4231d4e67f8d0ece29c5e11025b`（2026-10-07，分支 HEAD）。
> 本报告全部内容均以该 commit 的实际源码为准。

## 1. 项目组成（模块 → 真实文件 → 职责）

### 1.1 推理入口与采样

| 模块 | 真实路径 | 主要类/函数 | 输入 | 输出 |
|---|---|---|---|---|
| 推理主入口 | `unimate/inference/sample.py` | `InferenceArgs`、`main()`、`SampleManifest` | `exp_dir`（config.json + dataset_stats.npy + checkpoints/）、`--asset` / `--test_cases_json` / `--prompt` | `motions/*.npy`、`animations/*_fk.mp4`、`*_tpos.png`、`manifest.json` |
| 资产解析 | `unimate/inference/assets.py` | `Asset`、`AssetResolver` | rig_preprocess 输出目录 / cond.npy / `<dataset>:<object_type>` 引用 | 统一的 `Asset`（cond 条目、canonical GLB、关节顺序、stats 数据集） |
| 采样执行 | `unimate/inference/generate.py` | `generate_samples()`、`ClassifierFreeSampleModel` | model、cond、`motion_shape=(B,J,D,T)`、cfg_scale、可选 `x1_known`+`keep_mask` | motion 张量 `(B, J, 12, T)` |
| 条件构建 | `unimate/dataset/conditioning.py` | `create_sample_condition()` | config、`MotionDataset` 或测试用例（caption 编码 + 参考 clip） | 训练同格式的 cond batch |
| 可视化/保存 | `unimate/utils/visualization.py` | `visualize_and_save_motions()` | samples、cond、save_dir | 反归一化的 `(T, J, 12)` `.npy`、FK mp4、T-pose PNG |

### 1.2 预训练模型加载（`sample.py` 内部）

- `_resolve_exp_paths()`：定位 `config.json` 与 `checkpoints/checkpoint_step_*.pt` 中步数最大者；
- `_load_checkpoint()`：`torch.load(..., map_location='cpu')`，加载 `model_state_dict`；若 config `training.use_ema=true` 且 checkpoint 含 `ema_state_dict`，用 `EMAModel.copy_to()` 覆盖为 EMA 权重（uniml3d 官方配置即 `use_ema=true`）；
- 归一化统计：`_resolve_stats_path()` 读取 `exp_dir/dataset_stats.npy`（缺失时按 config `use_dataset_stats` 决定是否从数据重算，采样时硬性要求，见 sample.py L1224 附近报错）；
- 设备与耗时统计：模型 `.to(device)`；采样循环用 `time.perf_counter()` + 可选 `torch.cuda.synchronize()` 逐 chunk 记录秒数（日志中 `rep#k chunk[..] X.XXs for batch=N (Y.YYYs/motion)`）。

### 1.3 Text Encoder

| 项 | 内容 |
|---|---|
| 路径 | `unimate/models/text_encoder/factory.py`、`t5.py` |
| 默认模型 | `google/flan-t5-base`（config `model.text_encoder_version`） |
| 输出 | `caption_emb`（pooled 向量，供 `text_cond='adaln'`）与 `caption_tokens`（序列，供 `text_cond='cross_attn'`） |
| 加载方式 | 首次运行从 Hugging Face Hub 拉取；可用 `unimate/tools/precompute_text_emb.py` 预计算 |
| 文本归一化 | spaCy 3.8 + num2words（T5 conditioner） |

### 1.4 Skeleton Condition 读取

- `cond.npy` 为 0 维 object ndarray，`.item()` 后是按资产名（object_type）索引的 dict（实测见 `04_INPUT_OUTPUT.md`）；
- 关键字段：`parents`、`offsets`、`tpos_*`、`joint_relations`、`joint_graph_dists`、`joint_depths`、`edge_indexs`、`spectral_feats`（SignNet 谱特征，`max_freqs=8`）、`clean_joint_names`、`face_joint_idxs`、`scale_factor`；
- 拓扑工具：`unimate/utils/topology_utils.py::compute_edge_indexs` 等，为图注意 bias 与 Spec-RoPE 提供图结构。

### 1.5 Motion Generation（模型侧）

| 组件 | 路径 | 说明 |
|---|---|---|
| 模型工厂 | `unimate/models/factory.py` | `create_model` / `create_diffusion` / `create_transport` |
| TADiT 去噪器 | `unimate/models/denoiser/graph_adaln.py`、`full_cross_attn.py` 等 | `graph`×`adaln` 与 `full`×`cross_attn` 两种官方组合；`blocks/graph.py`（图距离/边类型/深度 bias）、`rope.py`（Spec-RoPE） |
| 流匹配 | `unimate/models/flow/transport.py`、`path.py`、`integrators.py` | `diff_model='flow'`：线性插值 + 速度预测；`Sampler` 封装 ODE 积分 |
| 高斯扩散（备用） | `unimate/models/diffusion/gaussian_diffusion.py` | `diff_model='diffusion'` 时启用 |

### 1.6 Forward Kinematics 与动作特征

| 项 | 路径 | 说明 |
|---|---|---|
| 特征定义 | `unimate/utils/motion_utils.py` | `compute_unimate_motion_feats()`：12 维 = RIFKE_pos(3) + rot6d(6) + local_velocity(3) |
| 恢复 | 同文件 `recover_unimate_root_quat_and_pos`、`recover_unimate_joint_pos_from_rot`、`recover_unimate_anim_from_rot` | 从 12 维特征恢复 root 位姿与全局关节位置（FK），供渲染与导出 |
| 对齐 | `realign_unimate_clip` / `rotate_unimate_facing` | frame-0 朝向归一到 +Z |

### 1.7 骨骼可视化

- `unimate/utils/visualization.py`：FK mp4（`_fk.mp4`）、RIC mp4（`_ric.mp4`，推理默认关）、`{object_type}_tpos.png`；
- 渲染依赖 `matplotlib` + `imageio` + `imageio-ffmpeg`。

### 1.8 Mesh Animation / GLB / FBX 导出

| 模块 | 路径 | 说明 |
|---|---|---|
| 批量入口 | `scripts/run_animate_motion.sh` | 读采样目录 `manifest.json`，逐条调用 stage-5 包装脚本 |
| manifest 检查 | `data_process/mesh_animation/sample_manifest.py` | 校验 motion / cond / canonical GLB 关节顺序与 `frame_digest` 一致 |
| 核心驱动 | `data_process/mesh_animation/animate_motion.py` | 读 cond + motion（npy 或 npz）→ 对齐骨骼（`sync_armature_bones`、`motion_axis_alignment`）→ 计算每骨骼 keyframe → 绑为 Blender Action → 导出 `.glb` + `.fbx` |
| 包装脚本 | `data_process/scripts/run_animate_motion.sh`（stage-5） | 在 `bpy` 4.0 内 headless 执行 |
| LBS 变体 | `data_process/mesh_animation/animate_lbs.py`、`animate_mixamo.py`、`animate_fbx.py`、`animate_npz.py` | 不同资产来源的驱动路径 |

### 1.9 Motion In-Betweening / Editing / Expansion

| 功能 | 路径 | 核心机制 |
|---|---|---|
| In-betweening | `unimate/inference/motion_inbetweening.py` + `scripts/run_sample_motion_inbetween.sh` | replacement-style flow 采样：`keep_mask (B,1,1,T)` 固定的帧每步钉在解析插值 `(1-t)·ε + t·x1_known` 上，ODE 结束（t=1）时被钉帧精确等于 GT |
| Editing | `unimate/inference/motion_editing.py` + `scripts/run_sample_motion_edit.sh` | `keep_joints` 按关节名（大小写不敏感）在全部帧钉住 GT，其余在新 prompt 下重生成 |
| Expansion | `unimate/inference/motion_expansion.py` + `scripts/run_sample_motion_expand.sh` | 多段文本链式生成，相邻段重叠 `expand_overlap` 帧互相钉住 |

### 1.10 数据预处理（data_process/）

| 子目录 | 职责 |
|---|---|
| `rig_preprocess/` | 任意 rigged GLB/glTF/FBX → 资产目录（cond.npy + canonical GLB + annotation），见 `04_INPUT_OUTPUT.md` 与阶段五 |
| `feature_extraction/` | 动画 clip → 12 维特征 NPZ / cond.npy |
| `joint_annotation/` | 关节标注（规则 / LLM / dataset 三种来源） |
| `mesh_animation/` | 网格驱动导出（上表） |
| `motion_export/`、`motion_rendering/` | 导出与 EEVEE 渲染（pip `bpy`） |
| `vlm_caption/` | Qwen3-VL 等 VLM 字幕 |

## 2. 数据流（Mermaid）

```mermaid
flowchart TD
    A["Rigged Asset (GLB/glTF/FBX)<br/>assets/examples/* 或 rig_preprocess 输出"] --> B["rig_preprocess<br/>data_process/rig_preprocess/<br/>Blender 导出→标注→特征→烘焙"]
    B --> C["cond.npy<br/>0-dim object ndarray<br/>{name: parents/offsets/tpos/<br/>joint_relations/spectral_feats/...}"]
    C --> D["AssetResolver<br/>unimate/inference/assets.py"]
    P["Text Prompt"] --> E["T5 Encoder (flan-t5-base)<br/>caption_emb / caption_tokens"]
    EXP["exp_dir: config.json<br/>dataset_stats.npy<br/>checkpoints/*.pt"] --> F["_load_checkpoint + EMA<br/>_resolve_stats_path"]
    D --> G["create_sample_condition<br/>unimate/dataset/conditioning.py"]
    E --> G
    F --> H["TADiT (graph_adaln)<br/>flow matching ODE<br/>unimate/models/"]
    G --> H
    H --> I["motion tensor (B, J, 12, T)<br/>12 = RIFKE_pos3 + rot6d6 + vel3"]
    I --> J["反归一化 + 裁剪<br/>visualize_and_save_motions"]
    J --> K["motions/*.npy (T, J, 12)<br/>animations/*_fk.mp4<br/>manifest.json"]
    K --> L["sample_manifest 检查<br/>关节顺序 + frame_digest"]
    L --> M["animate_motion.py (bpy 4.0)<br/>FK → 每骨骼 keyframe → Action"]
    CH["canonical GLB<br/>{object_type}.glb"] --> M
    M --> N["animated/*.glb + *.fbx<br/>带动画的最终资产"]
```

关键点：motion、cond、canonical GLB 三者必须共享同一关节顺序，导出前由 `sample_manifest.py` 用 manifest 里的 `frame_digest` 强制校验。

## 3. 关键执行关系（调用链）

```
bash scripts/run_smoke_test.sh
 └─ python -m unimate.inference.sample
     ├─ AssetResolver 解析 --asset（rig_preprocess 目录 → cond.npy + *.glb）
     ├─ create_text_encoder（flan-t5-base）编码 --prompt
     ├─ _load_checkpoint（model_state_dict + EMA 覆盖）
     ├─ create_sample_condition（参考 clip → crop → extract_conditions → normalize → pad）
     └─ generate_samples（flow ODE，cfg_scale=3.0 默认）
         └─ visualize_and_save_motions → motions/*.npy + animations/*_fk.mp4 + manifest.json
 └─ bash scripts/run_animate_motion.sh <samples_dir>
     └─ python -m data_process.mesh_animation.sample_manifest（生成作业列表）
         └─ bash data_process/scripts/run_animate_motion.sh（stage-5，bpy headless）
             └─ data_process/mesh_animation/animate_motion.py → animated/*.glb/.fbx
```
