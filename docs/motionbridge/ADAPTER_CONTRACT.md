# MotionBridge v0.1 后端适配器契约（ADAPTER_CONTRACT.md）

本文档定义 `MotionBackend` 公共接口以及三个已实现后端（`DeterministicBackend`、`UniMateAdapter`、`TopXAdapter`）的能力边界、编码/掩码映射规则与运行环境隔离机制。

---

## 1. 公共接口与设计原则

基类定义于 [`motionbridge/backends/base.py`](../../motionbridge/backends/base.py)：

- `capabilities() -> BackendCapabilities`：显式声明后端是否需要 GPU、是否原生支持位置/旋转/方向/根平移/文本/初值引导、最大帧数及特征表示。
- `prepare_inputs(condition, initial_pose=None, options=None) -> dict`：**纯 CPU 干跑**。在不导入 PyTorch 或模型源码的前提下，构造真实后端特征形状与掩码、量化步数、检查资产与语义缓存、生成全部能力告警（如中性 twist 假设或 Direct–FK 脱耦风险）。
- `generate(condition, initial_pose=None, options=None) -> MotionResult`：执行后端并返回通过 `validate_result` 的统一 `MotionResult`。

**核心隔离原则**：
1. 公共层只共享 `MotionObservation`、`MotionCondition` 和 `MotionInitialPose`；**不强行统一 UniMate 与 TopX 的底层特征张量或采样公式**。
2. 生成模型运行于各自既有的隔离 Conda/WSL2 环境，通过子进程桥接（[`_subprocess_bridge.py`](../../motionbridge/backends/_subprocess_bridge.py)）传递无 pickle 目录包，不破坏现有环境，也不因缺少 GPU 依赖而阻断核心 CPU 导入与单测。

---

## 2. 三大后端能力对照

| 能力 / 约束 | `DeterministicBackend` | `UniMateAdapter`（HML-12） | `TopXAdapter`（KTJD-17） |
|---|---|---|---|
| 特征表示 | 无（纯运动学 FK，不假造 12D/17D） | `[1, 71, 12, 60]`（`RIFKE_pos[3] + child_rot6d[6] + vel[3]`） | `[T, J, 17]`（`pos[3] + world_rest_delta_rot6d[6] + vel[3] + contact[1] + root_xz[2] + heading[2]`） |
| 帧数关系 | `T -> T`（无上限） | **`N` 姿态 → `N-1` 特征**；单窗最多 60 特征（60/61 帧） | **`T` 姿态 → `T` 特征**；`topx.pt` 最多 240 帧 |
| 原生骨段方向通道 | 是（直接最小弧 Swing） | 否（通过子槽位 6D Swing 旋转近似并告警） | 否（通过 `3:9` 6D Swing 旋转近似并告警） |
| 位置通道驱动 FK？ | 是（解析位置 IK） | **否**（`recover_unimate_anim_from_rot` 忽略非根 `0:3`） | **否**（`decode_ktjd17` 仅用 `3:9` 旋转算 FK，`0:3` 单独输出为 `global_positions_direct`） |
| 旋转槽位组织 | 直接 `local_rotations[t, j]` | **动态父→子槽位重排**（含多子节点冗余副本） | 逐关节世界 Rest-Delta 6D 旋转（`3:9`） |
| 文本条件 | 不支持（提供时记录忽略告警） | 可选 Flan-T5（复用离线缓存 `HF_HOME`） | 可选官方 Llama-3 LLM2Vec 4096-D 缓存（严禁替换未对齐 Mistral） |
| 初值引导采样 | 直接输出 IK / SLERP / PCHIP | ICPlan 部分加噪 `reflow_sample_ode`（默认 `t_start=0.75`, `steps=50`, `cfg=3.0`） | TopX Flow Matching 逐步钳制 + 部分加噪 T4（默认 `t_start=0.75` → 量化 `i_start=38/50=0.76`, `cfg=2.0`） |
| 零泄露速度保护 | 无跨帧泄露 | 默认不锁 `9:12` 速度通道 | 默认不锁 `9:13` 速度/接触通道 |
| 可选 R5 后处理 | 不适用 | 可选非破坏 `apply_r5`（默认 `false`） | 可选非破坏 `apply_r5`（默认 `false`） |

---

## 3. UniMateAdapter 关键约定

实现于 [`motionbridge/backends/unimate.py`](../../motionbridge/backends/unimate.py) 与 [`_unimate_worker.py`](../../motionbridge/backends/_unimate_worker.py)。

1. **动态父→子旋转槽位映射**：通过 `build_hml_child_slot_map(skeleton.parents)` 计算每个关节 `p` 的全部子节点 `children(p)`，当 `condition.rot_mask[t, p]` 为 `True` 时锁定所有 `c in children(p)` 的 `3:9` 通道（例如在 X-Bot 52 上，`Hips` 自动锁定 `Spine` / `RightUpLeg` / `LeftUpLeg` 三个子槽，`LeftArm` 自动锁定 `LeftForeArm` 子槽），全过程零硬编码关节编号。
2. **60 / 61 帧显式契约**：
   - `T <= 60` 且 `tail_frame_policy="duplicate_last"`：显式复制末帧补齐为 `T+1` 姿态以编码出 `T` 个 HML 特征，解码还原 `T` 帧姿态（与 `20261221` 实验一致）；
   - `T == 61`：必须显式设置 `tail_frame_policy="exact_61"` 才允许 61→60 编码，否则抛出 `AMBIGUOUS_61_FRAME_TAIL`，杜绝偷偷丢掉末帧；
   - `T > 61`：抛出 `UNSUPPORTED_WINDOW_LENGTH`，不声称已解决长序列拼接。
3. **离线文本缓存**：通过配置项 `hf_home` 传递本地 HuggingFace 离线缓存目录并设置 `HF_HUB_OFFLINE=1`，不访问外网、不替换模型权重。

---

## 4. TopXAdapter 关键约定

实现于 [`motionbridge/backends/topx.py`](../../motionbridge/backends/topx.py) 与 [`_topx_worker.py`](../../motionbridge/backends/_topx_worker.py)。

1. **独立位置/旋转/根掩码**：`0:3` 绑定 `pos_mask`，`3:9` 绑定 `rot_mask`，`root_idx` 的 `13:15` 与 `15:17` 分别绑定 `root_pos_mask` 与 `root_rot_mask`。非根关节仅设 `pos_mask` 而未设 `rot_mask` 时，主动发出 Direct–FK 脱耦告警。
2. **Rest-Delta 转换**：通过通用 `local_to_world_rest_delta` 与 `world_rest_delta_to_local` 在 `SkeletonSpec` 与 TopX continuation frame 之间往返转换，不依赖硬编码 X-Bot 索引。
3. **语义缓存强制对齐**：要求 `[J, 4096]` 的官方 `LLM2Vec-Meta-Llama-3-8B-Instruct` `joint_sem.npy` 与可选 `text_emb.npy`；若新骨架缺失 `joint_sem`，在 `prepare_inputs` 与运行报错中直接返回明确的准备步骤命令，不静默回退到未对齐编码器。
4. **双位置输出**：始终同时保存 `global_positions_fk`（驱动网格的真实 FK 结果）与 `global_positions_direct`（模型 `0:3` 直接解码结果），并在 `backend_mask_stats` 中记录 `direct_minus_fk_rms` 与 `degenerate_6d_count`。
