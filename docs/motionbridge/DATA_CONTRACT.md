# MotionBridge v0.1 数据契约规范（DATA_CONTRACT.md）

本文档定义 MotionBridge v0.1 的六类核心数据结构（`ProxySpec`、`SkeletonSpec`、`MotionObservation`、`MappingSpec`、`MotionCondition`、`MotionResult`）及独立初值对象（`MotionInitialPose`），并说明其溯源边界、序列化格式与校验规则。

---

## 1. 核心设计原则

1. **物理代理与目标骨架严格分离**：`ProxySpec` 描述被追踪的实体部件（例如木偶的 `left_upper_arm`），`SkeletonSpec` 描述目标角色骨骼（例如 `mixamorig:LeftArm`）。禁止将包围盒中心等同于关节位置，也禁止将实体部件 ID 当作目标关节编号。
2. **五态信息边界严格分离**：
   - **真实观测**（`observed` / `resampled`）：直接来自源传感器/MoCap 有效帧或有效相邻帧间的受控重采样；
   - **几何推导**（`geometric_derived`）：基于目标骨长与规范化观测方向推出的远端位置或最小弧 Swing 旋转（`twist_observable = False`）；
   - **显式假设 / 参考姿态**（`assumed`）：为未观测肢体或未观测根节点设置的显式基线姿态（如站立双臂自然下垂）；
   - **硬约束请求**（`*_mask = True`）：策略层明确要求后端锁定的条件槽位；
   - **未知自由度**（`unknown` / `*_mask = False`）：未观测或被遮挡/隐藏的自由度；条件数组中未锁定且非假设的隐藏条目统一置 `NaN`，防止下游泄露。
3. **无硬编码索引**：所有核心算法通过 `joint_ids`、`parents` 与 `topological_order()` 运行，不假设 BFS 顺序、不假设 `root_idx == 0`、不假设 52 关节，也不假设 `rest_local_rotations == I`。
4. **无 pickle 持久化**：所有目录包以 `metadata.json` + `arrays.npz`（`allow_pickle=False`）存储，带 `schema_version` 与确定性 SHA256 指纹。

---

## 2. 六类核心数据结构 + 初值对象

### 2.1 `FrameSpec`（公共坐标系与约定）

| 字段 | 类型 | 含义 |
|---|---|---|
| `handedness` | `str` | `"right"`（内部统一右手系）或 `"left"` |
| `up` / `forward` | `str` | 默认 `"+Y"` / `"+Z"`（与 TopX 及 Canonical X-Bot 一致） |
| `length_unit` | `str` | 如 `"BU"`、`"m"`、`"uncalibrated_pi3"`（禁止将未标定尺度宣称为米制） |
| `scale` | `float` | 固定标定尺度因子 |
| `quat_order` | `str` | 固定 `"wxyz"` |
| `rest_convention` | `str` | `"identity_world_aligned"` 或 `"bind_local"` |

### 2.2 `SkeletonSpec`（目标骨架）

定义于 [`motionbridge/schema/rig.py`](../../motionbridge/schema/rig.py)。

| 字段 | 类型 / Shape | 约定 |
|---|---|---|
| `skeleton_id` | `str` | 稳定唯一骨架标识（如 `"xbot52"`、`"dual_wing_synth"`） |
| `joint_ids` | `list[str]` `[J]` | 唯一稳定关节 ID（核心映射与对齐的唯一依据） |
| `joint_names` | `list[str]` `[J]` | 人类可读名称 |
| `parents` | `int32[J]` | 单根树，根节点为 `-1`；通过 `topological_order()` 支持非 BFS 排列 |
| `rest_offsets` | `float64[J, 3]` | 父骨局部坐标系下的骨段偏移向量 |
| `rest_local_rotations` | `float64[J, 4]` | `wxyz` 单位四元数；FK 对任意非单位 rest 旋转均成立 |
| `rest_global_positions` | `float64[J, 3]` | Rest Pose 世界关节位置，可用 `forward_kinematics` 验证 |
| `root_idx` | `int` | 根节点在 `joint_ids` 中的索引（不写死为 0） |
| `frame_spec` | `FrameSpec` | 坐标系、单位与 rest 约定 |
| `asset_ref` | `dict` | 源资产文件、提取方法与 SHA256 |

### 2.3 `ProxySpec`（源实体代理）

定义于 [`motionbridge/schema/rig.py`](../../motionbridge/schema/rig.py)。

| 字段 | 类型 | 约定 |
|---|---|---|
| `proxy_id` | `str` | 代理稳定标识（如 `"wooden_humanoid_simple_test"`） |
| `part_ids` / `part_names` | `list[str]` `[K]` | 被追踪的物理部件 ID 与名称 |
| `connections` | `list[(str, str)]` | 已知物理邻接关系；缺失时显式标记 `topology_complete=False`，不虚构完整人体骨架 |
| `frame_spec` | `FrameSpec` | 默认 `length_unit="uncalibrated_pi3"` |
| `calibration_pose` | `str` | 标定姿态说明（如 `"standing"` / `"tpose"`） |
| `anchors` | `dict` | 可用锚点声明（例如 `torso_anchor_observed: false`） |

### 2.4 `MotionObservation`（源代理观测包）

定义于 [`motionbridge/schema/observation.py`](../../motionbridge/schema/observation.py)。不含任何目标骨架关节数 `J`、HML-12 或 KTJD-17 字段。

| 字段 | Shape / 类型 | 含义 |
|---|---|---|
| `timestamps` | `float64[T]` | 秒，严格递增 |
| `source_frame_ids` | `int64[T]` | 原视频帧编号 `S`（不可用时为 `-1`），不把下采样序号误作 30 FPS 帧号 |
| `part_ids` | `list[str]` `[K]` | 部件 ID 列表 |
| `bbox_corners` | `float64[T, K, 8, 3]`（可选） | 源 PCA OBB 八顶点 |
| `part_centers` | `float64[T, K, 3]`（可选） | 源部件几何中心（**非关节位置**） |
| `part_directions` | `float64[T, K, 3]`（可选） | 近端→远端单位向量 |
| `part_rotations` | `float64[T, K, 4]`（可选） | 仅当传感器/算法提供真实 3D 刚体旋转时赋值；PCA BBox 下为 `None` |
| `joint_ids` / `joint_positions` / `joint_rotations` | `[N]` / `[T,N,3]` / `[T,N,4]`（可选） | 用于稀疏姿态或 MoCapAnything V2 等直接源关节输入 |
| `*_valid` | `bool[T, K]` 或 `bool[T, N]` | 逐模态有效性掩码；清洗数组存在有限值不代表 `valid=True` |
| `provenance_part` / `provenance_joint` | `<U32[...]` | 取值严格限定于 `Provenance`：`observed`、`resampled`、`occluded_interp`、`geometric_derived`、`assumed`、`unknown` |
| `confidence_kind` / `confidence_*` | `str` / `float64[...]` | 未校准概率时 `confidence_part=None`、`confidence_kind="unknown"` 或 `"uncalibrated_heuristic"` |
| `heuristic_quality_part` / `heuristic_quality_algorithm` | `float64[T, K]` / `str` | 独立保存未校准启发式质量分（如 Pi3 `conf_median`），绝不冒充概率置信度 |
| `source_ref` | `dict` | 源文件路径、SHA256、原始 FPS、覆盖率、算法版本及 `root_translation_observed` |

### 2.5 `MappingSpec`（显式映射配置）

定义于 [`motionbridge/schema/mapping.py`](../../motionbridge/schema/mapping.py)，由 [`ConfiguredMapper`](../../motionbridge/mapping/configured.py) 校验。

- `chains[]`: 每条运动链包含 `role`、`anchor`（`type`: `observed`/`rest_anchor`/`reference_pose` + `joint` ID）及有序 `parts[]`；
- 每个 `PartEdgeMapping` 声明 `source_part`、`target_edge: [parent_id, child_id]`、`direction_sign`（`±1`）、可选 `calibration_rotation_wxyz`、`map_direction`/`map_position`/`map_rotation` 和 `missing_policy`；
- `joint_mappings[]`: 直接源关节→目标关节映射（用于稀疏姿态 / MAV2）；
- 校验规则（违反时抛出带错误码的 `ValidationError`）：
  - `MISSING_PROXY_PART` / `MISSING_JOINT`：源部件或目标关节不存在；
  - `REVERSED_EDGE`：配置为 `[child, parent]` 反向边；
  - `CONFLICTING_EDGE` / `CONFLICTING_SOURCE_PART`：多部件映射到同一目标边或同一部件重复映射；
  - `UNSUPPORTED_MULTI_HOP_CHAIN`：跨多段骨的祖先→后代边（v0.1 显式拒绝，不静默猜骨）。

### 2.6 `MotionCondition`（目标骨架结构化条件 — 核心交付）

定义于 [`motionbridge/schema/condition.py`](../../motionbridge/schema/condition.py)。

| 字段 | Shape / 类型 | 含义 |
|---|---|---|
| `timestamps` / `fps` / `source_frame_ids` | `[T]` / `float` / `[T]` | 目标统一时间轴与原帧映射 |
| `skeleton` | `SkeletonSpec` | 目标完整骨架 |
| `positions` / `pos_mask` / `pos_provenance` | `[T,J,3]` / `bool[T,J]` / `<U32[T,J]` | 世界位置候选、硬锁掩码与逐条目溯源 |
| `local_rotations` / `rot_mask` / `rot_provenance` | `[T,J,4]` / `bool[T,J]` / `<U32[T,J]` | 局部旋转候选（`wxyz`）、硬锁掩码与溯源 |
| `edge_ids` / `edge_parents` / `edge_children` / `bone_directions` / `dir_mask` / `dir_provenance` | `[E]` / `[T,E,3]` / `bool[T,E]` | 显式目标骨段方向约束与逐帧有效/重采样/遮挡溯源 |
| `root_positions` / `root_rotations` / `root_pos_mask` / `root_rot_mask` | `[T,3]` / `[T,4]` / `bool[T]` | 根平移与根朝向独立控制与溯源 |
| `twist_observable` | `bool[T, J]` | 是否具备独立轴向扭转观测；校验器强制禁止 `twist_observable=True` 与 `rot_provenance=geometric_derived` 同时出现 |
| `keyframe_ids` | `int32[Q]` | 显式选择的关键帧索引（不替代逐关节掩码） |
| `action_description` | `Optional[str]` | 用户/实验配置显式提供的文本（永不从 BBox 自动编造） |
| `mapping_ref` / `policy` / `source_observation_ref` | `dict` | 完整策略、驱动关节列表、源观测哈希与审计记录 |

### 2.7 `MotionInitialPose`（独立运动学初值对象）

定义于 [`motionbridge/schema/result.py`](../../motionbridge/schema/result.py)。独立保存由允许观测通过 `direct_ik` / `slerp` / `pchip` 构造的完整有限姿态序列（`local_rotations`、`root_positions`、`global_positions_fk`），同时通过 `observed_joint_mask` 与 `observed_root_mask` 明确记录哪些条目有条件支撑、哪些是填补初值，**绝不回写或污染 `MotionObservation` 与 `MotionCondition`**。

### 2.8 `MotionResult`（统一输出结果）

定义于 [`motionbridge/schema/result.py`](../../motionbridge/schema/result.py)。

| 字段 | 含义 |
|---|---|
| `timestamps` / `fps` / `source_frame_ids` / `skeleton` | 输出时间轴与目标骨架 |
| `local_rotations[T,J,4]` / `root_positions[T,3]` | 驱动角色骨架的局部旋转与根位置 |
| `global_positions_fk[T,J,3]` | **唯一最终驱动网格的固定骨长 FK 结果** |
| `global_positions_direct[T,J,3]`（可选） | 后端如有直接位置通道（如 TopX `0:3`），单独保留用于 Direct–FK 脱耦审计 |
| `condition_ref` / `initial_pose_ref` | 输入条件包 SHA256 与初值包 SHA256 |
| `backend_name` / `backend_config` / `backend_mask_stats` | 后端权重哈希、采样步数、`t_start` 量化值、显存与掩码统计 |
| `action_description` / `seed` / `elapsed_s` | 文本、随机种子与耗时 |
| `warnings` / `limitations` / `export_audit` | 能力告警、限制声明与导出校验记录 |

---

## 3. 目录包序列化格式

每个对象保存为独立目录：

```text
<bundle_dir>/
  metadata.json   # schema_version、kind、单位、坐标系、策略、来源路径/SHA256、数组形状/dtype 清单
  arrays.npz      # 纯数值与安全定长 Unicode 数组，读取强制 allow_pickle=False
```

`compute_bundle_sha256(bundle_dir)` 对 `metadata.json` 与 `arrays.npz` 计算联合 SHA256，用于跨步骤与跨后端溯源。
