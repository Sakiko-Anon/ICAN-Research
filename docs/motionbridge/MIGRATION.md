# 旧实验代码到 MotionBridge v0.1 迁移对照（MIGRATION.md）

本文档记录将六组历史实验中的核心算法抽取至 `motionbridge` 公共包时的函数映射、接口变化、修复点与兼容性说明。所有历史实验目录及其原始脚本均保持原样不动。

---

## 1. 源码与模块迁移总表

| 历史实验与原文件 | 原函数 / 逻辑 | MotionBridge 新位置 | 行为变化与工程改进 |
|---|---|---|---|
| `20261220-simple-motion-comparison-r01/scripts/fit_split_bboxes.py` | 分段 BBox 产物结构（`bboxs_clean.npy`、`segment_axes_clean.npy`、`valid_mask.npy`、`validity.csv`、`frame_mapping.json`） | `motionbridge/io/dancingbox.py` (`load_dancingbox_observation`) | 消除硬编码路径；保留原始 `source_frame_ids`/`timestamps_s`；严格区分 `OBSERVED` 与 `OCCLUDED_INTERP`（清洗填补值不再标为有效）；将 `conf_median` 显式归类为未校准启发式质量而非概率置信度；单位显式标记为 `uncalibrated_pi3`。 |
| `20261220-simple-motion-comparison-r01/scripts/build_ik_and_interp.py` | `align_mat`, `fk_52`, `make_quat_hemisphere_continuous`, `slerp_resample_quats`, `pchip_resample_quats`, `build_standing_down_rot`, `LIMB_CHAINS` | `motionbridge/geometry/rotations.py`, `motionbridge/kinematics/{fk,directions,ik,interpolation}.py`, `configs/motionbridge/simple_test_xbot52_mapping.json` | 消除硬编码 `LIMB_CHAINS` 与 52 关节假设；`fk` 与 `solve_direction_swing_rotations` 改用 `topological_order()` 支持非 BFS 与任意非单位 `rest_local_rotations`；`standing` 参考姿态迁入配置；`align_vectors` 改用 `arctan2(||cross||, dot)` 提升近 180° 数值精度；`quat_geodesic_deg` 改用 `2*arcsin` 消除 `arccos(1-eps)` 的 `1.2e-6°` 浮点下限。 |
| `20261220-unimate-condition-validation-r01` (`INTERFACE_AUDIT.md`) | HML-12 父→子旋转槽位审计与多子副本锁定结论 | `motionbridge/backends/unimate.py` (`build_hml_child_slot_map`, `build_unimate_hml_mask`) | 将手工枚举的 `Hips/Spine2/LeftArm` 子槽表改为按 `skeleton.parents` 动态计算，零硬编码索引；补齐 60/61/>61 帧显式窗口契约与 RIC–FK 脱耦告警。 |
| `20261221-unimate-motion-refinement-r01/scripts/common_refinement.py` & `run_gpu_experiments.py` | `interp_pose_sequence`, `build_hml_full_pose_mask`, `reflow_sample_ode`, `kinematic_correct_r5` | `motionbridge/kinematics/interpolation.py`, `motionbridge/pipeline/initialize.py`, `motionbridge/backends/_unimate_worker.py` | 泛化至任意 `SkeletonSpec`；强化零泄露契约（隐藏帧在 `MotionCondition` 中直接置 `NaN`，插值器仅索引 `obs_mask`）；保留原版 ICPlan `reflow_sample_ode` 采样方程与 `t_start=0.75` 默认配置；通过配置项 `hf_home` 取代硬编码 `/home/felix/hf-cache`。 |
| `20261221-box2topx-r01/scripts/box2topx_adapter.py` | `load_xbot52_rig`, `xbot_local_quat_to_topx_local_rot`, `encode_motion`, `decode_motion`, `sample_conditioned`, `export_animation` | `motionbridge/io/pose.py` (`import_skeleton_from_topx_npz`), `motionbridge/kinematics/fk.py` (`local_to_world_rest_delta`), `motionbridge/backends/{topx,_topx_worker}.py`, `motionbridge/export/motion_npz.py` | 消除硬编码 `/mnt/d/...` 路径与 `XBOT_*` 关节索引表；CPU 侧独立提供 `prepare_inputs` 干跑审计（无需导入 PyTorch/TopX）；保留原版 `topx.pt` KTJD-17 编解码、逐步钳制与 `i_start=round(t_start*steps)` 量化。 |
| `20261222-topx-position-rotation-control-r01/scripts/pos_rot_control_lib.py` & `run_stage5_dancingbox.py` | `swing_twist_angle_deg`, `solve_pos_only_ik`, `solve_dir_only_ik`, 位置/旋转解耦掩码与实拍链路 | `motionbridge/geometry/rotations.py` (`swing_twist_decompose`), `motionbridge/kinematics/{ik,directions}.py`, `motionbridge/pipeline/{build_condition,run}.py` | 将 `C4_PARTIAL_JOINTS`、`IK_SWING_BONES`、`LIMB_MAP` 等硬编码索引替换为 ID 驱动拓扑遍历与显式 `MappingSpec`；将 `twist_observable` 纳入一等 Schema 字段并在验证器中强制检查。 |
| `20261222-topx-semantic-encoding-llama3-r01` | 官方 Llama-3 LLM2Vec `joint_sem` 与 `captions` 缓存 | `configs/motionbridge/example_run.yaml` + `motionbridge/backends/topx.py` | 原样复用已有 `nf4_gpu` Llama-3 缓存并校验 `[J, 4096]` 形状与 SHA256；缺失时返回明确生成指引，绝不替换 Mistral。 |
| `20261220-simple-motion-comparison-r01/scripts/export_xbot_blender.py` & `20261221-box2topx-r01/scripts/export_blender_topx.py` | Blender pose-bone 烘焙、LINEAR fcurve 与 GLB 回读 | `motionbridge/export/{blender,_blender_worker}.py` | 消除硬编码 `RIG_GLB`/`RIG_META_JSON`；兼容 Blender 4.0–4.5（含 Blender 4.5 slotted actions `action.layers`）；新增拓扑遍历、FBX 层级回读、旋转回读误差与自动多关键帧预览渲染。 |

---

## 2. 兼容模式与修复点说明

1. **历史 M5 重采样兼容模式**：历史 `build_ik_and_interp.py` 在 MoCap 采样时刻先求局部旋转再 SLERP 到 30 FPS；`build_motion_condition` 通过 `policy.resampling_domain` 同时支持 `"local_quat_slerp"`（精确回归 M5/M6/M7，FK RMS `<= 3.7e-8 BU`）和 `"direction_slerp"`（在 $S^2$ 上先球面插值方向再求 Swing）。
2. **数值精度修复**：
   - 修复了 `arccos(1 - eps)` 在小角度下的 `1.2e-6°` 精度地板（改为 `2 * arcsin` / `arctan2`）；
   - 修复了 `solve_direction_swing_rotations` 仅向直接子节点传播、未向孙节点（如手指）传播导致局部反旋转的潜在缺陷；
   - 修复了 `PyYAML` 顶层强依赖导致无 PyYAML 的隔离环境（如 `topx` Conda 环境）无法导入的问题（改为仅在读写 `.yaml` 时延迟加载）。
3. **严格无破坏兼容**：历史 `motion.npz` 导出桥接（`export_motion_npz`）保留 `global_positions`、`local_rotations`、`joint_names`、`parents`、`tpos_offsets`、`fps`、`source_indices` 及可选 `positions_direct`，可直接接入既有可视化与 Blender 工具。
