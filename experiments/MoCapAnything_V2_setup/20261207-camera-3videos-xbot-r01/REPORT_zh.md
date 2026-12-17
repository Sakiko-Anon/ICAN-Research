# MoCapAnything V2 X-Bot 三视频复测报告（20261207-camera-3videos-xbot-r01）

## 1. 实验目标与基线对照

使用 `D:\Projects\SSH\ican\provided_models\X-bot\X Bot.fbx`（Mixamo 标准人形角色，原 65 骨，经 `fix_fbx` 去除 13 个无蒙皮权重叶骨后保留 52 关节）替换上轮 `20261206-camera-3videos-r01` 中的 `Mannequin22`（22 关节），在相同的正立标准化三段实拍视频（`video01` 371 帧、`video02` 411 帧、`video03` 362 帧，1080×1920，30 fps）上重新测试 MoCapAnything V2（`video2pos2rot_epoch60.pt`，`MAX_SEQ_LEN=512`，wild 模式）。

## 2. 技术链路关键发现与修复

1. **朝向自动推断修正**：`align_character_face_zplus` 初次自动推断 `front.npy = [1, 0, 0]`，导致角色被错误旋转 90°。经检查 `characters_fix_facezplus/XBot/base_mesh.obj` 脚尖朝向（`+Z`），显式写入 `align_ref/XBot/front.npy = [0, 0, 1]` 后角色保持正面朝向 `+Z`。
2. **单静帧 FBX 触发 `static_rot_joints` 冻结问题（核心发现）**：由于 `X Bot.fbx` 仅含 2 帧静态 T-Pose，`build_species_info.py` 将 51 个非根关节全部判定为 `static_rot_joints`，导致 `Pose2RotMemoryRestModel` 在推理时将所有非根关节旋转覆写为 T-Pose 参考姿态（仅根节点与 Blender 转盘相机旋转，四肢僵直；`varying_curves=192~196`）。通过 `scripts/fix_xbot_static_joints.py` 清空 `species_info_dict.npy["XBot"]["static_rot_joints"]` 并重跑全部推理与烘焙后，关节旋转恢复正常（`varying_curves=400`）。

## 3. 定量核验结果

| 视频 | 期望 / 实测帧数 | 全有限值 | 倒立帧数 (`Head_Y < Hips_Y`) | 平均关节速度 | 最大关节速度 | 最大 / 平均骨长标准差 | Blender 映射骨骼 / 变化曲线 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `video01` | 371 / 371 | 是 | 0 | 1.476 | 38.405 | 0.0886 / 0.0282 | 52 / 400 |
| `video02` | 411 / 411 | 是 | 0 | 0.768 | 11.173 | 0.0620 / 0.0205 | 52 / 400 |
| `video03` | 362 / 362 | 是 | 0 | 1.784 | 16.687 | 0.0693 / 0.0321 | 52 / 400 |

- 三段视频均无 NaN/Inf，无截断，根向上朝向错误帧数均为 `0`。
- `X Bot.fbx` 原 65 骨中 52 个蒙皮关节与 BVH 100% 匹配（`unmapped_bvh_bones = []`），其余 13 个未映射骨骼均为 `*End` / `*4` 无权重末端叶骨；`root_translation_scale = 0.999999`。

## 4. 视觉预览（原视频 | MAV2 预测骨架 | Blender X-Bot 烘焙渲染）

### video01（371 帧，单臂侧举）
![video01_preview](outputs/previews/video01_preview.png)

### video02（411 帧，腿部抬起与交叉）
![video02_preview](outputs/previews/video02_preview.png)

### video03（362 帧，双臂上举与单腿抬起）
![video03_preview](outputs/previews/video03_preview.png)

## 5. 解释边界

- Wild 模式无 3D GT，日志中的 `MPJPE (mm): 0.000000` 为占位输出，不可作为 3D 精度指标。
- `video01`、`video03` 中仍可见手部遮挡引起的局部手腕/末端抖动（`max_joint_vel` 较高），与输入视频中操作者双手遮挡木偶关节有关。
