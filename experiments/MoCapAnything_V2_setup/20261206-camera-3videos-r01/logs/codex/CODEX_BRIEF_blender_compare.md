# Codex 任务：MAV2 R01 —— Blender 角色动画 + DancingBox 对照脚本（三视频完整推理已完成）

时间 Asia/Shanghai。你是本实验的实施者（Codex）。执行代理负责调度与 GPU 推理。

## 实验目录（只能在这里写）
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
只允许写入：$EXP/scripts/blender/、$EXP/scripts/compare/、$EXP/outputs/blender_smoke_test/、$EXP/outputs/blender/、$EXP/outputs/compare/、$EXP/logs/codex/、$EXP/logs/blender/。
**严禁**修改/删除：原始视频、`/mnt/d/Projects/SSH/ican/dancingbox`（只读）、`unimate`、`experiments/Box2Unimate_A`、r05（`20261205-dance-5060-r05`）、MoCapAnything_V2 仓库源码、$EXP/outputs/mav2_raw_video0*（只读）、$EXP/config、$EXP/patches。

## 重要约束
- 三段完整推理已于 01:02 完成并核验 PASS（371/411/362）。**不要重跑 MoCapAnything 推理**；不要覆盖 outputs/mav2_raw_video0*（只读）。不做 EEVEE（会 SIGABRT）。一次只跑一个 Blender 进程（串行）。Blender 只用后台模式（`-b`）、CPU；需要出图时用 Cycles CPU、低采样、低分辨率，或只写 .blend / .fbx 不渲染。
- 不截断帧；不编造数字；产物里写明哪些是冒烟（32 帧）测试。
- 不训练、不改模型结构、不用 V1/SAM2/UniMate。
- Linux Blender：/home/felix/blender-4.0.2-linux-x64/blender（EEVEE/EGL 曾 SIGABRT，避免）。WSL 不能直接执行 Windows .exe。

## 输入
- 冒烟 BVH：$EXP/outputs/mav2_raw_smoke/videos_smoke/Mannequin22#smoke32/Mannequin22_Mannequin22_rot6d_pred.bvh（32 帧）
- 冒烟 pose：同目录 *_pose_pred.npy (32,150,3)，rot6d (32,150,6)；Mannequin22 为 22 关节，150 是 padding，有效关节数/顺序见 $EXP/preprocessing/work/zoo 下 Mannequin22 的 species_info / bvh，以及 $EXP/rig/RIG_AUDIT.md
- 角色 FBX：$EXP/rig/ 下 Mannequin22 FBX（Box2Unimate 22 关节人形）
- DancingBox 对照（只读，不重跑）：/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/{video_01,video_02,video_03}/ 及 CAMERA_TEST_REPORT.md、validation.json、FINAL_TEST_REPORT.md

## 完整输入（新增）
- $EXP/outputs/mav2_raw_video0N/videos_video0N/Mannequin22#video0N/Mannequin22_Mannequin22_{pose_pred.npy,rot6d_pred.npy,rot6d_pred.bvh}，N=1,2,3，帧数 371/411/362
- 注意：推理日志里的 `[EVALMETRIC]`/`MPJPE 0.0` 是 wild 模式下对占位 GT（预处理 zoo 的 371 帧参考 BVH）计算的，**不是精度**，不得引用为精度。

## 交付
1. `scripts/blender/bvh_to_character.py`：Blender 后台脚本，参数 `--bvh <path> --fbx <character> --out_blend <path> --out_fbx <path> [--render_mp4 <path> --res 540x960 --engine CYCLES --samples 4]`。把 MAV2 BVH 驱动到 Mannequin22 角色（同骨架则直接按骨骼名映射；记录未映射骨骼），帧数 = BVH 帧数，30fps，输出 .blend 与带动画 .fbx；渲染可选。打印/写 JSON：帧数、映射骨骼数、未映射列表。
2. `scripts/blender/run_bvh_to_character.sh <vid>`：包装，日志写 $EXP/logs/blender/<vid>.log。
3. 用**冒烟 BVH** 实测 1 一次（不渲染或 Cycles CPU 极低采样），产物放 $EXP/outputs/blender_smoke_test/，核验帧数 32。
4. `scripts/compare/compare_dancingbox.py <vid> <expected_frames>`：读取 MAV2 输出（pose npy / BVH）与 DancingBox 对应 video 的已有结果，产出 JSON+Markdown：帧数对齐、DancingBox 已记录的问题（bbox 置零帧、中心跳变等，从其文件中读取，不要编造）、MAV2 侧可计算的无 GT 指标（逐帧关节速度/加速度/jitter、NaN、骨长恒定性方差、左右臂/腿运动幅度时间曲线）、可选 2D 叠加预览所需的数据。没有 3D GT，不能报 MPJPE；明确写“wild 模式无 GT”。先用冒烟数据 + DancingBox video_01 跑通（注明冒烟只覆盖前 32 帧）。
5. `logs/codex/blender_compare_NOTES.md`：你做了什么、命令、遇到的问题、未完成项。

6. 冒烟测通后，对三段完整 BVH 依次（串行）跑 bvh_to_character：输出 $EXP/outputs/blender/video0N/{video0N_character.blend, video0N_character.fbx, report.json}，并用 Cycles CPU 低采样渲 540x960 角色动画 mp4（全部帧，不截断；若太慢，记录每帧耗时并至少渲完 video01，其余写明未完成，不得伪造）。
7. 对三段跑 compare_dancingbox.py，输出 $EXP/outputs/compare/video0N/{compare.json, compare.md}，以及汇总 $EXP/outputs/compare/SUMMARY.md。

完成后在最后输出简短总结。
