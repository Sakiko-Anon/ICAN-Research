# Codex 任务 2：MAV2 R01 —— 统一时间轴对比视频、指标表、manifest

时间 Asia/Shanghai。实施者 Codex。前一个 Codex 任务（Blender 角色动画 + compare_dancingbox）已结束，其产物只读使用。

EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
只允许写入：$EXP/comparisons/、$EXP/metrics/、$EXP/manifest.json、$EXP/scripts/metrics/、$EXP/logs/codex/。
严禁写入/修改：原始视频、/mnt/d/Projects/SSH/ican/dancingbox（只读）、unimate、experiments/Box2Unimate_A、20261205-dance-5060-r05、MoCapAnything_V2 仓库、$EXP/outputs/**（只读）、$EXP/config、$EXP/patches、$EXP/*.md。
不得运行 MoCapAnything 推理；不得 GPU 渲染；不截断帧；不编造数字；wild 模式无 GT，不得报 MPJPE 或引用 [EVALMETRIC]/MPJPE 0.0。

## 输入
- 标准化视频：$EXP/inputs/normalized/（371/411/362 帧，1080×1920，30fps）
- MAV2：$EXP/outputs/mav2_raw_video0N/videos_video0N/Mannequin22#video0N/{*_pose_pred.npy,*_rot6d_pred.npy,*_rot6d_pred.bvh,*_pose_compare_{camera,side,image}.mp4}
- 角色动画：$EXP/outputs/blender/video0N/{video0N_character.mp4,report.json}
- 对照诊断：$EXP/outputs/compare/video0N/compare.json
- DancingBox：/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/video_0N/comparison/comparison_video_0N.mp4 等（只读）
- 推理日志：$EXP/logs/video0N/infer.log（起止时间、`frames -> 推理`、`EXIT`）；`vram_before.txt`/`vram_after.txt`；SETUP_REPORT.md 中的整卡采样峰值（video01 7817 MiB、video03 7857 MiB；video02 若无采样就写“未采样”）

## 交付
1. `comparisons/video0N/timeline_4way.mp4`：同一 30fps 时间轴纵向或 2×2 拼接：原始标准化视频 | DancingBox 现有对照视频 | MAV2 骨架（image 或 camera 视图） | MAV2 角色动画。全部帧，统一缩放，每格加标签。帧数不一致时按原始帧索引对齐并在 README 说明（不得静默丢帧）。用 imageio-ffmpeg 自带 ffmpeg（CPU）。
2. `comparisons/video0N/keyframes_contact.png`：每段≥10 帧代表帧（起始、动作开始、峰值、回落、遮挡严重、结束；按四肢运动幅度曲线选帧，写明选帧依据），四路并排。另存 `keyframes.json`（帧号与选择理由）。注意：这**不是**人工关节标注，人工标注未执行，需在 README 写明。
3. `metrics/metrics.csv`（每视频一行）：frame_coverage（处理帧/原始帧）、joint_count（有效 22）、nan_count、inf_count、bone_len_var_mean/max、speed_p95、accel_p95、jerk_p95、root_drift（根关节相对首帧的最大/末帧位移，原生坐标单位，注明单位未标定）、inference_wall_time_s（日志起止）、peak_vram_sampled_mib、character_render_frames。`metrics/joint_metrics.csv`（每视频×关节）。`metrics/review_notes.md`：如何算的。
4. `manifest.json`：列出关键产物（输入标准化视频、configs、patch diff、三段 npy/bvh/预览 mp4、blender blend/fbx/mp4、compare json/md、comparisons、metrics、日志、报告）路径、字节数、SHA-256；权重只记录路径与 SHA-256（`f201f553225e937c743486db05c1edf10af37dce096d0c0e8722dda90de0b28f`，请复算核对），不要复制。
5. `logs/codex/metrics_video_NOTES.md`：做了什么、命令、问题、未完成项。

完成后输出简短总结。
