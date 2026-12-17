# Codex 任务 3：MAV2 R01 —— 方向修正后重跑 Blender / 对照 / 指标 / manifest

时间 Asia/Shanghai。实施者 Codex。

EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01

## 背景（重要）
第一轮（attempt A）的 `inputs/normalized/` 用了 `-noautorotate -vf transpose=2`，源视频 Display Matrix 为 -90°，正确应顺时针转 90°；结果像素层面人偶**倒立**（180° 错），且残留旋转元数据。MAV2 用 cv2（ORIENTATION_AUTO=0）读到的就是倒立画面，三段角色末帧倒置与此相关。attempt A 的全部产物已移到 `archive/attemptA_inverted_input_20261207/`（只读，勿改）。
新的 `inputs/normalized/` 由 ffmpeg 默认 autorotate 生成：像素 1920×1080（H×W），无 Display Matrix，人偶正立，帧数 371/411/362（见 inputs/input_manifest.csv）。执行代理已用新输入在 5060 上串行重跑了冒烟和三段 MAV2 推理（见 logs/pipeline_upright.log、logs/video0N/verification.json、logs/smoke/）。

## 写入范围
只允许写：scripts/blender/、scripts/compare/、scripts/metrics/、outputs/blender/、outputs/blender_smoke_test/、outputs/compare/、comparisons/、metrics/、manifest.json、MANIFEST_SHA256.txt、logs/blender/、logs/codex/。
严禁：archive/**、原始视频、dancingbox（只读）、unimate、Box2Unimate_A、r05、MoCapAnything_V2 仓库、outputs/mav2_raw_*（只读）、config/、patches/、根目录 *.md 报告。不得重跑 MoCapAnything 推理；不做 EEVEE；Blender 串行；不截断；不编造；wild 无 GT，不报 MPJPE/EVALMETRIC。

## 要做
1. `scripts/metrics/build_review.py` 第 ~204 行对标准化输入硬编码 `hflip,vflip`（为倒立输入加的显示修正）。改为不翻转（或依据实际像素方向/元数据判断，并在 README 写明）。确认四路中原始画面正立、与 DancingBox 画面方向一致。
2. 依次（串行）：`scripts/blender/run_bvh_to_character.sh smoke`，再 video01/02/03（Cycles CPU 4 samples 540×960，全帧）。
3. `compare_dancingbox.py`：smoke(video01 32 --smoke)、video01 371、video02 411、video03 362，更新 outputs/compare/SUMMARY.md。
4. `build_review.py smoke`、`build`、`manifest`（manifest 也要把 archive/attemptA 作为“作废/对照”条目列出路径即可，不必逐文件哈希）。
5. `verify_deliverables.py` 全部通过；首/中/末帧抽查角色是否仍倒置，重新统计 BVH 根向上向量 Y<0 的帧数与末帧头-根 Y 差（与 attempt A 的 17/46/61 帧对照），写入 notes。
6. 额外：对比 attempt A 与新结果（同脚本口径）的 speed/accel/jerk P95、骨长方差、倒置帧数，写 `metrics/attemptA_vs_upright.md`（attempt A 数据从 archive 只读）。
7. `logs/codex/rerun_upright_NOTES.md`：命令、问题、结果、未完成项。

完成后输出简短总结。
