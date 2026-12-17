# MAV2 R01 正立输入复跑

- 实施者 Codex。时间 Asia/Shanghai。实验 20261206-camera-3videos-r01，本轮为 upright attempt。
- ICAN HEAD `7ee5a5216f51eccf762f752cc315e75ed97ddab4`。实验目录在运行前为未跟踪目录，仓库另有无关未跟踪文件。
- 对照为只读 `archive/attemptA_inverted_input_20261207/`。活跃结果写入 `outputs/blender_smoke_test/`、`outputs/blender/`、`outputs/compare/`、`comparisons/` 和 `metrics/`。
- 验收依次检查 32 帧烟测、371/411/362 帧全长、30 fps、可回读资产、四路画面及哈希。Blender 使用本机 Linux 4.0.2，Cycles CPU，4 samples，540×960。输入哈希与时间轴见 `inputs/input_manifest.csv`。上游使用 Setting A `video2pos2rot_epoch60.pt` 和 seed 42，复用现有 BVH。上游日志见 `logs/pipeline_upright.log`。
- Blender 命令串行执行 `bash scripts/blender/run_bvh_to_character.sh`，参数依次为 `smoke`、`video01`、`video02`、`video03`。各阶段日志见 `logs/blender/`。

## 命令与证据

```bash
bash scripts/blender/run_bvh_to_character.sh smoke
for vid in video01 video02 video03; do
  bash scripts/blender/run_bvh_to_character.sh "$vid" || break
done
py="$HOME/miniconda3/envs/mocapanything_v2/bin/python"
"$py" -B scripts/compare/compare_dancingbox.py video01 32 --smoke
"$py" -B scripts/compare/compare_dancingbox.py video01 371
"$py" -B scripts/compare/compare_dancingbox.py video02 411
"$py" -B scripts/compare/compare_dancingbox.py video03 362
"$py" -B scripts/metrics/compare_attempts.py
"$py" -B scripts/metrics/build_review.py smoke
"$py" -B scripts/metrics/build_review.py build
python3 -B logs/codex/verify_deliverables.py
"$py" -B scripts/metrics/build_review.py manifest
sha256sum --check --quiet MANIFEST_SHA256.txt
```

- `build_review.py smoke` 预检 video01 完整角色成片前 12 帧的四路合成。32 帧上游冒烟的导出与对照另行验证。
- `inputs/input_manifest.csv` 是本轮输入哈希与方向依据。`inputs/input_manifest.json` 和 `inputs/frame_mapping/*.json` 仍含 attempt A 的标准化信息。帧映射只用于核对原视频身份和 1:1 帧索引。
- FFprobe 核对三段编码分辨率 1080×1920、30 fps、无 Display Matrix。首、中、末帧与 DancingBox 对照内的输入子画面均正立且同向，见 `upright_source_video0N_qa.png`。
- Blender 冒烟完成。FBX 回读 32 帧、22 根映射骨骼及 5 个蒙皮网格。独立验证确认 7 张纹理与原 FBX 内嵌字节一致。启动产生 ALSA 无设备提示，导出和回读继续完成。
- 对照脚本冒烟和三段全片均报告时间轴 PASS。三段原视频 SHA-256 与 DancingBox 归档一致。
- 上游显存采样依据三段 `resource_samples.txt`，峰值为 7835、7825、7868 MiB。上游流水总日志未填第三段峰值，指标采用采样文件。
- 飞书任务 URL 无法读取，Linux 的 Lark CLI 找不到 Node，Windows 原生程序在本环境返回 Exec format error。实验编号沿用本地任务书。

## 朝向复算

| 视频 | BVH 根向上 Y<0 帧数（A → 正立） | 末帧 BVH 根向上 Y（A → 正立） | 末帧 pose 头根 Y 差（A → 正立） |
| --- | ---: | ---: | ---: |
| video01 | 17 → 0 | −0.999213 → +0.999204 | −0.420259 → +0.542259 |
| video02 | 46 → 0 | −0.961104 → +0.999328 | −0.389142 → +0.557676 |
| video03 | 61 → 0 | −0.917659 → +0.999562 | −0.554962 → +0.534643 |

骨骼向上标准为原始 BVH 根旋转作用于休止态 +Y 后的 Y 分量。头根差来自原始 pose 坐标。两轮的速度、加速度、jerk P95 和骨长方差见 [同口径复算](../../metrics/attemptA_vs_upright.md)。wild 视频没有关节真值，数值用于描述运动和朝向变化。

本地任务书 `TASK_DISPATCH.md` 记录任务 ID `20261206-mav2-camera-3videos-r01`。关联研究问题为从实物骨骼代理 RGB 直接估计三维关节运动，并与已有 DancingBox 结果做时间轴和诊断对照。代码 SHA、补丁和 seed 42 配置沿用上游执行记录。

## 交付验收

- Blender 串行完成，使用默认 8 线程。video01 于 02:18:07 开始、02:24:46 完成，video02 于 02:32:38 完成，video03 于 02:39:23 完成。
- `upright_metrics_smoke.log` 记录四路各 12 帧。正式四路各自及输出成片均为 30 fps，帧数分别为 371、411、362，PTS 核验通过。合成直接使用正立编码像素。
- `verify_deliverables.py` 四项通过。完整角色片为 H.264、540×960、30 fps，逐帧解码为 371、411、362 帧，帧内容哈希各自互异。四份 FBX 均匹配原始 7 张贴图，完整动画按预期帧范围回读。证据见 `upright_verification.jsonl`。
- 四路抽查的零起始帧号为 video01 的 0/185/370、video02 的 0/205/410、video03 的 0/181/361。三段源画面与 DancingBox 的原画面同向，MAV2 角色九帧均正立。抽查采用 FFmpeg 的 `select` 与 `tile`，证据见 `upright_4way_video0N_qa.png` 和 `upright_video0N_qa.png`。
- video03 末帧可见源人偶和 MAV2 骨架抬臂，角色的抬臂表现仍有差异。姿态与动作复现留待人工验收。
- 本轮请求的本地项均完成。Git 提交、推送和飞书远端同步未执行，实验文件保留在指定本地范围内。
- 同步工具的本地预览按 manifest 的 `run_id` 匹配。目录名筛选未命中，改用 `python3 -B ../../../tools/feishu_sync.py --dry-run --directory . --only 20261206-MAV2-Camera-3Videos-R01` 后预览 1 条、写入 0 条。
