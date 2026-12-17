# MAV2 R01 · Codex 任务 2

日期 2026-12-07（Asia/Shanghai）。实施者 Codex。实验 ID 见本地 TASK.md，`20261206-MAV2-Camera-3Videos-R01`。对照为同源 DancingBox 归档成片。验收条件为四路同源索引对齐、全帧 30 fps、每段至少 10 个选帧、覆盖三段和 66 个视频×关节指标及可复核的 SHA-256。

ICAN HEAD `7ee5a5216f51eccf762f752cc315e75ed97ddab4`，启动时该实验目录已有未跟踪的历史文件，工作树另有其他参与者的未跟踪文件。MAV2 HEAD `c99fb22c2f6001958c73c197065322b98ca0b93b`，历史实验的补丁和三段 seed=42 配置见 manifest。本次离线整理无随机步骤，输入和历史输出原址读取。只用现有 `mocapanything_v2` Conda Python、NumPy、Pillow 和 imageio-ffmpeg 自带 FFmpeg，CPU 解码与 libx264 编码，未运行新推理或 Blender 渲染。

实际运行入口（当前目录为实验根）：

```bash
~/miniconda3/envs/mocapanything_v2/bin/python -B scripts/metrics/build_review.py smoke
~/miniconda3/envs/mocapanything_v2/bin/python -B scripts/metrics/build_review.py build
~/miniconda3/envs/mocapanything_v2/bin/python -B scripts/metrics/build_review.py manifest
```

先用 video01 的 12 帧冒烟，随后全片构建。首轮全片视觉核对发现标准化像素本身倒立、image 视图骨架难辨；定稿对标准化画面增加 180° 显示修正并改用 camera 骨架。加入 PTS 核验时一次缩进错误在冒烟入口发现，已修正并重跑。FFmpeg 逐路命令与解码结果见 `metrics_build.log` 和 `metrics_decode_video*_*.log`。原始文件和前任务输出保持只读。两个既有整卡峰值来自任务单，当前本地设置报告缺少峰值采样原证据。

运行与交付核验完成。动作质量尚待人工验收，人工关节标注未执行。飞书任务链接未能通过网页工具读取，以本地任务档案核对实验 ID。仅在任务授权的目录写入，未做 Git 提交或飞书写入。
