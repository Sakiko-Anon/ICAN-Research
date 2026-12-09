# 实际命令与复跑

时间线为 Asia/Shanghai。PowerShell 从 `D:/Projects/SSH/ican` 运行。推理脚本在 WSL2 的 `s1bbox` 执行 Python，局部输出在本实验目录内。复测为每次推理分配独立名称。

## 环境、路径与哈希

```powershell
$exp = 'experiments/dancingbox/20261209-video01-arm-split-5060-r02'
$r01 = 'experiments/dancingbox/20261209-video01-arm-split-5090-r01'
$video = 'dancingbox/results_5090/camera_tests/video_01'
$sam = 'dancingbox/DancingBox/step1_bbox/sam2'
$py = '/home/felix/miniconda3/envs/s1bbox/bin/python'
git status --short --branch
git rev-parse HEAD
wsl -l -v
wsl -d Ubuntu-22.04 -- cat /etc/os-release
wsl -d Ubuntu-22.04 -- nvidia-smi
wsl -d Ubuntu-22.04 -- $py -c "import numpy, scipy, torch, PIL; print(numpy.__version__, scipy.__version__, torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability())"
wsl -d Ubuntu-22.04 -- $py -m pip show torch numpy scipy Pillow hydra-core matplotlib open3d
@(
  "$video/input/VID_20261203_183137.mp4"
  "$video/input/processed_h264.mp4"
  "$video/input/clicks.json"
  "$video/mocap/working_dir.tar.gz"
  "$video/mocap/mocap_frame_mapping.csv"
  "$r01/inputs/mocap_frame_mapping.csv"
  "$sam/checkpoints/sam2.1_hiera_large.pt"
  "$sam/testSAM2.py"
  "$sam/sam2/sam2_video_predictor.py"
  "$sam/sam2/build_sam.py"
  "$sam/sam2/configs/sam2.1/sam2.1_hiera_l.yaml"
) | ForEach-Object {
  $h = Get-FileHash -Algorithm SHA256 -LiteralPath $_
  "$($h.Hash.ToLower())  $_"
} | Set-Content "$exp/logs/environment/anchor_hashes.txt" -Encoding utf8
wsl -d Ubuntu-22.04 -- $py -u "$exp/scripts/provenance.py"
wsl -d Ubuntu-22.04 -- $py "$exp/scripts/inspect_raw.py" "$r01/intermediate/pi3_shared/images_processed" "$exp/overlays/audit"
```

API 参数签名、模块加载实际路径和权重路径由烟测记录。人工检查网格后选择 M40/S80 作为恢复锚点，M53/S106 作为二次锚点。B_v01 的已冻结首帧点击直接逐项录入三个配置。原视频每秒 30 帧，原任务按间隔 2 采样为 15 Hz，复跑直接读 68 张 Pi3 JPEG。

## SAM2 冒烟与消融

```powershell
wsl -d Ubuntu-22.04 -- bash "$exp/scripts/run_local.sh" B_v03b smoke --smoke
wsl -d Ubuntu-22.04 -- bash "$exp/scripts/run_local.sh" B_v03a full
wsl -d Ubuntu-22.04 -- bash "$exp/scripts/run_local.sh" B_v03b full
wsl -d Ubuntu-22.04 -- bash "$exp/scripts/run_local.sh" B_v03c full
wsl -d Ubuntu-22.04 -- bash "$exp/scripts/run_local.sh" B_v03b repeat
```

`run_local.sh` 记录时间戳、Python 实际参数、逐秒卡用量和退出码。烟测只推理 M40–42。主跑中 B_v03a 对同一个状态传播 M0–40，缓存校正前 M40，补点并重跑 M40–67。B_v03b 新建空状态、重用 M0–39 的历史结果，从 M40 以同一组点推理。B_v03c 复用重建方式，先推到 M53，再补点并重传播 M53–67。每个补点帧比较提示结果与后续条件帧结果的逐像素 XOR。

## 逐帧评估、点云与可视化

```powershell
wsl -d Ubuntu-22.04 -- env PYTHONDONTWRITEBYTECODE=1 $py -u "$exp/scripts/evaluate.py" 2>&1 |
  Tee-Object "$exp/logs/evaluate_review.log"
wsl -d Ubuntu-22.04 -- env PYTHONDONTWRITEBYTECODE=1 $py -u "$exp/scripts/evaluate.py" --geometry-only
wsl -d Ubuntu-22.04 -- env PYTHONDONTWRITEBYTECODE=1 $py -u "$exp/scripts/verify.py" --check-sources 2>&1 |
  Tee-Object "$exp/logs/verification.log"
```

初次统计日志在 `logs/evaluate.log`。复核更新了木掌／前臂坐标，加了 M0 轮廓、M53 与 M67 保守木掌区域，并使 Pi3 有限几何与正置信度计数分列。正式结果是第二次核验后的 `audit/` 与 `overlays/`。只评历史可以加 `--baseline-only`。重跑时选各组相同的独立目录名，例如给三个 `run_local.sh` 命令使用 `full2`，然后 `evaluate.py --attempt full2`。后者会更新本实验的汇总和叠图，原模型输出仍按尝试编号保留。

## 归档与单 ID 飞书同步

```powershell
python tools/archive_manifest.py $exp --write --check
python tools/feishu_sync.py --directory $exp --dry-run --check-remote --only 20261209-video01-arm-split-5060-r02 --archive-ref origin/codex/video01-arm-split-5060-r02
python tools/feishu_sync.py --directory $exp --only 20261209-video01-arm-split-5060-r02 --archive-ref origin/codex/video01-arm-split-5060-r02
python tools/feishu_sync.py --directory $exp --dry-run --check-remote --only 20261209-video01-arm-split-5060-r02 --archive-ref origin/codex/video01-arm-split-5060-r02
```
默认从总目录预览时，既有 xbot 档案的运行状态 `PASS` 先触发同步工具校验并中止。本轮改为直接扫描 r02 目录，远端预览只新增 r02 一条。
