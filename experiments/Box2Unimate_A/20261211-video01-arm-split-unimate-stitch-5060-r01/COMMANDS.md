# 复跑命令

从 ICAN 工作区根目录运行。先建立平级独立实验目录。Windows Blender 4.5 与 FFmpeg 用于导出和视频校验。

    $r = 'experiments/Box2Unimate_A/20261211-video01-arm-split-unimate-stitch-5060-r01'
    $lr = '/mnt/d/Projects/SSH/ican/' + $r
    $argsEnv = @('PYTHONDONTWRITEBYTECODE=1','HF_HOME=/home/felix/hf-cache','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',"XDG_CACHE_HOME=$lr/cache","TMPDIR=$lr/cache")
    $py = '/home/felix/miniconda3/envs/unimate/bin/python'
    wsl.exe -d Ubuntu-22.04 -- env @argsEnv $py -Bu "$r/scripts/prepare_split.py"
    wsl.exe -d Ubuntu-22.04 -- env @argsEnv $py -Bu "$r/scripts/rerun.py" smoke dense_42
    wsl.exe -d Ubuntu-22.04 -- env @argsEnv $py -Bu "$r/scripts/rerun.py" formal dense_42 dense_43 sparse_42 sparse_43

同样设置归档目录下的 Blender 用户配置及临时路径。模型组目录由执行入口新建，复跑需要新实验 ID。

## 回读与归档

    & "$r/scripts/export_groups.ps1" -RunDirectory $r
    python -B "$r/scripts/measure.py"
    python -B "$r/scripts/source_direction.py"
    python -B "$r/scripts/render.py"
    python -B "$r/scripts/package.py"
    & "$r/scripts/archive_drive.ps1" -RunDirectory $r
    python -B "$r/scripts/report.py"

视频由 FFprobe 计数并经 FFmpeg 全解码。上臂、前臂的图像方向复核复用了 12 月 10 日已有的可见估计和 Pi3 自拟投影。所有动画通过 Blender 的两个独立格式逐帧回读。飞书上传先创建本轮专用目录，再回读文件列表。

    $id = Split-Path $r -Leaf
    $ref = 'origin/codex/video01-arm-split-unimate-stitch-5060-r01'
    python tools/archive_manifest.py "$r" --write --check
    python tools/feishu_sync.py --directory "$r" --dry-run --check-remote --only $id --archive-ref $ref
    python tools/feishu_sync.py --directory "$r" --only $id --archive-ref $ref

飞书登记完成后以同一实验 ID 回读记录。
