# 复现

在 ICAN 根目录使用 Python、NumPy、SciPy、Matplotlib 和 FFmpeg。本轮输入哈希见 inputs/source_checksums.json，读取原视频与冻结运动数据。

    $r = 'experiments/Box2Unimate_A/20261211-video01-split-forearm-mapping-audit-r01'
    $env:MPLCONFIGDIR = Join-Path (Resolve-Path $r) 'intermediate/matplotlib'
    python -B "$r/scripts/audit.py" --smoke
    python -B "$r/scripts/audit.py"
    python -B "$r/scripts/verify_video_marker.py"

先校验 Dense 掩码和臂链槽位，再用冻结骨长和局部旋转逐帧复算。原 MP4 的九帧在 RGB 像素层核对。首次全量执行遇到 NumPy 整数序列化问题，修复后全量复算与视频回读均通过。

    python tools/archive_manifest.py "$r" --write --check
    $id = Split-Path $r -Leaf
    $ref = 'origin/codex/video01-split-forearm-mapping-audit-r01'
    python tools/feishu_sync.py --directory "$r" --dry-run --check-remote --only $id --archive-ref $ref
    python tools/feishu_sync.py --directory "$r" --only $id --archive-ref $ref
