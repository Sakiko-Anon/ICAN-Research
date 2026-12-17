# video_01：B1 上臂／前臂全长 MoCap 试验

从 `D:\Projects\SSH\ican` 的 PowerShell 执行。新实验只使用已有点图、RGB、配准和本机已安装的模型与环境。不改历史、不运行 MoGen/UniMate。

```powershell
$d = 'experiments/dancingbox/20261210-video01-arm-split-full-5060-r01'
$py = '/home/felix/miniconda3/envs/s1bbox/bin/python'
$db = '/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step1_bbox'
$opts = @('PYTHONDONTWRITEBYTECODE=1', 'PYTHONUNBUFFERED=1', 'CUDA_VISIBLE_DEVICES=0', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True')
wsl -d Ubuntu-22.04 -- env @opts "PYTHONPATH=${db}:${db}/sam2" $py -u "$d/scripts/sam_split.py" preflight
wsl -d Ubuntu-22.04 -- env @opts "PYTHONPATH=${db}:${db}/sam2" $py -u "$d/scripts/sam_split.py" smoke
wsl -d Ubuntu-22.04 -- env @opts "PYTHONPATH=${db}:${db}/sam2" $py -u "$d/scripts/sam_split.py" B1
wsl -d Ubuntu-22.04 -- env @opts "PYTHONPATH=${db}:${db}/sam2" $py -u "$d/scripts/keys.py"
wsl -d Ubuntu-22.04 -- env @opts "PYTHONPATH=${db}:${db}/sam2" $py -u "$d/scripts/sam_split.py" rescue
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/compare_masks.py" B1 rescue
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/probes.py"
Copy-Item "$d/config/track_review_B1.json" "$d/config/track_review.json"
wsl -d Ubuntu-22.04 -- env @opts "PYTHONPATH=${db}:${db}/co-tracker" $py -u "$d/scripts/track_split.py" B1
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/geometry_split.py" B1
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/preview_split.py" B1
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/verify.py"
```

正式 B1 的 M0–39 用原点击实际重跑；M40 清空时序状态独立重建；M46 同状态校正；M47–185 向前传播。r03 原产物只用于逐像素对照。原采样 M0–185，M 对源帧 S=2M、15 Hz。独立 `rescue` 是五组额外点击的同状态修正，不和 B1 正式结论混用。
`track_review_B1.json` 存放查询锚点和物理可见性审查区间。B1 全链对照仍保留未通过验收的候选，但无效帧不写入有效三维观测箱。

## M67 独立追踪增补（与前序轨迹逐点相同）

保留初跑在 variants/B1_initial_tracking/；单独用 track_M67.py 起一个 M67 前臂 cohort，再由 merge_tracks.py 原样拼接查询点维，确保历史轨迹不动。随后重新运行 geometry_split.py、preview_split.py 和 verify.py。实际运行日志 logs/tracking_M67.log、logs/merge_tracks.log、logs/geometry_B1_with_M67.log、logs/preview_B1_with_M67.log。以下从同一 PowerShell 根运行：

    wsl -d Ubuntu-22.04 -- env @opts "PYTHONPATH=${db}:${db}/co-tracker" $py -u "$d/scripts/track_M67.py" B1
    wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/merge_tracks.py"
    wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/geometry_split.py" B1
    wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/preview_split.py" B1
    wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/verify.py"
