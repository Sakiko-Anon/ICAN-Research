# 复现命令与验证入口

从 Windows PowerShell 的 D:\Projects\SSH\ican 执行。历史数据只读。为复跑复制本轮脚本、config、固定 X-Bot 休止骨架和日志模板到新的同级实验目录；不要在现有交付目录重复运行专门要求新输出路径的步骤。

```powershell
$d = 'experiments/dancingbox/20261210-video01-mocap-full-r01'
$py = '/home/felix/miniconda3/envs/s1bbox/bin/python'
$u = '/home/felix/miniconda3/envs/unimate/bin/python'
$db = '/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step1_bbox'
$envArgs = @('PYTHONDONTWRITEBYTECODE=1','PYTHONUNBUFFERED=1','CUDA_VISIBLE_DEVICES=0','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True')
wsl -d Ubuntu-22.04 -- $py -B -u "$d/scripts/preflight.py"
wsl -d Ubuntu-22.04 -- env @envArgs "PYTHONPATH=${db}:${db}/sam2" $py -B "$d/scripts/legacy_align.py"
wsl -d Ubuntu-22.04 -- env @envArgs "PYTHONPATH=${db}:${db}/sam2" $py -B "$d/scripts/sam_stage.py" smoke
wsl -d Ubuntu-22.04 -- env @envArgs "PYTHONPATH=${db}:${db}/sam2" $py -B "$d/scripts/sam_stage.py" base
wsl -d Ubuntu-22.04 -- env @envArgs "PYTHONPATH=${db}:${db}/sam2" $py -B "$d/scripts/sam_stage.py" corrected
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/mask_review.py" base corrected
# 先目视审核基线和修正版，确认 audit/identity_gate.json 许可。
# 历史发生过的失败尝试是 tracker.py base offline 10000|128|64 186，见 logs/。
# 复跑固定使用 corrected：M0 两组掩膜逐像素一致，仍会取同一组查询点。
# visibility_gate 最后会检查当前仓内实际 tracks；新目录的初始 gate 要先保留本轮已审核的结构和 masks='corrected'。
wsl -d Ubuntu-22.04 -- env @envArgs "PYTHONPATH=${db}:${db}/co-tracker" $py -B "$d/scripts/tracker.py" corrected online 128 186
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/visibility_gate.py" corrected
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/bbox_stage.py" corrected online_128_186
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/quality.py"
wsl -d Ubuntu-22.04 -- $py -B "$d/scripts/preview.py" corrected
$m = "$d/downstream/dancingbox_mogen"
$b = "$d/downstream/box2unimate_a"
wsl -d Ubuntu-22.04 -- $py -B "$m/smoke_loader.py" "$d/bbox/bboxs_clean.npy" --report "$m/reviewed_loader.json"
& 'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe' -b --python-exit-code 2 --python "$b/read_xbot.py" -- 'provided_models/X-Bot/X Bot.fbx' "$b/xbot_rest52.json"
wsl -d Ubuntu-22.04 -- $py -B "$b/prepare.py" --smoke --out "$b/smoke_reviewed"
wsl -d Ubuntu-22.04 -- $u -B "$b/native_features.py" "$b/smoke_reviewed" "$b/native_smoke_reviewed"
wsl -d Ubuntu-22.04 -- $py -B "$b/prepare.py" --out "$b/delivery_reviewed"
wsl -d Ubuntu-22.04 -- $u -B "$b/native_features.py" "$b/delivery_reviewed" "$b/native_delivery_reviewed"
```

初次真实轨迹以基线 M0 为查询（配置 `base`），之后的 `visibility_gate.py` 验证修正版 M0 和其逐像素相同，且 262 个查询点仍在相同对象中。采用两对象实际输入，原始三对象的地平面 ID0 未进入追踪，保留作原坐标变换的重放验证。Online 窗口长 16、步幅 8，分三批独立有状态追踪，所有批共用完整时间轴，序列内没有重置。

本轮归档的 `audit/pre_geometry_review/` 是对观测判据实施二次审查前的产物；最终使用带 `reviewed` 的下游验证及交付。不要误用历史 fixture 或未审查的 `delivery/` 做评价。当前不执行 MoGen checkpoint 前向或 UniMate 采样。

