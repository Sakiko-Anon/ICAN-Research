# 实际运行命令

在 PowerShell 的 D:\Projects\SSH\ican 下执行。现有 WSL Ubuntu 22.04 的 s1bbox；无需安装。所有输出写入本轮目录。已存在的推理目录禁止覆盖，复跑使用新尝试名或单独实验目录。

```powershell
$d = 'experiments/dancingbox/20261209-video01-arm-split-5060-r03'
$py = '/home/felix/miniconda3/envs/s1bbox/bin/python'
$db = '/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step1_bbox'
wsl -d Ubuntu-22.04 -- nvidia-smi
wsl -d Ubuntu-22.04 -- $py "$d/scripts/inspect_frames.py"
# 只在新目录尚无 configs 时运行 setup。归档点击已生成并固定。
# 实际目录名为 config/；可直接使用归档的 JSON 跳过 setup。
wsl -d Ubuntu-22.04 -- env "PYTHONPATH=${db}:${db}/sam2" PYTHONDONTWRITEBYTECODE=1 $py "$d/scripts/infer.py" setup
wsl -d Ubuntu-22.04 -- bash "$d/scripts/run_local.sh" A1 smoke
wsl -d Ubuntu-22.04 -- bash "$d/scripts/run_local.sh" A2 smoke
foreach ($a in @('A1','A2','B1','B2')) { wsl -d Ubuntu-22.04 -- bash "$d/scripts/run_local.sh" $a full }
wsl -d Ubuntu-22.04 -- bash "$d/scripts/run_local.sh" B1 repeat
wsl -d Ubuntu-22.04 -- env PYTHONDONTWRITEBYTECODE=1 $py "$d/scripts/audit.py" B1
wsl -d Ubuntu-22.04 -- $py "$d/scripts/contact.py"
wsl -d Ubuntu-22.04 -- env "PYTHONPATH=${db}:${db}/sam2" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $py "$d/scripts/seam.py"
git --work-tree='D:/Projects/SSH/ican' --git-dir='D:/Projects/SSH/ican/.git' --no-optional-locks status --short --branch
wsl -d Ubuntu-22.04 -- $py "$d/scripts/verify.py"
```

正式输出共 68 样本；M0–39 是冻结归档掩膜，不重新推理；M40–67 才是正式本轮推理段。A2 的历史 ID4 零数组只是格式占位，不能解释为模型确认“无手掌”。日志：logs/runs；冻结输入哈希清单：inputs/provenance。原始视频、权重和 Pi3 数据未复制到本实验。
