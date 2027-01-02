# 环境、命令和重放

工作根目录为 D:/Projects/SSH/ican。基线 323b79a57ee287d12c3b5ecfc56d35c3641358b3，加本地改动。实验脚本用自身上一级作为档案目录。原轮已经完成，不要覆盖原记录。正式复跑先把 scripts 复制到新实验 ID 下，并新建 inputs、config、ground_truth、metrics、previews、logs、runs、outputs 等目录。freeze 与 examples 会写共享示例，复建时请使用独立工作区。纯 CPU 新成员优先用 [独立示例](../../../docs/motionbridge/AUTOMATIC_MAPPING.md)，无需模型或视频。

## 本次实际执行顺序

以下 PowerShell 均从仓库根运行。基线和最后的 pytest 分别是 20/20 与 38/38，均返回 0。早期错误见 [失败记录](FAILURE_ANALYSIS.md)。
```powershell
$R = "experiments/motionbridge/20270101-motionbridge-v02-automatic-mapper-r01"
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = "."
git status --short --branch
git rev-parse HEAD
python -m pytest -q tests/motionbridge -rs
python "$R/scripts/freeze.py"
python "$R/scripts/examples.py"
$C = "configs/motionbridge/auto_examples/avian.yaml"
python -m motionbridge.cli map --config $C --out "$R/intermediate/pilot"
python -m motionbridge.cli prepare --config $C --out "$R/runs/avian/prep"
python -m motionbridge.cli generate --condition "$R/runs/avian/prep/condition" --config $C --backend deterministic --out "$R/runs/avian/deterministic"
python -m motionbridge.cli generate --condition "$R/runs/avian/prep/condition" --config $C --backend topx --out "$R/runs/avian/topx02"
foreach ($b in @("topx02","deterministic")) {
  python -m motionbridge.cli verify --run "$R/runs/avian/$b"
  python -m motionbridge.cli export --run "$R/runs/avian/$b" --out "$R/outputs/bird_$b" --config $C --render-preview
}
python "$R/scripts/smoke.py" legacy smoke
python "$R/scripts/smoke.py" legacy
python "$R/scripts/evaluate.py"
python "$R/scripts/partial.py"
python -m motionbridge.cli inspect --config $C
python -m motionbridge.cli inspect --config configs/motionbridge/example_run.yaml
python -m pytest -q tests/motionbridge -rs
python "$R/scripts/check_results.py"
python tools/archive_manifest.py $R --write --check
python tools/feishu_sync.py --directory $R --dry-run --only 20270101-motionbridge-v02-automatic-mapper-r01
python tools/feishu_sync.py --directory $R --dry-run --check-remote --only 20270101-motionbridge-v02-automatic-mapper-r01
```

本轮以初始内联脚本登记资产、从 Llama3 缓存提取两个目标骨架，等价提取步骤已经整理进 examples.py。第一次 TopX 失败目录为 runs/avian/topx；成功目录 topx02 对应显式原生 Python。第一次预览在 outputs/avian_det，后续两组重新取景。smoke.py 会复用已存在的 run_record，不把缓存当成新运行。脚本包含另外三种鸟翼动作、四足和人形确定性运行、人形 TopX、两 adapter 干跑和人形四足导出。partial.py 运行四足 3 对 2。修复掩码后独立重跑 legacy，未调整留出阈值。

## 输入和结果

- 图匹配只需标准库、NumPy 和 SciPy。示例配置另用 PyYAML。数字输入由物理几何独立产生。历史输入来自 experiments/mogen_comparison/20261220-simple-motion-comparison-r01/mocap，原始抽帧关系从 frame_mapping.json 读取。人形窗口 [32,92)，另外两段的回归边界为 [36,96)、[64,124)。
- TopX 使用 topx/models/topx.pt、20261222-topx-semantic-encoding-llama3-r01 的 nf4_gpu 与 rigs 目录。新机器需在生成的 YAML 里设置本机 python_executable 或 WSL 环境。人形模型文本沿用旧例，鸟类文本为 “An object flaps its wings in place.”。本轮没有尝试借用其他物种的语义向量。
- 旧版基线、预览、生成与校验日志在 logs。模型与结果 SHA、峰值显存、步数和实际时间见每次 run_record.json。检查脚本独立重算各次 FK。数据、模型和可编辑资产保留原位。远端推送与飞书同步未完成。
