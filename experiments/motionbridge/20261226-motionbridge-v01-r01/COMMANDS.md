# 可复现执行命令（`20261226-motionbridge-v01-r01`）

以下命令均可在仓库根目录（`d:\Projects\SSH\ican`）直接执行，无需调用 Agent 或修改任何硬编码绝对路径。

## 1. CPU 单元测试与三视频确定性回归（20/20）

```powershell
python -m pytest tests/motionbridge -v
```

## 2. 一键式配置驱动 CLI 全链路（`standing-lifting_arm` win60, `S=32..91`）

```powershell
$exp = "experiments/motionbridge/20261226-motionbridge-v01-r01"

# 检查配置、输入覆盖率、目标骨架拓扑与三后端能力声明
python -m motionbridge.cli inspect --config configs/motionbridge/example_run.yaml

# 生成同一份标准化 observation / condition / initial_pose
python -m motionbridge.cli prepare --config configs/motionbridge/example_run.yaml --out "$exp/runs/prepare"

# 纯 CPU 干跑审计（无 GPU 环境亦可运行）
python -m motionbridge.cli generate --condition "$exp/runs/prepare/condition" --backend unimate --config configs/motionbridge/example_run.yaml --dry-run --out "$exp/intermediate/dry_unimate"
python -m motionbridge.cli generate --condition "$exp/runs/prepare/condition" --backend topx    --config configs/motionbridge/example_run.yaml --dry-run --out "$exp/intermediate/dry_topx"

# 三种后端消费同一份 condition + initial_pose
python -m motionbridge.cli generate --condition "$exp/runs/prepare/condition" --backend deterministic --config configs/motionbridge/example_run.yaml --out "$exp/runs/deterministic"
python -m motionbridge.cli generate --condition "$exp/runs/prepare/condition" --backend unimate       --config configs/motionbridge/example_run.yaml --out "$exp/runs/unimate"
python -m motionbridge.cli generate --condition "$exp/runs/prepare/condition" --backend topx          --config configs/motionbridge/example_run.yaml --out "$exp/runs/topx"

# 校验三后端输出
python -m motionbridge.cli verify --run "$exp/runs/deterministic"
python -m motionbridge.cli verify --run "$exp/runs/unimate"
python -m motionbridge.cli verify --run "$exp/runs/topx"
```

## 3. Blender 动画导出、回读审计与预览渲染

```powershell
$exp = "experiments/motionbridge/20261226-motionbridge-v01-r01"
foreach ($b in @("deterministic","unimate","topx")) {
  python -m motionbridge.cli export --run "$exp/runs/$b" --config configs/motionbridge/example_run.yaml --out "$exp/runs/$b/blender" --render-preview
}
```

## 4. 汇总回归指标、冒烟对照表与 3×4 预览总览图

```powershell
python experiments/motionbridge/20261226-motionbridge-v01-r01/scripts/collect_acceptance_metrics.py
```

## 5. 刷新清单校验与飞书同步预览

```powershell
python tools/archive_manifest.py experiments/motionbridge/20261226-motionbridge-v01-r01 --write --check
python tools/feishu_sync.py --dry-run --only 20261226-motionbridge-v01-r01
```
