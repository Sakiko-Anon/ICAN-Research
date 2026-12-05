# 20261204-farm-rig-5060-r01 运行命令与复现步骤

在新建输出目录（勿原地覆盖 `$RUN/kimi-followup`）中于 WSL Ubuntu-22.04 执行收尾蒙皮重导入核验与三栏渲染：

```bash
RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-farm-rig-5060-r01
OUT=/tmp/farm_rig_replay_check
mkdir -p "$OUT/scripts" "$OUT/logs"
cp "$RUN/kimi-followup/scripts/"*.py "$OUT/scripts/"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate unimate
export PYTHONDONTWRITEBYTECODE=1

blender -b --factory-startup --python-exit-code 1 --python "$OUT/scripts/audit_skins.py" > "$OUT/logs/audit_skins.log" 2>&1
blender -b --factory-startup --python-exit-code 1 --python "$OUT/scripts/audit_factorial.py" > "$OUT/logs/audit_factorial.log" 2>&1
python "$OUT/scripts/render_comparisons.py" > "$OUT/logs/render.log" 2>&1
python "$OUT/scripts/analyze_matrix.py" > "$OUT/logs/matrix.log" 2>&1
python "$OUT/scripts/verify_artifacts.py" > "$OUT/logs/verify.log" 2>&1
```

前期拓扑修复、采样与根轨迹阶段脚本保留在 `scripts/`（`build_chain.py`、`sample.sh`、`roottrack.sh`、`chaintrack.sh`、`finish_poses.sh`）。
