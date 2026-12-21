# 复现命令清单 (`COMMANDS.md`)

以下全部命令在工作区 `D:\Projects\SSH\ican`（WSL2 `/mnt/d/Projects/SSH/ican`）执行。

## 1. 环境与权重准备

```bash
# 克隆 TopX 官方仓库（commit 44d00199a7174747520786a0f418cb5a20d4aef5）
git clone https://github.com/CHDTevior/TopX-OOD-Code.git topx/TopX-OOD-Code

# 创建独立 Python 3.10 环境（未修改 unimate / s1bbox / s2motion）
conda create -y -n topx python=3.10.22
python topx/scripts/bootstrap_topx_env.py   # 或在高速网络下 pip install -r topx/TopX-OOD-Code/requirements.txt

# 下载官方权重 topx.pt（293,162,895 bytes, SHA256 f6d8e086235d1f99069cce47a2a7e5d59141a9442b7b5b2880937716b0ee405a）
curl -L --fail --retry 3 -C - -o topx/models/topx.pt https://huggingface.co/Tevior/TopX-OOD/resolve/main/topx.pt
ln -sfn /mnt/d/Projects/SSH/ican/topx/models /mnt/d/Projects/SSH/ican/topx/TopX-OOD-Code/weights

# 构建 X-Bot 52 骨架与 52/52 官方预计算 LLM2Vec 语义缓存
/home/felix/miniconda3/envs/topx/bin/python topx/scripts/build_xbot52_cache.py
```

## 2. 阶段 1：官方 Demo 复现（12 条全量）

```bash
/home/felix/miniconda3/envs/topx/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/run_stage1_demos.py
# 一键复跑脚本：bash topx/scripts/run_demos.sh
```

## 3. 阶段 3：X-Bot 52 编解码回环、零泄露测试、全条件锁定与 `T1` 原生生成

```bash
/home/felix/miniconda3/envs/topx/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/verify_env_and_xbot.py
/home/felix/miniconda3/envs/topx/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/verify_stage3_roundtrip.py
/home/felix/miniconda3/envs/topx/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/run_stage3_full_lock.py
```

## 4. 阶段 4：60 帧对比（冒烟 → 开发集冻结 `t_start` → 留出测试集 → D2 真实视频 & 单肢缺失）

```bash
PY=/home/felix/miniconda3/envs/topx/bin/python
S=experiments/Box2TopX/20261221-box2topx-r01/scripts

$PY $S/run_stage4_60f.py --phase smoke
$PY $S/run_stage4_60f.py --phase dev
$PY $S/select_frozen_t_start.py
$PY $S/run_stage4_60f.py --phase test --t_start 0.75
$PY $S/run_stage4_60f.py --phase d2 --t_start 0.75
$PY $S/run_stage4_60f.py --phase limb --t_start 0.75
```

## 5. 阶段 5：120 / 180 / 240 帧与全长 `Simple_Test` 单窗口对比

```bash
/home/felix/miniconda3/envs/topx/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/run_stage5_longseq.py --t_start 0.75
```

## 6. 指标汇总、图表、同步对比视频、Blender 导出与产物清单

```bash
/home/felix/miniconda3/envs/unimate/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/analyze_and_plot.py
/home/felix/miniconda3/envs/topx/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/diag_rot_err.py
/home/felix/miniconda3/envs/s1bbox/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/render_box2topx_videos.py
/home/felix/miniconda3/envs/topx/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/make_blender_jobs.py
/home/felix/bin/blender --background --python experiments/Box2TopX/20261221-box2topx-r01/scripts/export_blender_topx.py -- \
  experiments/Box2TopX/20261221-box2topx-r01/scripts/blender_jobs.json \
  experiments/Box2TopX/20261221-box2topx-r01/metrics/blender_export_audit.json
/home/felix/miniconda3/envs/topx/bin/python experiments/Box2TopX/20261221-box2topx-r01/scripts/build_manifest.py
```
