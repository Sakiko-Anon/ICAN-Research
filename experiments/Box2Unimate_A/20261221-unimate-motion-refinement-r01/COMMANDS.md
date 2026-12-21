# 复现命令：`20261221-unimate-motion-refinement-r01`

所有命令在 PowerShell 中通过 WSL2 `Ubuntu-22.04` 执行。UniMate 推理前务必导出 `HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1`。

## 1. 生成 12 段独立于 UniMate 的自然动作 `D3`（`s2motion`）
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1; /home/felix/miniconda3/envs/s2motion/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/generate_d3_natural_motions.py"
```

## 2. 接口与零数据泄露单元测试（7/7 PASS）
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/test_interfaces.py"
```

## 3. 阶段 A：CPU 基准（26 段 × `K1–K5` / `G1–G4`）与 GPU `exp1` / `exp2`
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/run_phase_a_cpu_baselines.py"
wsl -d Ubuntu-22.04 -- bash -lc "export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1; /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/run_gpu_experiments.py --phase exp1 --seeds 42 43 --out_json metrics/exp1_gpu_unimate.json"
wsl -d Ubuntu-22.04 -- bash -lc "export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1; /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/run_gpu_experiments.py --phase exp2_body --seeds 42 43 --out_json metrics/exp2_body_gpu.json"
wsl -d Ubuntu-22.04 -- bash -lc "export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1; /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/run_gpu_experiments.py --phase exp2_limb --seeds 42 43 --out_json metrics/exp2_limb_gpu.json"
```

## 4. 阶段 B 与 C：开发集消融（`exp3_dev`）与留出测试集（`exp3_test`，4 种子）
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1; /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/run_gpu_experiments.py --phase exp3_dev --seeds 42 43 --out_json metrics/exp3_dev.json"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/summarize_dev.py"
wsl -d Ubuntu-22.04 -- bash -lc "export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1; /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/run_gpu_experiments.py --phase exp3_test --frozen_t_start 0.75 --frozen_init pchip --seeds 42 43 44 45 --out_json metrics/exp3_test.json"
```

## 5. 汇总、图表、视频、Blender 导出与清单
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/analyze_and_plot.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/summarize_test.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/make_blender_jobs.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/s1bbox/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/render_refinement_videos.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/blender-4.0.2-linux-x64/blender --background --python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/export_blender_r01.py -- /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/configs/blender_export_jobs.json"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261221-unimate-motion-refinement-r01/scripts/build_manifest.py"
```
