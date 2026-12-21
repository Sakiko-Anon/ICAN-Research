# 复现命令：`20261220-unimate-condition-validation-r01`

所有命令在 Windows PowerShell 中通过 WSL2 `Ubuntu-22.04` 执行，使用现有 `unimate` Conda 环境与 Blender 4.0.2。
注意：运行 UniMate 推理前务必导出 `HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1`，避免离线环境下加载 `google/flan-t5-base` 挂起。

## 1. 阶段一：源码审计校验
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/audit_source.py"
```

## 2. 阶段二与阶段三（U0）：构造数字标准答案并执行编码/解码回环
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/build_synthetic_and_u0.py"
```

## 3. 阶段三（U1 & U2）：全锁定与官方接口对照
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1; /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/run_u1_u2.py"
```

## 4. 阶段四：A0–A5 运动约束消融（先冒烟，再全量）
### 4.1 冒烟测试（S02/S03/S04 + 官方逐比特一致性校验）
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1; /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/run_ablations.py --clips S02_standing_idle S03_left_arm_raise S04_left_elbow_bend --verify_official --save_raw --out_json metrics/ablations_smoke.json"
```

### 4.2 剩余 11 段合并执行（也可不带 `--clips` 一次跑完 14 段）
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "cp /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/metrics/ablations_smoke.json /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/metrics/ablations_all.json && export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 && /home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/run_ablations.py --clips S01_tpose_idle S05_left_arm_elbow_compound S06_right_leg_knee S07_tpose_dual_arms_opposite S08_root_translate_yaw standing-idle standing-lifting_arm standing-bending_elbow standing-arm-elbow standing-leg-knee tpose-arms --save_raw --out_json metrics/ablations_all.json"
```

## 5. 阶段五：M5/M6/M7 公平对比汇总
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/eval_baselines_and_compare.py"
```

## 6. 阶段六：图表、同步对比视频与 Blender 导出
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/make_plots.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/render_validation_videos.py"
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/blender-4.0.2-linux-x64/blender --background --python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/export_and_render.py -- /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/configs/blender_export_jobs.json"
```

## 7. 资产清单
```powershell
wsl -d Ubuntu-22.04 -- bash -lc "/home/felix/miniconda3/envs/unimate/bin/python /mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/scripts/build_manifest.py"
```
