# 复现命令 (`COMMANDS.md`)

- **实验编号**：`20261222-topx-position-rotation-control-r01`
- **基线 Git SHA**：`8803e32`
- **硬件 / OS**：RTX 5060 Laptop 8 GB / WSL2 Ubuntu 22.04

## 一键全流程复现

```bash
bash /mnt/d/Projects/SSH/ican/experiments/Box2TopX/20261222-topx-position-rotation-control-r01/scripts/run_all.sh
```

## 分步命令

```bash
ROOT=/mnt/d/Projects/SSH/ican
EXP=$ROOT/experiments/Box2TopX/20261222-topx-position-rotation-control-r01
source /home/felix/miniconda3/etc/profile.d/conda.sh

# 1. 编码缺失的 9 条 Llama-3 文本向量 (N01-N06, S08-S10)
conda activate llm2vec
python $ROOT/experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/scripts/encode_llm2vec.py \
  --backbone llama3 --mode nf4_gpu \
  --merged_dir /home/felix/hf-cache/llama3_llm2vec/merged_llm2vec_llama3 \
  --job $EXP/embeddings/encode_missing_captions_job.json \
  --out_dir $EXP/embeddings

# 2. 构建 S01-S10（含新增轴向扭转 S09/S10）、N01-N12、DancingBox 实拍输入并执行零泄露单元测试
conda activate topx
python $EXP/scripts/build_datasets_and_tests.py

# 3. Stage 3/4 TopX 位置/旋转解耦消融（synthetic / dev / held-out test）
python $EXP/scripts/run_stage3_4.py --split synthetic
python $EXP/scripts/run_stage3_4.py --split dev
python $EXP/scripts/run_stage3_4.py --split test

# 4. Stage 5 DancingBox Simple_Test 6 段实拍链路
python $EXP/scripts/run_stage5_dancingbox.py

# 5. Stage 4 UniMate U1 跨模型基线（需离线 HF 变量；C5 如实标记 UNSUPPORTED）
export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
conda activate unimate
python $EXP/scripts/run_stage4_unimate.py

# 6. 汇总指标并绘图
python $EXP/scripts/analyze_and_plot.py

# 7. 渲染同步对比视频、关键帧对比图、可编辑 Blender 资产
conda activate s1bbox
python $EXP/scripts/render_videos_and_sheets.py
python $EXP/scripts/export_blender_anims.py

# 8. 生成产物清单
conda activate topx
python $EXP/scripts/build_manifest.py
```

## 冻结超参

- TopX 采样：`steps=50`, `cfg_text=2.0`, `t_start=0.75`（`T4`），`seeds=[42, 43]`。
- `C6` 观测退化：`noise_sigma=0.03 BU`, `missing_prob=0.20`, 固定噪声种子 `42`（确保所有方法接收完全一致的带噪缺失观测）。
- `R5` 后处理：`blend_k=3`, `smooth_win=5`（单独记录，不并入原生 TopX 统计）。
- `posthoc_fk_proj`：2-bone CCD `n_iters=6`（单独记录，不并入原生 TopX 统计）。
