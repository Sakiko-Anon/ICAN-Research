# COMMANDS — 20261209-video01-arm-split-5090-r01（冒烟）

时区：Asia/Shanghai (CST, UTC+8)

## 0. 环境

```bash
source /home/felix/miniconda3/etc/profile.d/conda.sh
conda activate s1bbox
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXP=/mnt/d/Projects/SSH/ican/experiments/dancingbox/20261209-video01-arm-split-5090-r01
DB=/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step1_bbox
```

## 1. 已执行：输入与 Pi3

```bash
bash $EXP/scripts/01_setup_inputs.sh
bash $EXP/scripts/02_extract_pi3.sh
```

## 2. 首帧预览（迭代 clicks_B）

```bash
cd $DB
PYTHONPATH=$DB:$DB/sam2:$PYTHONPATH python $EXP/scripts/preview_first_frame.py \
  --work-dir $EXP/intermediate/work_B \
  --out-dir $EXP/outputs/overlays/first_frame \
  --sam2-root $DB/sam2 \
  --tag B_v01
```

## 3. SAM2 68 样本冒烟

```bash
bash $EXP/scripts/run_sam2_smoke.sh A
bash $EXP/scripts/run_sam2_smoke.sh B
python $EXP/scripts/make_key_overlays.py --work-dir $EXP/intermediate/work_A --out-dir $EXP/outputs/overlays/A --group A
python $EXP/scripts/make_key_overlays.py --work-dir $EXP/intermediate/work_B --out-dir $EXP/outputs/overlays/B --group B
python $EXP/scripts/verify_mask_consistency.py --work-dir $EXP/intermediate/work_A --out-json $EXP/logs/mask_consistency_A.json
python $EXP/scripts/verify_mask_consistency.py --work-dir $EXP/intermediate/work_B --out-json $EXP/logs/mask_consistency_B.json
```

## 4. 编码 Agent

- Codex 主实现：`codex exec -s danger-full-access "..."`（需要 GPU / 非沙箱设备访问时）
- agy 交叉核验：`/mnt/c/Users/felix/AppData/Local/agy/bin/agy.exe -p "..." --mode=auto`（只读须写明并做前后快照）
- 禁止：`--dangerously-skip-permissions`、`--dangerously-bypass-approvals-and-sandbox`、`--yolo`、Codex/Kimi `--auto`

## 5. 本次执行记录

- A 使用原整臂点击，B 使用首帧候选分段点击。两组共用同一套已提取的 Pi3 数据。
- 本地 RTX 5060 Laptop GPU 8151 MiB，固定 `CUDA_VISIBLE_DEVICES=0`，设置 `PYTHONDONTWRITEBYTECODE=1`。完整设备快照见 `logs/nvidia-smi_before.txt`。
- SAM2 配置为 `configs/sam2.1/sam2.1_hiera_l.yaml`，显式导出 `SAM2_CHECKPOINT=$DB/sam2/checkpoints/sam2.1_hiera_large.pt`。权重与实际源文件哈希、代码 SHA、环境版本见 `logs/smoke_environment.txt`。
- 点击推理未设置 seed。上游叠图颜色与计算代码沿用原实现。时间轴以 `inputs/mocap_frame_mapping.csv` 为准，源帧每两帧采一帧，mocap 为 15 Hz。
- 本次未重复执行第 1 节。第 2 节用 `conda s1bbox`、`PYTHONUNBUFFERED=1` 运行，stdout/stderr 写入 `logs/B_v01.log`。仅执行 B_v01，EXIT=0，PyTorch 张量分配峰值 2119.9 MiB。
- 第 3 节的传播逐组串行，脚本设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，显存为 `nvidia-smi` 每秒采样的整卡用量峰值。

补充核对所有 68 帧的编号、对象、PNG/PLY、点云与置信度。脚本在实验目录内，读取上游输出。

```bash
python scripts/check_smoke_outputs.py --work-dir intermediate/work_A --out-json logs/output_integrity_A.json
python scripts/check_smoke_outputs.py --work-dir intermediate/work_B --out-json logs/output_integrity_B.json
```

A 首次附加核对因点图保留两个单例维度而退出 1。修正实验核对脚本索引后复跑，EXIT=0，SAM2 产物未重跑。

| 实际运行 | 退出码 | 帧数 | 显存峰值 |
| --- | --- | --- | --- |
| `bash scripts/run_sam2_smoke.sh A` | 0 | 68 | 5136 MiB 整卡 |
| `bash scripts/run_sam2_smoke.sh B` | 0 | 68 | 5212 MiB 整卡 |
| `make_key_overlays.py`，A/B | 0 / 0 | 5 / 5 | CPU |
| `verify_mask_consistency.py`，A/B | 0 / 0 | 5 / 5 | CPU |
| `check_smoke_outputs.py`，A/B 最终 | 0 / 0 | 68 / 68 | CPU |

```bash
nvidia-smi > logs/nvidia-smi_before.txt  # 开跑前
nvidia-smi > logs/nvidia-smi_after.txt   # 两组及核对结束后
sha256sum ../../../dancingbox/results_5090/camera_tests/video_01/input/clicks.json | tee logs/clicks_sha_after.txt
cmp logs/clicks_sha_before.txt logs/clicks_sha_after.txt
```

结束哈希及 `cmp` 均 EXIT=0。
