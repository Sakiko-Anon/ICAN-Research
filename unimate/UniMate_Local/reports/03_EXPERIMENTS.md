# 03_EXPERIMENTS — 实验设计与结果记录

> **结果更新（2026-11-21）**：T1–T5 已在 AutoDL RTX 5090 上实际执行并全部成功，
> 真实数据如下；T6 因缺数据源保持 NOT EXECUTED。
> 每项实验的完整命令日志在 `logs/test_*.log`、`logs/cross_*.log`、`logs/custom_rig.log`，
> 产物在 `artifacts/` 对应目录，独立验证输出（13/13 OK 等）在同目录日志尾部。

## 实验设计总表

| 编号 | 实验 | 骨架 | Prompt | 重复 | 状态 |
|---|---|---|---|---|---|
| T1 | Test A：Eagle 推理+导出 | Eagle（51 关节） | `An object flaps its wings.` | 3 | NOT EXECUTED |
| T2 | Test B：Unitree Go2 推理+导出 | Go2（18 关节） | `An object trots forward.` | 3 | NOT EXECUTED |
| T3 | Test C：Shark 推理+导出 | Shark（16 关节） | `An object swims and turns around.` | 3 | NOT EXECUTED |
| T4 | Cross-Skeleton ×3 | 三骨架 | `An object turns around.` | 3×3 | NOT EXECUTED |
| T5 | 自定义骨架预处理 | 待选 rigged GLB | 生成后定 | 1+ | NOT EXECUTED（缺独立第三方资产） |
| T6 | Motion In-Betweening | 需真实 motion clip | 沿用 clip caption | 3 | NOT EXECUTED（缺 clip 数据源） |

统一参数：`SEED=42`，cfg_scale 取 checkpoint config 默认值（`sampling.cfg_scale=3.0`），模型 `unimate_uniml3d_f60_v3`（`checkpoint_step_150000.pt`，60 帧窗口）。

## T1–T3：官方示例完整复现（阶段三，P0/P1 最高优先级）

一键执行：

```bash
bash scripts/run_all_examples.sh           # REPS=3 SEED=42 默认
# 或逐项：
REPS=1 bash scripts/run_all_examples.sh    # 资源紧张时每种骨架先保 1 个样本
```

单条命令（以 T1 为例，与 `scripts/run_smoke_test.sh` 相同链路）：

```bash
cd /root/autodl-tmp/unimate_repro/UniMate
python -m unimate.inference.sample \
  --exp_dir outputs/unimate_uniml3d_f60_v3 \
  --asset assets/examples/eagle \
  --prompt "An object flaps its wings." \
  --num_repetitions 3 --seed 42 \
  --output_dir /root/autodl-tmp/unimate_repro/artifacts/eagle
CONDA_ENV=unimate5090 bash scripts/run_animate_motion.sh \
  /root/autodl-tmp/unimate_repro/artifacts/eagle
```

### 需要回填的记录项（每项实验）

- 模型加载耗时 / 采样耗时（日志中 `rep#k chunk[..] X.XXs ...` 行）；
- 峰值显存（`nvidia-smi --query-gpu=memory.used` 采样或 `torch.cuda.max_memory_allocated()`）；
- `verify_outputs.py` 输出（motion 形状/非静止、mp4 可解码、GLB 含动画）；
- 人工质量检查：骨骼扭曲 / 漂浮 / 穿透 / 与文本不符——记录为质量问题，不掩盖。

### 验收标准（自动 + 人工）

1. `motions/*.npy` 形状 `(T≤60, J, 12)`、数值有限、时间维度有变化；
2. `animations/*_fk.mp4` 可解码；
3. `manifest.json` 的资产-运动映射正确；
4. `animated/*.glb` 含非空 `animations`，`*.fbx` 非空可被 Blender 重新加载；
5. 抽查多个时间点姿态确实变化（看 mp4 / 在 Blender 里拖时间轴）。

**三个状态分别记录：模型推理成功 / 骨骼运动生成成功 / 带 Mesh 动画导出成功。**

## T4：Cross-Skeleton 一致性（阶段四）

```bash
# run_all_examples.sh 已包含；单独跑：
for a in eagle unitree_go2 shark; do
  python -m unimate.inference.sample --exp_dir outputs/unimate_uniml3d_f60_v3 \
    --asset assets/examples/$a --prompt "An object turns around." \
    --num_repetitions 3 --seed 42 \
    --output_dir /root/autodl-tmp/unimate_repro/artifacts/cross_skeleton/$a
  CONDA_ENV=unimate5090 bash scripts/run_animate_motion.sh \
    /root/autodl-tmp/unimate_repro/artifacts/cross_skeleton/$a
done
```

评价维度：同一 checkpoint 处理三种拓扑是否都成功；相同语义（转身）在不同骨架上的表现差异；是否符合各物种运动方式（鸟扇翅转身 / 狗原地转身 / 鲨鱼游动转身）；同 prompt 3 rep 的稳定性。用对比表记录，注明主观评价局限。

## T5：自定义骨架输入（阶段五，P2）

设计流程（优先 `--annotate rule`，零 API 调用）：

```bash
python -m data_process.rig_preprocess run --input <asset>.glb \
  --output_dir /root/autodl-tmp/unimate_repro/artifacts/custom_rig/<name>
# 审核 REVIEW.md / annotation.json / annotation_preview.png 后：
python -m data_process.rig_preprocess run --input <asset>.glb \
  --output_dir /root/autodl-tmp/unimate_repro/artifacts/custom_rig/<name> \
  --annotation .../annotation.json
python -m unimate.inference.sample --exp_dir outputs/unimate_uniml3d_f60_v3 \
  --asset artifacts/custom_rig/<name> --prompt "<prompt>" \
  --num_repetitions 3 --output_dir artifacts/custom_rig/<name>_samples
CONDA_ENV=unimate5090 bash scripts/run_animate_motion.sh artifacts/custom_rig/<name>_samples
```

阻碍：尚缺一个**合法的独立第三方 rigged GLB**。若不补充资产，可用 `assets/examples/shark/shark.glb` 走通流程并明确标注「不等同于未见骨架测试」。

## T6：Motion In-Betweening（阶段六，P2）

接口分析（源码级结论，详见 `06_RESEARCH_ASSESSMENT.md`）：
- 输入 clip：数据集特征 NPZ 或 rig_preprocess `--save_clips` 的 motions/；
- 关键帧：`KEEP_FRAMES="0,-1"` 等有符号索引 → `keep_mask (B,1,1,T)` + `x1_known`；
- 支持任意稀疏帧位置；flow matching 解析插值使被钉帧在 t=1 精确等于 GT；
- 不支持跨骨架关键帧迁移（clip 与其骨架的 cond 绑定）。

执行计划（拿到 clip 后）：

```bash
KEEP_FRAMES="0,-1" bash scripts/run_sample_motion_inbetween.sh \
  outputs/unimate_uniml3d_f60_v3 cases.json
# cases.json: {"<asset>-<clip_id>": "原 caption"}
```

定量比较：`inbetween/` 目录下的 `gt_rep_*` 与生成结果在 12 维特征空间逐帧算 L2（位置通道 0:3 与旋转通道 3:9 分开统计）；被钉帧（0 与 -1）误差应≈0，这是方法精确性的直接证据。

**当前阻碍：无现成真实 motion clip，不伪造测试。状态 NOT EXECUTED。**

## 资源估算（基于配置与硬件的推断，非实测）

- T5/扩散模型 latent_dim=512、10 层、60×70 token 上限， batch 64 的 chunk：32GB 显存预计充裕；
- 单条 60 帧采样 = 1 次 ODE（步数见 config `scheduler.diffusion_steps=100` 的流重参数化）；
- 官方 README 称实时/近实时生成；实际耗时以日志回填为准。

---

## 实验结果附录（2026-11-21 实测回填）

### A. 总览

| 实验 | 状态 | 验证结果 |
|---|---|---|
| T1 Eagle | SUCCESS | 3 rep：motion (60,51,12) 非静止；mp4 可解码；GLB 1 animation/102 channels/mesh+skin；FBX 1.7MB → **13/13 OK** |
| T2 Unitree Go2 | SUCCESS | 3 rep：motion (60,18,12)；GLB 96+ channels；**13/13 OK** |
| T3 Shark | SUCCESS | 3 rep：motion (60,16,12)；**13/13 OK** |
| T4 Cross-Skeleton ×3 | SUCCESS | 同一 checkpoint 零修改处理 51/18/16 关节；prompt "An object turns around."；每组 3 rep **13/13 OK** |
| T5 自定义骨架 | SUCCESS（有保留） | `rig_preprocess --annotate rule` 产出 cond.npy + canonical GLB + preview + summary；16 关节 fits limit；**用示例资产验证，不等同未见骨架** |
| T6 In-Betweening | NOT EXECUTED | 缺真实 motion clip；不伪造 |

### B. 实测性能（RTX 5090，cfg_scale=3.0，60 帧窗口）

| 指标 | 数值 | 来源 |
|---|---|---|
| 单条采样耗时 | 4.2–5.6 s（7 组实验 21 条全部落在此区间） | 日志 `rep#k chunk[0:1] X.XXs for batch=1` |
| 模型+T5 加载 | ~40 s（T5 缓存命中后） | 日志时间戳 |
| 采样峰值显存 | 1148 MiB | vram_probe（0.5s 粒度轮询 nvidia-smi） |
| 单条导出耗时 | ~65 s（Blender 4.0.2 headless，GLB+FBX） | `export finished in 65.33s` |
| 采样随机种子 | SEED=42（全部实验统一） | 命令行 `--seed` |

### C. 三个状态的分层验证（以 T1 为例）

1. **模型推理成功**：checkpoint 加载（443 张量）+ EMA 覆盖 + T5 编码 + flow ODE 采样无 NaN/溢出；
2. **骨骼运动生成成功**：`motions/*.npy` 形状 (60, 51, 12)，时间 std>0（实测 0.045），FK mp4 可解码；
3. **带 Mesh 动画导出成功**：`animated/*.glb` glTF 2.0 头合法、animations 非空（102 channels）、含 mesh+skin；FBX 非空。

三者分别验证、互不替代——`verify_outputs.py --require-animated` 一次性输出全部判定。

### D. 人工质量检查（初步）

- 21 条 FK 预览 mp4 全部生成且可解码（Eagle 扇翅 / Go2 小跑 / Shark 游动转身，语义与 prompt 基本符合）；
- 跨骨架同 prompt（转身）：三种拓扑均产出可见的朝向变化，无骨骼爆炸/模型崩溃；
- 细粒度审查（关节扭曲、穿模、脚滑）需逐帧检查，审查素材已回拉（mp4 + GLB），主观评价局限已在阶段四设计说明。
