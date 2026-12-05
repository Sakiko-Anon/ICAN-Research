# Motion Expansion 冻结配置（运行前）

日期：2026-12-04。实验目录：`D:\Projects\SSH\ican\experiments\unimate\20261204-motion-expansion-5060-r01`（WSL：`/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01`）。除该目录外不写入实验产物，不修改 UniMate、旧实验、原始资产、项目索引、依赖或凭据。

## 固定计算与采样参数

- 环境：既有 `Ubuntu-22.04` WSL；本机 `NVIDIA GeForce RTX 5060 Laptop GPU`；`/home/felix/miniconda3/envs/unimate/bin/python`；Blender 4.0.2（`/home/felix/bin/blender`）。
- 仓库：`/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate`，只读使用。
- 模型目录：`outputs/unimate_uniml3d_f60_v3`。
- 权重：显式 `outputs/unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt`，SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`。
- 算法：官方 `python -m unimate.inference.sample --motion_expand`；首段自由生成，后续段仅将前 O 帧钉到上一段尾部；没有 keyframe insertion、没有旧生成动作、没有 ground-truth motion 输入。
- 段长 60；基准 O=10；每段新增 50 帧；总帧数 `60+50*(N-1)`。
- CFG=3.0；主实验 seed=42；每 case repetition=1；batch_size=1；`--only_save_motion`，采样器不以其骨架渲染代替实际蒙皮视频。
- 导出：官方 manifest 驱动 `scripts/run_animate_motion.sh`，FK，GLB+FBX，30 fps；实际蒙皮 MP4 来自 GLB 在 Blender 空场景重导入后逐帧求值的网格顶点，不做动作平滑、重定时、替换或修饰。
- 文本编码器：`google/flan-t5-base`，只读 `/home/felix/hf-cache` 既有缓存；`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，禁止下载。
- 采样、导出、审计和分析的临时文件、Python/Matplotlib/Blender 用户缓存均重定向到本实验 `logs/`；`PYTHONDONTWRITEBYTECODE=1`。

## 固定资产

- Go2：`/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate/assets/examples/unitree_go2`，`cond.npy` SHA256 `46f56a7c5c73119327bc53d16b987307a22a839ad5e96f6a405e5ad0d5b9b4e4`，`unitree_go2.glb` SHA256 `c2247dd7ab047fc052fbef83cf3fb12a681112ce008bb3a7e18ed1582cd5f49d`，18 joints，stats `general`。
- 修复 Sheep：`/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/inputs/SheepChain`，`cond.npy` SHA256 `90602f9dc7cfe7e025c5bfd9070f468d31ca926bcf14f9afa4704877ed06d759`，`Sheep.glb` SHA256 `86fb8219363f918f09e50ea387189f4a80d5a382b04a86e41b67f1907b89ec2c`，24 joints，stats `general`。只读取这里的静态资产，不读取其旧动作作为输入。

## Prompt list 与预期长度

| Case | 资产 | JSON | 顺序（每元素一段） | 段数 | O=10 帧数 / 秒 |
|---|---|---|---|---:|---:|
| A | Go2 | `cases/A.json` | `An object trots forward.` ×3 | 3 | 160 / 5.333 |
| B | Sheep | `cases/B.json` | `An object walks forward.` ×3 | 3 | 160 / 5.333 |
| C | Sheep | `cases/C.json` | `An object walks forward.`; `An object turns to the left in place.`; `An object walks forward.`; `An object stands still.` | 4 | 210 / 7.000 |
| D（条件） | Sheep | `cases/D.json` | `An object walks forward.` ×6 | 6 | 310 / 10.333 |

精确 JSON 内容即为 prompt list 唯一来源，采样前已写入。A 必须先运行并核验实际链长、GLB/FBX 导出与 Blender 重导入，之后才运行 B/C。

##  seam 与分析约定

- O=10 的实际 concat 起点为 0,60,110,160,210,260；接缝“第一新追加帧”是 60,110,160,210,260（按 case 截断），0-based。窗口统一为 `[s-5,s+5]`，并单列从 `s-1` 到 `s` 的跨接缝一步。
- 后续段只追加 `seg[overlap:]`，因此第一新追加帧对应新段局部第 10 帧（O=20 时局部第 20 帧）；不能用想象的重复帧索引替代实际索引。
- NPY 解码使用官方 FK。记录根 XYZ、积分水平速度、根朝向 yaw（`atan2(x,z)`，从 +Z 朝 +X 为左转正角）、逐关节速度、足部近地速度；接缝值与同段内部 nominal（避开边界/重叠）并列。
- 重导入记录 action frame_range、帧数、scene fps、网格/骨架/蒙皮修改器/关键帧、有限性、根与顶点相邻帧位移、地面穿透、边长比。GLB 和 FBX 都重导入；GLB 的逐帧求值网格用于 MP4。
- 近地滑移以重导入蒙皮足部骨骼权重顶点为准，接触阈值与统计会随结果明确记录；轻微穿地只记录，不单独否决。重置、瞬时位移、累积漂移、显著蒙皮/地面缺陷独立判断。
- C 分三项独立判断：转向段是否向左改变 heading；后续 walking 是否沿新 heading 前进；末段是否静止。接缝连续性不能替代动作语义判断。
- 技术导出成功不等于质量通过。最终质量结论必须同时参考逐帧数值与实际蒙皮视频/接缝关键帧。

## 条件后续（不自动执行）

- D 只有在 A/B/C 短链技术链路可靠且没有实质动作或接缝缺陷时才运行；否则在报告中记录 deferred 及具体原因。
- 若问题仅局限于接缝而全局指令遵循良好，只允许增加一个同 seed 的针对性 paired O=20 case；其总长和接缝位置改变，比较时按各 seam 对齐邻域并明确时长差，不按绝对帧号硬比。
- 若可行，只重跑一个代表 case seed43 检查稳健性，不重跑全部 seed。
- 若官方代码出现真实 runtime/export defect，只允许在本实验目录增加包装/诊断/修复脚本，保留失败日志；不得修改上游，也不得用美化后处理冒充原始官方结果。

## 预期产物布局

- `cases/*.json`：冻结 prompt lists。
- `outputs/<tag>/motion_expand/`：原始 NPY、manifest、captions、motion_expand 参数。
- `exports/<tag>/`：官方实际 GLB、FBX。
- `roundtrip/<tag>/`：GLB/FBX Blender 重导入摘要、逐帧蒙皮数据与 GLB 求值几何 NPZ。
- `analysis/<tag>/`：NPY/接缝/段级 JSON 和逐帧 CSV。
- `media/<tag>.mp4`、`media/<tag>_keyframes.jpg`：实际重导入蒙皮视频和接缝/分段关键帧。
- `logs/`：环境、采样 CLI/runtime、导出、Blender、分析和验证日志。
- `verification.json`、`visual_review.json`、`REPORT_zh.md`：最终验证、人工视觉复核与中文结论。
