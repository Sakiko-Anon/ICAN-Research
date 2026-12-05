# 20261204-sheep-observed-velocity-ablation-5060-r01 · 绵羊观察物理速度单变量消融（Z vs E）

> 状态：`运行完成` | 模块：`UniMate`

## 1. 实验目标

在固定五稀疏观察帧 `[0,19,28,39,59]`、相同初始噪声、mask 与两端点根 XZ 净位移约束的前提下，单变量对比“观察帧物理速度全置零（`Z`）”与“仅由五帧位置经 PCHIP 估计 19/28/39 帧局部速度（`E`）”，检验观察速度条件能否消除第 28 帧孤立钉帧并改善跳跃。

## 2. 实验状态

- 技术链路：`运行完成`（单变量不变性严格通过：`Z42/Z43` 与上一轮 `D42/D43` 逐位一致，`Z/E` 反事实逐位一致，5 个 GLB 蒙皮重导入与 2 段三栏对比 MP4 完整解码通过 `verification.json`）。
- 动作质量：`Z/E 两个 seed 均不通过`（`E42` 仍呈第 28 帧孤立腾空钉帧；`E43` 改善了中段 20–36 帧腾空与蒙皮变形，但 51–58 帧仍高飞并在末帧瞬降，未解决自然跳跃）。

## 3. 执行环境

- 主机 / GPU：WSL Ubuntu-22.04，NVIDIA GeForce RTX 5060 Laptop GPU
- 环境栈：Python 3.10.22、PyTorch 2.8.0+cu128、Blender 4.0.2（见 [`logs/runtime.json`](logs/runtime.json)）
- 共享权重：`checkpoint_step_150000.pt`（SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`，见 [`logs/checkpoint.sha256`](logs/checkpoint.sha256)）

## 4. 实验流程

1. 核对 `motion_utils.py` RIFKE 速度通道约定，仅用 `references/sparse_d.npz` 五帧经 PCHIP + 目标帧朝向 SLERP 估计第 19/28/39 帧局部速度（`scripts/prepare_inputs.py`）。
2. 运行配对 `Z42/E42`、`Z43/E43` 与反事实 `Z_cf_42/E_cf_42`（`scripts/run_models.sh`）。
3. 导出 GLB 并在 Blender 空场景求值逐帧蒙皮指标与 480 行速度审计表（`scripts/export_glbs.sh`、`scripts/audit_skins.py`、`scripts/analyze.py`）。
4. 渲染“参考 / Z / E”三栏对比视频与关键帧并执行全量哈希核验（`scripts/render_comparisons.py`、`scripts/verify.py`）。

## 5. 阶段结果

| 片段 | 四蹄腾空区间 | 28→29 根步进 | 末 3 帧落地 | 最差帧 p99 边比 | 质量判定 |
|---|---|---:|---|---:|---|
| Z42（零速对照） | 4–10, 28 | 0.4030 | 是 | 1.477 | 不通过（28 帧钉帧） |
| E42（PCHIP 速度） | 5–9, 28 | 0.3789 | 是 | 1.455 | 不通过（仍为钉帧） |
| Z43（零速对照） | 28, 50–58 | — | 否（末帧骤降 0.854） | 1.704 | 不通过 |
| E43（PCHIP 速度） | 17–18, **20–36**, 51–58 | 降低约 39% | 否（末帧骤降 0.870） | **1.484** | 不通过（中段改善但末段高飞） |

## 6. 最终产物

- 审计与指标：[`observed_velocity_audit.csv`](observed_velocity_audit.csv) · [`per_frame_skin.csv`](per_frame_skin.csv) · [`metrics_internal.json`](metrics_internal.json) · [`visual_review.json`](visual_review.json) · [`verification.json`](verification.json)
- 飞书云盘大文件档案：
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/XMEBfqeWelUHWhdYHAkcBKH0nhD)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261204-sheep-observed-velocity-ablation-5060-r01_binaries_all.zip` | 4.27 MB (4,481,842 B) | `700708962408ceca1674d73ae01b26a403203a8572bb06547aeea79a9b8553f6` | [下载](https://gcntfe9jqoe9.feishu.cn/file/QHkCbT9thobMyExpypvcZRT9n0d) |
| `observed_velocity_seed42.mp4` | 311.1 KB (318,590 B) | `6cbbf6f271620994b334d48670d2c57ece2364ff97c1e01f81fa1328d691121f` | [下载](https://gcntfe9jqoe9.feishu.cn/file/GUhKboUWqobxrDxeI0dcV9gnngg) |
| `observed_velocity_seed43.mp4` | 315.0 KB (322,557 B) | `8dfbba82665300e5ed283c39ce7df95f317fb5fb4b0da6e2dcfa8714fec7770d` | [下载](https://gcntfe9jqoe9.feishu.cn/file/IaXnb9qzuoBA3kx9zLGcVrtPnlg) |

## 7. 预览链接

### Seed 43 三栏对比关键帧（参考 / Z43 / E43，展示中段改善与末段高飞）
![observed_velocity_seed43_keyframes](media/observed_velocity_seed43_keyframes.jpg)

### Seed 42 三栏对比关键帧（参考 / Z42 / E42）
![observed_velocity_seed42_keyframes](media/observed_velocity_seed42_keyframes.jpg)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md) · [预登记判据](PREREGISTERED_CRITERIA.md)
- [复现命令](COMMANDS.md)
- [输入与估计器溯源](reference_provenance.json) · [实验档案清单](manifest.json) · [核验清单](verification.json)
