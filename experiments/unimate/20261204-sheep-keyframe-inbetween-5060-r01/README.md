# 20261204-sheep-keyframe-inbetween-5060-r01 · 绵羊两关键帧 UniMate 插帧实验（jump / bow）

> 状态：`运行完成` | 模块：`UniMate`

## 1. 实验目标

检验 UniMate 在仅给定首末两帧端点（槽 0 与 59）条件下的插帧能力，对比官方原始Euler替换（`raw`，末端根 XZ 不受最后特征槽约束）与 ODE 步内根 XZ 净位移对齐（`aligned`），并设置隐藏中段反事实与同端点线性 SLERP 对照。

## 2. 实验状态

- 技术链路：`运行完成`（`verification.json` 状态 PASS：8 个主运行 + 2 个反事实逐位一致 + 1 个文本对照 + 8 个 GLB 蒙皮重导入 + 2 段三栏 MP4 完整解码通过，`aligned` 首末端点位置/旋转误差 ≤ `2.5e-8`）。
- 动作质量：未通过自然动作标准（`jump` 两端均为相近站姿导致中间跳跃高度歧义，所选 UniMate 结果仍存在快速姿态跳变、穿地与前腿交叉）。

## 3. 执行环境

- 主机 / GPU：WSL Ubuntu-22.04，NVIDIA GeForce RTX 5060 Laptop GPU
- 环境栈：Conda `unimate`、PyTorch 2.8.0+cu128、Blender 4.0.2（60 帧 / 30 fps，CFG 3.0，50 步 Euler）
- 共享权重：`checkpoint_step_150000.pt`（SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`，见 [`logs/checkpoint.sha256`](logs/checkpoint.sha256)）

## 4. 实验流程

1. 构造独立两端点特征（槽 0、59，速度置零）及隐藏中段扰动反事实输入（`scripts/prepare_inputs.py`）。
2. 执行 `jump` 与 `bow` 的 `raw`/`aligned`（seed 42/43）、反事实与无端点文本对照采样（`scripts/run_models.sh`、`scripts/run_keyframe.py`）。
3. 生成同端点关节 SLERP + 根线性平移基线，导出 8 个 GLB 并在 Blender 空场景重导入求值蒙皮（`scripts/export_glbs.sh`、`scripts/audit_skins.py`）。
4. 汇总端点/连续性指标，渲染“参考 / 线性 / UniMate aligned”三栏对比视频并执行全量哈希核验（`scripts/analyze.py`、`scripts/render_comparisons.py`、`scripts/verify.py`）。

## 5. 阶段结果

| 指标项 | 结果摘要 | 证据 |
|---|---|---|
| `aligned` 首末端点误差 | 根位置 L2 max ≤ `2.49e-8`，局部旋转 max ≤ `9.51e-7°`（无事后硬覆盖） | [`metrics.json`](metrics.json) |
| 隐藏中段反事实 | `jump_cf_42`、`bow_cf_42` 与主运行输出最大差为 `0.0`（确认无隐藏帧泄漏） | [`verification.json`](verification.json) |
| 蒙皮重导入与视觉对照 | 8 个 GLB 求值通过；UniMate 中段存在快速姿态跳变与前腿交叉 | [`exports/skin_metrics.json`](exports/skin_metrics.json) · [`per_frame_metrics.csv`](per_frame_metrics.csv) |

## 6. 最终产物

- 指标与审计：[`metrics.json`](metrics.json) · [`per_frame_metrics.csv`](per_frame_metrics.csv) · [`OFFICIAL_AUDIT.md`](OFFICIAL_AUDIT.md) · [`verification.json`](verification.json)
- 飞书云盘大文件档案：
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/GxYVfFo4SlmT7mdwoprcBG6znfb)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261204-sheep-keyframe-inbetween-5060-r01_binaries_all.zip` | 5.19 MB (5,446,848 B) | `0e3f5b2df25d22495d8565a9572becad72129d0a2f40ef37f0d33d7f1443c4ed` | [下载](https://gcntfe9jqoe9.feishu.cn/file/XFHmbKFyeozP5VxZW6zcl0Q9nFg) |
| `bow_reference_linear_unimate.mp4` | 215.6 KB (220,745 B) | `801655d7c3f09c67d62eff6f78080c011d960cd8f627bd3c5c40b9a76e908ff0` | [下载](https://gcntfe9jqoe9.feishu.cn/file/JlmZb4GBBoYkZVx7LBFc4PjXntd) |
| `jump_reference_linear_unimate.mp4` | 268.0 KB (274,407 B) | `c0cc7cb6fe78f5292735452e56e857427ef9e0696d9213c1ccbd345d295a555f` | [下载](https://gcntfe9jqoe9.feishu.cn/file/JB80bFbVLoFEBQxKmJ5cCVFRnQd) |

## 7. 预览链接

### Jump 三栏对比关键帧（参考 / 线性 SLERP / UniMate aligned）
![jump_keyframes](media/jump_reference_linear_unimate_keyframes.jpg)

### Bow 三栏对比关键帧（参考 / 线性 SLERP / UniMate aligned）
![bow_keyframes](media/bow_reference_linear_unimate_keyframes.jpg)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md) · [官方采样审计](OFFICIAL_AUDIT.md)
- [复现命令](COMMANDS.md)
- [输入溯源](reference_provenance.json) · [实验档案清单](manifest.json) · [核验清单](verification.json)
