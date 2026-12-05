# 20261204-sheep-natural-jump-5060-r01 · 绵羊自然跳跃稀疏关键帧验证（2 / 3 / 5 帧对照）

> 状态：`运行完成` | 模块：`UniMate`

## 1. 实验目标

在固定两端点根 XZ 净位移且观察帧速度置零的条件下，对比两帧 `A [0,59]`、加入第 28 帧最高点姿态的三帧 `B [0,28,59]`、加入起跳/触地锚点的五帧 `D [0,19,28,39,59]` 模型采样以及同锚点确定性分段 SLERP 基线（`C`/`D smooth`），检验稀疏关键帧能否使 UniMate 生成自然单次跳跃。

## 2. 实验状态

- 技术链路：`运行完成`（9 次模型采样含 3 个逐位一致反事实、11 个 GLB 重导入求值共 660 行蒙皮记录、6 段对比 MP4 完整解码通过 `verification.json`）。
- 动作质量：UniMate 模型样本自然跳跃通过 `0/6`（B42/D42 虽将第 28 帧钉在根峰，但呈孤立钉帧缺乏连续腾空弧线；seed 43 出现末段高起后突降）。本轮视觉最自然的是非模型的确定性基线 **`d_smooth`（五稀疏姿态分段 SLERP + smoothstep 根平移，主腾空 20–37 帧）**，不能作为 UniMate 生成能力通过的证明。

## 3. 执行环境

- 主机 / GPU：WSL Ubuntu-22.04，NVIDIA GeForce RTX 5060 Laptop GPU
- 环境栈：Python 3.10.22、PyTorch 2.8.0+cu128、Blender 4.0.2（60 帧 / 30 fps，CFG 3.0，50 步 Euler）
- 共享权重：`checkpoint_step_150000.pt`（SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`，见 [`logs/checkpoint.sha256`](logs/checkpoint.sha256)）

## 4. 实验流程

1. 预登记四蹄腾空、根峰区间与末 3 帧落地判据（[`PREREGISTERED_CRITERIA.md`](PREREGISTERED_CRITERIA.md)），从 `finish 42` 提取 2/3/5 帧稀疏特征（`scripts/prepare_inputs.py`）。
2. 运行 A/B/D（seed 42/43）及 3 组隐藏帧反事实采样（`scripts/run_models.sh`），并生成三帧/五帧确定性 SLERP 对照（`scripts/make_stage_controls.py`）。
3. 导出全部 11 个 GLB 并在 Blender 空场景逐帧提取 1258 顶点蒙皮指标（`scripts/export_glbs.sh`、`scripts/audit_skins.py`）。
4. 渲染 6 组同镜头三栏对比 MP4 与含非锚点过渡帧的 `_keyframes.jpg`，运行校验（`scripts/render_comparisons.py`、`scripts/verify.py`）。

## 5. 阶段结果

| 片段 | 根峰 Z @ 帧 | 全部四蹄腾空区间 | 数值可辨识 | 视觉/质量结论 |
|---|---:|---|---|---|
| A (2 帧) seed 42 / 43 | 0.016 @ 58 / 0.951 @ 58 | 5–7 / 50–58 | 否 / 否 | 无中段主跳或末段冲高 |
| B (3 帧) seed 42 / 43 | 0.397 @ 28 / 0.938 @ 58 | 5–9, 28 / 28, 50–58 | 否 / 否 | 第 28 帧孤立钉帧，无自然起落 |
| D 模型 (5 帧) seed 42 / 43 | 0.397 @ 28 / — | 4–10, 28 / 不通过 | 否 / 否 | 零速观察槽抑制相邻帧过渡 |
| C (3 帧 SLERP / smooth) | 0.397 @ 28 | 5–53 / 8–51 | 是 | 连续但滞空过长（漂浮感） |
| **D smooth（5 帧确定性基线）** | **0.397 @ 28** | **20–37** | **是** | **本轮最自然（非模型生成结果）** |

## 6. 最终产物

- 指标与核验：[`per_frame_skin.csv`](per_frame_skin.csv) · [`metrics_internal.json`](metrics_internal.json) · [`visual_review.json`](visual_review.json) · [`verification.json`](verification.json)
- 飞书云盘大文件档案：
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/UyoHfL3GXlmilcdF2EUcKCSAnHN)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261204-sheep-natural-jump-5060-r01_binaries_all.zip` | 8.08 MB (8,469,814 B) | `b6ee47bcc7980293a92af6188faa86b16ca3f74862088c92cd82fe5c1111f29c` | [下载](https://gcntfe9jqoe9.feishu.cn/file/UYuubey3UomMO6xnpEOc5lM6nBb) |
| `Sheep-d_smooth-rep_0-0.glb` | 127.4 KB (130,448 B) | `f660c50560ae52c9bca83b9269ca09cf6918ddcef6279c7b8d235b7764a8b637` | [下载](https://gcntfe9jqoe9.feishu.cn/file/TX15bwAZvo8LiixFhkPcilbxnIh) |
| `ab_seed42.mp4` | 397.9 KB (407,403 B) | `faa2cd4651170f1021bc32667cbb3f2ce7fd4e8cc984e04036297ba2b61a5955` | [下载](https://gcntfe9jqoe9.feishu.cn/file/DwsebZtVaoRSYIxN3XOc90yJn8d) |
| `ab_seed43.mp4` | 379.4 KB (388,459 B) | `3b58b9b06334c89c042f6168b84c9fb671869a66565c84b4cc1e0deddd364081` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Wu7Lbv8kjo2Ij2xdADfcmlsQn8b) |
| `best_reference.mp4` | 319.0 KB (326,646 B) | `c3ec1f593c317cfbea169451bab13e1018c7a24a027f37910b5e9df1da08d1e5` | [下载](https://gcntfe9jqoe9.feishu.cn/file/FJGRbXcSoo8Em8xfDgsc0Z5enbc) |
| `c_reference_controls.mp4` | 313.7 KB (321,237 B) | `82493880fc0b7a1634e2d329714f709014c787afb57b27463830137d8ff9a4fa` | [下载](https://gcntfe9jqoe9.feishu.cn/file/OvQEbhCeYouop7xmnRFcTA8mnJe) |
| `d_seed42.mp4` | 516.0 KB (528,343 B) | `ec4d8221f9f5ca726bb55332ecf2bac23ef54fe2c2146b22dccdede86b5d4b59` | [下载](https://gcntfe9jqoe9.feishu.cn/file/T6lfbPTwDo5VV9xDjACcFUvonJh) |
| `d_seed43.mp4` | 466.6 KB (477,792 B) | `397d6d9b020ffe5229c69d5fce7e9af8c2f5ab3c81d5db0fc662f2878aa45117` | [下载](https://gcntfe9jqoe9.feishu.cn/file/BGJ5bWCjqoF3ZexsYBscGfJtnSg) |

## 7. 预览链接

### 最佳确定性对照（合成参考 / D linear / D smooth）非锚点过渡关键帧
![best_reference_keyframes](media/best_reference_keyframes.jpg)

### 五帧模型对照（D seed 42）关键帧
![d_seed42_keyframes](media/d_seed42_keyframes.jpg)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md) · [预登记判据](PREREGISTERED_CRITERIA.md)
- [复现命令](COMMANDS.md)
- [输入溯源](reference_provenance.json) · [实验档案清单](manifest.json) · [核验清单](verification.json)
