# 20261204-sheep-root-height-5060-r01 · 修骨绵羊插帧：连续根高约束单变量对照（E vs H）

> 状态：`运行完成` | 模块：`UniMate`

## 1. 实验目标

在配对复用上一轮 `E42/E43` 全部条件（五观测帧 `[0,19,28,39,59]`、PCHIP 观测速度、初始噪声、两端点水平净位移）的基础上，仅由五个已知根高值生成 PCHIP 曲线并在每一步 Euler 采样内约束非观测帧根高通道（`关节 0, 通道 1`），检验采样内连续根高条件能否消除钉帧与末段二次高飞。

## 2. 实验状态

- 技术链路：`运行完成`（`H42/H43` 真实采样、反事实逐位一致、五锚点位姿误差 ≤ `6.62e-8`、整条根高目标误差 ≤ `5.69e-8`、60 帧 30 fps GLB/FBX Blender 往返核对与对比 MP4 解码全部通过 `verification.json`）。
- 动作质量：`部分通过 / 完整自然单跳 0/2`（两种子根高峰均归位至第 28 帧且消除了末帧骤降；`H42` 主跳 f21–37 连续但 f3–14 存在预跳；`H43` 消除了末段二次抬升但末 3 帧腿部姿态落地仍不合格）。

## 3. 执行环境

- 主机 / GPU：WSL Ubuntu-22.04，NVIDIA GeForce RTX 5060 Laptop GPU
- 环境栈：Conda `unimate`、PyTorch 2.8.0+cu128、Blender 4.0.2（60 帧 / 30 fps，CFG 3.0，50 步 Euler）
- 共享权重：`checkpoint_step_150000.pt`（SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`）

## 4. 实验流程

1. 从五个已知锚点的根高构造 PCHIP 目标曲线，并在 Euler 采样步内仅约束非观测帧的 `root` 高度通道（`scripts/run_keyframe.py`，无导出后覆盖）。
2. 运行 `H42`、`H43` 及隐藏帧扰动反事实 `H_cf_42`（`scripts/run_all.sh`）。
3. 导出 GLB 与转换 FBX，执行 Blender 空场景重导入蒙皮评估与 GLB–FBX 根轨迹往返核对（`scripts/export_glbs.sh`、`scripts/audit_skins.py`、`scripts/export_check_fbx.py`）。
4. 渲染“参考 / E / H”三栏对比视频与关键帧并执行全量校验（`scripts/render_comparisons.py`、`scripts/verify_all.sh`）。

## 5. 阶段结果

| 对照 | 根高峰帧 | 最大单帧根高变化 | 四蹄腾空区间 | 58→59 根高变化 | 末 3 帧落地代理 |
|---|---:|---:|---|---:|---|
| E42（无连续根高） | 28 | 0.37889 | 4–8, 28 | -0.02831 | 通过（但 28 帧孤立钉帧） |
| **H42（连续根高）** | **28** | **0.06254** | **3–14（预跳）, 21–37（主跳）** | **-0.000031** | **通过（展示候选，含预跳）** |
| E43（无连续根高） | 58 | 0.86981 | 17–18, 20–36, 51–58 | -0.86981 | 不通过 |
| H43（连续根高） | 28 | 0.06254 | 12–16, 24–33 | -0.000031 | 不通过（f58 腿前伸切回站姿） |

## 6. 最终产物

- 指标与核验：[`per_frame_skin.csv`](per_frame_skin.csv) · [`exports/skin_metrics.json`](exports/skin_metrics.json) · [`exports/fbx/roundtrip.json`](exports/fbx/roundtrip.json) · [`verification.json`](verification.json)
- 飞书云盘大文件档案：
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/MF4DfVSHxluEKLd3ld0cd5c0n4f)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261204-sheep-root-height-5060-r01_binaries_all.zip` | 3.56 MB (3,737,835 B) | `0fb140170d47fe2498fb173111dde4c394198dfa242948904066626855bd04b2` | [下载](https://gcntfe9jqoe9.feishu.cn/file/K0AybqU0Jo0EHNx2SCAcOl6znKh) |
| `Sheep-h_42-rep_0-0.glb` | 127.4 KB (130,448 B) | `2ef64bf8f74b78cc205d111d5db834ddfdd52ba6ccfbc0056f90899bfc9c6e03` | [下载](https://gcntfe9jqoe9.feishu.cn/file/L8Edb51nlomvuqx8rtmcChUmnxe) |
| `Sheep-h_43-rep_0-0.glb` | 127.4 KB (130,448 B) | `9e95c9314170da78ea879d5dab24d39492ce1fd64f39d9c0183eaffacbca7563` | [下载](https://gcntfe9jqoe9.feishu.cn/file/N9awbdmueoKoaVx339TcW5Jpnuh) |
| `root_height_seed42.mp4` | 319.9 KB (327,558 B) | `cdb2f34b9a0f47bdca315d0b6798fe755e6e13f8765cc4b01f96d7b729716beb` | [下载](https://gcntfe9jqoe9.feishu.cn/file/NPvzbst1VoUcA9xj5rbcTzjqn5b) |
| `root_height_seed43.mp4` | 323.2 KB (331,006 B) | `9d0f99debb73c3a9b8078dfb865b0637d51b733bc22c151a08e46d0864abb5d2` | [下载](https://gcntfe9jqoe9.feishu.cn/file/OJqgb2on0oNYLExX2yEcK4ffnZb) |

## 7. 预览链接

### Seed 42 三栏对比关键帧（参考 / E42 / H42，主跳连续性恢复）
![root_height_seed42_keyframes](media/root_height_seed42_keyframes.jpg)

### Seed 43 三栏对比关键帧（参考 / E43 / H43，末段二次高飞消除）
![root_height_seed43_keyframes](media/root_height_seed43_keyframes.jpg)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md) · [预登记判据](PREREGISTERED_CRITERIA.md)
- [复现命令](COMMANDS.md)
- [输入溯源](reference_provenance.json) · [实验档案清单](manifest.json) · [核验清单](verification.json)
