# 20261204-sheep-dance-5060-r01 · 修脚链羊纯文本短动作与跳舞实验

> 状态：`运行完成` | 模块：`UniMate`

## 1. 实验目标

测试修脚链后的静态 `SheepChain` 资产在纯文本模式（`mode="text"`，无关键帧、无轨迹引导、无后处理）下对 4 类短节奏/舞蹈提示词（seed 42/43）及简化摇头点蹄提示词（seed 42/43/44）共 11 段的生成表现。

## 2. 实验状态

- 技术链路：`运行完成`（11 个 GLB/几何源与 26 个统一相机媒体文件全部通过 `verification_primary_simple_head_tap.json` 完整性与解码核验）。
- 动作质量：`0/11 通过`（完整目标动作通过 `0/11`，可辨认舞蹈通过 `0/11`；`two_hops_quarter_turn` seed 42 仅作为包含两次垂直腾空的局部动作候选，第二跳末段未落地且缺第二次转身）。

## 3. 执行环境

- 主机 / GPU：WSL Ubuntu-22.04，NVIDIA GeForce RTX 5060 Laptop GPU
- 环境栈：PyTorch 2.8.0+cu128、Blender 4.0.2（60 帧 / 30 fps，CFG 3.0）
- 共享权重：`checkpoint_step_150000.pt`（SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`）

## 4. 实验流程

1. 准备首轮 4 条舞蹈/节奏提示词（`inputs/prompts.json`）与简化组提示词（`inputs/simple_head_tap.json`）。
2. 调用 `scripts/run_primary.sh` 与 `scripts/run_text_group.sh` 完成 11 段纯文本采样与 GLB 导出。
3. 在 Blender 空场景重导入 11 个 GLB 求值 60×1258×3 顶点并计算逐帧指标（`scripts/audit_skins.py`、`scripts/build_evaluation.py`）。
4. 统一正交相机渲染单段与总览视频/关键帧并执行校验（`scripts/render_previews.py`、`scripts/verify_artifacts.py`）。

## 5. 阶段结果

| 组别 | 样本数 | 技术核验 | 动作质量结论 | 证据 |
|---|---:|---|---|---|
| 首轮 4 prompt × seed 42/43 | 8 | PASS | 0/8 完整通过；仅 `two_hops_quarter_turn_42` 具两段垂直腾空 | [`evaluation.json`](evaluation.json) · [`metrics_primary.json`](metrics_primary.json) |
| 简化组 `simple_head_tap` × 42/43/44 | 3 | PASS | 0/3 通过（未形成清晰摇头点蹄节奏） | [`metrics_simple_head_tap.json`](metrics_simple_head_tap.json) |
| 统一相机合并核验 | 11 | PASS | 26 个媒体文件完整解码无误 | [`verification_primary_simple_head_tap.json`](verification_primary_simple_head_tap.json) |

## 6. 最终产物

- 评估与指标：[`evaluation.json`](evaluation.json) · [`metrics_primary_simple_head_tap.json`](metrics_primary_simple_head_tap.json) · [`per_frame_metrics_primary_simple_head_tap.csv`](per_frame_metrics_primary_simple_head_tap.csv)
- 飞书云盘大文件档案：
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/IO7qf53AZlP7iEdQLtVcFtGRnNb)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261204-sheep-dance-5060-r01_binaries_all.zip` | 7.84 MB (8,223,192 B) | `0ef89b111d1fcc5b0e07d8cb6f1d530524c931ac1860b88f5e96f6d1ae352f72` | [下载](https://gcntfe9jqoe9.feishu.cn/file/XdJpbopILom46yxxSAGcvJL8nUe) |
| `Sheep-two_hops_quarter_turn-rep_0-0.glb` | 127.4 KB (130,448 B) | `0b122bd39f6bab3b52b595a2b8d6cd2819021db0eda42d40a41af29b055427cb` | [下载](https://gcntfe9jqoe9.feishu.cn/file/S7pKb28NRoHz3dxM2rncM2ZfnSf) |
| `primary_overview.mp4` | 975.8 KB (999,237 B) | `e3da185f1d27ebf53b99cdb60946a17a65a068b35d0fc406c8dbd3ba9f43420b` | [下载](https://gcntfe9jqoe9.feishu.cn/file/I9zKbnZ1uoxqqsxCvn3cILUuny7) |
| `primary_two_hops_quarter_turn_42.mp4` | 163.7 KB (167,646 B) | `49e7bcae8d9bbea0ee8219229603c6b8fdabbdef7eef9b5a569c5af913d9828d` | [下载](https://gcntfe9jqoe9.feishu.cn/file/XvJEbQMseoDjmwxwqLicnHoHn4b) |
| `simple_head_tap_overview.mp4` | 286.8 KB (293,642 B) | `6cc0dcfae140aca88ad9f29f1cffcfbf3cc34419128ff1e9030a899f03dd96fe` | [下载](https://gcntfe9jqoe9.feishu.cn/file/QkBUbh6XPogNK9xB3c0coKChnfh) |

## 7. 预览链接

### 局部动作候选：`two_hops_quarter_turn` seed 42 关键帧
![primary_two_hops_quarter_turn_42](media/primary_simple_head_tap/primary_two_hops_quarter_turn_42_keyframes.jpg)

### 首轮 4×2 总览关键帧
![primary_overview](media/primary_simple_head_tap/primary_overview_keyframes.jpg)

### 简化组总览关键帧
![simple_head_tap_overview](media/primary_simple_head_tap/simple_head_tap_overview_keyframes.jpg)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md)
- [复现命令](COMMANDS.md)
- [实验档案清单](manifest.json) · [核验清单](verification_primary_simple_head_tap.json)
