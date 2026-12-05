# 20261205-demo-5060-r02 · Zoo 批量 CUDA 推理与 Windows 渲染验证

> 状态：`运行受阻` | 模块：`MoCapAnything V2` | 任务 ID：`T-006` | 研究问题：`RQ-006`

## 1. 实验目标

使用官方 Zoo 全部 5 条视频与原模型配置，验证经 WSL 互操作调用 Windows Blender 4.5.10 的批量推理与渲染。

## 2. 实验状态

- 技术链路：`partial（运行受阻；官方入口退出码 0，5 条 Zoo 样例均完成 CUDA 推理、NPY/BVH 导出与双视角骨架视频，但 Windows Blender 未生成网格视频）。`
- 动作质量 / 验收边界：5 条样例（Dog-2 61 帧、Eagle 91 帧、Hamster 109 帧、Horse 139 帧、Jaguar 34 帧）均产出有限值姿态/旋转数组、同帧数 BVH 及三栏 1200×400 视频（15 FPS）；因缺少网格渲染，未完成网格可视化验收。

## 3. 执行环境

- WSL2 Ubuntu 22.04
- Python 3.10.22
- PyTorch 2.9.0+cu128
- Windows Blender 4.5.10 (经 WSL 互操作调用)
- RTX 5060 Laptop GPU
- seed 42
- 上游代码版本：`c99fb22c2f6001958c73c197065322b98ca0b93b`

## 4. 实验流程

1. 通过 scripts/run_batch.sh 调用 r01 的 scripts/run.sh zoo 批量推理全部 5 条官方 Zoo 视频
2. 调用 Windows Blender 4.5.10 渲染网格（上游脚本用 '/' 分割 Windows 反斜杠路径触发 KeyError 而跳过）
3. 运行 verify_run.py 逐条校验 5 条样例的数组、BVH 与视频解码

## 5. 阶段结果

| 阶段 | 结果 | 证据 |
|---|---|---|
| Zoo 五样例批量 CUDA 推理与 BVH 导出 | 通过（退出码 0，成功 5 / 失败 0） | `experiments/MoCapAnything_V2_setup/20261205-demo-5060-r02/logs/zoo.log` |
| Windows Blender 4.5.10 网格渲染 | 失败（KeyError: key 'mesh\\0000' not found） | `experiments/MoCapAnything_V2_setup/20261205-demo-5060-r02/outputs/zoo/results/demo_zoo/nbg_zoo/Dog-2#DOG-SwimIdle_y30/camera/blender.log` |
| 结构与视频解码校验 | 部分通过（5/5 导出与三栏骨架可读，0/5 含网格视频） | `experiments/MoCapAnything_V2_setup/20261205-demo-5060-r02/verification.json` |

## 6. 最终产物

### 仓库内主要产物与指标路径
- `experiments/MoCapAnything_V2_setup/20261205-demo-5060-r02/outputs/zoo/results/demo_zoo/nbg_zoo`：5 条 Zoo 样例的 NPY、BVH、obj 序列与三栏 1200×400 骨架成片
- `experiments/MoCapAnything_V2_setup/20261205-demo-5060-r02/outputs/zoo/exit-code`：批量运行退出码 (0)

### 飞书云盘大文件档案
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/Q9fsfh7RRlm0L1dO5kOcMLG9n6c)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261205-demo-5060-r02_outputs_all_part01.zip` | 5.73 MB (6,003,374 B) | `b597760e5db2442d1b7aef5de66989f32b4995d0622a5c7b42065eab4ed58e37` | [下载](https://gcntfe9jqoe9.feishu.cn/file/NxbCbQ6p5olc1Bx5ayMceVRonth) |
| `20261205-demo-5060-r02_outputs_all_part02.zip` | 6.45 MB (6,765,762 B) | `9fe6cccb7293f8749dcde593a0d52bf55e38a36d846405aec8d8cb6a8383f8b7` | [下载](https://gcntfe9jqoe9.feishu.cn/file/HaXbbcVVMotXDSx5cCwcfItQnne) |
| `20261205-demo-5060-r02_outputs_all_part03.zip` | 5.23 MB (5,488,679 B) | `8a9c51f72b444004b5ae0620093ba2a3ab0cc8f14dbde488c8507e3c1ef281ee` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Twa5bzfAJovweJxP2HDc4IwsnQc) |
| `20261205-demo-5060-r02_outputs_all_part04.zip` | 6.41 MB (6,724,240 B) | `a39d01801ed592d49d75972fb9d6a54fda77bad80a28936b1d7c97bfd1996503` | [下载](https://gcntfe9jqoe9.feishu.cn/file/GudGb2sW2o0h0mxF46ccW1YqnVd) |
| `20261205-demo-5060-r02_outputs_all_part05.zip` | 5.63 MB (5,907,529 B) | `197855b9e63b521b0f6603651dd3c6c786532361444d7b3a17ab8c079734d87a` | [下载](https://gcntfe9jqoe9.feishu.cn/file/ZGambiEQCo3x5PxD78XcYSuBnZd) |
| `20261205-demo-5060-r02_outputs_all_part06.zip` | 6.82 MB (7,151,435 B) | `5929d2af5ae41d5c78811d40ee1b5237a1618d2c7de08099c31141beba54b667` | [下载](https://gcntfe9jqoe9.feishu.cn/file/F8IEbyFNZoG8MbxDH9rcggo1nIx) |
| `20261205-demo-5060-r02_outputs_all_part07.zip` | 5.18 MB (5,436,483 B) | `59096393ea40088cdda546f49298b21eb50f673692103b5fa7f4f3abb9f11e2e` | [下载](https://gcntfe9jqoe9.feishu.cn/file/PuRDbtEmvo2DG2xTWLAcih7inCc) |
| `20261205-demo-5060-r02_outputs_all_part08.zip` | 5.19 MB (5,444,881 B) | `2788ff0d2a9a9b14f748dc1d99b9a96380190d9a5122f05104e06e1f36081750` | [下载](https://gcntfe9jqoe9.feishu.cn/file/QEJrbVRoho08BHxtx4WcUsuhnGo) |
| `20261205-demo-5060-r02_outputs_all_part09.zip` | 5.21 MB (5,458,898 B) | `6b5838a7ebd88905b9a94f10d29e7c97a29848e4124a564941e1ed808f105a9f` | [下载](https://gcntfe9jqoe9.feishu.cn/file/U9U8b5DGioJlhtxJNHLcy520npc) |
| `20261205-demo-5060-r02_outputs_all_part10.zip` | 5.20 MB (5,454,005 B) | `f3fe9a9f140b6d5195b815f60e9f53686dfd50009d841cd5ec7f003e36e5bb5e` | [下载](https://gcntfe9jqoe9.feishu.cn/file/KNHqbxszpoUWdrxjFL2cR0NjnRb) |
| `20261205-demo-5060-r02_outputs_all_part11.zip` | 5.18 MB (5,433,910 B) | `714219ca9cfadb32ac7311d51492102a498ec1d7693c176f47457aec0468c8b2` | [下载](https://gcntfe9jqoe9.feishu.cn/file/TgLlbjsYJo6iSlxOs5ccrjDbnDh) |
| `20261205-demo-5060-r02_outputs_all_part12.zip` | 5.19 MB (5,436,952 B) | `71d5861aba535c46cfce6113ba6d9de7a8ac49693447aef9c99b65a49efe022a` | [下载](https://gcntfe9jqoe9.feishu.cn/file/BCbVbq1SEobildx1BJnc7JmenTc) |
| `20261205-demo-5060-r02_outputs_all_part13.zip` | 7.19 MB (7,538,154 B) | `ec1f6e21549ebbc4edadfd2bd4f01e69990ce19414f86e5169b7df6ffb4f9dee` | [下载](https://gcntfe9jqoe9.feishu.cn/file/LTVgbhWDto6l4FxN0DocMvfMnVp) |
| `20261205-demo-5060-r02_outputs_all_part14.zip` | 2.87 MB (3,010,572 B) | `df2f1f73065fcf1a80f06a45d903981755c86a973a3fd766fb396bd75f3e7726` | [下载](https://gcntfe9jqoe9.feishu.cn/file/BIAdb4TULoJMCqxmVXYci7abnFx) |
| `Dog-2#DOG-SwimIdle_y30_final.mp4` | 256.3 KB (262,452 B) | `aa68df763e2a1977008ac8bb000af22b1ab9a62e9c9a1cbc14df38d5a7510f95` | [下载](https://gcntfe9jqoe9.feishu.cn/file/VWElbFKR5oRmKWxvRAccMZ0gndB) |
| `Eagle#Eagle-Landing_y15_final.mp4` | 260.6 KB (266,805 B) | `c8e9993eb8115c8cbecd87b88e9ee386f17c36efb7b6fdfc3e8025901543aeb8` | [下载](https://gcntfe9jqoe9.feishu.cn/file/LhhYbH4ccoKO5AxWlVxcGRYKncc) |
| `Hamster#Hamster-RollAttack_y60_final.mp4` | 433.0 KB (443,417 B) | `ef28ffd84aea8840983cacf994a77e883b374627a24ce20e7de38e6bdf09454d` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Pf3Lbd1URocgXQxF3RYcaUtVnhc) |
| `Horse#HorseALL-FeetUp_y30_final.mp4` | 452.4 KB (463,249 B) | `6a7020902a6f2639a217be777caf7c0a6fdf39080df69e94310ee01cb98260d9` | [下载](https://gcntfe9jqoe9.feishu.cn/file/RBZWbAh3eoQgaCxc4zVcDVAHnOb) |
| `Jaguar#Jaguar-Run_y60_final.mp4` | 130.1 KB (133,209 B) | `3452215c883271ad6ba9bf0780ec748a0750f8db4a755d923e7018a2abab3946` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Ilwtb9ttYo3z58x5dItc1shZnwd) |

## 7. 预览链接

### Zoo 五样例关键帧总览

![Zoo 五样例关键帧总览](outputs/preview_keyframes.jpg)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md)
- [复现命令](COMMANDS.md)
- [运行配置](run.json) · [实验清单](manifest.json) · [核验结果](verification.json)
