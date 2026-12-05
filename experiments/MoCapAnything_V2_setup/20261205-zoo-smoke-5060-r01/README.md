# 20261205-zoo-smoke-5060-r01 · Zoo 单样例 CUDA 推理与 BVH 回读

> 状态：`运行受阻` | 模块：`MoCapAnything V2` | 任务 ID：`T-006` | 研究问题：`RQ-006`

## 1. 实验目标

以 MoCapAnything_V2_setup 为基线，完成 Zoo 最短单样例 Jaguar（34 帧）CUDA 推理、NPY 校验与 BVH Blender 回读。

## 2. 实验状态

- 技术链路：`partial（运行受阻；CUDA 推理、NPY、BVH 回读及三栏骨架视频通过，WSL Blender 4.0.2 Cycles 网格渲染初始化约 4 分钟后被中止，缺少两路网格视频）。`
- 动作质量 / 验收边界：姿态 (34×150×3) 与旋转 (34×150×6) 均为有限值，Windows Blender 4.5.10 回读 BVH 含 39 根骨骼、1–34 帧、120 条曲线（117 条有变化）；预览 15 FPS 与 BVH 约 30 FPS 需同一时间轴对齐；网格可视化验收未完成。

## 3. 执行环境

- WSL2 Ubuntu 22.04
- mocapanything_v2 Python 3.10.22
- PyTorch 2.9.0+cu128
- GeForce RTX 5060 Laptop GPU (8151 MiB)
- Blender 4.0.2 (WSL 网格渲染中止)
- Windows Blender 4.5.10 LTS (BVH 回读)
- seed 42
- 上游代码版本：`c99fb22c2f6001958c73c197065322b98ca0b93b`

## 4. 实验流程

1. 补齐官方 Demo 2,645 个文件校验并下载 Gradio 离线 wheel 与 SAM2.1 权重
2. 运行 scripts/run.sh zoo 'Jaguar#Jaguar-Run_y60.mp4' 执行 CUDA 推理与三栏骨架导出
3. WSL Blender 4.0.2 Cycles 渲染初始化耗时约 4 分钟后于 15:03 中止子进程，入口保存三栏视频并结束
4. 用 Windows Blender 4.5.10 与 scripts/blender_readback.py 回读 BVH 骨骼与动作曲线
5. 运行 scripts/verify_run.py 校验输出结构与视频解码

## 5. 阶段结果

| 阶段 | 结果 | 证据 |
|---|---|---|
| 官方 Demo 数据全量校验 | 通过（2,645 文件） | `experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/logs/dataset-final-verify.log` |
| CUDA 推理与 NPY/BVH 导出 | 通过（成功 1 / 失败 0） | `experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/logs/zoo.log` |
| Windows Blender BVH 回读 | 通过（39 骨骼，34 帧，117 条活动曲线） | `experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/logs/zoo-blender-readback.log` |
| WSL Blender 4.0.2 网格渲染 | 失败（SIGTERM 中止，缺 mesh_camera/mesh_side） | `experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/verification.json` |

## 6. 最终产物

### 仓库内主要产物与指标路径
- `experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/outputs/zoo/results/demo_zoo/nbg_zoo/Jaguar#Jaguar-Run_y60/Jaguar_Jaguar_pose_pred.npy`：预测 3D 姿态数组 (34, 150, 3)
- `experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/outputs/zoo/results/demo_zoo/nbg_zoo/Jaguar#Jaguar-Run_y60/Jaguar_Jaguar_rot6d_pred.npy`：预测 6D 旋转数组 (34, 150, 6)
- `experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/outputs/zoo/results/demo_zoo/nbg_zoo/Jaguar#Jaguar-Run_y60/Jaguar_Jaguar_rot6d_pred.bvh`：预测 BVH 动画（34 帧，约 30 FPS）
- `experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/outputs/zoo/results/demo_zoo/nbg_zoo/Jaguar#Jaguar-Run_y60_final.mp4`：15 FPS 三栏输入与双视角骨架合成视频 (1200×400)

### 飞书云盘大文件档案
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/VIMIfgUlqlxIPGdCsEjcXXeBnoe)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261205-zoo-smoke-5060-r01_outputs_and_intermediate_part01.zip` | 5.84 MB (6,127,692 B) | `558b5c5264e60affe2b5491e7550419e35befc77cabb832223b812e69f26b910` | [下载](https://gcntfe9jqoe9.feishu.cn/file/C1VmbHw26o9E4jx9g8Mcp2yhnje) |
| `20261205-zoo-smoke-5060-r01_outputs_and_intermediate_part02.zip` | 1.75 MB (1,840,217 B) | `e219d6f7f01605eb1bdbd608941efd4d09d9342ba71820e45b959aeb888f2c97` | [下载](https://gcntfe9jqoe9.feishu.cn/file/MqCGbCy4Poi55ixYFlmcd6Xcn5e) |
| `Jaguar#Jaguar-Run_y60_final.mp4` | 130.1 KB (133,209 B) | `3452215c883271ad6ba9bf0780ec748a0750f8db4a755d923e7018a2abab3946` | [下载](https://gcntfe9jqoe9.feishu.cn/file/C6kAbNAj6oqDZAxGqRlcbdVonWe) |
| `Jaguar_Jaguar_pose_compare_camera.mp4` | 213.9 KB (219,011 B) | `37bea28c32270556c5397543cabaff633c4418e174c371c17d4e2b4d1ab76b7c` | [下载](https://gcntfe9jqoe9.feishu.cn/file/KROfbdw2todEhbxzUQBcOAOXnIc) |
| `Jaguar_Jaguar_pose_compare_side.mp4` | 137.1 KB (140,393 B) | `5402811109def6c0a6b880bffb772fff80a84986e8d256d59154bbe073c512c7` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Aqpqb7K2RoNEW1xo7SxcfXaDn9f) |
| `Jaguar_Jaguar_rot6d_pred.bvh` | 44.9 KB (46,005 B) | `7450f22e7e98a8b8a8a2726b34b96868a6346438d8b6a989bfbbad552f0f3638` | [下载](https://gcntfe9jqoe9.feishu.cn/file/JrTwbVVkSoHrW9x5NPMcvNJdnse) |

## 7. 预览链接

### Jaguar 关键帧预览

![Jaguar 关键帧预览](outputs/preview_keyframes.jpg)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md)
- [复现命令](COMMANDS.md)
- [运行配置](run.json) · [实验清单](manifest.json) · [核验结果](verification.json)
