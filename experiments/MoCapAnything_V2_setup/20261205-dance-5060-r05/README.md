# 20261205-dance-5060-r05 · Dance Anything 音视频链路复验

> 状态：`运行完成` | 模块：`MoCapAnything V2` | 任务 ID：`T-006` | 研究问题：`RQ-006`

## 1. 实验目标

沿用 r04 环境与 FFmpeg 参数兼容包装（-vsync 转 -fps_mode），复验官方 Dance Anything（n2.mp4 前 3 秒到 Jaguar）的 SAM2 分割跟踪与带音轨成片导出。

## 2. 实验状态

- 技术链路：`completed（运行完成；检出 8 个 SAM2 图层、跟踪 90 帧 RGBA，生成含 AAC 音轨的 45 帧成片并完整解码）。`
- 动作质量 / 验收边界：完成音视频技术链路复验（输入标准化 30 FPS/90 帧，输出成片 922×360、45 帧、15 FPS、3.0 秒，AAC 音轨 2.995 秒）；动作迁移质量留给独立评估。

## 3. 执行环境

- WSL2 Python 3.10.22
- PyTorch 2.9.0+cu128
- Transformers 4.57.1
- Gradio 5.49.1
- imageio-FFmpeg 9.0.2 (经 r04 ffmpeg_compat.sh 包装)
- SAM2.1 Hiera Base Plus (b7320756a13354e7530a63935656d35b2f91a290)
- RTX 5060 Laptop GPU
- 上游代码版本：`c99fb22c2f6001958c73c197065322b98ca0b93b`

## 4. 实验流程

1. 通过 scripts/start_demo.sh 复用 r04 服务启动与 FFmpeg 兼容包装
2. 在 Gradio 选择官方 dance/n2.mp4 前 3 秒（标准化为 30 FPS / 90 帧）与 Jaguar 目标
3. SAM2 识别 8 个候选图层并选取第 1 个主体完成 90 帧 RGBA 跟踪
4. 导出姿态与 BVH，生成三栏成片并回填 AAC 音轨输出 dance_Jaguar.mp4
5. 使用 r04/scripts/verify_web.py --dance 解码校验视频与音轨

## 5. 阶段结果

| 阶段 | 结果 | 证据 |
|---|---|---|
| 输入标准化与 SAM2 分割跟踪 | 通过（8 个图层，90 帧 RGBA 跟踪） | `experiments/MoCapAnything_V2_setup/20261205-dance-5060-r05/verification.json` |
| Dance 带音轨成片生成与解码校验 | 通过（922×360、45 帧、15 FPS 视频 + 2.995s AAC 音轨） | `experiments/MoCapAnything_V2_setup/20261205-dance-5060-r05/logs/dance-verification.log` |

## 6. 最终产物

### 仓库内主要产物与指标路径
- `experiments/MoCapAnything_V2_setup/20261205-dance-5060-r05/outputs/dance/dance_Jaguar.mp4`：Dance 到 Jaguar 带 AAC 音轨三栏成片 (922×360，45 帧，15 FPS，SHA-256 ccaad41649e8afea068f03507239a2591ab7b35f72472e280fb664548146b026)

### 飞书云盘大文件档案
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/CJoEfCpDUlLtevdjis0cp0d3nRe)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261205-dance-5060-r05_sam2_candidates.zip` | 3.46 MB (3,632,764 B) | `a191d691ae29c05fb01dabfdad054dfea884abf56759e9be480907f8f4d66362` | [下载](https://gcntfe9jqoe9.feishu.cn/file/M4yebUfJgodqkLx0TNLc4r1Hn2c) |
| `dance_Jaguar.mp4` | 346.8 KB (355,174 B) | `ccaad41649e8afea068f03507239a2591ab7b35f72472e280fb664548146b026` | [下载](https://gcntfe9jqoe9.feishu.cn/file/YCGSbye3po8geRxcXDUcq4ixnN0) |

## 7. 预览链接

### Dance Jaguar 成片关键帧预览

![Dance Jaguar 成片关键帧预览](outputs/dance/dance_Jaguar_keyframes.jpg)

### SAM2 检出 8 个候选图层网格

![SAM2 检出 8 个候选图层网格](intermediate/sam2_candidates_grid.jpg)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md)
- [复现命令](COMMANDS.md)
- [运行配置](run.json) · [实验清单](manifest.json) · [核验结果](verification.json)
