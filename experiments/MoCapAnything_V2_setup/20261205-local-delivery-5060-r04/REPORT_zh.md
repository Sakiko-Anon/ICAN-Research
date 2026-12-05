# MoCapAnything V2 本机搭建与复跑

任务 T-006，研究问题 RQ-006。固定 [官方仓库](https://github.com/phongdaot/MocapAnything) 的 `c99fb22c2f6001958c73c197065322b98ca0b93b`。代码位于 `D:\Projects\SSH\ican\MoCapAnything_V2`，环境位于 WSL2 的 `~/miniconda3/envs/mocapanything_v2`。使用 RTX 5060 Laptop GPU、PyTorch 2.9.0+cu128、Windows Blender 4.5.10、Gradio 5.49.1，完整 Python 版本见[环境锁定](../20261205-full-setup-5060-r03/env-lock.txt)。

## 数据与权重

官方 Demo 数据以 `1a0a2db97229c797b0cd5964f4fb1b1436490aae` 固定。在 `demo/data` 逐文件校验了 2,645 个文件。DrvFS 将一个含冒号的纹理名显示为 Windows 的 U+F03A，WSL 仍使用原文件名。主权重位于 `checkpoints/`，RMBG 和 DINOv2 使用独立 Hugging Face 缓存，运行采取离线模式。SAM2 通过 Transformers 读取官方 `facebook/sam2.1-hiera-base-plus` 快照，所需五个文件固定到 `b7320756a13354e7530a63935656d35b2f91a290`。

## 技术验证

- [Zoo 批量推理](../20261205-demo-5060-r02/REPORT_zh.md)覆盖全部五条官方 Zoo 视频，五条均导出有限值 NPY 和 BVH。
- [三种输入验证](../20261205-full-setup-5060-r03/REPORT_zh.md)覆盖 Zoo、Obj、Wild 的 34、52、60 帧官方样例，均生成两路骨架、两路网格和五栏视频。
- 本轮在 Windows Blender 调用中向角色目录传入绝对路径，保留官方渲染逻辑。Jaguar 两路网格恢复漫反射纹理，34 帧五栏视频完成解码。抽取同一时点与官方示例对照，确认网格呈豹纹。此前 [BVH 回读](../20261205-zoo-smoke-5060-r01/REPORT_zh.md)记录 39 根骨骼和 34 帧动作。
- Web Demo 在 Windows 本机返回 HTTP 200。官方页面加载 72 个 Zoo 正面参考、72 个侧面参考和 19 个 Obj 目标，SAM2 模型已预载。通过 Gradio 选择 Jaguar 输入和目标，完成 34 帧推理。下载包的 HTTP 请求返回 200，SHA-256 与本机 ZIP 一致。包内两份 NPY 均为有限值，并包含 BVH、骨架 GLB、蒙皮 GLB 和预览视频。
- 第一次 Dance 请求触发 FFmpeg 9 对旧 `-vsync` 参数的错误。入口现使用本机兼容包装传入 `-fps_mode`，Dance 复验见 [独立记录](../20261205-dance-5060-r05/REPORT_zh.md)。

## 启动和复跑

在 PowerShell 启动本机 Web Demo，服务监听 [127.0.0.1:7860](http://127.0.0.1:7860)。

```powershell
& 'D:\Projects\SSH\ican\MoCapAnything_V2\setup_docs\start-local-demo.ps1'
```

从 WSL 使用本轮启动脚本也可执行。需要重跑官方 CLI 时按 [实验规范](../../RUN_TEMPLATE.md) 先登记新 ID，并为 `MOCAP_RUN_DIR` 指定新的同层实验目录，使用 [共用运行脚本](../20261205-zoo-smoke-5060-r01/scripts/run.sh)。脚本接受 `zoo`、`obj` 或 `wild`，以及可选的单条官方 MP4 文件名。配置、分帧目录和输出均落在该新实验中。将 `BLENDER_BIN` 指向本轮的 `scripts/blender_windows.sh` 使用已验证的绝对角色路径。

## 产物与边界

`outputs/zoo/Jaguar-final.mp4` 为完整五栏示例。`outputs/web/mocapanything_Jaguar.zip` 为网页导出。原始结果在 `outputs/zoo/results/`，日志在 `logs/`，[校验证据](verification.json)随报告归档。模型、示例数据和完整输出保存在本机。

本次覆盖公开重实现的本机推理、渲染与导出。官方 Demo 的预览固定 15 FPS，BVH 沿用参考骨架帧时间，工程回读和跨方法评估需单独对齐时间轴。研究精度验收留在飞书。
