# Dance Anything 音视频链路复验

2026-12-05 的 T-006 / RQ-006 复核，沿用 [本机搭建](../20261205-local-delivery-5060-r04/REPORT_zh.md) 的环境。输入为官方 `n2.mp4` 的前 3 秒，目标为 Jaguar。沿用上游 Web 事件和数据处理。归档模型为 SAM2.1 Hiera Base Plus，使用 RTX 5060 Laptop GPU。

本机 FFmpeg 9.0.2 已移除 Dance 入口使用的 `-vsync` 参数。前轮首次请求退出码 8，本轮通过本机包装传入 `-fps_mode`。官方代码保持固定版本，运行前的参数修正局限于 FFmpeg 启动层。

输入标准化后得到 30 FPS、90 帧。通过 Gradio 选择输入、目标和第一个主体候选，SAM2 识别 8 个候选图层并生成 90 帧 RGBA 跟踪结果。姿态和 BVH 导出后，Web 端生成三栏成片并回填音轨。

输出 `outputs/dance/dance_Jaguar.mp4` 经完整解码，视频为 922 × 360、45 帧、15 FPS，共 3 秒，AAC 音轨为 2.995 秒。30 FPS 是标准化和跟踪时间轴，15 FPS 是该发布版的成片时间轴。[校验证据](verification.json)收录视频、音轨与 SHA-256。原始请求日志位于本轮 `logs/`。本轮完成技术链路复验，动作迁移质量留给独立评估。
