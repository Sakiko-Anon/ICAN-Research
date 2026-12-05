# Zoo 批量 CUDA 推理与 Windows 渲染验证

2026-12-05 的 T-006 / RQ-006 复核。使用官方 Zoo 五条视频和原模型配置，改用现有 Windows Blender 4.5.10。上游代码版本与种子沿用上一轮。

15:03 至 15:07，官方入口退出码 0，成功 5、失败 0。五条样例均生成有限的姿态和旋转数组、帧数一致的 BVH 和两路骨架视频。

Windows Blender 能识别 RTX 5060 的 CUDA 和 OptiX。渲染脚本导入 mesh 后使用 Linux 路径分隔符提取对象名，Windows 下对象名包含反斜杠，触发 `KeyError`。后续单样例验证使用独立的调用包装和临时渲染脚本。

[结构与视频校验](verification.json)逐条检查数组、BVH 和可解码的视频。本轮原始日志与产物位于 `logs/zoo.log` 和 `outputs/zoo/results/`。生成的三栏视频为输入和两路骨架视图。
