# <run_id> · DancingBox 实验记录

> 状态：`未执行` | 模块：`DancingBox` | 任务 ID：`待关联` | 研究问题：`待关联`

## 1. 实验目标

说明本轮验证的部件观测、BBox 条件运动生成与角色绑定目标。

## 2. 实验状态

- 技术链路：`not_run`
- 动作质量：`not_reviewed`

## 3. 执行环境

- 主机 / GPU：
- Conda / Python / PyTorch / Blender：
- 代码版本（commit SHA）：
- 共享权重（路径与 SHA256，不复制）：

## 4. 实验流程

1. 检查原视频、点击标注与帧映射对应同一段，且写入路径仅指向本轮目录。
2. 分阶段执行 MoCap → MoGen → Retarget → 对比渲染，保存阶段结果与诊断日志。
3. 整理 `logs/`、`intermediate/`、`outputs/` 与 `manifest.json`。

## 5. 阶段结果

记录各阶段输出、耗时与关键指标（运行后填写）。

## 6. 最终产物

在 `outputs/` 与 `manifest.json` 列出最终模型、视频与评价指标；大型二进制文件上传飞书云盘并在此填写下载链接、大小与 SHA256。

## 7. 预览链接

- 关键帧预览：运行后补充 `![preview](outputs/preview_keyframes.jpg)`
- 飞书云盘目录：待上传

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md)
- [复现命令](COMMANDS.md)
- [运行配置](run.json) · [实验清单](manifest.json)
