# 独立验收：ICAN 科研工作区重构

验收日期：2026-12-03。验收环境：LAPTOP-J64JUG31，Windows PowerShell / Python 3.11。实施与验收分别进行。

**结论：本地目录结构、导航和复跑入口预检通过；推理与动作质量尚未验收。**

| 检查项 | 实测 |
|---|---|
| 历史实验 | 8 组及其 49 项引用与迁移前清单一致；文件可读且非空，目录存在 |
| 导航 | 10 份文档中的 97 个本地链接均可解析 |
| 关键历史文件 | 独立迁移前基线中 11 个文件的 SHA-256 保持一致，覆盖报告、BLEND、MP4、BBox、旧 MoCap 脚本和申报书样本 |
| 实际迁移 | 7 个 DancingBox 旧诊断脚本已归到 historical-diagnostics；原路径已空出，新路径哈希与迁移清单一致 |
| 正常预检 | UniMate Eagle 和 DancingBox 官方 BBox 入口都返回 0；输出指向各自新 run，预检不创建目录 |
| 保护检查 | 两入口均拒绝历史绝对路径和向上跳转的相对路径；用内存模拟已存在的新 run，两入口均返回 2；在 Windows 直接要求执行也会在创建目录前拒绝 |
| 未验收 | WSL 环境加载、GPU 实际推理、模型输出/角色导出和动作质量；未执行旧 MoCap 脚本、远端任务或计费实例 |

从 ICAN 根目录运行只读预检，名称示例若已存在请换新编号：

```powershell
python -B experiments/replay.py unimate 20991230-dot-audit-local-r03
python -B experiments/replay.py dancingbox 20991230-dot-audit-local-r03
```

实现、参考来源与回退步骤见本目录 [README.md](README.md)，迁移路径见 [moves.csv](moves.csv)。这不是逐文件全盘校验，也不把预检通过等同于 GPU 复现成功。

