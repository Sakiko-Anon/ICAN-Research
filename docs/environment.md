# 环境、上游和复跑

平台与档案预览用 Git 和 Python 3.10+。模型运行继承各研究模块的 WSL/Linux、GPU 和 Conda 环境。先按下表准备与任务有关的模块，再从实验报告确认实际版本。

| 本机路径 | 上游与版本 | 环境或本机差异 |
| --- | --- | --- |
| `dancingbox/DancingBox` | [官方源码](https://github.com/YYYYYHC/DancingBox/tree/86d14f9781e1ac8c2ba920ec4bbd79d40db150f8) | 本机目录没有 Git 元数据。固定 SHA 是可获取的上游起点。授权为 CC BY-NC-ND 4.0，本机改版留在原工作区。依照[本地报告](../dancingbox/reports/SETUP_REPORT.md)配置 MoCap 各依赖与 `s2motion`。 |
| `unimate/UniMate_Local/UniMate` | [MIT 上游源码](https://github.com/Friedrich-M/UniMate/tree/b78c7807df7cf4231d4e67f8d0ece29c5e11025b) | 盘点时工作区 HEAD 与上游一致，27 个 Shell 脚本仅换行符差异。历史实验可能使用特定权重及本地素材，按[复现步骤](../unimate/UniMate_Local/reports/05_REPRODUCTION.md)核对。权重和数据单独按原授权获取。 |
| `MoCapAnything_V2` | [MIT 上游源码](https://github.com/phongdaot/MocapAnything/tree/c99fb22c2f6001958c73c197065322b98ca0b93b) | HEAD 与上游一致，已跟踪文件无修改。下载缓存、模型和 demo 数据留在本机，环境与失败条件见[部署档案](../experiments/MoCapAnything_V2_setup/delivery/SETUP_REPORT.md)。 |
| `experiments/Box2Unimate_A` | [组内脚本和 r01 档案](../experiments/Box2Unimate_A/20261204-video01-5060-r01/) | Box2UniMate 适配代码在实验目录内，依赖已有 DancingBox 框几何和 UniMate checkpoint。 |

新 worktree 可把独立上游克隆到表中对应路径，然后运行 `git -C <路径> checkout <固定 SHA>`。第三方许可证随各自仓库保留，SAM 2、CoTracker、Pi3 等依赖按 DancingBox 上游文档和各自条款准备。已存在的上游目录继续使用当前 Git 工作树。资产或实验报告记录专用本机绝对路径时，先向组内取得授权的副本，再按当前机器修改配置副本。

## 不启动 GPU 的检查

```bash
python tools/feishu_sync.py --dry-run
python -B experiments/replay.py unimate 20261205-eagle-local-r01
python -B experiments/replay.py dancingbox 20261205-jump-local-r01
```

后两条命令在备齐所需本地源码、资产及权重时检查实际路径。默认执行预检，打印命令和目标。正式实验请按各项目报告设定环境并使用新 ID。复现证据以报告、配置、实际命令、指标、版本和资产校验为准。
