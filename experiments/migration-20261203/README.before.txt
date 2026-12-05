# ICAN 工作区

## 从这里开始

- [历史实验总览](experiments/README.md)：八组实验，按项目查报告、视频、指标与复跑入口。
- [UniMate 实验索引](unimate/EXPERIMENTS.md) · [DancingBox 实验索引](dancingbox/EXPERIMENTS.md)
- 新实验：[UniMate](experiments/unimate/README.md) · [DancingBox](experiments/dancingbox/README.md)

## 目录分工

| 位置 | 用途 |
|---|---|
| [experiments/](experiments/) | 统一索引、机器可读清单、可复制模板、新跑的独立目录 |
| [unimate/](unimate/) | UniMate 源码、历史脚本与历史产物，原路径保留 |
| [dancingbox/](dancingbox/) | DancingBox 源码、本机/远端回传、原始相机素材，原路径保留 |
| [provided_models/](provided_models/) | 两个项目可复用的源资产；只读使用，指定实际采用的版本与路径 |
| [Application/](Application/) · [Application_V2_QA_20261124/](Application_V2_QA_20261124/) | 申报材料与当时的质检记录，未迁移 |

历史压缩包 [dancingbox.zip](dancingbox.zip) 和 [UniMate_Local.7z](unimate/UniMate_Local.7z) 保留在原位，不当作活跃工程。旧目录里的代码、权重、素材、结果与脚本不移动；部分脚本硬编码了 Windows/WSL/远端绝对路径。不要通过重复运行把旧结果当成临时文件覆盖。
