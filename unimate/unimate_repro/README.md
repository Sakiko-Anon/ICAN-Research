# UniMate 复现工程 — 审查入口

**项目**：UniMate — One Unified Model to Animate Diverse Skeletons（SIGGRAPH Asia 2026）
**仓库**：https://github.com/Friedrich-M/UniMate ｜ 论文：https://arxiv.org/abs/2609.05415
**基准 commit**：`b78c7807df7cf4231d4e67f8d0ece29c5e11025b`（2026-10-07）
**目标环境**：AutoDL 云服务器 · RTX 5090 32GB · conda env `unimate5090`

## 项目概况

用官方预训练模型 `unimate_uniml3d_f60_v3` 复现「文本 → 任意骨架三维动画」全流程：
Eagle / Unitree Go2 / Shark 三个非人形示例 → 跨骨架一致性 → （可选）自定义骨架与 Motion In-Betweening。

## 复现状态（2026-11-21 更新）

**P0/P1 全部达成 ✅**：环境检查、权重加载、三示例推理+导出、Cross-Skeleton 全部 SUCCESS；
T5（自定义骨架预处理）SUCCESS（示例资产验证，有保留）；T6 因缺 clip 数据源保持 NOT EXECUTED。
实测性能：单条 60 帧采样 4.2–5.6s，峰值显存 1148MiB，导出约 65s/条。
状态明细见 `TEST_MATRIX.csv`；实测数据见 `reports/03_EXPERIMENTS.md` 附录。

**最低验收标准（P0）达成度**：全部 6 项通过（环境/权重/非静态 motion/GLB-FBX 导出/结构播放检查/报告）。

## 目录导航

```text
unimate_repro/
├── UniMate/                  # 官方仓库（含新增 requirements-5090.txt）
│   └── outputs/              # 模型下载位置（download_model.sh）
├── artifacts/                # 实验产物（推理后生成；按实验分目录）
│   ├── eagle/ unitree_go2/ shark/ cross_skeleton/ custom_rig/ inbetweening/
├── logs/                     # 环境/安装/下载/各实验日志（tee 落盘）
├── scripts/                  # 一键复现套件（见下）
├── reports/
│   ├── 00_SUMMARY.md             实验总结
│   ├── 01_ENVIRONMENT.md         环境检查与 5090 依赖适配
│   ├── 02_ARCHITECTURE.md        模块与数据流（Mermaid）
│   ├── 03_EXPERIMENTS.md         实验设计与结果记录
│   ├── 04_INPUT_OUTPUT.md        cond.npy / motion npy / GLB 格式
│   ├── 05_REPRODUCTION.md        可复现指南（按序执行）
│   └── 06_RESEARCH_ASSESSMENT.md 科研适用性评估
├── ARTIFACT_MANIFEST.csv     产物清单（collect_artifacts.py 生成）
├── TEST_MATRIX.csv           实验状态矩阵
└── README.md                 本文件
```

## 快速复现（服务器上按序执行）

```bash
cd /root/autodl-tmp/unimate_repro
conda create -n unimate5090 python=3.10 -y && conda activate unimate5090
pip install "setuptools<81"
pip install -r UniMate/requirements-5090.txt --no-build-isolation
export CONDA_ENV=unimate5090
bash scripts/check_environment.sh     # 1. GPU 实测
bash scripts/download_model.sh        # 2. 权重（自动 hf-mirror）
bash scripts/run_smoke_test.sh        # 3. 最小推理（Eagle）
bash scripts/run_all_examples.sh      # 4. 三示例 + cross-skeleton
python scripts/collect_artifacts.py   # 5. 产物清单
```

## 对仓库的修改（全部记录在案）

1. 新增 `UniMate/requirements-5090.txt`（torch 2.8.0+cu128，适配 Blackwell sm_120；
   内有两处 `file://` 本地 wheel 引用及原因注释）；原始 `requirements.txt` 未做任何改动；
2. 全库 `.sh` CRLF→LF 转换（Windows autocrlf 副作用，非代码修改）；
3. 未改动任何模型算法与 Python 源码。

## 已知问题

1. 工作机直连 GitHub 被重置——已改用 githubfast.com 镜像克隆；AutoDL 上若同样问题脚本内已给镜像备选；
2. Hugging Face 在 AutoDL 需走 `HF_ENDPOINT=https://hf-mirror.com`（download_model.sh 自动探测）；
3. 官方包装脚本默认激活 `unimate` 环境——必须 `export CONDA_ENV=unimate5090`；
4. 缺独立第三方 rigged GLB（阶段五 P2）与真实 motion clip（阶段六 P2）。
