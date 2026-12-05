# 05_REPRODUCTION — 可复现指南

> 目标环境：AutoDL 云服务器，单卡 RTX 5090 32GB，系统盘镜像任意主流 Ubuntu。
> 工作根目录：`/root/autodl-tmp/unimate_repro/`。
> 以下命令按顺序执行即完成 P0/P1 验收；每步标注首次/重复属性。

## 0. 前置（一次性）

```bash
mkdir -p /root/autodl-tmp/unimate_repro && cd /root/autodl-tmp/unimate_repro
# 仓库（国内直连 GitHub 不稳时的镜像方案）：
git clone https://github.com/Friedrich-M/UniMate.git UniMate || \
git clone https://githubfast.com/Friedrich-M/UniMate.git UniMate
cd UniMate && git log -1 --format=%H   # 记录 commit（本工程基准: b78c7807df7cf4231d4e67f8d0ece29c5e11025b）
```

把本工程的 `scripts/` 放到 `/root/autodl-tmp/unimate_repro/scripts/`（与 `UniMate/` 平级）。
`requirements-5090.txt` 已在仓库根目录（随仓库分发）。

## 1. 首次安装（一次性，约 15–25 分钟）

```bash
conda create -n unimate5090 python=3.10 -y
conda activate unimate5090
cd /root/autodl-tmp/unimate_repro/UniMate
pip install "setuptools<81"
pip install -r requirements-5090.txt --no-build-isolation 2>&1 | tee ../../logs/dependency_install.log
pip freeze | sort > ../../logs/pip_freeze.txt
```

## 2. 环境检查（首次必跑；换机/换镜像后重跑）

```bash
bash scripts/check_environment.sh        # GPU 张量实测，结果落 logs/environment_check.log
```
退出码 0 = PyTorch 正确驱动 RTX 5090。

## 3. 下载模型（一次性，checkpoint 约数 GB）

```bash
bash scripts/download_model.sh           # 自动探测 hf-mirror，落 logs/download_model.log
```
产物：`UniMate/outputs/unimate_uniml3d_f60_v3/{config.json, dataset_stats.npy, checkpoints/checkpoint_step_150000.pt}`。
脚本含 checkpoint `torch.load` 冒烟验证；原始权重只读，不改动。

## 4. 首次最小推理（Smoke Test）

```bash
export CONDA_ENV=unimate5090
bash scripts/run_smoke_test.sh           # Eagle × 1 prompt × 1 rep + 动画导出 + 验证
```
预期产物：`artifacts/eagle/{motions/*.npy, animations/*_fk.mp4, manifest.json, animated/*.glb+fbx}`。
失败排查顺序：模型路径 → GPU 显存（降 `--batch_size`）→ T5 下载（HF_ENDPOINT）→ bpy 导入。

## 5. 完整复现（阶段三+四）

```bash
bash scripts/run_all_examples.sh                    # 3 骨架 × 3 rep + 导出 + 验证
# 资源紧张时：
REPS=1 bash scripts/run_all_examples.sh
```
独立日志：`logs/test_{eagle,unitree_go2,shark,cross_*}.log`。

## 6. 重复推理 / 动画导出（幂等）

- 重复推理：同一 `output_dir` 再跑会在 `manifest.json` 追加一个 run，旧 motion 保留；
- 单独导出：`bash scripts/export_animations.sh [samples_dir...]`（缺省扫 `artifacts/` 全部 manifest）；
- 结果验证：`python scripts/verify_outputs.py --samples artifacts/eagle --require-animated`。

## 7. 收尾

```bash
python scripts/collect_artifacts.py      # 生成 ARTIFACT_MANIFEST.csv
```

## 已知注意点（2026-11-21 实测修订）

1. `CONDA_ENV` 必须设为 `unimate5090`（官方包装脚本默认找 `unimate`）；
2. **仓库 `.sh` 必须是 LF 行尾**——Windows 克隆（autocrlf）会产生 CRLF 导致 bash 报错，
   上传服务器后执行：`find . -name "*.sh" -exec sed -i "s/$//" {} +`；
3. **导出需要 Blender 二进制**（stage-5 脚本硬编码 `blender -b -P`，pip bpy 模块不被它使用）：
   清华镜像下载 `blender-4.0.2-linux-x64.tar.xz` 解压后软链到 PATH，并
   `apt install libsm6 libice6 libxrender1 libxext6 libxfixes3 libxi6 libxkbcommon0 libgl1 libegl1 libglib2.0-0`；
   同时 `export PYTHONPATH=$CONDA_PREFIX/lib/python3.10/site-packages`（本工程 `scripts/common.sh` 已自动处理）；
4. `export HF_ENDPOINT=https://hf-mirror.com`（huggingface.co 直连不通；本工程 common.sh 已默认）；
5. pip 用腾讯/清华镜像（aliyun 源在该实例 403）；大文件断流时循环断点续传重跑即可；
6. **系统盘仅 30G**：安装过程 `pip cache purge && conda clean -a` 至少一次；建议 `HF_HOME` 指向数据盘；
7. AutoDL 无卡模式不能跑推理，只适合做 0–3 步；
8. `bpy` 首次导入较慢（初始化 Blender 运行时），属正常；
9. 不要下载完整 UniML3D（≈88GB）——示例资产自包含，无需数据集。
