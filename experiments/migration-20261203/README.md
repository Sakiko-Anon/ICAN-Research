# ICAN 工作区迁移与独立验收

从 Windows PowerShell 切到项目根目录。日常先打开历史索引，再预检一个新实验名。

```powershell
Set-Location D:\Projects\SSH\ican
Invoke-Item experiments/README.md
python -B experiments/replay.py unimate 20261203-eagle-local-r01
python -B experiments/replay.py dancingbox 20261203-jump-local-r01
python -B experiments/migration-20261203/check.py
```

两个预检均只读，输出实验配置、源代码工作目录、完整参数和预期输出位置。检查本地资源首字节，不加载模型。已有名称必须换用下一序号。专用入口统一为 replay.py 的两个子项目参数。

## 本机 WSL 复跑

下列命令供需要重新推理时使用，要求历史报告中的本机环境、离线模型缓存及相应硬件可用。每条仅运行对应的采样阶段。在 WSL Bash 中运行。

```bash
cd /mnt/d/Projects/SSH/ican
source ~/miniconda3/etc/profile.d/conda.sh
conda activate unimate
HF_HOME="$HOME/hf-cache" PYTHONPATH="$CONDA_PREFIX/lib/python3.10/site-packages" python -B experiments/replay.py unimate 20261203-eagle-local-r01 --execute
conda activate s2motion
python -B experiments/replay.py dancingbox 20261203-jump-local-r01 --execute
```

## 前后结构与职责

迁移前一级目录、文件大小和属性在 [before.csv](before.csv)。迁移后结构在 [after.csv](after.csv)。两个项目原来的数据、代码、日志、结果各有自己的历史路径。活动层按以下方式使用：

|用途|UniMate|DancingBox|
|---|---|---|
|只读输入|UniMate_Local/UniMate/assets/examples/eagle，使用 cond.npy 和 annotation.json|DancingBox/examples/ASingleBoxJumpping/bboxs.npy|
|研究代码|UniMate_Local/UniMate 中的 unimate.inference.sample|DancingBox/step2_motion 中的 sample.custom_generate_sequence|
|预检和采样配置|[Eagle 单次采样](../unimate/smoke.json)|[官方 BBox 单次 MoGen](../dancingbox/smoke.json)|
|历史报告和评估|[UniMate 索引](../../unimate/EXPERIMENTS.md)|[DancingBox 索引](../../dancingbox/EXPERIMENTS.md)|

输入及研究代码的表内路径相对于对应项目。权重位置见两份配置的 required 数组。新运行独占创建 experiments/<项目>/<run_id>/，以 run.json 保存当次配置、命令及工作目录，logs/sample.log 保存合并输出，logs/exit-code.txt 保存进程退出码，outputs/ 内存放样本。失败实例保留供定位。复杂多阶段实验仍可使用原有 _template。推理结束后另行记录动作质量与导出结果。

## 迁移、取舍与回退

七个 run_dbg*.sh 总计不足 3 KB，源码均先切换到固定 DancingBox 工作目录，内部输入不依赖脚本所在位置。在两项目和 experiments 的 Markdown、Shell、Python、JSON 中检索文件名，未发现调用者。逐个归入 dancingbox/historical-diagnostics，脚本原字节及原目标见 [moves.csv](moves.csv)。其中 run_dbg5.sh 写历史诊断文本，整组仅作历史记录。其他散落脚本涉及远端、下载、固定目录、模型处理或历史报告引用。UniMate work_tmp 是 Alpaca 脚本和 batch_manifest.json 的已登记位置。保留这些路径，用项目索引及两份可执行配置直接指向所需资源。

根 README 的迁移前副本为 README.before.txt。回退时先停止新入口的使用，从根目录执行以下 PowerShell，按行校验并恢复脚本。遇到不符就停止核对。

```powershell
foreach ($r in (Import-Csv experiments/migration-20261203/moves.csv)) {
    if ((Test-Path -LiteralPath $r.old) -or ((Get-FileHash -LiteralPath $r.new).Hash -ne $r.sha256)) { throw "路径或哈希冲突 $($r.old)" }
    Move-Item -LiteralPath $r.new -Destination $r.old
}
```

根 README 只需撤去末尾“本机采样与验收”一节，可与原副本逐字核对。新增文件为 experiments/replay.py、两个项目的 smoke.json、本迁移目录内的说明、清单、校验脚本、校验输出和 README 备份。回退时可将这些新增材料一并归档；后续用户运行的数据单独保留。

## 参考依据

- 按输入、处理代码和结果区分职责，保留只读输入的稳定位置，省去模板安装与大资产复制。[DrivenData 目录结构](https://cookiecutter-data-science.drivendata.org/#directory-structure)
- 每个项目保留独立目录，复跑驱动统一记录处理步骤，复用已有研究代码。[Wilson 等，Project organization](https://doi.org/10.1371/journal.pcbi.1005510)
- 分开查看参考实现、执行配置和结果证据；此处沿用既有报告、指标和历史实验索引，没有引入基准测试框架。[MLCommons Training](https://github.com/mlcommons/training)

## 验收范围

[check.py](check.py) 按顺序检查机器清单、导航链接、迁移哈希、两个项目的默认预检、历史路径拒绝和同名拒绝。[check-output.txt](check-output.txt) 保存实测记录。重名测试独占创建并移除一个空的新实验目录。读取检查覆盖每份索引文件的首字节或目录存在性，未对大型媒体完整解码。未执行 GPU、WSL 环境加载、模型采样、导出、动作质量评估或远端任务。模型依赖和离线缓存运行时兼容性仍需实际推理确认。