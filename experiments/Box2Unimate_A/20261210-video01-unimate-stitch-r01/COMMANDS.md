
# 复现实验

从 ICAN 工作区根目录执行以下 PowerShell 命令。WSL 发行版 Ubuntu-22.04，UniMate 环境使用仓库原始模型入口及本地 T5 缓存。图表和视频用已有 s1bbox 环境；Blender 4.5.10、FFmpeg/FFprobe 9.0 使用 Windows 安装。正式执行及失败日志在 [logs](logs/)。

现有正式档案中，采样和离线阶段要求组输出目录不存在。完整重跑请在工作区同样的目录深度创建独立实验编号，复制本轮 scripts、TASK 和 config/protocol.json，建立 config、inputs、baseline、overlap_blend、conditioned_sliding、comparison 下的 trajectories/keyframes/videos、audit、logs 和 cache。以下命令中修改 $r 指向该实验目录。各阶段按顺序执行，保留两种冒烟和 Dense-42 全序列检查。使用独立标准输出日志名记录实际命令、退出码及时间。此次因默认本地执行服务不可用，命令用逐调用的受限自动审查执行。

## 离线、模型采样与评价

    $r = 'experiments/Box2Unimate_A/20261210-video01-unimate-stitch-r01'
    $LinuxRun = '/mnt/d/Projects/SSH/ican/' + $r
    $envArgs = @('PYTHONDONTWRITEBYTECODE=1','HF_HOME=/home/felix/hf-cache','HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', "XDG_CACHE_HOME=$LinuxRun/cache", "TMPDIR=$LinuxRun/cache", "MPLCONFIGDIR=$LinuxRun/cache")
    $py = '/home/felix/miniconda3/envs/unimate/bin/python'
    $viz = '/home/felix/miniconda3/envs/s1bbox/bin/python'
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/evidence.py" inputs
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/offline.py" smoke
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/offline.py" formal
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/conditioned.py" smoke dense_42
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/conditioned.py" formal dense_42
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/conditioned.py" formal dense_43 sparse_42 sparse_43

在 Dense-42 的 status.json 检查零硬约束残差、371 姿态与重叠 FK 保持后运行其他三组。export.py 使用历史导出入口的世界坐标换算，额外要求 GLB 和 FBX 两种格式的动作帧范围、父节点拓扑和 30 FPS，通过逐帧回读验证。运动控制与连续性在导出后独立评价。

    $Blender = 'C:/Program Files/Blender Foundation/Blender 4.5/blender.exe'
    $env:BLENDER_USER_CONFIG = Join-Path (Resolve-Path $r) 'cache/blender_config'
    $env:BLENDER_USER_SCRIPTS = Join-Path (Resolve-Path $r) 'cache/blender_scripts'
    $env:TEMP = Join-Path (Resolve-Path $r) 'cache'
    $env:TMP = $env:TEMP
    $groups = @('dense_42','dense_43','sparse_42','sparse_43')
    $jobs = foreach ($m in 'overlap_blend','conditioned_sliding') { foreach ($g in $groups) { "$m/$g" } }
    & $Blender -b -t 2 --factory-startup --python-exit-code 2 --python "$r/scripts/export.py" -- @jobs
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/evaluate.py"
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/evidence.py" audit

## 可视化及校验

    $history = 'experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a'
    $roster = [ordered]@{}
    foreach ($g in $groups) {
        $roster[$g + '_hard'] = (Resolve-Path "$history/$g/motion.glb").Path
        $roster[$g + '_blend'] = (Resolve-Path "$r/overlap_blend/$g/motion.glb").Path
        $roster[$g + '_sliding'] = (Resolve-Path "$r/conditioned_sliding/$g/motion.glb").Path
    }
    $roster | ConvertTo-Json | Set-Content "$r/config/mesh_roster.json" -Encoding utf8
    wsl.exe -d Ubuntu-22.04 -e g++ -O3 -shared -fPIC "$r/scripts/raster.cpp" -o "$r/cache/raster.so"
    & $Blender -b -t 2 --factory-startup --python-exit-code 2 --python "$r/scripts/mesh_cache.py" -- "$r/cache" "$r/config/mesh_roster.json"
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $viz -Bu "$r/scripts/visualize.py" video
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $viz -Bu "$r/scripts/visualize.py" plots
    & "$r/scripts/verify_videos.ps1"
    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/evidence.py" manifest

本机验证实际分批执行。离线 Dense-42 先导出，滑窗 Dense-42 单独导出，剩余各方法组批量导出。网格缓存先处理硬切及融合，再处理各滑窗；视频先验证 Dense-42 的 371 帧和 182 帧慢速序列，再处理其他组。额外提前运行 evaluate.py --offline-only 得到阶段性指标，该快照发生在其余融合资产全部回读之前。正式验收使用 comparison/metrics.csv。临时 cache 可由上述命令重建。

## 自带外部条件的长序列入口

external.py 直接接收一个 NPZ。normalized 为使用当前 Mixamo 统计的 [T,52,12] 归一化特征，keep_mask 是同形布尔掩膜，joint_names 按官方 XBot52 的 BFS 顺序。输出组名需为新目录名，权重、图结构、FPS 与当前 Box2UniMate_A 一致。生成任意数量有效特征与 T+1 姿态，自带输入模式独立生成首窗，后续窗直接使用传入的条件和已生成历史。当前验证覆盖 105 帧输入和实际两窗采样，更长时轴的窗口索引通过 421 特征行的切片复核。

    wsl.exe -d Ubuntu-22.04 -- env @envArgs $py -Bu "$r/scripts/external.py" "$r/inputs/external_105_smoke.npz" external_105_repeat --seed 42 --method fk

本轮实测输出标签为 external_105_smoke，并与正式选择冒烟的两份完整归一化模型输出逐元素比较。见 [独立入口复核](audit/reusable_entry.json) 与 [模型日志](logs/external_105_smoke.log)。
