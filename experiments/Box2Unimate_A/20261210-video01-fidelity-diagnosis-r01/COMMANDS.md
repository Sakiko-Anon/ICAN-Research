# 复现

在 D:\Projects\SSH\ican 的 PowerShell 执行。输入必须在 [冻结件索引](inputs/frozen_files.json) 和 [历史动画索引](outputs/animation_assets.json) 所列位置可用。Python 3.11.9 需要 NumPy、SciPy、Pillow、Matplotlib。视频使用 FFmpeg/FFprobe 9.0。冻结姿态与掩码均由 CPU 回读，GPU 显存消耗不适用。环境库版本见 config/environment.txt。

## 实际运行入口

    $d = 'experiments/Box2Unimate_A/20261210-video01-fidelity-diagnosis-r01'
    python -B "$d/scripts/source_audit.py" --smoke
    python -B "$d/scripts/source_audit.py"
    python -B "$d/scripts/model_audit.py" --smoke
    python -B "$d/scripts/model_audit.py"
    python -B "$d/scripts/render.py" --smoke
    python -B "$d/scripts/render.py"
    python -B "$d/scripts/verify.py"
    python tools/archive_manifest.py "$d" --write --check

以上命令的实际执行输出位于 logs，顺序为输入审计→历史张量→媒体→资产。正式执行前先确认本轮 RUN 目录仅用于本次归档。复跑请将本轮脚本和配置复制到另一个带新 ID 的平级目录，三个冻结实验的路径与内嵌哈希仍以已归档数据为准。模型运行、人工校正和 C0/C1/C2 未进入本轮命令集。

## 输入与尺度

15 Hz 样本、30 Hz 姿态和模型 370 行特征的关系见 config/protocol.json。真实 BBox 来自 mocap-full-r01/bbox；mogen-comparison 输入副本逐字节一致。旧 M2 的 clean_flags.json 和 ik_motion.npz 只用于回核 82 帧口径。窗口输入的均值与标准差来自 stitch 冻结张量，权重哈希及历史 seed 已登记。本轮读取权重哈希而不加载权重。

## 归档

从实验目录的 manifest.json 核验文件与飞书链接。Git 发布引用为 origin/codex/video01-fidelity-diagnosis-r01。同步范围限定当前实验 ID。

    $id = '20261210-video01-fidelity-diagnosis-r01'
    $ref = 'origin/codex/video01-fidelity-diagnosis-r01'
    python tools/feishu_sync.py --directory $d --dry-run --check-remote --only $id --archive-ref $ref
    python tools/feishu_sync.py --directory $d --only $id --archive-ref $ref

同步完成后回读对应实验记录，核对实验 ID、运行状态、GitHub 报告和云盘档案。源片画面与角色二进制保存在团队云盘及原档案。
