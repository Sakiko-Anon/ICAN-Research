只读交叉核查任务（agy）。**本任务只读：不得创建、修改、删除任何文件，不得运行 GPU 推理或 Blender 渲染。** 只能运行读取类命令（ls、cat、sha256sum、python 只读加载 npy 打印统计）。

实验目录：Windows `D:\Projects\SSH\ican\experiments\MoCapAnything_V2_setup\20261206-camera-3videos-r01`（WSL 路径 /mnt/d/...）。你在 Windows 上运行；需要 Linux 工具或 conda 环境时可用 `wsl -e bash -lc "source /home/felix/miniconda3/etc/profile.d/conda.sh; conda activate mocapanything_v2; python ..."` 只读执行。

请独立核查以下声明，逐条给出 CONFIRMED / REFUTED / CANNOT_VERIFY 及证据（命令与输出摘录）：
1. outputs/mav2_raw_video0{1,2,3}/videos_video0N/Mannequin22#video0N/ 下 pose_pred.npy 形状为 (371,150,3)/(411,150,3)/(362,150,3)，rot6d_pred.npy 帧数相同，均无 NaN/Inf；rot6d_pred.bvh 的 `Frames:` 分别为 371/411/362。
2. inputs/normalized/ 三段视频帧数 371/411/362、分辨率 1080×1920（用 python cv2 或 imageio 只读计数）。
3. 三段推理日志 logs/video0N/infer.log 中出现 `Using device: cuda`、`video2pos2rot_epoch60.pt`、`N frames -> 推理`、`成功 1 / 失败 0`，且无 `[Cap]`、`[Truncate]`、`[Window]` 截断行。
4. config/inference_video0N.yaml 除 image_roots / save_dir 外相同，且均无 eval_seq_len。
5. patches/inference/video2pose2rot.py 与仓库 /mnt/d/Projects/SSH/ican/MoCapAnything_V2/inference/video2pose2rot.py 的差异仅为 MAX_SEQ_LEN 与 check_and_clean_output_dir 相关（对照 patches/video2pose2rot.py.diff）。
6. MANIFEST_SHA256.txt 中三段 pose_pred.npy 与 rot6d_pred.bvh 的哈希与当前文件一致。
7. outputs/blender/video0N/report.json 与 metrics/metrics.csv、comparisons/video0N/timeline_4way.mp4（帧数）、manifest.json（抽查 5 个文件哈希）。outputs/blender/video0N/report.json 帧数与 BVH 帧数一致；outputs/compare/ 中的数字可由其脚本与输入复现性地解释（只读审阅脚本，不运行写文件的脚本）。指出任何被当作精度引用的 wild 模式 MPJPE/EVALMETRIC。
8. 是否存在对 /mnt/d/Projects/SSH/ican/dancingbox、unimate、experiments/Box2Unimate_A、20261205-dance-5060-r05 的写入迹象（看 mtime 是否在 2026-12-06 22:56 之后）。

输出一个 Markdown 表格 + 简短结论。不要写入任何文件。
