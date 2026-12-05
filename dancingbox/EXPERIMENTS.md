# DancingBox 历史实验索引

[全项目索引](../experiments/README.md) · [新跑目录与模板](../experiments/dancingbox/README.md)

按原报告记录。历史脚本路径保持不变，不在旧结果目录原地复跑。

## 本机降载、官方 BBox 冒烟与端到端

- ID：`20261122-dancingbox-local5060`
- 环境：本机 WSL2 RTX 5060（8 GB）
- 技术链路：MoGen 官方 BBox 测试与降载的 RGB → BBox → 动作 → BVH 分别完成；Pi3 interval=4，端到端 30 帧。
- 动作质量：用于核对本机链路；不要与 5090 的全帧结果直接横比。
- 复跑前：先采用已有 BBox 验证 MoGen；如需重新捕捉，按同一报告记录 interval、清晰度和内存限制，输出到新 run。
- 入口：[环境搭建](../dancingbox/reports/SETUP_REPORT.md) · [本机测试＋复现命令](../dancingbox/reports/TEST_REPORT.md) · [MoGen 冒烟产物](../dancingbox/results) · [本机端到端产物](../dancingbox/results_e2e) · [本机 BBox](../dancingbox/DancingBox/results/working_dir_008593amraiseArm/bboxs/bboxs.npy)

## 官方举臂、候选 BVH 与双角色绑定

- ID：`20261122-dancingbox-official-arm5090`
- 环境：AutoDL RTX 5090；本地为回传结果
- 技术链路：输入 123 帧，处理保留 117 帧；10 个 BVH 候选；CesiumMan、UBC 绑定与对比输出。
- 动作质量：适合作为工程基线；不把可导出或绑定成功当成控制准确。
- 复跑前：远端环境与本机脚本不同；旧 p2_mocap.sh 会先删除其指定的旧工作目录，不能原地运行。先用历史 BBox 跑独立 MoGen 对照。
- 入口：[远端准备报告](../dancingbox/reports/REMOTE_SETUP_REPORT.md) · [最终测试报告](../dancingbox/results_5090/FINAL_TEST_REPORT.md) · [官方视频](../dancingbox/results_5090/input/008593amraiseArm.mp4) · [四画面对比](../dancingbox/results_5090/comparison_4way.mp4) · [候选及 BVH](../dancingbox/results_5090/motion) · [绑定排查历史](../dancingbox/retarget_test)

## 自录 3 段木偶视频：左臂、左腿、多肢

- ID：`20261203-dancingbox-camera3-5090`
- 环境：AutoDL RTX 5090；本机审查和归档
- 技术链路：3 段 MoCap 与各 10 个候选、6 组角色输出；报告记录回传、回导入、对比时间轴与归档验证。
- 动作质量：01 左臂存在跳变；02 左腿三段中最好，仍有附加动作；03 双臂大量零帧，链路运行完成不代表完整捕捉。
- 复跑前：逐段复用各自点击标注和采样参数，不混用。01/02 的 MoCap 为 15 FPS，03 为 30 FPS，MoGen 原生 20 FPS；按帧映射同步。旧 camera_mocap.sh 先清空固定工作目录，需隔离。
- 入口：[最终报告](../dancingbox/results_5090/camera_tests/CAMERA_TEST_REPORT.md) · [原交付索引](../dancingbox/results_5090/camera_tests/README.md) · [三段总览](../dancingbox/results_5090/camera_tests/overview/all_videos_comparison.mp4) · [本地原始视频目录](../dancingbox/Assets/Camera) · [video 01](../dancingbox/results_5090/camera_tests/video_01) · [video 02](../dancingbox/results_5090/camera_tests/video_02) · [video 03](../dancingbox/results_5090/camera_tests/video_03) · [检查结果](../dancingbox/results_5090/camera_tests/validation.json) · [归档检查](../dancingbox/results_5090/camera_tests/archive_validation.json) · [脚本快照](../dancingbox/results_5090/camera_tests/overview/experiment_scripts.tar.gz) · [本地验收入口](../dancingbox/results_5090/scripts/camera_local_validate.py)
