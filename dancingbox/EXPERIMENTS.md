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
## 历史实验飞书云盘大文件索引

| 实验 ID | 云盘目录 | 文件名 | 大小 | SHA256 | 链接 |
|---|---|---|---:|---|---|
| `20261122-dancingbox-local5060` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/GO7bfQntol5ehJdyFOtc7iwkn0c) | `e2e_sample00_rep00.mp4` | 7.2 KB (7,420 B) | `13c6e9e0517479c601135404a96dc197c0753cc827d9f808a64dbf8be04a2b0c` | [下载](https://gcntfe9jqoe9.feishu.cn/file/XhJxbDfshosv5OxGNKUcBe7Wnmh) |
| `20261122-dancingbox-local5060` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/GO7bfQntol5ehJdyFOtc7iwkn0c) | `mogen_smoke_sample00_rep00.mp4` | 16.9 KB (17,263 B) | `f5e330be6a0dff68f4a43a4f49f39c05c8c67337be2975050a3f3ac43b89885d` | [下载](https://gcntfe9jqoe9.feishu.cn/file/JF24b8PdgonEwyxGeGNcGeTAn5b) |
| `20261122-dancingbox-official-arm5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/YkzufIJzxlly55dV4uWcZ4QZnbf) | `008593amraiseArm.mp4` | 986.6 KB (1,010,239 B) | `5169acd4a83637bf3471249a9ff0e8a0e3a1f724897d19ddf8128e0f34f8d3c0` | [下载](https://gcntfe9jqoe9.feishu.cn/file/HbY4bz8IuomrUcxm6TlcvXdknYT) |
| `20261122-dancingbox-official-arm5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/YkzufIJzxlly55dV4uWcZ4QZnbf) | `comparison_4way.mp4` | 228.2 KB (233,630 B) | `ba42c646707fbae4d94ecc913ba41813bd2cf4cf641ff8c13c2d69d98eb2304d` | [下载](https://gcntfe9jqoe9.feishu.cn/file/SxfXbfXrkoSBNKxWvSGc4Pvtnph) |
| `20261203-dancingbox-camera3-5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/KvUHfwlwGlkNSTdl1OgcDE0HnPc) | `VID_20261203_183137_video01.mp4.zip.001` | 18.00 MB (18,874,368 B) | `adc91c702bbef7ab1bdfd19a8a09c5ed7b472c2bcb23df6e53c95e65add933be` | [下载](https://gcntfe9jqoe9.feishu.cn/file/WDREbgkgsoJr94xINSmcGS5CnEf) |
| `20261203-dancingbox-camera3-5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/KvUHfwlwGlkNSTdl1OgcDE0HnPc) | `VID_20261203_183137_video01.mp4.zip.002` | 6.60 MB (6,924,096 B) | `f854fdace13066adc7b1c2653ea53445fff02be44cff81b695b318e4c434bc00` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Ng8LbtjglogavPxaDfacOZpJnpb) |
| `20261203-dancingbox-camera3-5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/KvUHfwlwGlkNSTdl1OgcDE0HnPc) | `VID_20261203_183244_video02.mp4.zip.001` | 18.00 MB (18,874,368 B) | `0775f103ccc8c12533cc9940345ae042445e8653380f7ac59e255da16d27d36f` | [下载](https://gcntfe9jqoe9.feishu.cn/file/MoLSbzixtoeVqGxJH8XcdKT8nwb) |
| `20261203-dancingbox-camera3-5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/KvUHfwlwGlkNSTdl1OgcDE0HnPc) | `VID_20261203_183244_video02.mp4.zip.002` | 8.41 MB (8,815,840 B) | `8d7719c1a196c7ccf4c649ef6e812ed8076f7dad332ec017282406aad0eaf74e` | [下载](https://gcntfe9jqoe9.feishu.cn/file/UJeBbQcx6opJnDxhbTBcPmI2nAv) |
| `20261203-dancingbox-camera3-5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/KvUHfwlwGlkNSTdl1OgcDE0HnPc) | `VID_20261203_183359_video03.mp4.zip.001` | 18.00 MB (18,874,368 B) | `dbf912391981ad2166620d1b214d3913f23595768f8a916ebf8e0913326449e5` | [下载](https://gcntfe9jqoe9.feishu.cn/file/BNebbN9dWovCBGxqnOqcd2Runqe) |
| `20261203-dancingbox-camera3-5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/KvUHfwlwGlkNSTdl1OgcDE0HnPc) | `VID_20261203_183359_video03.mp4.zip.002` | 6.63 MB (6,953,763 B) | `cc4a228274107afa205d6860844f2df14f3b84f3641d21024bcc9e811d03d325` | [下载](https://gcntfe9jqoe9.feishu.cn/file/QQbKbrBvhoUHCfxk7ifcQKzOnSg) |
| `20261203-dancingbox-camera3-5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/KvUHfwlwGlkNSTdl1OgcDE0HnPc) | `all_videos_comparison.mp4` | 2.37 MB (2,482,782 B) | `4b650cb9d9af45bd0bbc8bc428f356ae30f3961638d5dededf0e41f828456eec` | [下载](https://gcntfe9jqoe9.feishu.cn/file/MU3jbvUdToagTDxxZR8csFAOnhf) |
