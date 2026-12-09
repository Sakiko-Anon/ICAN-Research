# 只读输入

- 原始相机档案为 `dancingbox/results_5090/camera_tests/video_01`。原视频、归一化视频、Pi3 打包结果和映射表的 SHA256 见 [基础输入哈希](../logs/environment/anchor_hashes.txt)。
- 本轮模型输入为 r01 `intermediate/pi3_shared/images_processed/00000.jpg`–`00067.jpg`。相同编号的 `point_maps/*.npy` 用于几何审计。136 个成员均用原始 `working_dir.tar.gz` 流式读取校验。
- A_v01、B_v01、B_v02a 和 B_v02b 的掩膜、点击、传播日志、每版 68 张历史 PNG 和 PLY、逐对象 XYZ 和置信度 NPY 的原路径和 SHA256 见 [历史文件清单](../audit/source_inventory.json)。B_v01 使用 r01 `archive/B_v01/work_B` 的冻结副本。
- 大文件保留在原本机科研档案。复跑时按照同一仓库相对布局恢复本机档案。