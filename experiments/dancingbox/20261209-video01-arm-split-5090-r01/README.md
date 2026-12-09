# 20261209-video01-arm-split-5090-r01 · DancingBox 左上臂／左前臂分段标注（冒烟）

> 状态：`本机冒烟 PARTIAL，正式验收待复核` | 模块：`DancingBox` | 任务：ENG-8 / 20261209-video01-arm-split-5090-r01

## 1. 实验目标

在 video01 上把整条左臂拆成左上臂与左前臂两个 SAM2 对象，先完成本机 68 样本冒烟，验证首帧能否分开且传播不串段。冒烟通过后由小此通知 Master 开远端 5090，再做 186 全量。

## 2. 对照

- **A**：ID 0 桌面、1 躯干、2 整条左臂（复制原 clicks.json）
- **B**：ID 0/1 同 A；ID 2 左上臂、ID 3 左前臂

## 3. 环境

- 主机：LAPTOP-J64JUG31（WSL2 Ubuntu 22.04.5），RTX 5060 Laptop 8GB
- Conda：`s1bbox`
- SAM2：`sam2.1_hiera_large.pt` + `configs/sam2.1/sam2.1_hiera_l.yaml`
- 代码：只读使用 `DancingBox/step1_bbox/sam2/testSAM2.py`；实验脚本在本目录 `scripts/`

## 4. 输入

- 只读源：`dancingbox/results_5090/camera_tests/video_01/input` 与 `mocap/working_dir.tar.gz`
- 本轮 Pi3：从成功目录 `working_dir_camera_video_01` 提取 mocap 0–67 的 `images_processed/` + `point_maps/` 到 `intermediate/pi3_shared/`，再复制到 `work_A` / `work_B`
- 哈希见 `inputs/hashes.txt`

## 5. 复现入口

- [COMMANDS.md](COMMANDS.md)
- [TASK.md](TASK.md)

- [冒烟结果与核对证据](logs/SMOKE_SUMMARY.md)
- [产物索引](outputs/README.md)
