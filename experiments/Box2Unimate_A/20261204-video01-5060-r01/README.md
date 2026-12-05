# 20261204-video01-5060-r01 · Box2Unimate_A 长序列框几何适配与补全（video_01）

> 状态：`运行完成` | 模块：`Box2UniMate_A`

## 1. 实验目标

以同一次 `video_01`（371 帧木偶左臂抬起与放下）运行检验从 DancingBox 部件 BBox 几何到 UniMate 长序列补全及动画交付的技术链路，涵盖源帧映射、BBox 清洗、二骨 IK、UniMate 特征适配、Dense/Sparse/Linear 对照生成、重叠拼接、固定骨长导出回读与量化评估。

## 2. 实验状态

- 技术链路：`运行完成`（M0–M8 八阶段通过本地结构、回读与视频解码校验，见 [`logs/m8_status.json`](logs/m8_status.json)）。
- 动作质量 / 验收边界：`待验收`（加权轨迹与固定骨长 FK 存在腕目标保持与骨长约束取舍；腕/肘为框中心代理与二骨 IK 估计，缺乏独立真值，不预设胜者）。

## 3. 执行环境

- 主机 / GPU：WSL Ubuntu 22.04，NVIDIA RTX 5060 Laptop GPU（M4 CUDA 峰值 allocated 454 MB / reserved 539 MB；M7/M8 CPU 审计）
- 环境栈：Conda `unimate`、PyTorch 2.8.0+cu128、conda `bpy`、FFmpeg
- 共享权重：`checkpoint_step_150000.pt`（SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`）

## 4. 实验流程

1. **M0–M1 源审计与几何清洗**（`scripts/m0_audit.py`、`scripts/m1_geometry.py`）：对齐 371 帧视频与 186 帧 MoCap BBox，诊断左臂 MoCap 147/167 跳变并输出 30 fps Raw/Clean 轨迹。
2. **M2–M3 二骨 IK 与特征适配**（`scripts/m2_ik.py`、`scripts/m3_features.py`）：尺度拟合 `0.496558`，生成 `370×22×12` 规范化特征并通过官方 RIC/FK 往返校验。
3. **Smoke 与 M4 窗口采样**（`scripts/run_smoke.sh`、`scripts/run_m4.sh`）：60 帧窗口、15 帧重叠、CFG 3.0、Euler 50 步，运行 Dense/Sparse × seed 42/43 共 32 个窗口及 Linear 基线。
4. **M5–M6 拼接与导出回读**（`scripts/run_m5.sh`、`scripts/run_m6.sh`）：拼接 371 帧序列，导出 4 个 GLB、2 个 FBX 并完成 Blender 回读与四栏对比视频合成。
5. **M7–M8 指标汇总与完整性核验**（`scripts/m7_metrics.py`、`scripts/verify_all.py`）：生成 [`metrics.csv`](metrics.csv) 并校验全部产物与哈希。

## 5. 阶段结果

| 阶段 | 结果摘要 | 证据与报告 |
|---|---|---|
| M0–M1 几何清洗 | 检出左臂 MoCap 147 异常步长 1.127 并标记替换 | [`reports/M0_REPORT.md`](reports/M0_REPORT.md) · [`reports/M1_REPORT.md`](reports/M1_REPORT.md) |
| M2 二骨 IK | 预裁剪目标腕最大距离 0.0515，骨长误差 1.59e-8 | [`reports/M2_REPORT.md`](reports/M2_REPORT.md) |
| M3 特征往返 | 官方 RIC/FK 误差 2.78e-17 / 2.15e-8（< 1e-4） | [`reports/M3_REPORT.md`](reports/M3_REPORT.md) |
| M4–M5 采样拼接 | 32 次窗口保留通道归一化误差 0；5 条序列满 371 帧 | [`reports/M4_REPORT.md`](reports/M4_REPORT.md) · [`reports/M5_REPORT.md`](reports/M5_REPORT.md) |
| M6–M8 导出与审计 | 4 GLB + 2 FBX 回读通过；M7 八项门槛与 M8 校验通过 | [`reports/M6_REPORT.md`](reports/M6_REPORT.md) · [`reports/M7_REPORT.md`](reports/M7_REPORT.md) · [`metrics.csv`](metrics.csv) |

## 6. 最终产物

- 量化指标与清单：[`metrics.csv`](metrics.csv) · [`RUN_MANIFEST.json`](RUN_MANIFEST.json) · [`SHA256SUMS.txt`](SHA256SUMS.txt) · [`FAILURES.md`](FAILURES.md)
- 动画与对比视频（大文件归档于飞书云盘）：
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/EFVIf811qljS9udokDucsDDinPg)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `Box2Unimate_A_comparison.mp4` | 2.37 MB (2,485,684 B) | `a84df6d0a85c5257efcd461cca269bc3bdcc19039d425a00452d4b25ef155598` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Bd68bJ7U7ofgq0xbVa8cm59knVg) |
| `Box2Unimate_A_dense_seed42.fbx` | 15.26 MB (15,999,740 B) | `25819ae8b3ae96698d00c246f50f1e3230a9c5fc99fe25b700c6a16e476ddd71` | [下载](https://gcntfe9jqoe9.feishu.cn/file/V7t3bFU8lognxwxsWyScbbHgnch) |
| `Box2Unimate_A_dense_seed42.glb.zip` | 16.22 MB (17,004,216 B) | `ade643d04b6c360a7cbdc4f08259934c6563c9895e4e6d7cf8e3571fa629c687` | [下载](https://gcntfe9jqoe9.feishu.cn/file/JIhVbu8R9o2MYOxkS08cHAvBntn) |
| `Box2Unimate_A_dense_seed43.glb.zip` | 16.22 MB (17,005,521 B) | `ecf05d8acb4b1e3fdf7df50a0ed295d907769e08268eac3d2e9c8e2773502710` | [下载](https://gcntfe9jqoe9.feishu.cn/file/CqkWbJJi9oV7fvxa64OcFVudngh) |
| `Box2Unimate_A_r01_intermediate_all_part01.zip` | 10.34 MB (10,844,454 B) | `6e4a47c84934ef7b2dfd59c73cc1675b25d3a5e93a2597e9a09c89826dbc80f4` | [下载](https://gcntfe9jqoe9.feishu.cn/file/VUtvbk53fosyAzxFL2qcuVyMnLd) |
| `Box2Unimate_A_r01_intermediate_all_part02.zip` | 6.76 MB (7,088,059 B) | `b49c6ae8892726d19492042dd48910723c78849efe14afd8833a215c3f993012` | [下载](https://gcntfe9jqoe9.feishu.cn/file/SDDEbZhFBoHTdPx9z58cjPRJnGh) |
| `Box2Unimate_A_r01_intermediate_all_part03.zip` | 6.79 MB (7,123,856 B) | `48c600c084c74b9a458a1bf5c1561d41f95b58a8c385d51f0f6141a7f20e6799` | [下载](https://gcntfe9jqoe9.feishu.cn/file/YnKGbo5IBocpTlx9Krbcg6Qznzd) |
| `Box2Unimate_A_r01_intermediate_all_part04.zip` | 6.78 MB (7,109,075 B) | `ace2dc7faca20d7b15fdd745be8134790beafbddf54de465b58824037865b019` | [下载](https://gcntfe9jqoe9.feishu.cn/file/ItgabLN4qoiwYZxurf3cwC2nnZf) |
| `Box2Unimate_A_r01_intermediate_all_part05.zip` | 6.78 MB (7,106,512 B) | `802933a59a0bf222ff971b2d945d4b764fbf3bfe0c32a114ccf13b317a06e225` | [下载](https://gcntfe9jqoe9.feishu.cn/file/TE1HboBj2oSYkTxLrmHc9Agknlf) |
| `Box2Unimate_A_r01_intermediate_all_part06.zip` | 7.14 MB (7,485,797 B) | `6b7ab1c009a38ef46f120532ffb6d71dd8e080d8b7f2d14943e1a230e10a0b12` | [下载](https://gcntfe9jqoe9.feishu.cn/file/QdxLbdHwIo4vc6xIVeNc5JlJn4d) |
| `Box2Unimate_A_r01_intermediate_all_part07.zip` | 5.41 MB (5,673,502 B) | `265e199c9c32c824b3d1f153dcf0bcdf80f6655ea21e5b1a044afc119072adac` | [下载](https://gcntfe9jqoe9.feishu.cn/file/J6pabi5Ggoy3RxxS1fbc3RX6nVu) |
| `Box2Unimate_A_r01_intermediate_all_part08.zip` | 10.38 MB (10,886,637 B) | `7f8211411bf80c7588ee04fa31cff7758501c007653e49cdb3eac88d363bd570` | [下载](https://gcntfe9jqoe9.feishu.cn/file/XtZGbe0WvosA8CxhyZ7cW4M5ndd) |
| `Box2Unimate_A_r01_intermediate_all_part09.zip` | 8.08 MB (8,474,671 B) | `220a07c77ab4df53d17ce0d9676adde902eb601cd3b97e33e6d3f1c5086705d3` | [下载](https://gcntfe9jqoe9.feishu.cn/file/NnSbbmBr7odLSPxoI22cv8TWnHb) |
| `Box2Unimate_A_r01_outputs_arrays_and_textures.zip` | 10.78 MB (11,299,647 B) | `023dbece6fa0b83f4e09b8ca4ac64b07e39ff1ce786300f975d9010a58be9a35` | [下载](https://gcntfe9jqoe9.feishu.cn/file/BZAfb9KVboHrfDxlILTcVqUwnoC) |
| `Box2Unimate_A_sparse_seed42.fbx` | 15.26 MB (15,996,092 B) | `14a56f6eb890815d04510ae189092ad93840a92a6ba3efd68d48bb05ab472289` | [下载](https://gcntfe9jqoe9.feishu.cn/file/BswybluPDoIjLgxMFgUcgXvGnTb) |
| `Box2Unimate_A_sparse_seed42.glb.zip` | 16.22 MB (17,002,792 B) | `e5002618a49bc8fbce68015fabc25b6f7a18b784e5c7d876f525aa01f91652c0` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Q5B5bs65ro5SjpxYc5YchmPnnkh) |
| `Box2Unimate_A_sparse_seed43.glb.zip` | 16.22 MB (17,004,826 B) | `cc803e92c5e4c0afb3983155977a054553df04d065914df829b200f04eb5d8c7` | [下载](https://gcntfe9jqoe9.feishu.cn/file/MDpIbJ790odqCkxTwBrccnqun9c) |
| `bbox_3d_preview.mp4` | 796.2 KB (815,282 B) | `0a9502f77c73aefdc9e8450683f4c16f20dc89eefeb55dcb3b262e1685bb6fba` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Z7NebcYyXop0SsxqrtdcIdnnnvd) |
| `bbox_overlay.mp4` | 17.13 MB (17,961,184 B) | `1cbd2e8139a7b51d2b5cc1178cfd988752a71ac4cba9d27bc135260c63f5c960` | [下载](https://gcntfe9jqoe9.feishu.cn/file/L3VYbV37Ro67utxlUS4c3ZSHn3d) |
| `m2_ik_skeleton.mp4` | 224.1 KB (229,470 B) | `88aa124345a9c44014193533c0408104aaa3fa4c2715f4e9fa9ee9922e2cf23d` | [下载](https://gcntfe9jqoe9.feishu.cn/file/RrGjbkzHmoWydFxGnNdcPSfYnlg) |
| `mask_track_overlay.mp4` | 14.43 MB (15,130,104 B) | `1c6c00f787131c9bf6b4c16bbb9fb78cd79d3b2ff364cf6e178a805f06969eab` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Hcb1blWehoXtpzxKW9Jc37Tbneg) |

## 7. 预览链接

### 四栏同步对比关键帧（原视频 / BBox+IK / Linear / Dense 42 FK）
![comparison_keyframes](outputs/animated/comparison_keyframes.jpg)

### M1 BBox 轨迹与跳变诊断
![m1_raw_clean_steps](visualizations/m1_raw_clean_steps.png)

### M2 二骨 IK 关键帧
![m2_ik_keyframes](visualizations/m2_ik_keyframes.png)

## 8. 实验报告及复现入口

- [完整最终报告](reports/FINAL_REPORT.md) · [标准报告入口](REPORT_zh.md) · [失败案例记录](FAILURES.md)
- [复现命令](commands.md) · [PowerShell 入口](run_box2unimate_a.ps1)
- [运行清单](RUN_MANIFEST.json) · [实验档案清单](manifest.json)
