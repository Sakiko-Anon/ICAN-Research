# ICAN 实验档案总索引

[回工作区](../README.md) · [新实验与复跑规范](RUN_TEMPLATE.md) · [机器可读历史索引](runs.json) · [档案验收报告](../docs/archive-acceptance.md) · [飞书实验多维表格](https://gcntfe9jqoe9.feishu.cn/base/GjbQbGa9NaQ9L4sBNF1cvpK0nQf?table=tblRNN5L0v7cYfqD) · [飞书云盘大文件档案总目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/CyfZfN87xlJ8rXdS7oBcwJoYnUf) · [ICAN 科研知识库](https://gcntfe9jqoe9.feishu.cn/wiki/Atppw5f6bi8X8YkBtoBc3K0dn7b)

本目录归档 ICAN 项目全部正式实验的过程配置、输入溯源、运行命令、完整日志、有研究价值的中间产物、量化指标、关键帧预览与文件清单（`manifest.json`）。普通小型文件直接保存在 GitHub；大型二进制产物（GLB/FBX/BVH/MP4/NPZ 等）统一归档于团队飞书云盘，并在各实验 `README.md` 与 `manifest.json` 中保留下载链接、字节大小与 SHA256 校验值。

统计时严格区分两列：**技术链路**（能否加载、推理、导出、Blender 重导入与解码）和 **动作质量**（语义是否合意、同步、连续、接地，含明确解释边界）。

---

## 一、正式实验档案（14 轮标准目录 + 1 个搭建基线）

### 1. UniMate（骨架拓扑修复、长序列扩展与稀疏关键帧插帧消融，7 轮）

| 实验 ID | 实验目标与主题 | 技术链路 | 动作质量与边界 | 实验入口 | 飞书云盘与代表预览 |
|---|---|---|---|---|---|
| `20261204-farm-rig-5060-r01` | Farm Animal Pack 脚链拓扑修复（`Foot -> LowLeg`）与 8 格因子矩阵 Blender 求值蒙皮核验 | 运行完成（PASS） | 修脚链将 p99 边长比从 6.6–12.5 降至 1.43–1.51；`finish 42` 为展示候选（含外部根轨迹与后处理） | [目录](unimate/20261204-farm-rig-5060-r01/) · [README](unimate/20261204-farm-rig-5060-r01/README.md) · [报告](unimate/20261204-farm-rig-5060-r01/kimi-followup/REPORT_zh.md) · [manifest](unimate/20261204-farm-rig-5060-r01/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/XzE0fxtnhlCoOPdYeQsc2zXmneb) · [关键帧](unimate/20261204-farm-rig-5060-r01/kimi-followup/media/Sheep_old_chaintrack_finish_42_keyframes.jpg) |
| `20261204-motion-expansion-5060-r01` | Unitree Go2 与修骨羊 `O=10` 原生长序列扩展（160–310 帧，最长 10.33s） | 5/5 通过 | 有限通过：四动作顺序可辨识、接缝无重置，仍有滑步与局部变速 | [目录](unimate/20261204-motion-expansion-5060-r01/) · [README](unimate/20261204-motion-expansion-5060-r01/README.md) · [报告](unimate/20261204-motion-expansion-5060-r01/REPORT_zh.md) · [manifest](unimate/20261204-motion-expansion-5060-r01/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/JOLRfLszLl9TCFdza6fcp6Oknmf) · [关键帧](unimate/20261204-motion-expansion-5060-r01/media/D_o10_s42_keyframes.jpg) |
| `20261204-sheep-dance-5060-r01` | 修脚链羊 11 段纯文本短动作与跳舞实验（4 prompt + 简化组） | 11/11 核验通过 | 0/11 舞蹈通过；仅 `two_hops_quarter_turn_42` 具两段垂直腾空 | [目录](unimate/20261204-sheep-dance-5060-r01/) · [README](unimate/20261204-sheep-dance-5060-r01/README.md) · [报告](unimate/20261204-sheep-dance-5060-r01/REPORT_zh.md) · [manifest](unimate/20261204-sheep-dance-5060-r01/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/IO7qf53AZlP7iEdQLtVcFtGRnNb) · [关键帧](unimate/20261204-sheep-dance-5060-r01/media/primary_simple_head_tap/primary_two_hops_quarter_turn_42_keyframes.jpg) |
| `20261204-sheep-keyframe-inbetween-5060-r01` | 绵羊两关键帧插帧（`raw` vs ODE 步内根端点对齐 `aligned`）与反事实审计 | 运行完成（PASS） | 端点误差 ≤ 2.5e-8；两端相近站姿歧义下仍有姿态跳变与穿地 | [目录](unimate/20261204-sheep-keyframe-inbetween-5060-r01/) · [README](unimate/20261204-sheep-keyframe-inbetween-5060-r01/README.md) · [报告](unimate/20261204-sheep-keyframe-inbetween-5060-r01/REPORT_zh.md) · [manifest](unimate/20261204-sheep-keyframe-inbetween-5060-r01/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/GxYVfFo4SlmT7mdwoprcBG6znfb) · [关键帧](unimate/20261204-sheep-keyframe-inbetween-5060-r01/media/jump_reference_linear_unimate_keyframes.jpg) |
| `20261204-sheep-natural-jump-5060-r01` | 绵羊自然跳跃 2 / 3 / 5 稀疏关键帧模型采样与确定性分段 SLERP 对照 | 运行完成（PASS） | 模型样本 0/6 通过（零速观察槽致 28 帧孤立钉帧）；最自然为五帧确定性基线 `d_smooth` | [目录](unimate/20261204-sheep-natural-jump-5060-r01/) · [README](unimate/20261204-sheep-natural-jump-5060-r01/README.md) · [报告](unimate/20261204-sheep-natural-jump-5060-r01/REPORT_zh.md) · [manifest](unimate/20261204-sheep-natural-jump-5060-r01/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/UyoHfL3GXlmilcdF2EUcKCSAnHN) · [关键帧](unimate/20261204-sheep-natural-jump-5060-r01/media/best_reference_keyframes.jpg) |
| `20261204-sheep-observed-velocity-ablation-5060-r01` | 五稀疏帧观察物理速度单变量消融（零速 `Z` vs PCHIP 速度估计 `E`） | 运行完成（PASS） | Z/E 两 seed 均不通过；`E43` 改善中段 20–36 帧腾空但末段高飞骤降 | [目录](unimate/20261204-sheep-observed-velocity-ablation-5060-r01/) · [README](unimate/20261204-sheep-observed-velocity-ablation-5060-r01/README.md) · [报告](unimate/20261204-sheep-observed-velocity-ablation-5060-r01/REPORT_zh.md) · [manifest](unimate/20261204-sheep-observed-velocity-ablation-5060-r01/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/XMEBfqeWelUHWhdYHAkcBKH0nhD) · [关键帧](unimate/20261204-sheep-observed-velocity-ablation-5060-r01/media/observed_velocity_seed43_keyframes.jpg) |
| `20261204-sheep-root-height-5060-r01` | 采样内五锚点 PCHIP 连续根高约束单变量对照（`E` vs `H`） | 运行完成（PASS） | 根高峰归位至 28 帧且消除末帧骤降；`H42` 有预跳，`H43` 腿部落地仍未过 | [目录](unimate/20261204-sheep-root-height-5060-r01/) · [README](unimate/20261204-sheep-root-height-5060-r01/README.md) · [报告](unimate/20261204-sheep-root-height-5060-r01/REPORT_zh.md) · [manifest](unimate/20261204-sheep-root-height-5060-r01/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/MF4DfVSHxluEKLd3ld0cd5c0n4f) · [关键帧](unimate/20261204-sheep-root-height-5060-r01/media/root_height_seed42_keyframes.jpg) |

---

### 2. Box2UniMate_A（部件 BBox 几何到 UniMate 长序列适配，1 轮）

| 实验 ID | 实验目标与主题 | 技术链路 | 动作质量与边界 | 实验入口 | 飞书云盘与代表预览 |
|---|---|---|---|---|---|
| `20261204-video01-5060-r01` | `video_01`（371 帧木偶左臂）从 DancingBox BBox 清洗、二骨 IK 到 UniMate Dense/Sparse/Linear 拼接与导出 | M0–M8 全部通过 | 加权轨迹与固定骨长 FK 存在腕目标与骨长取舍；腕/肘为框代理与 IK 估计，待评审验收 | [目录](Box2Unimate_A/20261204-video01-5060-r01/) · [README](Box2Unimate_A/20261204-video01-5060-r01/README.md) · [报告](Box2Unimate_A/20261204-video01-5060-r01/reports/FINAL_REPORT.md) · [manifest](Box2Unimate_A/20261204-video01-5060-r01/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/EFVIf811qljS9udokDucsDDinPg) · [关键帧](Box2Unimate_A/20261204-video01-5060-r01/outputs/animated/comparison_keyframes.jpg) |

---

### 3. MoCapAnything V2（本机 WSL2 CUDA 搭建、跨物种推理、纹理修复与 Web/Dance 验证，基线 + 5 轮）

| 实验 ID | 实验目标与主题 | 技术链路 | 动作质量与边界 | 实验入口 | 飞书云盘与代表预览 |
|---|---|---|---|---|---|
| `MoCapAnything_V2_setup` | 本地 WSL2 CUDA 环境搭建、主权重与 RMBG-1.4 下载及首次冒烟基线 | 运行受阻（13:17 暂停，后续 r01–r05 完成） | 阶段基线，尚未产出导出动作 | [目录](MoCapAnything_V2_setup/) · [README](MoCapAnything_V2_setup/README.md) · [报告](MoCapAnything_V2_setup/delivery/SETUP_REPORT.md) | — |
| `20261205-zoo-smoke-5060-r01` | 官方 Zoo Jaguar（34 帧）单样例 CUDA 推理与 Windows Blender BVH 回读 | 部分通过（WSL Cycles 网格渲染中止） | 39 骨 34 帧 BVH 可读；缺两路网格视频 | [目录](MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/) · [README](MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/README.md) · [报告](MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/REPORT_zh.md) · [manifest](MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/VIMIfgUlqlxIPGdCsEjcXXeBnoe) · [关键帧](MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/outputs/preview_keyframes.jpg) |
| `20261205-demo-5060-r02` | 官方 Zoo 全部 5 条样例批量 CUDA 推理与双视角骨架视频导出 | 部分通过（Windows 反斜杠路径致网格渲染跳过） | 5/5 导出有限值 NPY/BVH 与三栏骨架视频 | [目录](MoCapAnything_V2_setup/20261205-demo-5060-r02/) · [README](MoCapAnything_V2_setup/20261205-demo-5060-r02/README.md) · [报告](MoCapAnything_V2_setup/20261205-demo-5060-r02/REPORT_zh.md) · [manifest](MoCapAnything_V2_setup/20261205-demo-5060-r02/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/Q9fsfh7RRlm0L1dO5kOcMLG9n6c) · [关键帧](MoCapAnything_V2_setup/20261205-demo-5060-r02/outputs/preview_keyframes.jpg) |
| `20261205-full-setup-5060-r03` | Zoo / Obj / Wild 三类官方样例端到端推理与 2000×400 五栏成片渲染 | 运行完成（Jaguar 相对路径未载入贴图呈粉色） | 34/52/60 帧五栏成片完整解码；精度待独立复核 | [目录](MoCapAnything_V2_setup/20261205-full-setup-5060-r03/) · [README](MoCapAnything_V2_setup/20261205-full-setup-5060-r03/README.md) · [报告](MoCapAnything_V2_setup/20261205-full-setup-5060-r03/REPORT_zh.md) · [manifest](MoCapAnything_V2_setup/20261205-full-setup-5060-r03/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/NhNLfN2gplXtOrdM20jcPHLdnuf) · [关键帧](MoCapAnything_V2_setup/20261205-full-setup-5060-r03/outputs/preview_keyframes.jpg) |
| `20261205-local-delivery-5060-r04` | 恢复角色漫反射贴图绝对路径 + 本机 Gradio Web Demo 与 NPY/BVH/GLB 下载包验证 | 运行完成（全部通过） | Jaguar 恢复豹纹五栏成片；15 FPS 预览与 ~30 FPS BVH 跨方法须对齐时间轴 | [目录](MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/) · [README](MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/README.md) · [报告](MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/REPORT_zh.md) · [manifest](MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/NyC8f6PpblVV00dtLrJcKNQjnAg) · [预览图](MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/outputs/zoo/Jaguar-preview.png) |
| `20261205-dance-5060-r05` | FFmpeg `-fps_mode` 兼容包装复验 Dance Anything（`n2.mp4` 到 Jaguar 带音轨成片） | 运行完成（SAM2 90 帧跟踪 + AAC 音轨解码通过） | 音视频技术链路通过；动作迁移质量留待独立评估 | [目录](MoCapAnything_V2_setup/20261205-dance-5060-r05/) · [README](MoCapAnything_V2_setup/20261205-dance-5060-r05/README.md) · [报告](MoCapAnything_V2_setup/20261205-dance-5060-r05/REPORT_zh.md) · [manifest](MoCapAnything_V2_setup/20261205-dance-5060-r05/manifest.json) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/CJoEfCpDUlLtevdjis0cp0d3nRe) · [关键帧](MoCapAnything_V2_setup/20261205-dance-5060-r05/outputs/dance/dance_Jaguar_keyframes.jpg) |

---

### 4. DancingBox（左臂部件遮挡恢复，1 轮）

| 实验 ID | 实验目标与主题 | 技术链路 | 研究结果与边界 | 实验入口 |
|---|---|---|---|---|
| `20261209-video01-arm-split-5060-r02` | video01 左上臂和前臂的 SAM2 多关键帧提示与状态重建 | 本机 RTX 5060 完成三个版本各 68 帧，B_v03b 独立复测哈希一致 | PARTIAL。B_v03b 在 M40–67 无主要双段重叠，M47 起仍有木掌污染，暂缓 CoTracker3。 | [目录](dancingbox/20261209-video01-arm-split-5060-r02/) · [中文报告](dancingbox/20261209-video01-arm-split-5060-r02/REPORT_zh.md) · [三版对照](dancingbox/20261209-video01-arm-split-5060-r02/overlays/comparisons/r02_threshold_masks.png) · [manifest](dancingbox/20261209-video01-arm-split-5060-r02/manifest.json) |

---

## 二、代表性可视化预览（GitHub 原生展示）

### 1. UniMate `20261204-motion-expansion-5060-r01` · 修骨羊步行 ×6（310 帧 / 10.33s）
![D_o10_s42_keyframes](unimate/20261204-motion-expansion-5060-r01/media/D_o10_s42_keyframes.jpg)

### 2. UniMate `20261204-sheep-root-height-5060-r01` · 连续根高约束单变量对照（参考 / E42 / H42）
![root_height_seed42_keyframes](unimate/20261204-sheep-root-height-5060-r01/media/root_height_seed42_keyframes.jpg)

### 3. Box2UniMate_A `20261204-video01-5060-r01` · 原视频 / BBox+IK / Linear / Dense 42 四栏对照
![Box2Unimate_A_comparison](Box2Unimate_A/20261204-video01-5060-r01/outputs/animated/comparison_keyframes.jpg)

### 4. MoCapAnything V2 `20261205-local-delivery-5060-r04` · Jaguar 实纹理五栏成片帧
![Jaguar-preview](MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/outputs/zoo/Jaguar-preview.png)

---

## 三、前期历史实验档案（8 组，详见 `runs.json` 与各模块 `EXPERIMENTS.md`）

| 实验 ID | 模块 | 主题 | 技术链路与质量边界摘要 | 报告与模块索引 | 飞书云盘档案 |
|---|---|---|---|---|---|
| `20261121-unimate-official-5090` | UniMate | 官方示例与跨骨架复现 | 官方推理与导出通过；仅验证示例可运行 | [报告](../unimate/UniMate_Local/reports/00_SUMMARY.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/JiGOfB4fDlgl2tdrrsScbcEmnEt) |
| `20261121-unimate-rin-5060-vs-5090` | UniMate | 远坂凛 FBX 简化与双机对照 | 321→22 骨双机最大差 ≤0.005；裙发刚性化、道具错位 | [报告](../unimate/UniMate_Local/LOCAL_FBX_TEST_REPORT.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/SyZ7fH3bzlCFPHdROA3cHIOWn6e) |
| `20261122-unimate-batch19-5060` | UniMate | 恐龙、鸟、动物包 19 模型批量 | 318 条成功导出；导出成功不等同逐条语义通过 | [报告](../unimate/UniMate_Local/BATCH_GENERATION_REPORT.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/F9OEf3g2KlRVZWd2HPTcayRtnOd) |
| `20261202-unimate-alpaca-ab` | UniMate | Alpaca 43 / 34 骨删骨 A/B 诊断 | 删辅助骨致 7 关节变叶节点丢旋转，映回不可恢复 | [报告](../unimate/UniMate_Local/assets/alpaca_diagnosis/ALPACA_RIG_DIAGNOSIS.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/RIDffLW8NluYTsdesXncEr7unNd) |
| `20261202-unimate-farm7` | UniMate | Farm Animal Pack 七模型 / 21 动作 | 21 条导出与总览场景通过；部分滑步、Sheep 跳跃未落地 | [报告](../unimate/UniMate_Local/reports/FARM_ANIMAL_UNIMATE_TEST_REPORT.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/PwZtfPm0Nlt2VxduKQ0c5UVdnve) |
| `20261122-dancingbox-local5060` | DancingBox | 本机 RTX 5060 降载冒烟与端到端 | Pi3 interval=4 端到端 30 帧跑通；不与 5090 全帧直接横比 | [报告](../dancingbox/reports/TEST_REPORT.md) · [索引](../dancingbox/EXPERIMENTS.md) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/GO7bfQntol5ehJdyFOtc7iwkn0c) |
| `20261122-dancingbox-official-arm5090` | DancingBox | 官方举臂、10 候选 BVH 与双角色绑定 | 117 帧保留与 CesiumMan/UBC 绑定通过；绑定成功不等于控制准确 | [报告](../dancingbox/results_5090/FINAL_TEST_REPORT.md) · [索引](../dancingbox/EXPERIMENTS.md) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/YkzufIJzxlly55dV4uWcZ4QZnbf) |
| `20261203-dancingbox-camera3-5090` | DancingBox | 自录 3 段木偶视频（左臂、左腿、多肢） | 3 段回传与对比完成；01 跳变、02 最佳仍有附加动作、03 大量零帧 | [报告](../dancingbox/results_5090/camera_tests/CAMERA_TEST_REPORT.md) · [README](../dancingbox/results_5090/camera_tests/README.md) | [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/KvUHfwlwGlkNSTdl1OgcDE0HnPc) |

---

## 四、新建实验与清单维护工具

- 新增实验请复制 [unimate/_template](unimate/_template/) 或 [dancingbox/_template](dancingbox/_template/)，遵循 [RUN_TEMPLATE.md](RUN_TEMPLATE.md)。
- 刷新并检查全部正式实验 `manifest.json`：
  ```bash
  python tools/archive_manifest.py --all --write --check
  ```
- 推送 GitHub 后同步飞书多维表格：
  ```bash
  python tools/feishu_sync.py --dry-run --check-remote
  python tools/feishu_sync.py
  ```
