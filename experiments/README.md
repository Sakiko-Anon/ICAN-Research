# ICAN 实验档案总索引

[回工作区首页](../README.md) · [新实验与复跑规范](RUN_TEMPLATE.md) · [机器可读历史索引](runs.json) · [飞书实验多维表格](https://gcntfe9jqoe9.feishu.cn/base/GjbQbGa9NaQ9L4sBNF1cvpK0nQf?table=tblRNN5L0v7cYfqD) · [飞书云盘大文件总目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/CyfZfN87xlJ8rXdS7oBcwJoYnUf) · [ICAN 科研知识库](https://gcntfe9jqoe9.feishu.cn/wiki/Atppw5f6bi8X8YkBtoBc3K0dn7b)

本索引汇总 ICAN 项目截至 **2026-12-26** 的全部 **43 项实验记录**（**34 轮正式 `YYYYMMDD-*` 实验目录 + 1 个搭建基线 + 8 组不重叠的早期历史档案**；`runs.json` 中共 9 条，其中 `20261204-motion-expansion-5060-r01` 已在正式目录统计）。普通文本、脚本、指标与代表性预览图保存在 GitHub；大型二进制产物（GLB/FBX/BVH/MP4/NPZ/BLEND 等）保留在本地受控工作区或团队飞书云盘，并在各实验 `manifest.json` 中记录大小与 SHA256。

阅读与验收时严格区分两栏：**技术链路**（程序是否完整跑通、导出与回读是否正常）与 **研究结果与边界**（动作质量或定位结论是否达到目标，以及尚存局限），不把“链路跑通”等同于“目标实现”。

---

## 一、正式实验档案（34 轮标准目录 + 1 个搭建基线）

### 1. DancingBox（左臂上下段拆分、遮挡恢复与全长 MoCap，5 轮）

| 实验 ID | 做了什么 | 技术链路 | 研究结果与边界 | 报告与产物入口 |
|---|---|---|---|---|
| `20261209-video01-arm-split-5090-r01` | 在 `video_01` 前 68 帧（实际于本机 5060 冒烟）将左臂拆成左上臂/左前臂两个 SAM2 对象，与整臂做对照 | PASS（A/B 各 68 帧跑通，无 OOM） | **PARTIAL**：首帧完全分开（重叠 0 px），但仅靠首帧提示传播时，前臂在 M20–35 连续掉段 16 帧、32/68 帧上下臂串段重叠，不能直接放量跑全序列 | [目录](dancingbox/20261209-video01-arm-split-5090-r01/) · [报告](dancingbox/20261209-video01-arm-split-5090-r01/REPORT_zh.md) · [预览](dancingbox/20261209-video01-arm-split-5090-r01/outputs/overlays/first_frame/B_v01_frame0_arm_split.png) |
| `20261209-video01-arm-split-5060-r02` | 逐帧审计 M20–40 遮挡真值，在 68 帧上对比 M40 同状态补点（`B_v03a`）与新建空状态重建（`B_v03b`/`c`） | PASS（三版本各 68 帧完成，复测哈希一致） | **PARTIAL**：确认 M21–37 前臂被手完全遮挡；`B_v03b` 将 M40–67 主要重叠帧从 28/28 降至 0/28，但 M47 起前臂吞并同色木掌，暂缓进 CoTracker3 | [目录](dancingbox/20261209-video01-arm-split-5060-r02/) · [报告](dancingbox/20261209-video01-arm-split-5060-r02/REPORT_zh.md) · [预览](dancingbox/20261209-video01-arm-split-5060-r02/overlays/comparisons/r02_threshold_masks.png) |
| `20261209-video01-arm-split-5060-r03` | 针对 M47 吞并木掌问题，在 68 帧上对比木掌负点（A1）、新增木掌对象（A2）与 M46/M47 前臂校正（B1/B2） | PASS（4 组消融 + B1 独立复跑 + C1 短验证完成） | **PARTIAL（CoTracker3 NO-GO）**：`B1`（M46 校正）将木掌污染几乎清零、M46→47 中心跳变降 86%，但引入 8/28 帧阈值重叠且 M39→40 历史接缝仍有 55 px 跳变 | [目录](dancingbox/20261209-video01-arm-split-5060-r03/) · [报告](dancingbox/20261209-video01-arm-split-5060-r03/REPORT_zh.md) · [预览](dancingbox/20261209-video01-arm-split-5060-r03/overlays/comparisons/palm_ablation.png) |
| `20261210-video01-arm-split-full-5060-r01` | 将 `B1` 分段方案扩至 `video_01` 全长 186 帧，接入 CoTracker3 Online 与 3D PCA 包围盒并测试后程补点消融 | PASS（186 帧全链跑通，无隐藏插值） | **PARTIAL**：186 帧中仅 61 帧双段同时有三维观测支撑（最长连续窗 M89–115 共 27 帧）；M116–185 后程旋转后再次吞并木掌并掉段，不可直接作全长干净条件 | [目录](dancingbox/20261210-video01-arm-split-full-5060-r01/) · [报告](dancingbox/20261210-video01-arm-split-full-5060-r01/REPORT_zh.md) · [预览](dancingbox/20261210-video01-arm-split-full-5060-r01/overlays/late_holdouts_comparison.jpg) |
| `20261210-video01-mocap-full-r01` | 用多关键帧修正提示与显式观测门控重跑 `video_01` 全长 186 帧双对象（躯干+整臂）MoCap，校验下游接口 | PASS（186 帧 MoCap 及 MoGen/UniMate 接口校验通过） | **PARTIAL**：消除 M147（1.127→0.059）与 M167（0.475→0.050）极端跳变，左臂 134/186 帧有观测（52 帧插值已显式隔离）；整臂框仍无法直接提供真实肩肘腕，且 MoGen 存在 15 vs 20 FPS 失配 | [目录](dancingbox/20261210-video01-mocap-full-r01/) · [报告](dancingbox/20261210-video01-mocap-full-r01/REPORT_zh.md) · [预览](dancingbox/20261210-video01-mocap-full-r01/overlays/bbox/anomaly_M147.jpg) |

---

### 2. Box2UniMate_A（BBox 几何到 UniMate 适配、误差诊断、控制验证与插值引导修正，7 轮）

| 实验 ID | 做了什么 | 技术链路 | 研究结果与边界 | 报告与产物入口 |
|---|---|---|---|---|
| `20261204-video01-5060-r01` | `video_01`（371 帧左臂）从 DancingBox BBox 清洗、二骨 IK 到 UniMate Dense/Sparse/Linear 长序列导出 | PASS（M0–M8 全通，GLB/FBX 回读正常） | **待评审 / 存在失真**：固定骨长 FK 相对裁剪前腕代理最大误差为 Linear 0.234、UniMate 0.281–0.602；加权轨与固定骨长 FK 分叉，缺独立腕肘真值 | [目录](Box2Unimate_A/20261204-video01-5060-r01/) · [报告](Box2Unimate_A/20261204-video01-5060-r01/reports/FINAL_REPORT.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/EFVIf811qljS9udokDucsDDinPg) · [预览](Box2Unimate_A/20261204-video01-5060-r01/outputs/animated/comparison_keyframes.jpg) |
| `20261210-video01-fidelity-diagnosis-r01` | 离线逐环节审计 `video_01` 侧别、坐标、S0 初始姿态、IK 基线与 12 条历史 UniMate 轨迹的误差来源 | PASS（审计与离线旋转替换全部完成；C0–C2 未跑） | **FAIL（定位根因）**：（1）S0 初始姿态受 T-Pose 先验偏置成 ~90° 水平（实拍约 24° 下垂）；（2）**RIC–FK 分离**：外部仅锁腕 RIC 位置（误差 2.3e-8 BU），未锁肩/肘旋转子槽，导致固定骨长 FK 腕 RMS 高达 0.727 BU | [目录](Box2Unimate_A/20261210-video01-fidelity-diagnosis-r01/) · [报告](Box2Unimate_A/20261210-video01-fidelity-diagnosis-r01/REPORT_zh.md) · [预览](Box2Unimate_A/20261210-video01-fidelity-diagnosis-r01/comparison/joint_angle_curves.png) |
| `20261210-video01-unimate-stitch-r01` | 针对 60 帧分窗硬切跳变，在 4 组 Dense/Sparse × Seed 42/43 上对比离线余弦/SLERP 融合与 FK 条件滑窗 | PASS（8 条 371 帧动画与 Blender 回读全通） | **PARTIAL**：相对硬切控制保持 8/8 通过；连续性离线融合 2/4 通过（仅 Seed 42 达标），FK 条件滑窗 0/4 通过（每窗首个新增帧仍跳变且节奏失真）；FK 腕绝对误差仍在 ~0.75 BU | [目录](Box2Unimate_A/20261210-video01-unimate-stitch-r01/) · [报告](Box2Unimate_A/20261210-video01-unimate-stitch-r01/REPORT_zh.md) · [预览](Box2Unimate_A/20261210-video01-unimate-stitch-r01/comparison/trajectories/seam_error_comparison.png) |
| `20261211-video01-arm-split-unimate-stitch-5060-r01` | 将全长分臂 B1 产物（115 有效帧）替换整臂代理，重跑 12 条（硬切/余弦SLERP/FK滑窗）UniMate 拼接动画 | PASS（12 条动画与 4 条对比视频回读通过） | **PARTIAL**：12/12 路世界腕 RMS 较整臂下降至 0.589–0.685 BU，但绝对误差仍大且 S195 抬臂偏低；连续性融合 2/4、滑窗 0/4；S231–370 长尾 140 帧无双段支撑 | [目录](Box2Unimate_A/20261211-video01-arm-split-unimate-stitch-5060-r01/) · [报告](Box2Unimate_A/20261211-video01-arm-split-unimate-stitch-5060-r01/REPORT_zh.md) · [预览](Box2Unimate_A/20261211-video01-arm-split-unimate-stitch-5060-r01/outputs/split_angle_comparison.png) |
| `20261211-video01-split-forearm-mapping-audit-r01` | 审计上轮 Dense-42 视频中粉色腕点跳变/缺失原因，并定位分臂前臂方向在何处丢失 | PASS（像素回读、映射链审计与旋转替换完成） | **故障定位确证**：粉色点 S34→S80 缺失 45 帧系遮挡与门控所致；Split reference 可精确复现前臂轴（<10⁻⁶°），但 UniMate 生成偏离 55.8°–57.2°。离线同时替换肩+肘旋转可将偏差压至 13.9° / 0.127 BU，证实缺失环节是未锁肩肘旋转子槽 | [目录](Box2Unimate_A/20261211-video01-split-forearm-mapping-audit-r01/) · [报告](Box2Unimate_A/20261211-video01-split-forearm-mapping-audit-r01/REPORT_zh.md) · [预览](Box2Unimate_A/20261211-video01-split-forearm-mapping-audit-r01/outputs/forearm_diagnostics.png) |
| `20261220-unimate-condition-validation-r01` | 源码审计 + 8 段数字真值（`S01–S08`）+ 6 段真实 `win60` 上完成 `U0` 回环、`U1` 全锁、`U2` 官方接口对照、336 组 `A0–A5` 约束消融及 `M5/M6/M7` 公平对比 | PASS（`U0`/`U1` 机器精度，官方一致性 `0.000e+00`，16/16 Blender 回读 `1e-6`） | **Dense 接口已修复；Sparse 局限确认**：定位历史 `Box2UniMate_A` 未锁 HML 父子旋转槽与 `Hips` 3 子槽；改锁 HML 旋转后（`A2–A4`）目标链误差 `0.0000°`，`A5 Dense` 全身 `FK/gap/inact = 0.0000 BU`。但 Sparse 下官方 `U2` 与 `A5` 仍现剧烈锯齿（`nkf_all=0.189–0.211 BU`, `jerk95≈20,000`），远差于 `M6` SLERP / `M7` PCHIP（`0.0003–0.0078 BU`） | [目录](Box2Unimate_A/20261220-unimate-condition-validation-r01/) · [报告](Box2Unimate_A/20261220-unimate-condition-validation-r01/REPORT_zh.md) · [审计](Box2Unimate_A/20261220-unimate-condition-validation-r01/INTERFACE_AUDIT.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/WC1Qf7xYRlMMfOdNdO1cOLuBnD9) · [曲线](Box2Unimate_A/20261220-unimate-condition-validation-r01/comparisons/plots/angle_curves_comparison.png) |
| `20261221-unimate-motion-refinement-r01` | 在 `D1`（8 段数字真值）/`D2`（6 段真实 `M5`）/`D3`（12 段独立 DancingBox HumanML3D 复杂自然动作，6 dev + 6 test）上完成 `K1–K5` 密度、`G1–G4` 缺失与 `ICPlan` Flow Matching 插值引导修正 `R0–R5`（768 组 GPU 采样） | PASS（7/7 零泄露单测通过，12/12 Blender 回读 `1e-6`，留出集 4 种子零调参） | **较纯噪声 `R2` 碾压级改善；长缺口局部反超 `PCHIP`**：留出集 `R4_pchip_t075`（`2.7s`）比 `R2` 误差降 **3×–7.5×**、边界跳变降 **8.4×–17.7×**、`jerk95` 降 **8×–74×**；`K3_9` 仍以 `R1_PCHIP` 最优（`0.0514` vs `0.0552`），`G3_30`（1.0s）上 `R5` 均值略优 `R1`（`0.1468` vs `0.1477`，`3/6` 片段获胜） | [目录](Box2Unimate_A/20261221-unimate-motion-refinement-r01/) · [报告](Box2Unimate_A/20261221-unimate-motion-refinement-r01/REPORT_zh.md) · [方法](Box2Unimate_A/20261221-unimate-motion-refinement-r01/METHOD.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/QQbufdfkVlmERcdnvHtcw4uDnhc) · [汇总图](Box2Unimate_A/20261221-unimate-motion-refinement-r01/comparisons/plots/exp3_test_heldout_comparison.png) |

---

### 2b. Box2TopX（TopX 本地部署、KTJD-17 接口审计、语义编码复现与位置/旋转解耦验证，4 轮）

| 实验 ID | 做了什么 | 技术链路 | 研究结果与边界 | 报告与产物入口 |
|---|---|---|---|---|
| `20261221-box2topx-r01` | 在独立 `topx` 环境本地部署 `TopX-OOD-Code` + `topx.pt`、完成 `KTJD-17` 审计与 X-Bot 52 适配，对比 `B1/B2/U1/U2` 与 `T1–T4`（60 帧与 120/180/240 帧长序列） | PASS（12/12 Demo、`S01–S08` 回环 `<=1.49e-8 BU`、全条件锁定 8/8、`seed_diff=0`、Blender 10/10 回读 `1e-6`） | **解决 RIC–FK 分离与 60 帧拼接接缝，纯噪声关键帧仍坍塌**：原生 `dir-fk` 仅 `0.004–0.008 BU`（显存 645 MB、240 帧恒定 `~11s`）；纯噪声 `T3` 仍比 `U1` 降 21–42% 误差但出现非关键帧伏地；`T4_pchip_t075` 在 `G2_20`（`0.1220` vs `0.1224`）微弱胜出 PCHIP 且 `seed_sd` 为 UniMate 一半，全长真实视频消除 `0.424→0.008 BU` 接缝；LLM2Vec 8B 因 HF 401 门禁改用 52/52 官方 Demo 预计算映射，手部/旋转 `rot_d` 高于 PCHIP（`5.25°` vs `1.74°`） | [目录](Box2TopX/20261221-box2topx-r01/) · [报告](Box2TopX/20261221-box2topx-r01/REPORT_zh.md) · [审计](Box2TopX/20261221-box2topx-r01/INTERFACE_AUDIT.md) · [失败分析](Box2TopX/20261221-box2topx-r01/FAILURE_ANALYSIS.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/IzgnfMwc6lfDpGdupzvcS5AFn2f) · [对比图](Box2TopX/20261221-box2topx-r01/comparisons/plots/heldout_d3_comparison.png) |
| `20261222-topx-semantic-encoding-r01` | 因 Llama-3-8B 门禁审批中，改用 `LLM2Vec-Mistral-7B`（冻结 `topx.pt`）完整复现离线合并、4-bit NF4 / `bf16_cpu` 编码、Demo 核验、A/B/C/D 消融、360 组 Box2TopX 补全复测与 `Sheep`/`Bird` 扩展 | PASS（`nf4_gpu` `3.97 GB` / `cos>0.991` vs `bf16_cpu`，Blender 12/12 回读 `1e-6~2e-6`，BVH 16/16 回读 `<=1.1e-6`） | **FAIL（跨编码器未对齐负结果）**：原始 Mistral-7B 与官方 Llama-3-8B 坐标近乎正交（`cos≈0.00`, 范数 `2.27×`），致 `|dir-fk|/s` 恶化 40–210×、`D3_test K3_9` `T4_R5` 从 `0.0532` 升至 `0.3816`（主因为 `joint_sem`）；但两者相对几何相关性高达 `pair_r=0.943~0.969`，留一骨架线性映射可恢复关节 `cos=0.953~0.978` | [目录](Box2TopX/20261222-topx-semantic-encoding-r01/) · [报告](Box2TopX/20261222-topx-semantic-encoding-r01/REPORT_zh.md) · [审计](Box2TopX/20261222-topx-semantic-encoding-r01/ENCODING_AUDIT.md) · [失败分析](Box2TopX/20261222-topx-semantic-encoding-r01/FAILURE_ANALYSIS.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/MX06fYi1Wlj7TYdbRl5cLX87nng) · [对齐图](Box2TopX/20261222-topx-semantic-encoding-r01/comparisons/plots/embedding_alignment_mistral_vs_llama3.png) |
| `20261222-topx-semantic-encoding-llama3-r01` | Llama-3-8B 审批通过后替换 Mistral-7B，完整复现官方 `LLM2Vec-Meta-Llama-3-8B-Instruct` 离线合并、`nf4_gpu`/`bf16_cpu` 编码、38 组文本、48 组 A/B/C/D 消融、360 组 Box2TopX 补全复测与 `Sheep`/`Bird` 扩展 | PASS（`bf16_cpu` **`cos=0.99996`** vs 官方；`nf4_gpu` `4.78 GB` / `cos=0.982~0.985` / `fk_rms=0.0565`，Blender 12/12 回读 `1e-6~2e-6`，BVH 16/16 回读 `<=1.0e-6`） | **PARTIAL/PASS**：彻底恢复物理一致性（`|dir-fk|/s=0.0087~0.0134`, `Sheep=0.015~0.080`, `Bird=0.025~0.068`）；**`T3` 补全 18/18 降误 `-9.8%~-25.5%`**（`D2` `-20.8%~-32.1%`），`T4+R5` 在 `D3_test G3_30` 最优（`0.1462` vs `PCHIP 0.1477`，4/6 胜出）；局限：X-Bot 单臂文本仍偏置右臂，短缺口仍以 `PCHIP` 最稳 | [目录](Box2TopX/20261222-topx-semantic-encoding-llama3-r01/) · [报告](Box2TopX/20261222-topx-semantic-encoding-llama3-r01/REPORT_zh.md) · [审计](Box2TopX/20261222-topx-semantic-encoding-llama3-r01/ENCODING_AUDIT.md) · [失败分析](Box2TopX/20261222-topx-semantic-encoding-llama3-r01/FAILURE_ANALYSIS.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/FgI8fhlyqlYBuPdZmxFcHESAn2f) · [对齐图](Box2TopX/20261222-topx-semantic-encoding-llama3-r01/comparisons/plots/embedding_alignment_llama3_vs_official.png) |
| `20261222-topx-position-rotation-control-r01` | 独立验证 TopX (`KTJD-17`) 位置与旋转解耦控制（`C0–C6` × `dense60/K3_9/G2_20`）：复用 `S01–S08` + 新增轴向扭转 `S09/S10`、`D3`（dev+留出 test）、`Simple_Test` 6 段 DancingBox 实拍链路与 `UniMate U1` 对照 | PASS（零泄露单测 6/6 全过；`C1` 全锁 `0.0000 BU / 0.0°`；Blender 14/14 回读 `1e-6`；修复骨盆参考向量并重跑受影响分片） | **证实 `100%` Direct–FK 脱耦与 `C5`/去噪优势**：`C2`（仅位置）下 `T3` 全线脱耦（`DIR=0.0000` vs `FK=0.2925~0.3989 BU`），`C3_root` 镜像漂移 `0.088~0.191 BU`；误用 BBox 中心（`R2a`）方向错 `47.80°`；**留出集 `test` 上 `T4_TopX_Guided` 在 `C4`（`-30.6%`）、`C5`（`-19.0%`）、`K3_9/G2_20 C5`（`-12.5%/-13.9%`）及 `C6` 去噪（`T3 -18.2%`, 抖动降 `9.7×`）胜出基线**；`C3` 根平移推演在留出集不稳定（`+47.5%`）；`S09/S10` 确认轴向扭转不可辨识 | [目录](Box2TopX/20261222-topx-position-rotation-control-r01/) · [报告](Box2TopX/20261222-topx-position-rotation-control-r01/REPORT_zh.md) · [审计](Box2TopX/20261222-topx-position-rotation-control-r01/INTERFACE_AUDIT.md) · [失败分析](Box2TopX/20261222-topx-position-rotation-control-r01/FAILURE_ANALYSIS.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/RthufY96ClRN3EdGvrecPKFQn1E) · [对比图](Box2TopX/20261222-topx-position-rotation-control-r01/comparisons/plots/fig1_c1_c6_direct_vs_fk_test.png) |

---

### 3. MoGen 横向对照（同源 MoCap 与统一 X-Bot 评测，2 轮）

| 实验 ID | 做了什么 | 技术链路 | 研究结果与边界 | 报告与产物入口 |
|---|---|---|---|---|
| `20261210-video01-mogen-comparison-r01` | 用同一份完整 MoCap 与 52 关节 X-Bot，横向对比 `DancingBox MoGen`、`UniMate` 与确定性 `Fixed IK / Linear IK` | PASS（全流程采样、交付与 Blender 回读全通） | **FAIL（两生成路线均未过验收）**：DancingBox 较平顺且保留部分抬落，但非目标全身多余运动大、候选方差高；UniMate 存在硬切跳变与 RIC–FK 分离，腕 RMS（0.747–0.780）不如 Linear IK（0.012）。现阶段建议以可审计的确定性 IK 作为工程基线 | [目录](mogen_comparison/20261210-video01-mogen-comparison-r01/) · [报告](mogen_comparison/20261210-video01-mogen-comparison-r01/REPORT_zh.md) · [预览](mogen_comparison/20261210-video01-mogen-comparison-r01/comparison/contact_sheet/elevation_timeline.png) |
| `20261220-simple-motion-comparison-r01` | 在 `Simple_Test` 6 段低遮挡短视频（立正/T-pose，静止/举臂/屈肘/复合/抬腿屈膝/双臂反向）与统一 52 关节 X-Bot 上全量横评 M1–M7（修复 Pi3 等比例 672×378 与分段分离，UniMate 单窗+全长双 seed，MoCapAnything V2 全 6 段） | PASS（6 段×7 方法、8 栏对比视频、汇总预览与 60/60 Blender 导出全通） | **M5/M6/M7 准确复现全部 6 动作；生成式路线未优于确定性基线**：M5/M6/M7 非目标肢体误动 0.000、骨长误差 `<1e-15`；UniMate 单窗仍现 RIC–FK 解耦（`RIC=0.0000` vs `FK=0.327–0.369`），全长接缝跳变 0.26–0.76 BU；DancingBox 归一化致蹲姿（`Hips.y=0.688–0.772` vs `0.875`）；MAV2 高频抖动最强（`Jerk P95=2515.5`） | [目录](mogen_comparison/20261220-simple-motion-comparison-r01/) · [报告](mogen_comparison/20261220-simple-motion-comparison-r01/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/D8aBfQMmflf6jjdsuTpcReXOnCc) · [总览图](mogen_comparison/20261220-simple-motion-comparison-r01/comparisons/contact_sheets/ALL6_midframe_overview.jpg) |

---

### 4. MoCapAnything V2（本机搭建、官方样例验证与自拍三视频对照，基线 + 7 轮）

| 实验 ID | 做了什么 | 技术链路 | 研究结果与边界 | 报告与产物入口 |
|---|---|---|---|---|
| `MoCapAnything_V2_setup` | 本机 WSL2 CUDA 环境搭建、主权重与 RMBG-1.4 下载及首次冒烟基线 | 受阻（12-05 13:17 暂停，后续 r01–r05 完成） | 阶段搭建基线，尚未产出导出动作 | [目录](MoCapAnything_V2_setup/) · [报告](MoCapAnything_V2_setup/delivery/SETUP_REPORT.md) |
| `20261205-zoo-smoke-5060-r01` | 官方 Zoo Jaguar（34 帧）单样例 CUDA 推理与 Windows Blender BVH 回读 | 部分通过（WSL Cycles 渲染中止） | 39 骨 34 帧 BVH 可读；缺两路网格渲染视频 | [目录](MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/) · [报告](MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/VIMIfgUlqlxIPGdCsEjcXXeBnoe) |
| `20261205-demo-5060-r02` | 官方 Zoo 全部 5 条样例批量 CUDA 推理与双视角骨架视频导出 | 部分通过（Windows 反斜杠致网格渲染跳过） | 5/5 导出有限值 NPY/BVH 与三栏骨架视频 | [目录](MoCapAnything_V2_setup/20261205-demo-5060-r02/) · [报告](MoCapAnything_V2_setup/20261205-demo-5060-r02/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/Q9fsfh7RRlm0L1dO5kOcMLG9n6c) |
| `20261205-full-setup-5060-r03` | Zoo / Obj / Wild 三类官方样例端到端推理与 2000×400 五栏成片渲染 | PASS（Jaguar 相对路径未载贴图呈粉色） | 34/52/60 帧五栏成片完整解码；精度待独立复核 | [目录](MoCapAnything_V2_setup/20261205-full-setup-5060-r03/) · [报告](MoCapAnything_V2_setup/20261205-full-setup-5060-r03/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/NhNLfN2gplXtOrdM20jcPHLdnuf) |
| `20261205-local-delivery-5060-r04` | 恢复角色贴图绝对路径 + 本机 Gradio Web Demo 与 NPY/BVH/GLB 下载包验证 | PASS（全部通过） | Jaguar 恢复豹纹五栏成片；15 FPS 预览与 ~30 FPS BVH 跨方法须对齐时间轴 | [目录](MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/) · [报告](MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/NyC8f6PpblVV00dtLrJcKNQjnAg) · [预览](MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/outputs/zoo/Jaguar-preview.png) |
| `20261205-dance-5060-r05` | FFmpeg `-fps_mode` 兼容包装复验 Dance Anything（`n2.mp4` 到 Jaguar 带音轨成片） | PASS（SAM2 90 帧跟踪 + AAC 音轨解码通过） | 音视频技术链路通过；动作迁移质量留待独立评估 | [目录](MoCapAnything_V2_setup/20261205-dance-5060-r05/) · [报告](MoCapAnything_V2_setup/20261205-dance-5060-r05/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/CJoEfCpDUlLtevdjis0cp0d3nRe) |
| `20261206-camera-3videos-r01` | 在自拍木偶三视频（371/411/362 帧）上跑通 22 骨 `Mannequin22` 单目推理、Blender 烘焙与 DancingBox 对照 | PASS（解决 WSL OOM 与首跑输入倒立后正立复跑全通） | **PARTIAL / 待人工验收**：正立复跑将根倒立帧从 17/46/61 降至 0/0/0，Speed/Jerk P95 减半；wild 模式无 3D 真值，动作复现度待人工验收 | [目录](MoCapAnything_V2_setup/20261206-camera-3videos-r01/) · [对比总结](MoCapAnything_V2_setup/20261206-camera-3videos-r01/outputs/compare/SUMMARY.md) · [倒立 vs 正立](MoCapAnything_V2_setup/20261206-camera-3videos-r01/metrics/attemptA_vs_upright.md) · [预览](MoCapAnything_V2_setup/20261206-camera-3videos-r01/logs/codex/upright_4way_video01_qa.png) |
| `20261207-camera-3videos-xbot-r01` | 在相同三段正立视频上改用 Mixamo 52 关节 `X-Bot` 推理与 Blender 烘焙，排查并修复朝向与关节冻结问题 | PASS（三视频 52 骨 100% 映射，倒立 0 帧） | **PARTIAL**：解决静帧 FBX 触发 `static_rot_joints` 冻结全身旋转与朝向误判；wild 无 GT，手部遮挡时腕/末端仍有高频抖动（`video01` max_vel 38.4） | [目录](MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/) · [报告](MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/REPORT_zh.md) · [预览](MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/outputs/previews/video01_preview.png) |

---

### 5. UniMate（骨架拓扑修复、长序列扩展与稀疏关键帧插帧消融，7 轮）

| 实验 ID | 做了什么 | 技术链路 | 研究结果与边界 | 报告与产物入口 |
|---|---|---|---|---|
| `20261204-farm-rig-5060-r01` | Farm Animal Pack 脚链拓扑修复（`Foot -> LowLeg`）与 8 格因子矩阵 Blender 蒙皮核验 | PASS | 修脚链将 p99 边长比从 6.6–12.5 降至 1.43–1.51；`finish 42` 为展示候选（含外部根轨迹与后处理，仍有过渡穿地） | [目录](unimate/20261204-farm-rig-5060-r01/) · [报告](unimate/20261204-farm-rig-5060-r01/kimi-followup/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/XzE0fxtnhlCoOPdYeQsc2zXmneb) |
| `20261204-motion-expansion-5060-r01` | Unitree Go2 与修骨羊 `O=10` 原生长序列扩展（160–310 帧，最长 10.33s） | 5/5 PASS | **有限通过**：四动作顺序可辨识、接缝无重置，仍有滑步与局部变速 | [目录](unimate/20261204-motion-expansion-5060-r01/) · [报告](unimate/20261204-motion-expansion-5060-r01/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/JOLRfLszLl9TCFdza6fcp6Oknmf) · [预览](unimate/20261204-motion-expansion-5060-r01/media/D_o10_s42_keyframes.jpg) |
| `20261204-sheep-dance-5060-r01` | 修脚链羊 11 段纯文本短动作与跳舞实验（4 prompt + 简化组） | 11/11 PASS | **不通过（0/11 舞蹈通过）**：仅 `two_hops_quarter_turn_42` 具两段垂直腾空，无可用舞蹈样本 | [目录](unimate/20261204-sheep-dance-5060-r01/) · [报告](unimate/20261204-sheep-dance-5060-r01/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/IO7qf53AZlP7iEdQLtVcFtGRnNb) |
| `20261204-sheep-keyframe-inbetween-5060-r01` | 绵羊两关键帧插帧（`raw` vs ODE 步内根端点对齐 `aligned`）与反事实审计 | PASS | **不通过**：端点误差 ≤ 2.5e-8，但两端相近站姿歧义下仍有姿态跳变与穿地 | [目录](unimate/20261204-sheep-keyframe-inbetween-5060-r01/) · [报告](unimate/20261204-sheep-keyframe-inbetween-5060-r01/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/GxYVfFo4SlmT7mdwoprcBG6znfb) |
| `20261204-sheep-natural-jump-5060-r01` | 绵羊自然跳跃 2 / 3 / 5 稀疏关键帧模型采样与确定性分段 SLERP 对照 | PASS | **不通过（模型 0/6 通过）**：零速观察槽致 28 帧孤立钉帧；最自然的是五帧确定性基线 `d_smooth` | [目录](unimate/20261204-sheep-natural-jump-5060-r01/) · [报告](unimate/20261204-sheep-natural-jump-5060-r01/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/UyoHfL3GXlmilcdF2EUcKCSAnHN) |
| `20261204-sheep-observed-velocity-ablation-5060-r01` | 五稀疏帧观察物理速度单变量消融（零速 `Z` vs PCHIP 速度估计 `E`） | PASS | **不通过**：Z/E 两 seed 均未过；`E43` 改善中段 20–36 帧腾空但末段高飞骤降 | [目录](unimate/20261204-sheep-observed-velocity-ablation-5060-r01/) · [报告](unimate/20261204-sheep-observed-velocity-ablation-5060-r01/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/XMEBfqeWelUHWhdYHAkcBKH0nhD) |
| `20261204-sheep-root-height-5060-r01` | 采样内五锚点 PCHIP 连续根高约束单变量对照（`E` vs `H`） | PASS | **部分通过（自然单跳 0/2）**：根高峰归位至 28 帧且消除末帧骤降；`H42` 有预跳，`H43` 落地未过 | [目录](unimate/20261204-sheep-root-height-5060-r01/) · [报告](unimate/20261204-sheep-root-height-5060-r01/REPORT_zh.md) · [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/MF4DfVSHxluEKLd3ld0cd5c0n4f) · [预览](unimate/20261204-sheep-root-height-5060-r01/media/root_height_seed42_keyframes.jpg) |

---

### 6. mocap_ground_truth（独立真值评测计划与双人盲标试标准备，1 轮）

| 实验 ID | 做了什么 | 技术链路 | 研究结果与边界 | 报告与产物入口 |
|---|---|---|---|---|
| `20261222-simple-a0-cpu-r01` | 针对 `Simple_Test` 6 段横屏原片（1030 帧）逐帧 FFprobe 核验、每片抽 2 帧去元数据随机打乱打包（`A.zip`/`B.zip`），配套离线 Tk 标注工具、一致性门禁检查与合成测试 | PASS（原图尺寸/哈希/无 EXIF/ZIP 校验与模拟 144 行门禁测试全过） | **待真人执行**：双人盲标尚未回收，尚无实际五态一致率、像素差、相机配准或独立三维真值评分；历史 `M1`/`M4` 输出仅作时间轴与读档核查 | [总计划](mocap_ground_truth/README.md) · [目录](mocap_ground_truth/20261222-simple-a0-cpu-r01/) · [报告](mocap_ground_truth/20261222-simple-a0-cpu-r01/REPORT_zh.md) · [命令](mocap_ground_truth/20261222-simple-a0-cpu-r01/COMMANDS.md) |

---

### 7. MotionBridge（公共运动中间层，2 轮）

新增 [v0.2 自动映射验收](motionbridge/20270101-motionbridge-v02-automatic-mapper-r01/REPORT_zh.md)。12 个合成留出配对共 100 条边正确，15 个拒绝挑战均安全。真实人形与数字代理驱动的 Bird、Sheep 已验证，鸟形实体拍摄待补。

| 实验 ID | 做了什么 | 技术链路 | 研究结果与边界 | 报告与产物入口 |
|---|---|---|---|---|
| `20261226-motionbridge-v01-r01` | 抽取统一运动数据契约、通用拓扑 FK/IK/SLERP/PCHIP、三大后端（Deterministic / UniMate / TopX）统一 CLI 调度与 Blender 4.5.10 LTS 导出回读，完成 CPU 单测、3 视频确定性回归与同源 60 帧三后端冒烟 | PASS（CPU 单测 20/20、确定性回归 9/9、三后端同源实跑与 Blender 回读 3/3 全过） | **工程重构验收通过；不构成新精度评测**：历史确定性回归误差 `1.9e-16~3.7e-8 BU`；三后端同源均准确复现左臂侧举（骨长 `<1e-15 BU`）；自动映射、非人形实拍闭环与置信度自适应留待 v0.2（大体积二进制待上传飞书云盘） | [目录](motionbridge/20261226-motionbridge-v01-r01/) · [报告](motionbridge/20261226-motionbridge-v01-r01/REPORT_zh.md) · [模块文档](../docs/motionbridge/README.md) · [预览](motionbridge/20261226-motionbridge-v01-r01/previews/three_backends_keyframes.png) |

---

## 二、代表性可视化预览（GitHub 原生展示）

### 1. Box2TopX `20261222-topx-position-rotation-control-r01` · 留出集 `C1–C6` Direct vs FK 误差对比
![fig1_c1_c6_direct_vs_fk_test](Box2TopX/20261222-topx-position-rotation-control-r01/comparisons/plots/fig1_c1_c6_direct_vs_fk_test.png)

### 2. Box2TopX `20261222-topx-semantic-encoding-llama3-r01` · 官方 Llama-3-8B 对齐验证
![embedding_alignment_llama3_vs_official](Box2TopX/20261222-topx-semantic-encoding-llama3-r01/comparisons/plots/embedding_alignment_llama3_vs_official.png)

### 3. Box2TopX `20261222-topx-semantic-encoding-r01` · Mistral-7B 替换对齐诊断（负结果）
![embedding_alignment_mistral_vs_llama3](Box2TopX/20261222-topx-semantic-encoding-r01/comparisons/plots/embedding_alignment_mistral_vs_llama3.png)

### 4. Box2UniMate_A `20261221-unimate-motion-refinement-r01` · 留出集插值引导修正 `R0–R5` 汇总
![exp3_test_heldout_comparison](Box2Unimate_A/20261221-unimate-motion-refinement-r01/comparisons/plots/exp3_test_heldout_comparison.png)

### 5. MoGen 横向对照 `20261220-simple-motion-comparison-r01` · `Simple_Test` 6 段中帧总览
![ALL6_midframe_overview](mogen_comparison/20261220-simple-motion-comparison-r01/comparisons/contact_sheets/ALL6_midframe_overview.jpg)

### 6. MoGen 横向对照 `20261210-video01-mogen-comparison-r01` · 举臂高度曲线对比
![elevation_timeline](mogen_comparison/20261210-video01-mogen-comparison-r01/comparison/contact_sheet/elevation_timeline.png)

### 7. Box2UniMate_A `20261211-video01-split-forearm-mapping-audit-r01` · 前臂方向与旋转替换诊断
![forearm_diagnostics](Box2Unimate_A/20261211-video01-split-forearm-mapping-audit-r01/outputs/forearm_diagnostics.png)

### 8. MoCapAnything V2 `20261207-camera-3videos-xbot-r01` · X-Bot 52 关节实拍 `video01` 预览
![xbot_video01_preview](MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/outputs/previews/video01_preview.png)

### 9. DancingBox `20261210-video01-arm-split-full-5060-r01` · 全长分臂后程遮挡与补点对照
![late_holdouts_comparison](dancingbox/20261210-video01-arm-split-full-5060-r01/overlays/late_holdouts_comparison.jpg)

### 10. UniMate `20261204-motion-expansion-5060-r01` · 修骨羊步行 ×6（310 帧 / 10.33s）
![D_o10_s42_keyframes](unimate/20261204-motion-expansion-5060-r01/media/D_o10_s42_keyframes.jpg)

---

## 三、前期历史实验档案（8 组，详见 `runs.json` 与各模块 `EXPERIMENTS.md`）

| 实验 ID | 模块 | 主题 | 技术链路与质量边界摘要 | 报告与模块索引 | 飞书云盘档案 |
|---|---|---|---|---|---|
| `20261121-unimate-official-5090` | UniMate | 官方示例与跨骨架复现 | 官方推理与导出通过；仅验证示例可运行 | [报告](../unimate/UniMate_Local/reports/00_SUMMARY.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/JiGOfB4fDlgl2tdrrsScbcEmnEt) |
| `20261121-unimate-rin-5060-vs-5090` | UniMate | 远坂凛 FBX 简化与双机对照 | 321→22 骨双机最大差 ≤0.005；裙发刚性化、道具错位 | [报告](../unimate/UniMate_Local/LOCAL_FBX_TEST_REPORT.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/SyZ7fH3bzlCFPHdROA3cHIOWn6e) |
| `20261122-unimate-batch19-5060` | UniMate | 恐龙、鸟、动物包 19 模型批量 | 318 条成功导出；导出成功不等同逐条语义通过 | [报告](../unimate/UniMate_Local/BATCH_GENERATION_REPORT.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/F9OEf3g2KlRVZWd2HPTcayRtnOd) |
| `20261202-unimate-alpaca-ab` | UniMate | Alpaca 43 / 34 骨删骨 A/B 诊断 | 删辅助骨致 7 关节变叶节点丢旋转，映回不可恢复 | [报告](../unimate/UniMate_Local/assets/alpaca_diagnosis/ALPACA_RIG_DIAGNOSIS.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/RIDffLW8NluYTsdesXncEr7unNd) |
| `20261202-unimate-farm7` | UniMate | Farm Animal Pack 七模型 / 21 动作 | 21 条导出与总览场景通过；部分滑步、Sheep 跳跃未落地 | [报告](../unimate/UniMate_Local/reports/FARM_ANIMAL_UNIMATE_TEST_REPORT.md) · [索引](../unimate/EXPERIMENTS.md) | [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/PwZtfPm0Nlt2VxduKQ0c5UVdnve) |
| `20261122-dancingbox-local5060` | DancingBox | 本机 RTX 5060 降载冒烟与端到端 | Pi3 interval=4 端到端 30 帧跑通；不与 5090 全帧直接横比 | [报告](../dancingbox/reports/TEST_REPORT.md) · [索引](../dancingbox/EXPERIMENTS.md) | [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/GO7bfQntol5ehJdyFOtc7iwkn0c) |
| `20261122-dancingbox-official-arm5090` | DancingBox | 官方举臂、10 候选 BVH 与双角色绑定 | 117 帧保留与 CesiumMan/UBC 绑定通过；绑定成功不等于控制准确 | [报告](../dancingbox/results_5090/FINAL_TEST_REPORT.md) · [索引](../dancingbox/EXPERIMENTS.md) | [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/YkzufIJzxlly55dV4uWcZ4QZnbf) |
| `20261203-dancingbox-camera3-5090` | DancingBox | 自录 3 段木偶视频（左臂、左腿、多肢） | 3 段回传与对比完成；01 跳变、02 最佳仍有附加动作、03 大量零帧 | [报告](../dancingbox/results_5090/camera_tests/CAMERA_TEST_REPORT.md) · [索引](../dancingbox/EXPERIMENTS.md) | [云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/KvUHfwlwGlkNSTdl1OgcDE0HnPc) |

---

## 四、阶段复盘、实验规划与维护工具

- **阶段进展与研究规划**：[项目阶段性进展与未来研究规划（2026-12-17）](../docs/ICAN_Progress_and_Research_Plan_20261217.md)（梳理截至 12-17 的 34 项实验）
- **阶段复盘**：[Box2UniMate_A r01 复盘与改进路线](../docs/Box2Unimate_A_r01_POSTMORTEM_AND_ROADMAP.md)
- **独立真值评测与 A0 试标**：[跨轮评测计划](mocap_ground_truth/README.md) · [A0 试标准备（20261222-simple-a0-cpu-r01）](mocap_ground_truth/20261222-simple-a0-cpu-r01/)
- **公共运动中间层**：[MotionBridge v0.1 文档](../docs/motionbridge/README.md) · [v0.1 验收档案](motionbridge/20261226-motionbridge-v01-r01/)
- **阶段规划（仅计划，非已完成成果）**：[2026-12-08 实验统筹计划](../docs/ICAN_Experiment_Plan_20261208.md)
- **新增实验**：复制 [unimate/_template](unimate/_template/) 或 [dancingbox/_template](dancingbox/_template/)，遵循 [RUN_TEMPLATE.md](RUN_TEMPLATE.md)。
- **刷新清单与同步飞书**：
  ```bash
  python tools/archive_manifest.py --all --write --check
  python tools/feishu_sync.py --dry-run --check-remote
  python tools/feishu_sync.py
  ```
