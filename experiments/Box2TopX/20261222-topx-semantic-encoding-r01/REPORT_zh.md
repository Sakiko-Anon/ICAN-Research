# 实验报告：TopX 文本及骨骼语义编码完整复现（`LLM2Vec-Mistral-7B` 替代验证）

- **实验编号：** `20261222-topx-semantic-encoding-r01`
- **日期：** 2026-12-22
- **工作区：** `D:\Projects\SSH\ican`
- **执行环境：** RTX 5060 Laptop 8 GB、WSL2 `Ubuntu-22.04`（`11 GiB` RAM + `8 GiB` Swap）
- **核心前提：** 因 `meta-llama/Meta-Llama-3-8B-Instruct` 门禁访问申请仍在等待审批，本轮按用户指令改用同一研究团队（McGill-NLP）发布的 **`LLM2Vec-Mistral-7B`**（`mistralai/Mistral-7B-Instruct-v0.2` + `LLM2Vec-Mistral-7B-Instruct-v2-mntp` + `-supervised`），**冻结 TopX 主模型权重 `topx.pt`（不重新训练）**，如实检验替代编码器的可行性与实际影响。

> **一句话核心结论：**
> 本机已完整打通 **LLM2Vec 离线合并 + 4-bit NF4 编码（仅需 `3.97 GB` 显存、`cos = 0.992` 保真度）+ 全流程评估/视频/Blender 导出**；但由于 **`LLM2Vec-Mistral-7B` 与冻结 TopX 所用 `Llama-3-8B` 的 4096 维坐标空间几乎完全正交（`cos ≈ 0.00`）且范数放大 `2.27×`**，**直接替换会导致物理一致性严重崩塌（`|Direct-FK|/s` 放大 40–210 倍）并全面劣化 Box2TopX 补全精度**。与此同时，两者**相对语义几何高度一致（`pair_r = 0.943 ~ 0.969`）**，仅用约 50 个去重关节即可通过线性岭回归在未见骨架上把余弦相似度拉升至 **`0.953 ~ 0.978`**（零样本文本 `0.638 ~ 0.651`），为后续跨编码器对齐或等 Llama-3 授权后一键零改动复跑指明了方向。

---

## 一、回答任务书的八个核心问题

### 1. 完成了哪些功能，哪些尚未实现？

**已完成：**
- 独立 `llm2vec` Conda 环境搭建与 RTX 5060 `sm_120` 4-bit NF4 验证（未改动原有 `topx`/`unimate`/`s1bbox` 环境）。
- `Mistral-7B-Instruct-v0.2` 3 个 `.safetensors` 分片（`14.48 GB`，SHA256 与官方 Hugging Face LFS 逐位一致）及两个 `LLM2Vec-Mistral-7B-Instruct-v2` LoRA 适配器下载，完成低内存精确分片式合并（`224/224` 层匹配）。
- 复现 TopX `src/data/text_encoders.py` 与 `scripts/generate.py` 的单条（`bs=1`）文档模式编码契约（支持 `mistral` 与 `llama3` 双骨干一键切换），校验 Mistral `[INST] ... [/INST]` 包裹与 `embed_mask` 严格对齐。
- 完成 38 条动作文本 + 7 套骨架（4 个官方 Demo + `X-Bot 52` + `Sheep 24` + `Bird 55`）的 `nf4_gpu` 全量编码，以及 `bf16_cpu` 非量化参考样本编码。
- 完成官方 Demo 向量核验、跨空间线性对齐诊断、X-Bot 38 组原生文本驱动测试、48 组 A/B/C/D 四组语义消融、360 组 Box2TopX 补全复测、`Sheep`/`Bird` 16 组非人形骨架测试。
- 产出 4 张对比图表、6 段同步对比视频与联系表、12 组可编辑 Blender 动画（`.blend`/`.glb`/`.fbx`，全部通过回读误差 `1e-6 ~ 2e-6` 校验）及 16 个非人形 `.bvh` 文件（回读误差 `6.2e-7 ~ 1.1e-6`）。

**尚未完成（如实记录）：**
- **原版 `Meta-Llama-3-8B-Instruct` 复现：** 门禁审批尚未通过，待授权后可直接用同一脚本 `--backbone llama3` 零改动重跑。
- **`Chicken` 模型资产：** 工作区不存在 `Chicken`，经用户确认采用 `provided_models/Bird Rig/bird.glb`（`J=55`）替代。
- **跨空间对齐向量实际驱动 TopX：** 本轮严格按原始未对齐 Mistral-7B 向量报告主实验结果；岭回归线性映射仅作 CPU 几何诊断（未混入主表）。

---

### 2. 本机运行 LLM2Vec 的资源开销和耗时如何？

| 运行模式 | 模型加载 | 文本编码（38 条 / 3 条） | 骨架编码 | 峰值显存 | 峰值内存 (RSS) |
|---|---:|---:|---:|---:|---:|
| **`nf4_gpu`（4-bit NF4）** | `180.49s` | 38 条 **`15.76s`**（`0.41s`/条） | 7 套骨架 **`16.22s`**（281 关节） | **`3967.2 MB`** | **`5708.7 MB`** |
| **`bf16_cpu`（非量化参考）** | `22.19s` | 3 条 **`189.32s`**（`63.1s`/条） | `viking_worker`（28 唯一）**`3260.73s`** | `0.0 MB` | **`11126.9 MB`**（Swap `~924 MiB`） |

**量化精度对比（`nf4_gpu` vs `bf16_cpu`，详见 [embedding_verification.json](metrics/embedding_verification.json)）：**
- `xbot_left_arm_raise_obj`：`cos = 0.9913`, `rel_l2 = 0.1319`, 范数 `290.38 / 290.71`
- `crawling_human_text_emb_1`：`cos = 0.9930`, `rel_l2 = 0.1184`, 范数 `290.99 / 291.98`
- `viking_worker_text_emb_1`：`cos = 0.9924`, `rel_l2 = 0.1228`, 范数 `298.23 / 299.31`
- `viking_worker_joint_sem`（30 关节）：`cos_mean = 0.9920`（`0.9899 ~ 0.9934`）, `rel_l2_mean = 0.1259`, 范数 `301.09 / 301.18`

**结论：** 4-bit NF4 在 RTX 5060 8 GB 上显存仅占一半（`3.97 GB`），编码速度比纯 CPU `bf16` 快约 **110 倍**，且余弦保真度 **`>0.991`**，完全可用于后续离线批量编码。

---

### 3. 新生成的语义向量是否与官方实现一致？

**不对齐（因底层 LLM 骨干不同），而非量化或代码误差导致。**

| 对比对象 | `nf4_gpu` vs 官方 Llama-3 `cos` | `bf16_cpu` vs 官方 Llama-3 `cos` | 相对 L2 误差 | 范数（Mistral / 官方） | 成对相似度相关性 `pair_r` |
|---|---:|---:|---:|---:|---:|
| `bat_text_emb_1` | `-0.0053` | — | `2.4224` | `295.64 / 134.31` | （全局 5 文本）`0.9455` |
| `crawling_human_text_emb_1` | `-0.0053` | `-0.0051` | `2.3787` / `2.3852` | `290.99 / 135.15` | 同上 |
| `stag_text_emb_1` | `-0.0002` | — | `2.4373` | `294.91 / 132.70` | 同上 |
| `viking_worker_text_emb_1` | `+0.0111` | `+0.0121` | `2.4792` / `2.4859` | `298.23 / 130.82` | 同上 |
| `viking_worker_text_emb_2` | `+0.0030` | — | `2.4069` | `286.84 / 130.83` | 同上 |
| `rig: bat`（48 关节） | `-0.0180` | — | `2.4951` | `301.78 / 133.07` | **`0.9622`** |
| `rig: crawling_human`（44 关节） | `-0.0137` | — | `2.5031` | `303.07 / 132.88` | **`0.9691`** |
| `rig: stag`（28 关节） | `-0.0197` | — | `2.5062` | `302.93 / 132.99` | **`0.9428`** |
| `rig: viking_worker`（30 关节） | `-0.0146` | `-0.0134` | `2.4919` / `2.4915` | `301.09 / 132.78` | **`0.9445 / 0.9457`** |

- **`viking_worker_1`（`seed=17`）同种子动画对比：** 直接输入 `nf4_gpu` Mistral-7B 向量后 **`fk_rms/s = 3.76993`, `fk_max/s = 6.96930`**，与官方参考动画完全偏离。
- **关键几何发现（见 [cross_space_alignment_diagnostic.json](metrics/cross_space_alignment_diagnostic.json)）：** 即使未量化 `bf16_cpu` 也同样 `cos ≈ 0.00`；但两者**相对语义关系高度一致（`pair_r = 0.943 ~ 0.969`）**。用约 50 个去重关节向量做留一骨架岭回归拟合后，未见骨架的关节 `cos` 可升至 **`0.9534 ~ 0.9776`**，零样本文本 `cos` 从 `0.0007` 升至 **`0.6382 ~ 0.6512`**。

---

### 4. TopX 能否正确理解动作文本中的方向、速度及运动部位？

**使用原始未对齐 `LLM2Vec-Mistral-7B` 时：不能。**（38 组结果见 [native_text_tests.json](metrics/native_text_tests.json) 与 [native_text_lr_speed.png](comparisons/plots/native_text_lr_speed.png)。）

- **物理一致性崩塌：** 正常基线 `|Direct-FK|/s_rig = 0.0094 ~ 0.0164`；原始 Mistral 全部 38 组均飙升至 **`0.4236 ~ 1.4974`**（放大 40–90 倍）。
- **静止指令失败：** `xbot_idle_hum` 出现大幅漂移与肢体甩动（`root_max_disp = 5.23 ~ 5.67`, `all_max_disp = 0.45 ~ 0.52`）。
- **左右方向与运动部位混淆：** `xbot_right_arm_raise_obj` 中左臂位移（`0.132`）与腿部位移（`0.156`）均大于右臂（`0.097`）；`xbot_right_leg_knee_obj` 中左臂位移（`0.149`）大于右腿（`0.112`）。
- **速度词失控：** `"A humanoid"` 句式下 `slow` 与 `fast` 的左臂峰值速度接近甚至倒挂（`3.53` vs `3.30`），且伴随更严重的腿部乱动与根漂移。
- **句式对比（`"An object"` vs `"A humanoid"`）：** 训练句式 `"An object"` 的物理误差略低（如左臂抬起 `|dir-fk|/s`: `0.486` vs `0.612`），但仍远高于健康阈值（`~0.01`）。

---

### 5. 原生骨骼语义编码是否优于上一轮缓存映射方案？

**在原始未对齐 Mistral-7B 条件下：明显更差，且 `joint_sem` 是首要破坏源。**

四组消融（以 `xbot_left_arm_raise_obj` 为例，完整数据见 [semantic_ablation.json](metrics/semantic_ablation.json) 与 [semantic_ablation_abcd.png](comparisons/plots/semantic_ablation_abcd.png)）：

| 实验组 | 骨骼语义 | 动作文本 | `cfg` | `\|Direct-FK\|/s_rig` | `root_max_disp` | 画面表现（[联系表](comparisons/contact_sheets/ablation_abcd_left_arm_raise_sheet.jpg)） |
|---|---|---|---:|---:|---:|---|
| `A_cached_zero` | 缓存 Llama-3 | 零向量 | 1.0 | **`0.0094 ~ 0.0097`** | `0.074 ~ 0.431` | 物理正常，无文本指导随机下蹲 |
| `B_cached_text` | 缓存 Llama-3 | 原始 Mistral | 1.0 / 2.0 | `0.037` / `0.342 ~ 0.374` | `0.536 ~ 0.655` | 站立偏僵硬，未飞出画面 |
| `C_native_zero` | 原始 Mistral | 零向量 | 1.0 | **`1.983 ~ 2.241`**（恶化 **~210×**） | **`6.547 ~ 10.094`** | **直接飞出画面顶部** |
| `D_native_text` | 原始 Mistral | 原始 Mistral | 1.0 / 2.0 | `0.706 ~ 0.739` / `0.485 ~ 0.487` | `1.486 ~ 2.817` | **悬空大字形僵硬姿态** |

**注意：** 这里反映的是“跨 LLM 空间未对齐”，而不是“TopX 原生编码思路本身比缓存差”。只要保持 Llama-3 同空间，X-Bot 52 的 52 条描述字符串本身与上一轮缓存 **0/52 差异**。

---

### 6. 完整语义输入是否改善 Box2TopX 的动画生成与缺失动作补全效果？

**未对齐 Mistral-7B 全面劣化了 `T3` 与 `T4+R5`，远差于 `PCHIP` 和 `T4_R5_no_sem`。**（360 组汇总见 [retest_summary.json](metrics/retest_summary.json) 与 [box2topx_semantic_retest.png](comparisons/plots/box2topx_semantic_retest.png)。）

#### 复杂自然留出测试集 `D3_test`（`N07–N12`）

| 条件 | 方法 | `nkf_fk_all_rel_bu` | `nkf_rot_mean_deg` | `jerk_p95` | `boundary_jump_bu` | `\|Direct-FK\|` | 平均耗时 |
|---|---|---:|---:|---:|---:|---:|---:|
| `K3_9` | `B1_SLERP` | `0.0534` | `1.84°` | `1,448.1` | `0.0496` | `0.0000` | `0.0s` |
| `K3_9` | `B2_PCHIP` | **`0.0514`** | **`1.74°`** | **`517.1`** | `0.0598` | `0.0000` | `0.0s` |
| `K3_9` | `T3_no_sem` | `0.3577` | `33.38°` | `35,889.6` | `0.4160` | `0.0357` | `10.3s` |
| `K3_9` | `T3_full_sem`（Mistral） | `0.5743` | `30.54°` | `59,784.2` | `0.6387` | **`0.6671`** | `20.7s` |
| `K3_9` | `T4_R5_no_sem` | **`0.0532`** | `3.49°` | `562.5` | `0.0629` | **`0.0063`** | `2.5s` |
| `K3_9` | `T4_R5_full_sem`（Mistral） | `0.3816` | `16.43°` | `16,761.4` | `0.1033` | **`0.5914`** | `5.1s` |
| `G2_20` | `B2_PCHIP` | `0.1224` | **`4.15°`** | **`658.8`** | `0.0125` | `0.0000` | `0.0s` |
| `G2_20` | `T4_R5_no_sem` | **`0.1217`** | `5.97°` | `672.3` | **`0.0124`** | `0.0038` | `2.5s` |
| `G2_20` | `T4_R5_full_sem`（Mistral） | `0.5118` | `28.82°` | `6,460.1` | `0.0727` | **`0.3777`** | `5.0s` |
| `G3_30` | `B2_PCHIP` | `0.1477` | **`5.63°`** | **`648.0`** | `0.0125` | `0.0000` | `0.0s` |
| `G3_30` | `T4_R5_no_sem` | **`0.1469`** | `7.71°` | `672.6` | **`0.0123`** | `0.0046` | `2.5s` |
| `G3_30` | `T4_R5_full_sem`（Mistral） | `0.5386` | `30.63°` | `6,274.6` | `0.0743` | **`0.4563`** | `5.1s` |

#### 实拍代理参考 `Simple_Test (D2)`（注：M5 Direct IK 为代理参考，非独立动捕真值）

- **`K3_9`：** `B1_SLERP` `0.0054` / `B2_PCHIP` `0.0086` / `T4_R5_no_sem` `0.0104`（`jerk = 236.1`） vs `T4_R5_full_sem` **`0.4226`（`jerk = 17,148.6`，恶化 ~40×）**。
- **`G2_20` / `G3_30`：** `T4_R5_no_sem` 为 `0.0256` / `0.0350`，而 `T4_R5_full_sem` 暴涨至 **`0.5926` / `0.6175`**（恶化 **17–23×**）。
- **目视诊断（[N07_run K3_9 联系表](comparisons/contact_sheets/retest_N07_run_K3_9_sem_sheet.jpg)）：** 所有方法均精确锁住了已知关键帧（`OBS`），但每到未知帧（`UNK`），`T3_full_sem` 与 `T4_R5_full_sem` 都会**瞬间弹跳成悬空的僵硬 T-pose**；而 `T4_R5_no_sem` 保持了自然连续的奔跑动作。

---

### 7. 对非人形骨架（`Sheep`、`Bird`）的测试效果如何？

- **独立骨架建模与导出链路完全打通：**
  - `Sheep`（`J=24`, 四足, `side_check=16/16`）：8 组 `.bvh` 回读误差 `8.3e-7 ~ 1.1e-6`, `deg6d = 0`。
  - `Bird`（`J=55`, 禽类, `side_check=38/38`）：8 组 `.bvh` 回读误差 `6.2e-7 ~ 8.0e-7`, `deg6d = 0`。
- **动作生成结果（原始未对齐 Mistral-7B，见 [nonhumanoid_tests.json](metrics/nonhumanoid_tests.json) 与 [Sheep 联系表](comparisons/contact_sheets/nonhumanoid_sheep_mistral_sheet.jpg)）：**
  - `Sheep`: `|Direct-FK|/s = 0.9606 ~ 2.0329`（`lower_head` 在空中剧烈翻滚）。
  - `Bird`: `|Direct-FK|/s = 0.9101 ~ 3.2600`（同样因跨空间向量失配而严重崩塌）。

---

### 8. 下一步有哪些值得继续研究的问题？

1. **优先（最高性价比）：** 待 `meta-llama/Meta-Llama-3-8B-Instruct` 审批通过后，**直接复用本轮全部脚本（`--backbone llama3`）**运行 `nf4_gpu` 编码（仅需约 3 分钟）并复测，正式回答“同空间原版语义编码是否改善 Box2TopX 补全”。
2. **备选（若 Llama-3 长期无法获取）：** 基于本轮发现的 **`pair_r = 0.943 ~ 0.969` 强几何一致性**，研究**跨编码器轻量线性/Procrustes 对齐层**（或用更多公开文本-句对拟合稳定 4096→4096 映射），检验对齐后的 Mistral-7B 能否在不微调 `topx.pt` 的前提下恢复正常物理与文本控制。
3. **方法边界：** 即使在 `no_sem` 正常条件下，`Box2TopX T4+R5` 在 `D3_test` 上也仅与 `PCHIP` 基本持平（`0.1217` vs `0.1224`），在 `Simple_Test` 上甚至略逊于 `SLERP/PCHIP`；若原版 Llama-3 语义仍无法拉开显著差距，说明当前冻结生成模型的价值主要集中在**长遮挡先验与复杂全身协同补全**，而非简单低遮挡动作。

---

## 二、关键产物与人工复核入口

| 产物类型 | 路径 | 说明 |
|---|---|---|
| 向量对齐图表 | [embedding_alignment_mistral_vs_llama3.png](comparisons/plots/embedding_alignment_mistral_vs_llama3.png) | 余弦相似度 vs 旋转不变几何相关性 |
| 四组消融图表 | [semantic_ablation_abcd.png](comparisons/plots/semantic_ablation_abcd.png) | A/B/C/D 肢体位移与 `\|Direct-FK\|/s` |
| 补全复测图表 | [box2topx_semantic_retest.png](comparisons/plots/box2topx_semantic_retest.png) | `Simple_Test` / `D3_test` 6 方法对比 |
| 左右与速度图表 | [native_text_lr_speed.png](comparisons/plots/native_text_lr_speed.png) | X-Bot 左右互换与快慢对照 |
| 同步对比视频 | [comparisons/videos/](comparisons/videos/) | 6 段 MP4（含消融、`N07_run`、`N12_punch_kick`、`Sheep`、`Bird`） |
| 联系表 | [comparisons/contact_sheets/](comparisons/contact_sheets/) | 6 张关键帧联系表 JPG |
| 可编辑 Blender 工程 | [animations/](animations/) | 12 套 `.blend` / `.glb` / `.fbx`（回读误差 `1e-6 ~ 2e-6`） |
| 非人形 BVH | [runs/nonhumanoid/](runs/nonhumanoid/) | `Sheep` 与 `Bird` 各 8 组 `.bvh` |
| 审计与复现文档 | [ENCODING_AUDIT.md](ENCODING_AUDIT.md) / [ENVIRONMENT.md](ENVIRONMENT.md) / [COMMANDS.md](COMMANDS.md) / [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) | 源码契约、环境与权重 SHA256、命令与失败剖析 |
| 全量指标 JSON | [metrics/](metrics/) | 全部原始数据表（含 `embedding_verification.json`、`retest_summary.json`、`cross_space_alignment_diagnostic.json`） |
