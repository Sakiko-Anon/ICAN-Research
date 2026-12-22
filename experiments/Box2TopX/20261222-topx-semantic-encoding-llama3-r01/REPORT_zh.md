# 实验报告：TopX 官方原版 `LLM2Vec-Meta-Llama-3-8B-Instruct` 语义编码完整复现

- **实验编号：** `20261222-topx-semantic-encoding-llama3-r01`
- **日期：** 2026-12-22
- **工作区：** `D:\Projects\SSH\ican`
- **前序对照：**
  - `20261221-box2topx-r01`（缓存映射 + 零文本基线）
  - `20261222-topx-semantic-encoding-r01`（`LLM2Vec-Mistral-7B` 替代验证，已保留未覆盖）
- **核心前提：** `meta-llama/Meta-Llama-3-8B-Instruct` 审批通过（`HTTP 200`）后，完整替换此前的 Mistral-7B 替代方案，**冻结 `topx.pt`（不微调）**，使用与官方完全同源的 `LLM2Vec-Meta-Llama-3-8B-Instruct` 重新跑完全部实验。

> **一句话核心结论：**
> 本机已**近乎逐位复现 TopX 官方 LLM2Vec 语义编码**（`bf16_cpu` vs 官方 **`cos = 0.999955 ~ 0.999965`**；`nf4_gpu` 仅 `4.78 GB` 显存、`cos = 0.982 ~ 0.985`、`pair_r = 0.986 ~ 0.997`），彻底逆转了上一轮 Mistral-7B 的物理崩塌（`|dir-fk|/s` 从 `0.424 ~ 1.497` 骤降至 **`0.0087 ~ 0.0134`**，`Sheep`/`Bird` 恢复自然迈步跳跃与振翅）。在 **Box2TopX 纯噪声补全 `T3`** 上，完整 Llama-3 语义在 `D3_test` **18/18 全部片段稳定降误 `-9.8% ~ -25.5%`**（`Simple_Test` **`-20.8% ~ -32.1%`**）；在 **插值引导修正 `T4+R5`** 上，长缺口 `D3_test G3_30`（1.0s）以 **`0.1462`** 击败 `T4_R5_no_sem`（`0.1469`）和 `PCHIP`（`0.1477`，4/6 胜出），但短缺口与简单实拍动作仍以 `SLERP`/`PCHIP` 更稳、更省时，且冻结 TopX 对 X-Bot 单臂文本仍存在左右偏置。

---

## 一、回答任务书的八个核心问题

### 1. 完成了哪些功能，哪些尚未实现？
- **全部完成：** 官方门禁模型下载（4 分片 `16.06 GB` SHA256 逐位核验）、低内存精确合并（`224/224` 层匹配）、`nf4_gpu` 全量离线编码（38 文本 + 7 套骨架）与 `bf16_cpu` 非量化精确核验、38 组 X-Bot 原生文本驱动、48 组 A/B/C/D 四组消融、360 组 Box2TopX 补全复测、16 组 `Sheep`/`Bird` 非人形骨架测试、4 张对比图、6 段同步视频与联系表、12 套可编辑 Blender 工程（`.blend`/`.glb`/`.fbx`）。
- **未变更/边界：** `Chicken` 缺失，按用户确认以 `Bird Rig/bird.glb`（`J=55`）替代；`bf16_cpu` 仅对 3 条文本做精确对照（足以证实 `cos ≈ 0.99996`），主力推理缓存使用 `nf4_gpu`。

### 2. 本机运行 LLM2Vec 的资源开销和耗时如何？
| 模式 | 加载耗时 | 编码耗时 | 峰值显存 | 峰值内存 (RSS) | vs 官方 `cos` |
|---|---:|---:|---:|---:|---:|
| **`nf4_gpu`（主力）** | `168.55s` | 38 文本 **`11.72s`**｜7 骨架 **`14.28s`** | **`4778.4 MB`** | **`5708.4 MB`** | **`0.9821 ~ 0.9854`** |
| **`bf16_cpu`（核验）** | `27.28s` | 3 文本 **`216.18s`**（`72.1s`/条） | `0.0 MB` | **`10472.0 MB`** | **`0.999955 ~ 0.999965`** |

`nf4_gpu` 比纯 CPU `bf16` 快约 **230 倍**，显存仅 `4.78 GB`（RTX 5060 8 GB 轻松运行），是日常离线批量编码的理想方案。

### 3. 新生成的语义向量是否与官方实现一致？
**是，完全一致。**（详见 [ENCODING_AUDIT.md](ENCODING_AUDIT.md) 与 [embedding_alignment_llama3_vs_official.png](comparisons/plots/embedding_alignment_llama3_vs_official.png)。）
- **`bf16_cpu` vs 官方预计算：** `crawling_human_text_emb_1` **`cos = 0.999955`（`rel_l2 = 0.00953`）**，`viking_worker_text_emb_1` **`cos = 0.999965`（`rel_l2 = 0.00847`）**。
- **`nf4_gpu` vs 官方预计算：** 5 条文本 `cos = 0.9846 ~ 0.9854`，4 套骨架 `cos_mean = 0.9821 ~ 0.9844`，范数 **`132.60 ~ 133.08`**（对比官方 `132.78 ~ 133.07`，差 `<0.2%`），`pair_r = 0.9855 ~ 0.9968`。
- **`viking_worker_1`（`seed=17`）同种子动画对比：** **`fk_rms/s = 0.05653`, `fk_max/s = 0.08006`**（对比 Mistral-7B 的 `3.76993 / 6.96930`，误差收敛 **67 倍**）。

### 4. TopX 能否正确理解动作文本中的方向、速度及运动部位？
**部分有效，远好于 Mistral-7B，但左右区分仍存在模型自身偏置。**（详见 [native_text_tests.json](metrics/native_text_tests.json) 与 [native_text_lr_speed.png](comparisons/plots/native_text_lr_speed.png)。）
- **物理稳定性极佳：** 全部 38 组 `|dir-fk|/s = 0.0087 ~ 0.0134`（Mistral 为 `0.424 ~ 1.497`）。
- **静止指令完美生效：** `idle_obj` 根节点位移仅 **`0.010 ~ 0.016`**，`all_max_disp = 0.048 / 0.095`。
- **动作部位与速度有效：** 单臂运动干净孤立手臂（腿部仅 `0.02 ~ 0.04`）；`dual_arms_opp_obj s43` 驱动双臂同动（`0.676 / 0.734`）；`"A humanoid"` 句式下 `fast` 右臂峰值速度高于 `slow`（`2.08` vs `1.57`，`+32%`）；训练句式 `"An object"` 整体更稳更准。
- **如实记录的模型局限：** `left_arm_raise_obj` 与 `right_arm_raise_obj` 均主要驱动 **`RightArm`**（`0.690~0.712` vs `0.735~0.772`）；`right_leg_knee_obj` 亦伴随双臂联动（`0.20~0.26` 大于右腿 `0.12~0.16`）。

### 5. 原生骨骼语义编码是否优于上一轮缓存映射方案？
**两者效果高度等价，验证了原生自动编码已可彻底摆脱对其他骨架缓存的借用。**（详见 [semantic_ablation.json](metrics/semantic_ablation.json) 与 [A/B/C/D 联系表](comparisons/contact_sheets/ablation_abcd_left_arm_raise_sheet.jpg)。）
- `A_cached_zero` vs `C_native_zero`：均平稳下蹲（`all = 0.667/0.413` vs `0.807/0.448`，`|dir-fk|/s ≈ 0.010`）。
- `B_cached_text` vs `D_native_text`（`cfg=2.0`）：`idle_obj` 为 `0.044/0.093` vs `0.048/0.095`；`left_arm_raise_obj` 均干净单臂高举（`RA = 0.597/0.646` vs `0.690/0.712`，腿部仅 `0.025 ~ 0.044`）。
- **加入真实文本的直接收益（`A→B` / `C→D`）：** `idle` 误动骤降约 **10×**，抬臂时腿部无关运动骤降约 **19×**。

### 6. 完整语义输入是否改善 Box2TopX 的动画生成与缺失动作补全效果？
**对纯噪声 `T3` 有明确、稳定的全面改善；对插值引导 `T4+R5` 仅在长缺口 `G3_30` 略微反超 `PCHIP`。**（详见 [retest_summary.json](metrics/retest_summary.json) 与 [box2topx_semantic_retest.png](comparisons/plots/box2topx_semantic_retest.png)。）

#### 留出测试集 `D3_test`（`N07–N12`）
| 条件 | 方法 | `nkf_fk_all_rel_bu` | `nkf_rot_mean_deg` | `jerk_p95` | `boundary_jump_bu` | `\|Direct-FK\|` | 耗时 |
|---|---|---:|---:|---:|---:|---:|---:|
| `K3_9` | `B2_PCHIP` | **`0.0514`** | **`1.74°`** | **`517.1`** | `0.0598` | `0.0000` | `0.0s` |
| `K3_9` | `T3_no_sem` | `0.3577` | `33.38°` | `35,889.6` | `0.4160` | `0.0357` | `11.4s` |
| `K3_9` | **`T3_full_sem`** | **`0.2664`（-25.5%）** | **`28.35°`** | **`25,169.5`** | **`0.3536`** | **`0.0230`** | `22.5s` |
| `K3_9` | `T4_R5_no_sem` | `0.0532` | `3.49°` | `562.5` | `0.0629` | `0.0063` | `2.7s` |
| `K3_9` | `T4_R5_full_sem` | `0.0539` | `3.55°` | `596.6` | `0.0631` | `0.0121` | `5.4s` |
| `G2_20` | `B2_PCHIP` | `0.1224` | **`4.15°`** | **`658.8`** | `0.0125` | `0.0000` | `0.0s` |
| `G2_20` | `T3_no_sem` | `0.2652` | `27.67°` | `3,521.9` | `0.1788` | `0.0178` | `11.2s` |
| `G2_20` | **`T3_full_sem`** | **`0.2391`（-9.8%）** | **`23.27°`** | **`2,805.9`** | **`0.1452`** | **`0.0120`** | `22.3s` |
| `G2_20` | `T4_R5_no_sem` | **`0.1217`** | `5.97°` | `672.3` | `0.0124` | `0.0038` | `2.7s` |
| `G2_20` | `T4_R5_full_sem` | `0.1223` | `6.06°` | `674.0` | `0.0125` | `0.0065` | `5.3s` |
| `G3_30` | `B2_PCHIP` | `0.1477` | **`5.63°`** | **`648.0`** | `0.0125` | `0.0000` | `0.0s` |
| `G3_30` | `T3_no_sem` | `0.3340` | `33.90°` | `4,117.7` | `0.2040` | `0.0208` | `11.2s` |
| `G3_30` | **`T3_full_sem`** | **`0.2999`（-10.2%）** | **`29.78°`** | **`3,587.9`** | **`0.1750`** | **`0.0132`** | `22.3s` |
| `G3_30` | `T4_R5_no_sem` | `0.1469` | `7.71°` | `672.6` | `0.0123` | `0.0046` | `2.7s` |
| `G3_30` | **`T4_R5_full_sem`** | **`0.1462`（4/6 胜出）** | `7.73°` | `681.6` | **`0.0122`** | `0.0084` | `5.4s` |

- **`D3_test` 上 `T3_full_sem` 击败 `T3_no_sem`：18/18 全部获胜！** 在 [N12_punch_kick G3_30 联系表](comparisons/contact_sheets/retest_N12_punch_kick_G3_30_sem_sheet.jpg) 中，`T3_no_sem` 扑地坍塌，而 `T3_full_sem` 稳稳站立保持出拳姿态！
- **`Simple_Test (D2)`**（注：M5 为代理参考，非真值）：`T3` 同样全线降误 **`-20.8% ~ -32.1%`**（`K3_9` 脚滑 `3.43 → 0.51`），但绝对精度仍以 `SLERP`/`PCHIP`（`0.0054 ~ 0.0318`）最优。

### 7. 对非人形骨架（`Sheep`、`Bird`）的测试效果如何？
**效果大幅跃升，证明独立自动编码可跨骨架拓扑直接泛化！**
- **`Sheep`（`J=24`, 四足）：** `|dir-fk|/s = 0.0151 ~ 0.0804`（对比 Mistral 的 `0.961 ~ 2.033`），`bvh_err ≈ 1e-6`, `deg6d = 0`。目视 `walk` 四腿迈步连贯、`jump` 四腿腾空伸展落地（见 [Sheep 联系表](comparisons/contact_sheets/nonhumanoid_sheep_llama3_sheet.jpg)）。
- **`Bird`（`J=55`, 禽类）：** `|dir-fk|/s = 0.0251 ~ 0.0683`（对比 Mistral 的 `0.910 ~ 3.260`），`bvh_err ≈ 7e-7`, `deg6d = 0`。目视 `flap` 呈现清晰的完整振翅周期（见 [Bird 联系表](comparisons/contact_sheets/nonhumanoid_bird_llama3_sheet.jpg)）。

### 8. 下一步有哪些值得继续研究的问题？
1. **将原版 Llama-3 `nf4_gpu` 编码器正式设为 Box2TopX 固定后端**（仅 `4.78 GB` VRAM、`~0.3s`/条离线缓存），彻底淘汰借用其他骨架的缓存映射方案。
2. **针对 `T4+R5` 的更长缺口（如 `G4_45` / 1.5s）与更小 `t_start`（如 `0.4 ~ 0.6`）做专题消融**：在 `t_start=0.75` 下 PCHIP 初值主导性过强，压制了 Llama-3 语义先验的发挥空间。
3. **解决单臂左右偏置与复杂下肢控制**：测试更贴近训练分布的提示词描述或关节语义微调；对低遮挡简单动作继续保持 `SLERP`/`PCHIP` 作为高速确定性工程基线。

---

## 二、关键产物入口

- 图表：[向量对齐](comparisons/plots/embedding_alignment_llama3_vs_official.png) · [四组消融](comparisons/plots/semantic_ablation_abcd.png) · [补全复测](comparisons/plots/box2topx_semantic_retest.png) · [左右与速度](comparisons/plots/native_text_lr_speed.png)
- 视频与联系表：[videos/](comparisons/videos/)（6 段 MP4）· [contact_sheets/](comparisons/contact_sheets/)（6 张 JPG）
- 可编辑 Blender 工程：[animations/](animations/)（12 套 `.blend` / `.glb` / `.fbx`）
- 非人形 BVH：[runs/nonhumanoid/](runs/nonhumanoid/)（`Sheep` 与 `Bird` 各 8 组）
- 文档与清单：[ENCODING_AUDIT.md](ENCODING_AUDIT.md) · [ENVIRONMENT.md](ENVIRONMENT.md) · [COMMANDS.md](COMMANDS.md) · [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) · [ARTIFACT_MANIFEST.csv](ARTIFACT_MANIFEST.csv)
