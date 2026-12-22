# 失败案例与原因分析 (`FAILURE_ANALYSIS.md`)

> 实验编号：`20261222-topx-semantic-encoding-r01` ｜ 原则：完整保留所有负结果与工程坑点，不隐藏、不粉饰。

---

## 一、核心科学失败：原始未对齐 `LLM2Vec-Mistral-7B` 无法直接替代冻结 TopX 的 Llama-3-8B 编码器

### 现象汇总

| 测试模块 | 正常基线（缓存 Llama-3 `joint_sem` + 零文本） | 原始 Mistral-7B 输入 | 典型失效表现 |
|---|---|---|---|
| Demo 向量核验 | `cos = 1.0`, `rel_l2 = 0` | `cos = -0.020 ~ +0.011`, `rel_l2 = 2.38 ~ 2.51` | 绝对坐标轴近乎**正交**，且范数放大 **`2.21× ~ 2.27×`** |
| `viking_worker_1` 同种子 | 官方参考动作 | `fk_rms/s = 3.770`, `fk_max/s = 6.969` | 与官方动画完全不一致 |
| X-Bot 原生文本（38 组） | `\|dir-fk\|/s = 0.0094 ~ 0.0164` | **`0.424 ~ 1.497`** | 静止动作出现 `root_max_disp = 5.23 ~ 5.67`；左右肢体与速度指令失效 |
| 四组消融 `C_native_zero` | `A`: `\|dir-fk\|/s = 0.0094 ~ 0.0097` | `C`: **`1.983 ~ 2.241`** | X-Bot 直接**飞出画面顶部**（`root_max_disp = 6.55 ~ 10.09`） |
| 四组消融 `D_native_text` | `A`: `0.0094 ~ 0.0097` | `D`: `0.485 ~ 0.739` | 冻结的空中“大字形/海星状”悬浮姿态 |
| Box2TopX 补全 `D3_test K3_9` | `T4_R5_no_sem`: `nkf_fk = 0.0532`, `jerk = 562.5` | `T4_R5_full_sem`: **`nkf_fk = 0.3816`, `jerk = 16,761.4`** | 已知关键帧被锁住，但每到未知帧就**瞬间弹跳回空中僵硬 T-pose** |
| 非人形 `Sheep`（`J=24`） | 正常骨架 `~0.015` | `\|dir-fk\|/s = 0.961 ~ 2.033` | `lower_head` 等动作在空中剧烈翻滚（BVH 回读误差仅 `8.3e-7 ~ 1.1e-6`，排除骨架问题） |
| 非人形 `Bird`（`J=55`） | 正常骨架 `~0.015` | `\|dir-fk\|/s = 0.910 ~ 3.260` | 物理一致性崩塌 60×–220×（BVH 回读误差仅 `6.2e-7 ~ 8.0e-7`） |

### 根因定位
1. **绝对坐标系正交 + 尺度失配：** 虽然 Mistral-7B 与 Llama-3-8B 同为 4096 维且由同一团队（McGill-NLP）用 LLM2Vec 训练，但两者从不同的预训练 LLM 权重出发，4096 个坐标轴不存在一一对应关系（`cos ≈ 0.00`），且 Mistral 向量 L2 范数（`~302`）约为 Llama-3（`~133`）的 `2.27×`。
2. **`joint_sem` 是首要破坏源：** 消融组 `C_native_zero`（仅替换 `joint_sem`、文本置零）将 `|dir-fk|/s` 从 `0.0096` 恶化至 **`2.11`（放大 ~210 倍）**；`B_cached_text`（保留 Llama-3 `joint_sem`、仅换 Mistral 文本）在 `cfg=1.0` 时仅恶化至 `0.017 ~ 0.037`，但在 `cfg=2.0` 下放大至 `0.156 ~ 0.374`。
3. **非对齐文本并非无害，而是叠加噪声：** 在 `D3_test` 的 `G2_20`/`G3_30` 长缺失条件下，`T4_R5_full_sem` 误差是 `T4_R5_no_sem` 的 **3.7×–4.2×**，在 `Simple_Test (D2)` 上甚至达到 **17×–40×**（因为简单实拍动作本身高度平滑，被 Mistral 错误语义强行拉向空中 T-pose）。

### 为什么不是骨架、代码或采样器 Bug？
- X-Bot 52 的 `joint_descriptions` 与上一轮缓存 **0/52 差异**；`Sheep`、`Bird` 的 `side_check` 通过率均为 **100%**。
- 12/12 组 Blender 导出回读误差 **`1e-6 ~ 2e-6`**；16/16 组 `Sheep`/`Bird` BVH 回读误差 **`6.2e-7 ~ 1.1e-6`**，`degenerate_6d = 0`。
- `token_span_audit` 证实 Mistral `[INST] ... [/INST]` 包裹与 `embed_mask` 句子跨度提取完全对齐。
- 同一批代码保留缓存 Llama-3 `joint_sem`（`A_cached_zero` / `T4_R5_no_sem`）时，`D3_test` 仍保持 **`|dir-fk|/s = 0.0038 ~ 0.0097`** 与 `PCHIP` 持平。

---

## 二、工程过程失败与已修复问题

| 阶段 | 问题 | 根因 | 修复 |
|---|---|---|---|
| 模型下载 | WSL 经代理下载 HF 仅 `~90 KB/s` | 单连接代理限速 | 改用 Windows 直连 ModelScope 官方镜像 6 并发分块下载（`4.82~4.92 MB/s`），逐片核验 SHA256 与 HF LFS 一致 |
| LoRA 合并 | 初始键名匹配 `0/224` | `MistralEncoderModel` 键名为 `layers.*`，基础模型分片为 `model.layers.*` | `merge_mistral_lora.py` 补全 `model.` 前缀，224/224 精确匹配 |
| NF4 加载 | `ValueError: .to is not supported for 4-bit` | `accelerate>=1.15` 在 `transformers 4.44` 调用 `dispatch_model` 时对单卡 4-bit 误调 `.to(0)`，且当时 `is_loaded_in_4bit` 尚未置位 | 在 `_safe_dispatch` 按 `Params4bit`/`Int8Params` 检测跳过冗余 `.to(0)` |
| NF4 前向 | `rotary_emb` 张量设备不一致（`cpu` vs `cuda:0`） | 跳过 `dispatch_model` 后非参数缓冲区 `inv_freq` 留在 CPU | 在 `_safe_dispatch` 显式将所有 `_buffers` 与未量化参数搬运至 `cuda:0` |
| 视频渲染 | `Sheep`/`Bird` 初版联系表骨架极小 | 全局坐标 `ptp()` 被根节点漂移拉爆 | 改为每帧相对根节点居中缩放（`pos[t] - pos[t, 0]`） |
| 消融图表 | 初版 `semantic_ablation_abcd.png` 下排标题与上排 x 标签重叠 | 默认子图间距过紧 | 设置 `fig.subplots_adjust(hspace=0.44, wspace=0.22)` 重绘并目视复核 |

---

## 三、指标边界与未完成项

- **`inactive_motion_bu` 为 `NaN`：** `box2topx_semantic_retest.json` 的三组条件（`K3_9`、`G2_20`、`G3_30`）均为全身帧缺失（无“非目标静止关节”掩码集合），故该指标按设计返回 `NaN`，已在报告中如实标注。
- **尚未完成的官方复现：** `meta-llama/Meta-Llama-3-8B-Instruct` 门禁访问仍在等待审批；因此“严格原版 Llama-3 语义编码是否改善 Box2TopX 补全”**目前仍未得出结论**，必须等审批通过后用同一套脚本零改动复跑（`--backbone llama3`）才能下结论。
- **`Chicken` 资产缺失：** 经用户确认 A3 采用 `provided_models/Bird Rig/bird.glb`（`J=55`）替代。
