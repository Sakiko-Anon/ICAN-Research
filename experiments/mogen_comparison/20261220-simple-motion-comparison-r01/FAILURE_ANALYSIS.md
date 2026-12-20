# 失败尝试与误差来源分析（FAILURE_ANALYSIS.md）

实验编号：`20261220-simple-motion-comparison-r01`

本文档按实验执行顺序，完整记录所有失败尝试、被发现的工程 bug 以及定量定位到的核心误差来源，**不隐藏任何失败结果**。

---

## 一、工程执行中的失败尝试与修复

| 序号 | 阶段 | 问题现象 | 根因 | 修复措施 |
|---|---|---|---|---|
| 1 | Pi3 首次冒烟 | `HF_HUB_OFFLINE=1` 报错 `LocalEntryNotFoundError` | HF 缓存目录 `models--yyfz233--Pi3` 中仅有 0 字节 `.incomplete` 残留，真实权重位于 `dancingbox/DancingBox/step1_bbox/Pi3/model.safetensors` | 修改 `scripts/run_pi3.py` 直接用 `safetensors.load_file` 加载本地权重 |
| 2 | Pi3 画面比例 | 官方 `load_images_as_tensor` 将 1920×1080 强压为 **504×504**，木偶被横向压扁 **1.78×** | 官方代码使用 `actual_size = min(W_orig, H_orig)` 计算方形尺寸 | 改写 `load_video_aspect_preserving` 为 **672×378**（同像素预算 254,016，保持精确 16:9，无额外显存开销）；保留 504×504 冒烟日志作对照 |
| 3 | SAM2 `tpose-arms` v1 | `left_forearm` 掩膜缩水至 21–39 px（正常约 446 px） | 首帧点击坐标偏右 ~15 px，误落到肘/腕金属关节销与木掌区域 | 在 3× 放大网格图 `grid_M00/M12/M20.jpg` 上重选坐标并补加 `M12/M20` 锚点，修复至 411–514 px（28/28 帧清晰分离） |
| 4 | SAM2 `standing-leg-knee` v1–v3 | v1 中 M08–M29 `right_shin` 吞并 `right_thigh`；v2 因历史状态重叠仍呈紫色交叠；v3 中 M01–M07 大腿吞并小腿 | 默认 `non_overlap_masks=False` 且在旧状态内追加修正点会残留历史污染 | 在 `run_sam2.py` 增加 `--fresh_state --non_overlap`，在 `M00/M01/M08/M16/M25` 重置状态并分离大腿/小腿；30/30 帧均获得两段分离掩膜（仅 M22–M23 小腿蓝膜略偏向脚部） |
| 5 | UniMate 首次冒烟 | `google/flan-t5-base` 初始化挂起 >180 s | 未设置 `HF_HOME=/home/felix/hf-cache` 与 `HF_HUB_OFFLINE=1`，模型尝试联网访问 HuggingFace | 指定本地缓存环境变量，并重构为单进程批处理 `run_unimate_batch.py`（权重与 T5 仅加载一次，48 路 22 分钟跑完） |
| 6 | Blender 4.0.2 导出 | 读取历史 `cond.npy` 报 `ModuleNotFoundError: No module named 'numpy._core'` | `cond.npy` 由 NumPy 2 序列化，Blender 4.0.2 内置 NumPy 1.x | 提前提取纯 JSON `intermediate/rig52_meta.json`，跨版本零依赖加载 |

---

## 二、核心误差来源分层定位（按“动捕 → 映射 → 生成”拆解）

### 1. 运动捕捉层（MoCap）

- **DancingBox 分段 MoCap（Pi3 + SAM2.1 + CoTracker3）**：
  - 在低遮挡短视频上，6/6 视频实现 **100% 有效 3D 分段观测覆盖率**（无掉段补值）。
  - **薄圆柱体单目深度倾角偏差（真实局限）**：Pi3 仅靠单机位视角估计 3D 点云时，对细长圆柱木段存在轻微前后 Z 轴倾角偏差：
    - `standing-idle`：`left_upper_arm` 首帧向量 `[0.10, -0.96, -0.26]`（约 15° Z 向倾角），静止期帧间抖动约 0.018 BU。
    - `standing-leg-knee`：`right_shin` 首帧向量 `[-0.04, -0.77, +0.64]`，导致站立首帧计算出的膝关节弯曲角为 **42.3°**（实拍约 0° 伸直），并在 M22–M23 因小腿掩膜偏至脚部引起短暂跳变。
    - `tpose-arms`：`right_upper_arm` 首帧向量 `[-0.88, +0.17, +0.44]`（约 26° Z 向倾角）。
  - **人手操作遮挡**：`standing-arm-elbow` 中 `left_forearm` 的 CoTracker3 平均可见率降至 **0.55**（`t=3.8–5.6s` 手指握持木臂操作时出现尖峰跳变）；`standing-leg-knee` `right_shin` 可见率降至 **0.33**。
- **MoCapAnything V2（M4）**：
  - **高频抖动极严重**：6 段视频平均核心关节位置 `jerk P95 = 2515.5 BU/s³`，是 M5/M6/M7 的 **130–500 倍**，是 UniMate 的 **3–4 倍**。
  - **误动与静止漂移严重**：在完全静止的 `standing-idle` 上产生 **0.428 BU** 的虚假肢体位移；6 段平均非目标肢体最大位移高达 **0.661 BU**（所有方法中最高）；在 `tpose-arms` 末端，原本垂下的左臂被错误拉回高举至 **130°**。

### 2. 骨骼映射与初始姿态层（Mapping & Rest Pose）

- **本轮 M5 / M6 / M7 已验证修复了历史 S0 初始姿态偏置**：
  - 保留 X-Bot 原始 T-pose Rest Pose，站立视频通过显式肩关节旋转让双臂垂下（首帧左/右臂抬角约 **10° / 6°**，而非 T-pose 的 90°）。
  - `tpose-arms` 首帧自然落在 **81° / 100°**（接近水平 T-pose）。
  - 所有 7 种方法均严格保持骨骼长度不变（最大骨长误差 `< 1e-5 BU`）。
- **DancingBox M1 的归一化蹲姿偏置（新发现）**：
  - `custom_generate_sequence.normalize_hint` 默认使用 `target_height=1.3, y_offset=0.2`，将原本站立的木偶缩放到偏低身高，导致 HumanML3D 模型在全部 6 段站立/T-pose 视频首帧都生成**屈膝蹲坐姿态**：X-Bot 归一化基准站姿 `Hips.y = 0.875`，而 M1 首帧平均仅 `0.772`（s42）/ `0.688`（s43），最低达 **`0.445`**（`tpose-arms` s43）。
- **M4 跨模型结构映射误差**：
  - 52/52 关节名与帧率（30 FPS）精确对齐，但 MoCapAnything V2 对木偶极简几何（无五官、无纹理、细金属关节销）缺乏人类先验，且人手进入画面时常把操作者手指运动误认为木偶肢体姿态。

### 3. 动作生成层（MoGen）

- **Box2UniMate_A（M2 Dense & M3 Sparse）**：
  - **RIC–FK 解耦缺陷在“干净低遮挡单窗口”上被铁证复现**：
    - 全部 **24 路 M2 Dense**（含 `win60` 单窗口与 `full` 全长）：被锁定的末端 `RIC` 位置通道 RMS 严格为 **`0.00000`**，但通过 6D 旋转经固定骨长 FK 解码后的根相对末端误差高达 **`0.148 – 0.672 BU`**（`win60` 平均 `0.327` / `0.369`）！
    - 即使在**完全静止的 `standing-idle`** 单窗口上，M2 Dense 的 `RIC=0.00000` 而 `FK=0.148–0.219`，全长 seed 43 甚至无故挥臂 **0.653 BU**。
    - `M3 Sparse` 在与 M6/M7 完全相同的稀疏关键帧上，单窗口末端偏差（相对 M5）高达 **0.437 / 0.485 BU**，而 M6/M7 仅 **0.008 / 0.012 BU**（差 **40–55 倍**）。
  - **长序列分窗硬切接缝极严重**：
    - 全长 `full` 序列（2–4 个窗口接缝）在每个 60 帧窗口边界（`t=2.0s, 3.5s, 5.0s, 6.5s`）出现高达 **0.263 – 0.757 BU** 的单帧瞬跳（`tpose-arms` M3 s42 最大接缝跳变 **0.757 BU**，几乎等于整条手臂长度！），带动 `jerk P95` 飙升至 **537 – 872 BU/s³**。
  - **跨 seed 不稳定性**：同一视频同一提示词下 seed 42 与 seed 43 表现截然不同（如 `standing-lifting_arm` s43 开局把双臂举到 **105°**，`standing-idle` s43 臂部自发摆动 **0.653 BU**）。
- **DancingBox 原生 MoGen（M1）**：
  - 优点：单窗口可覆盖全部 6 段视频（≤148 帧 @ 20 Hz），**无拼接接缝跳变**，帧间较平顺（`jerk P95 = 17.6–29.3 BU/s³`）。
  - 缺点：（1）归一化导致的蹲坐初始姿态；（2）强烈的非目标全身多余运动（平均 `inactive_max_disp = 0.278–0.365 BU`，`root_drift = 0.085–0.101 BU`）；（3）对 `standing-bending_elbow`、`standing-leg-knee`、`tpose-arms` 这类非日常全身语料动作泛化失败；（4）seed 方差大（如 `standing-lifting_arm` s42 捕捉到了抬臂，但 s43 全程僵在屈肘姿态）。

---

## 三、结论边界

- **无独立 3D 真值**：所有 `proxy_ee_rms_vs_M5` 与角度相关性指标均仅衡量“相对 M5 分段动捕 IK 代理的一致性”，**不得**解读为相对实体木偶真实关节角度的绝对准确率。
- **尚未运行“锁肩肘旋转子槽”的 UniMate 消融**：本轮严格复现历史 `Box2UniMate_A`（仅锁末端 RIC 位置 + 根通道）以验证低遮挡场景下是否仍存在该缺陷；修复后的旋转锁消融列入下一步最高优先级。
- **人工标注模板已备齐**：88 张原视频关键帧及 `comparisons/annotation_keyframes/manual_annotation_template.csv` 已导出，待后续独立人工测量角度后做真值复核。
