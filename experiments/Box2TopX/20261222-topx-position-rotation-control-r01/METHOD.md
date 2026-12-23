# 实验方法说明 (`METHOD.md`)

## 1. 条件模式定义 (`C0–C6`)

| 编号 | 名称 | `pos_mask` (`0:3`) | `rot_mask` (`3:9`) | `root_xz` (`13:15`) | `root_head` (`15:17`) | 关键说明 |
|---|---|---|---|---|---|---|
| `C0` | Rest Pose + Text | 无 | 无 | 无 | 无 | 纯官方原生文本生成基线（`cond_mask=None`） |
| `C1` | Full Pos + Full Rot | 全部观测 `(t,j)` | 全部观测 `(t,j)` | 观测帧 `t` | 观测帧 `t` | 控制接口上限；连续帧额外锁定 `9:13`（仅 `(t,t+1)` 同时观测时） |
| `C2` | Joint Pos Only | 全部观测 `(t,j)` | **无** | 观测帧 `t` | **无** | 严格零泄露：位置→旋转恢复。**严禁注入真实旋转** |
| `C3` | Bone Rot Only | **无** | 全部观测 `(t,j)` | **无**（单独记录） | 观测帧 `t` | 严格零泄露：旋转→位置恢复。另外报告 `C3_root`（旋转+根平移）以区分根平移未知 vs 模型姿态误差 |
| `C4` | Partial Joint Pos | 稀疏关键关节（躯干+四肢主链末端/中段，共 11 关节） | **无** | 观测帧 `t` | **无** | 模拟稀疏空间关键点（如 2D/3D 关键点检测仅给大关节） |
| `C5` | Limb Dir + Sparse Pos | 少量关节位置（根 `Hips` + `Head` + 左右手脚末端，6 关节） | 目标肢体**由观测方向零泄露推导**的 Swing 旋转（无轴向 twist） | 观测帧 `t` | **无** | 模拟 DancingBox 的真实输出能力（仅肢体方向 + 少量锚点） |
| `C6` | Noisy + Missing Pos | 高斯噪声 `σ=0.03 BU` 且随机丢弃 `20%` 的 `(t,j)`（固定 seed） | **无** | 观测帧 `t`（同样加噪） | **无** | 测试位置误差与随机缺帧下的鲁棒恢复能力 |

### 关键关节集合（X-Bot 52 真实索引）

- **11 个稀疏主关节 (`C4_PARTIAL_JOINTS`)**：`Hips(0)`, `Spine2(7)`, `Head(17)`, `LeftArm(15)`, `LeftForeArm(18)`, `LeftHand(20)`, `RightArm(16)`, `RightForeArm(19)`, `RightHand(21)`, `LeftFoot(9)`, `RightFoot(8)`。
- **6 个稀疏末端锚点 (`C5_ANCHOR_JOINTS`)**：`Hips(0)`, `Head(17)`, `LeftHand(20)`, `RightHand(21)`, `LeftFoot(9)`, `RightFoot(8)`。
- **主要肢体方向骨段 (`C5_LIMB_BONES`)**：`(LeftArm→LeftForeArm)`, `(LeftForeArm→LeftHand)`, `(RightArm→RightForeArm)`, `(RightForeArm→RightHand)`, `(LeftUpLeg→LeftLeg)`, `(LeftLeg→LeftFoot)`, `(RightUpLeg→RightLeg)`, `(RightLeg→RightFoot)`（共 8 段）。

## 2. 三种时间观测密度

- **Dense (`dense60`)**：全部 60 帧（`0..59`）。
- **Sparse 9 keyframes (`K3_9`)**：`[0, 8, 16, 24, 32, 40, 48, 56, 59]`（复用历史 stride-8）。
- **20-frame gap (`G2_20`)**：隐藏居中连续 20 帧 `[20, 40)`，保留 `[0..19]` 与 `[40..59]`。

## 3. 零泄露构造原则（`pos_rot_control_lib.py`）

1. **绝不直接编码隐藏后的完整序列**：在调用 `encode_ktjd17_channels` 前，构造**仅包含观测信息**的输入姿态：
   - 仅位置模式（`C2/C4/C6`）：首先清空所有真实旋转；使用 `solve_pos_only_ik()` 仅从**当前观测帧的关节位置**解算零泄露 IK 旋转（绝不读取 `gt_local_rotations`！）；对未观测帧用 `SLERP/PCHIP` 从已知帧插值（`build_zero_leakage_interp`）。
   - `C3`（仅旋转）：清空所有真实根平移（设为 Rest `Hips` 常量），仅保留观测帧的局部旋转；**单独**在 `C3_root` 对照组中提供观测帧根位置以隔离平移影响。
   - `C5`（肢体方向+稀疏位置）：仅使用观测帧肢体单位方向向量计算最小弧对齐 Swing 旋转（`align_mat`，不包含任何沿骨轴 twist 分量！），与少量关节位置共同构造条件。
2. **绝不锁定跨帧泄露通道**：`vel (9:12)` 和 `contact (12)` 仅在 `C1` 且 `(t, t+1)` 两帧**均被观测**时锁定；`C2–C6` 一律不锁定 `9:13`。
3. **无泄露平滑根轨迹**：对稀疏/缺帧序列，`encode_zero_leakage_condition` 的根轨迹仅基于**已观测帧的插值**计算 `smooth_root_xz`；隐藏帧被修改时条件张量逐比特不变。

## 4. 恢复方法对比（Stage 4）

| 方法 | 说明 |
|---|---|
| `B1_IK` | 传统 FK/IK：对 `C2/C4/C6` 用零泄露位置 IK（未观测帧保持最近观测/插值），对 `C3` 用 FK，对 `C5` 用方向对齐 IK |
| `B2_IK_SLERP` | 在观测帧执行零泄露 IK 后，对隐藏帧执行四元数 SLERP + 根平移线性插值 |
| `B3_IK_PCHIP` | 在观测帧执行零泄露 IK 后，对隐藏帧执行展开旋转向量 PCHIP + 根平移 PCHIP |
| `U1_UniMate` | 现有 UniMate `HML-12` 适配器（仅在真正支持的条件上运行，严禁注入真实旋转） |
| `T3_TopX_Pure` | 从纯噪声出发，使用 `cond_mask` 逐步 clamping（`steps=50, cfg_text=2.0, t_start=0.0`） |
| `T4_TopX_Guided` | 使用**仅由观测数据构造的** `B3_IK_PCHIP` 初值进行部分加噪 Flow Matching 修正（`t_start=0.75, steps=50, cfg_text=2.0`） |
| `T4_R5` | 在 `T4_TopX_Guided` 输出上施加已有运动学一致性后处理 `R5`（单独统计） |
| `posthoc_fk_proj` | **独立隔离扩展**：针对 `C2/C4/C6`，在 `T3/T4` 输出旋转基础上用 2-bone/direction 投影对齐观测位置，**单独建表，不混入原生 TopX 指标** |

## 5. 不可辨识轴向旋转测试（`S09`、`S10`）

- **`S09_forearm_axial_twist`**：在立正/半屈肘基础姿态上，令 `mixamorig:LeftForeArm` 绕其骨轴（`LeftHand - LeftForeArm = [+0.2378, 0, 0]`）做 `0° → +90° → 0°` 正弦往返扭转；`LeftHand` 关节位置严格不变（理论位移 `= 0`），仅手部及手指子骨骼围绕腕轴自转。
- **`S10_wrist_roll`**：在相同基础姿态上，令 `mixamorig:LeftHand` 绕其前臂轴做 `0° → +90° → 0°` 正弦往返扭转；`LeftElbow`/`LeftHand` 位置严格不变。
- 评估时通过 **swing–twist 分解**（`R = R_swing @ R_twist`，轴为父→子rest骨轴）将旋转误差拆分为：
  - `swing_err_deg`：改变子骨骼方向的摆动误差（理论上可从位置辨识）；
  - `twist_err_deg`：绕骨轴的自转误差（仅凭该骨两端的关节位置**在几何上完全不可辨识**）。
