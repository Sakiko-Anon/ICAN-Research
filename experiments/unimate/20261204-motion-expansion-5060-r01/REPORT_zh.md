# UniMate Motion Expansion 实验报告（RTX 5060 / r01）

## 结论

本轮已实际完成 A、B、C、D 及代表 C 的 seed43，共 5 条链；主实验均为 O=10、seed42。所有链的 NPY、官方 GLB/FBX 导出、Blender 重导入、逐帧蒙皮求值、实际蒙皮 MP4、CLI/runtime 日志和接缝分析均已保存。

- **技术链路：5/5 通过。** 实际长度分别为 160/160/210/310/210 帧，GLB 与 FBX 重导入均为 30 fps，骨架、动作、蒙皮修改器及逐帧顶点有效。
- **动作/接缝：所有 case 均为“有限通过”。** 可辨识指令动作和连续前进，实际接缝未见根重置、瞬时大位移或动作重启；但滑步、局部速度变化、A 的航向漂移和少量地面穿透限制自然度，不能称为无缺陷自然步态。
- **C 的三项语义在两个 seed 分别成立：** 原地向左转、沿新航向向前、末段站立。它们与接缝连续性分开判断。
- **D 已执行而非 deferred。** 短链技术结果可靠且没有实质接缝/指令失败，满足预注册门槛。D 第三段放慢，但后续恢复，没有累积失效。
- **未执行 O=20。** 本轮没有仅局限于接缝的独立缺陷；接触滑移也存在于段内，A 的航向漂移和 B/D 的速度变化同样不是单纯接缝问题，因此不满足 paired O=20 触发条件。
- **稳健性只检查了代表 C seed43。** 两个 seed 的三项语义一致，但速度、末段根部稳定性和接缝 60 接触滑移不同；不能据此泛化到全部 seed、动作或骨架。

最终人工复核见 `visual_review.json`；完整技术断言、MP4 全解码结果和产物 SHA256 见 `verification.json`。

## 冻结设置与输入

冻结文件：`CONFIG.md`、`COMMANDS.md`、`cases/{A,B,C,D}.json`。完整实际 CLI 另存于 `logs/<tag>_command.txt`。

- 官方 `python -m unimate.inference.sample --motion_expand --expand_overlap 10`，60 帧段，O=10 时后续段追加 50 帧。
- CFG 3.0、batch 1、repetition 1、主 seed42；只有代表 C 增加 seed43。
- 权重 `checkpoint_step_150000.pt`，SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`。
- Go2 使用官方 `assets/examples/unitree_go2`；Sheep 只使用指定的已修复 `SheepChain` 静态 cond/GLB。没有 keyframe insertion、旧生成动作、预修复动作或 ground-truth motion 输入。
- 30 fps FK 导出。MP4 来自 GLB 在 Blender 空场景重导入后的 ARMATURE 修改器逐帧求值顶点，不是骨架代理渲染；没有动作平滑、重定时、替换或美化后处理。
- 既有 Ubuntu 22.04 WSL、RTX 5060 Laptop GPU、UniMate conda、Blender 4.0.2、离线 T5 缓存。未下载、安装、训练、使用外部服务或产生付费计算。

Prompt list：

| Case | 资产 | 顺序 |
|---|---|---|
| A | Go2 | `An object trots forward.` ×3 |
| B | Sheep | `An object walks forward.` ×3 |
| C | Sheep | `An object walks forward.` → `An object turns to the left in place.` → `An object walks forward.` → `An object stands still.` |
| D | Sheep | `An object walks forward.` ×6 |

确定性复核：B/C seed42 的共同首段 60 帧逐位一致；B 与 D seed42 的前 160 帧也逐位一致。这来自相同 seed/prompt/asset 的实际采样，不是读取旧动作。

## 实际链长、导出与 Blender round-trip

NPY 保存时去掉模型 71 槽 padding，所以 Go2 为 18 joints、Sheep 为 24 joints；这不是缺帧或运行时缺陷。

| Tag | NPY shape | GLB 重导入 | FBX 重导入 | 骨骼/蒙皮检查 | GLB–FBX 根位置最大差 |
|---|---|---|---|---|---:|
| A_o10_s42 | 160×18×12 | 160 帧，30 fps，range 0–159 | 160 帧，30 fps，range 1–160 | 18 bones；动作/蒙皮/顶点有限性通过 | 0.000002306 |
| B_o10_s42 | 160×24×12 | 160 帧，30 fps | 160 帧，30 fps | 24 bones；通过 | 0.000125973 |
| C_o10_s42 | 210×24×12 | 210 帧，30 fps | 210 帧，30 fps | 24 bones；通过 | 0.003029786 |
| D_o10_s42 | 310×24×12 | 310 帧，30 fps | 310 帧，30 fps | 24 bones；通过 | 0.000249894 |
| C_o10_s43 | 210×24×12 | 210 帧，30 fps | 210 帧，30 fps | 24 bones；通过 | 0.005627756 |

A 的 GLB 有 17 个蒙皮网格对象、167826 个重导入顶点和 228179 个三角形；FBX 的顶点拆分方式不同（157696），但帧数、骨骼、动作和根轨迹一致。Sheep 每个重导入蒙皮为 1258 顶点。每个格式的 action frame_range、fcurve/关键帧数、网格/骨骼名及逐帧检查均在 `roundtrip/<tag>/summary.json`。

A/B/C/D 主采样 wall time 分别约 85.90/89.77/92.67/111.37 s，C seed43 约 87.30 s；`/usr/bin/time -v`、GPU 和完整 CLI 均在采样日志中。

## 接缝分析方法与 nominal 对照

O=10 的实际首段为 0–59；后续追加段的开始和“第一新追加帧”为 60、110、160、210、260。第一新追加帧对应新段局部第 10 帧，不能把 overlap 的起点误当 concat 新帧。

`analysis/<tag>/seam_windows.csv` 保留每个接缝 ±5 帧的根 XYZ、yaw、根/非根关节速度、最大速度关节和近地滑移。`per_frame.csv` 保存全链数据；`metrics.json` 保存段级和接缝汇总。yaw 为 `atan2(x,z)` 解缠结果，+Z 向 +X 为左转正角。关节位置使用官方 FK 全局恢复，而非 `Animation.positions` 中的固定局部 offsets。

Nominal 使用同段内部目的帧，并排除所有接缝完整 ±5 邻域。下表速度单位均为 m/s；接触是蒙皮足部权重顶点最低高度不超过 0.02×rest height 的近地代理（Go2 阈值 0.014929m，Sheep 0.024257m），不是物理接触力真值。

| Tag | nominal 根水平速度 p95 | nominal 非根最大速度 p95 | nominal 接触滑移 p95 |
|---|---:|---:|---:|
| A_o10_s42 | 2.632 | 5.660 | 4.635 |
| B_o10_s42 | 0.955 | 2.270 | 1.556 |
| C_o10_s42 | 0.928 | 1.596 | 1.365 |
| D_o10_s42 | 1.079 | 2.501 | 1.644 |
| C_o10_s43 | 1.218 | 2.694 | 1.866 |

### 全部实际接缝摘要

“根步进”是 `s-1 → s` 的水平位移（m）；“非根峰值”是该一步的全 FK 非根关节最大速度及关节；滑移为近地足部最大水平速度。完整 ±5 窗口最大值/均值和每个中间帧在 CSV，不由下表替代。

| Tag | seam s | 根步进 | yaw 步进（°） | 非根峰值（关节） | 近地滑移 |
|---|---:|---:|---:|---|---:|
| A42 | 60 | 0.06921 | -3.959 | 2.647（RL_calf） | 2.187 |
| A42 | 110 | 0.07226 | -4.233 | 3.103（RR_foot） | 1.253 |
| B42 | 60 | 0.01324 | -0.045 | 0.687（BackFoot.L） | 0.000 |
| B42 | 110 | 0.02669 | +0.403 | 2.183（FrontFoot.R） | 0.000 |
| C42 | 60 | 0.01324 | +0.378 | 1.434（FrontFoot.R） | 1.131 |
| C42 | 110 | 0.00059 | -3.185 | 1.283（Back） | 0.000 |
| C42 | 160 | 0.00602 | +0.086 | 0.417（BackLowLeg.L） | 0.344 |
| D42 | 60 | 0.01324 | -0.045 | 0.687（BackFoot.L） | 0.000 |
| D42 | 110 | 0.02669 | +0.403 | 2.183（FrontFoot.R） | 0.000 |
| D42 | 160 | 0.00766 | +0.119 | 0.995（FrontFoot.R） | 1.002 |
| D42 | 210 | 0.00883 | +0.210 | 1.446（BackFoot.L） | 0.656 |
| D42 | 260 | 0.02793 | +0.056 | 1.131（Head） | 0.405 |
| C43 | 60 | 0.04219 | +0.977 | 3.820（FrontFoot.R） | 3.896 |
| C43 | 110 | 0.00054 | -3.895 | 1.972（BackFoot.R） | 0.000 |
| C43 | 160 | 0.01356 | +0.829 | 1.784（FrontFoot.R） | 0.000 |

所有接缝的根大位移、非根大位移、yaw>45° 和 >3×nominal 接触滑移告警均未触发。C43 接缝 60 的非根峰值约为 nominal p95 的 1.42 倍、接触滑移约 2.09 倍，属于需要记录的显著接触/速度告警，但视频中无瞬移或姿态重置，且滑移并非只出现在接缝。

## 分 case 技术与质量判定

### A：Go2 trot ×3（160 帧）

**技术通过；质量有限通过。** 实际视频可见连续四肢 trotting 和前进，60/110 无可见重置。根水平路径 12.184m，三段净水平位移约 4.402/3.843/3.774m，均速约 2.242/2.357/2.316m/s。

全段 yaw 净变化 **-32.50°**，每段约 -8.15/-7.46/-8.70°，是逐渐累积的右向航向漂移；接缝单步 yaw 为 -3.96/-4.23°，没有瞬时转向重置。最大地面穿透 **0.046115m（帧24）**，接触足滑移明显，不能把连续 trot 等同于自然接触。

### B：Sheep walk ×3（160 帧）

**技术通过；质量有限通过。** 行走可辨识、根位置持续前进、两个接缝无可见重置。根水平路径 3.562m，净 yaw +2.17°。

三段净水平位移为 **1.621/1.491/0.410m**，均速为 **0.824/0.913/0.251m/s**。第三段显著放慢、步幅减小，但没有停止，也不是接缝跳变。求值蒙皮无地面穿透；段内及接缝附近接触滑步仍限制自然度。

### C：Sheep walk / left in place / walk / stand（210 帧）

**技术通过；质量有限通过。三项语义分别通过，不能用接缝连续性替代语义判断。**

| 指标 | seed42 | seed43 |
|---|---:|---:|
| 转向段 yaw 变化（正为左） | +72.772° | +80.886° |
| 转向段根水平净位移 / 路径 | 0.02064 / 0.04138m | 0.04582 / 0.06149m |
| 转向段非根平均速度 | 0.34043m/s | 0.37947m/s |
| 后续 walking 新航向净投影 | +0.31615m | +1.50244m |
| 后续 walking 正向步进比例 | 100% | 100% |
| 后续 walking 根均速 | 0.19660m/s | 0.94083m/s |
| 末段根水平净位移 / 路径 | 0.00470 / 0.01048m | 0.03858 / 0.03933m |
| 末段根均速 / p95 | 0.00642 / 0.00995m/s | 0.02408 / 0.04210m/s |
| 末段非根平均速度 | 0.04834m/s | 0.04980m/s |
| 末段 yaw 变化 | +0.174° | +0.014° |

- **左转：** 两个 seed 均向左且基本原地，不是右转或以前进代替转向。
- **新航向前进：** 两个 seed 的所有步进在新航向投影均为正；seed43 明显更快，seed42 较慢。
- **末端静止：** 视觉上均保持站立。seed42 根部更稳定；seed43 末段仍有小根漂移。两者均有小的非根残余运动，因此不是数学零速。
- **接缝：** 无可见重置。C42 最大地面穿透 0.004342m，轻微且不单独否决；C43 无穿透，但接缝 60 接触滑移突出。

### D：Sheep walk ×6（310 帧 / 10.333s）

**技术通过；质量有限通过；没有累积失效。** 五个实际接缝 60/110/160/210/260 全部保留，视频持续行走，无瞬移、动作重启或明显地面穿透。

六段根水平均速依次为 **0.824/0.913/0.251/0.592/1.045/0.897m/s**，净水平位移为 **1.621/1.491/0.410/0.966/1.706/1.465m**。第三段放慢后，第四至六段恢复，不能描述为随链长单调退化。全段水平路径 **7.745m**，净 yaw **+4.68°**，没有 A 那样的明显累积航向漂移。主要质量问题仍是接触滑步和段间速度不均。

## 地面与蒙皮检查

| Tag | 最大地面穿透 | 最差逐帧 p99 边长比 | 最大边长比 | 说明 |
|---|---:|---:|---:|---|
| A42 | 0.046115m | 1.00113 | 1.07854 | 穿透和接触滑步需记录；蒙皮边长稳定 |
| B42 | 0 | 1.17654 | 1.30038 | 无穿透；有接触滑步 |
| C42 | 0.004342m | 1.10158 | 1.20272 | 轻微穿透，不单独否决 |
| D42 | 0 | 1.17654 | 1.30038 | 无穿透；有接触滑步 |
| C43 | 0 | 1.22063 | 1.64095 | 无穿透；接缝60滑步突出 |

这些检查是顶点对地面和边长比代理，不含接触力、自碰撞或完整动力学。轻微穿透没有被用作单独否决，也没有被隐藏。

## 产物路径

以下路径均相对于本实验目录 `experiments/unimate/20261204-motion-expansion-5060-r01`。

| Tag | 原始 NPY | GLB / FBX | 实际蒙皮 MP4 / 关键帧 |
|---|---|---|---|
| A42 | `outputs/A_o10_s42/motion_expand/motions/unitree_go2-A_go2_trot_x3-rep_0-0.npy` | `exports/A_o10_s42/unitree_go2-A_go2_trot_x3-rep_0-0.{glb,fbx}` | `media/A_o10_s42.mp4`; `media/A_o10_s42_keyframes.jpg` |
| B42 | `outputs/B_o10_s42/motion_expand/motions/Sheep-B_walk_x3-rep_0-0.npy` | `exports/B_o10_s42/Sheep-B_walk_x3-rep_0-0.{glb,fbx}` | `media/B_o10_s42.mp4`; `media/B_o10_s42_keyframes.jpg` |
| C42 | `outputs/C_o10_s42/motion_expand/motions/Sheep-C_walk_left_walk_stand-rep_0-0.npy` | `exports/C_o10_s42/Sheep-C_walk_left_walk_stand-rep_0-0.{glb,fbx}` | `media/C_o10_s42.mp4`; `media/C_o10_s42_keyframes.jpg` |
| D42 | `outputs/D_o10_s42/motion_expand/motions/Sheep-D_walk_x6-rep_0-0.npy` | `exports/D_o10_s42/Sheep-D_walk_x6-rep_0-0.{glb,fbx}` | `media/D_o10_s42.mp4`; `media/D_o10_s42_keyframes.jpg` |
| C43 | `outputs/C_o10_s43/motion_expand/motions/Sheep-C_walk_left_walk_stand-rep_0-0.npy` | `exports/C_o10_s43/Sheep-C_walk_left_walk_stand-rep_0-0.{glb,fbx}` | `media/C_o10_s43.mp4`; `media/C_o10_s43_keyframes.jpg` |

每个 tag 另有：

- `outputs/<tag>/motion_expand/{manifest.json,captions.json,motion_expand.json}`：资产、prompt、seed、checkpoint 和 overlap 记录。
- `roundtrip/<tag>/summary.json`、`per_frame_skin.csv`、`geometry.npz`、`fbx_roots.npy`：双格式重导入、实际求值蒙皮和接触数据。
- `analysis/<tag>/metrics.json`、`per_frame.csv`、`seam_windows.csv`：根位置/yaw、段级指标、非根关节变化、全部接缝 ±5 帧。
- `media/<tag>_manifest.json`：MP4 来源 GLB 哈希、帧数、fps 和渲染方法。
- `logs/<tag>_{command.txt,sample.log,export.log,roundtrip.log,analysis.log,render.log}`：实际命令、CLI/runtime、导出、审计和渲染日志。

## 运行问题、修复与剩余限制

- 首次官方导出在 manifest 解析前因 wrapper 找不到 `python` 退出；只在本实验 `scripts/env.sh` 将既有 conda `bin` 加入 PATH 后，同一官方导出成功。失败记录保存在 `logs/A_o10_s42_export_attempt1_python_path.log`。
- FBX 重导入 action 从 1 开始是格式惯例，不是缺帧；审计接受 0 或 1 起点并保留实际 range。初次审计日志保存在 `logs/A_o10_s42_roundtrip_attempt1_fbx_origin.log`。
- Git Bash 的 `/mnt` 参数转换在预检阶段发现并修正；`COMMANDS.md` 使用 `MSYS_NO_PATHCONV=1`，最终命令可直接运行。
- 实验侧审计曾修正 NPY padding 假设、concat metadata、FK 全局关节恢复和 MP4 showinfo 解析；这些均未修改原始采样/导出。B 仅调整相机以包含全身并用同一求值网格重渲染，没有改变动作。
- **无剩余技术 blocker。** 质量限制已逐 case 标明；不把技术导出成功当成自然度证明。
- 主实验每 case 一个 seed，稳健性仅 C 多一个 seed；样本量不足以估计一般成功率。接触阈值、地面平面和边长比都是代理指标，视觉结论也受当前相机和单资产限制。
