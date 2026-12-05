# UniMate / Farm Animal Pack 收尾核验报告

## 结论与推荐

本轮没有重新采样模型，只读取既有导出并补做 Blender 重导入、逐帧蒙皮量化、矩阵核验和预览。

- **首选展示候选：Sheep finish seed 42**
  `experiments/unimate/20261204-farm-rig-5060-r01/outputs/Sheep_jump_up_finish_42/samples/animated/Sheep-jump_up-rep_0-0.glb`
- **备选：Sheep finish seed 43**
  `experiments/unimate/20261204-farm-rig-5060-r01/outputs/Sheep_jump_up_finish_43/samples/animated/Sheep-jump_up-rep_0-0.glb`

两者都形成连续 19 帧（第 20–38 帧，0.6333 秒）的四蹄腾空，末 3 帧都回到站立姿态，且根高度与全网格最低点通过预注册的 10% 静息身高容差。**两者仍存在过渡帧穿地，因此是“经蒙皮验证的展示候选”，不是严格零穿地通过，也不是 UniMate 纯文本生成能力的证明。** seed 42 的最大穿地更小，故优先推荐；seed 43 在前腿过渡阶段穿地更明显。

本轮未再叠加接触/姿态修复，保留这两个 finish 及其 chaintrack 失败对照；未新增猪转向或牛步态采样/修复。

## 方法与判定口径

环境为既有 WSL Ubuntu-22.04、Blender 4.0.2。每个 GLB 都在空场景中重新导入，逐帧读取带 `ARMATURE` 修改器的求值网格；不是读取 NPY 代替网格，也不是只检查根骨。每个片段为 60 帧、30 fps、1258 个蒙皮顶点。

- 坐标：Blender 世界坐标，z 向上，六个预览片段共用地面 `z=0`。
- 静息身高：`1.124968933`；四蹄腾空阈值：每只脚权重大于 0.5 的脚部顶点最低点均高于 `0.056248447`，且四脚同时满足。
- 末 3 帧：clip frame 57、58、59；落地容差为 `0.112496893`。另单独检查根相对首帧高度。
- 最大穿地：全网格所有帧、所有顶点的 `max(0, -min(z))`。
- 最大相邻帧位移：全网格对应顶点的最大欧氏位移。
- 边拉伸代理：当前唯一三角形边长 / 重导入绑定姿态边长；静息边长不超过 `1e-4` 的边排除。表中 p99 是“最差帧的第 99 百分位边长比”，不是物理应变或碰撞检测。
- 预览直接渲染上述重导入后的求值顶点。六个片段共用同一正交相机、比例、地面和单栏画幅；MP4 为 1440×370 三栏、30 fps，关键帧为 0、15、29、44、59。

## finish 的实际蒙皮结果

| seed | 四蹄同时腾空 | 末 3 帧全网格最低点 z | 最大穿地（帧） | 最大相邻帧顶点位移（至帧） | 最差帧 p99 边长比 | 最大边长比 |
|---|---|---|---|---|---|---|
| 42 | 20–38；19 帧 / 0.6333 s | `[0.00190576, 0.00106831, -0.00000022]` | 0.00867996（12） | 0.11418267（39） | 1.427021（37） | 1.708386（39） |
| 43 | 20–38；19 帧 / 0.6333 s | `[0.00190576, 0.00106831, -0.00000022]` | 0.03700834（13） | 0.13036006（21） | 1.350199（18） | 1.716745（17） |

两种子的末 3 帧根高度差最大值均仅 `0.00190594`，最低点容差检查通过；但严格 `1e-4` 零穿地检查均失败。最大穿地分别约为静息身高的 0.77% 和 3.29%。末段站立相同是统一后处理回到规范站姿的结果，不能解释为模型自然学会了相同落地。

按相同 5% 身高阈值分别统计单脚腾空时长：

| seed | FrontFoot.L | FrontFoot.R | BackFoot.L | BackFoot.R |
|---|---|---|---|---|
| 42 | 25 帧 / 0.8333 s | 24 帧 / 0.8000 s | 21 帧 / 0.7000 s | 22 帧 / 0.7333 s |
| 43 | 26 帧 / 0.8667 s | 19 帧 / 0.6333 s | 27 帧 / 0.9000 s | 27 帧 / 0.9000 s |

逐帧数值见 `per_frame_metrics.csv`，汇总见 `metrics.json`；每条记录保留源 GLB 路径与 SHA256。

## 三方并排预览、关键帧和来源

以下路径均相对项目根目录；绝对路径、源 GLB、几何缓存及各自 SHA256 的完整对应关系见 `preview_manifest.json`。

| seed | 产物 | 相对路径 | SHA256 |
|---|---|---|---|
| 42 | MP4 | `experiments/unimate/20261204-farm-rig-5060-r01/kimi-followup/media/Sheep_old_chaintrack_finish_42.mp4` | `d1da0e8c1c21efbe388f4b8a4bc71c709726e1e9fd31452a9606982037242295` |
| 42 | 关键帧 | `experiments/unimate/20261204-farm-rig-5060-r01/kimi-followup/media/Sheep_old_chaintrack_finish_42_keyframes.jpg` | `1c2fed3581a1fd65d300fe34dfc9c96d3c6669ecb49d07667e4389136861f89a` |
| 43 | MP4 | `experiments/unimate/20261204-farm-rig-5060-r01/kimi-followup/media/Sheep_old_chaintrack_finish_43.mp4` | `bd60da9ec5fbf7f3ab63f92f5bd2dc7b2a1e54068291b37986e19eb03557a78d` |
| 43 | 关键帧 | `experiments/unimate/20261204-farm-rig-5060-r01/kimi-followup/media/Sheep_old_chaintrack_finish_43_keyframes.jpg` | `016992d9ef5c523e9de99447a3e5ff2c7721bcf1f139523bc002a8bc1fb1f044` |

三列顺序固定为旧拓扑自由根轨迹、修脚链加连续根轨迹、finish。源 GLB 哈希为：

| 片段 | 源 GLB SHA256 |
|---|---|
| old 42 | `546636b595bc07ffe1a0336e95e61de8932594cbd2c616394b5457e6de96aabf` |
| chaintrack 42 | `e169c64a90f6bc9896bf8f7bf35eb32f4a04206b4fd5313752212328e5989391` |
| finish 42 | `8c926eb22dcaefd4de72c1ff05ee9652ee8b2f1f4b2f99ad5526b794ff56ed74` |
| old/base 43 | `74af6fbe915da3d345bd290f5a523b14dc60779bc2f13899d78e1c6c8dfe4da2` |
| chaintrack 43 | `dca1695244ea3aa72bcaf9e83a9d1edccb728a7fb4e7d501ca50a038f376b7b6` |
| finish 43 | `682f62812f4c074876dedfdcb7c8af01703c832bba8421888f580db16abc97e8` |

这里的 seed 43 “旧版”指既有 `Sheep_jump_up_base_43` 原拓扑、原文本自由根轨迹对照，不冒充历史 seed 42 旧产物。

## Sheep 原拓扑/修脚链 × 自由/连续根轨迹矩阵

此前 `chain_42/43` 只有 GLB，没有对应蒙皮几何与边拉伸结果。本轮已补齐全部 8 格的新 Blender 重导入，结果见 `factorial_metrics.json` 和 `sheep_matrix.json`。

| seed | 拓扑 | 根轨迹 | 四蹄腾空区间 | 末3最低点绝对值最大 | 最大穿地 | 最大相邻顶点位移 | p99 边长比 | 判定 |
|---|---|---|---|---|---|---|---|---|
| 42 | 原 | 自由 | 41–59 | 1.941737 | 0.050456 | 0.321449 | 12.543392 | 起飞后不落回；失败 |
| 42 | 修脚链 | 自由 | 4–6 | 0.017123 | 0.038744 | 0.074858 | 1.511142 | 数值腾空/落地过线，但仅 3 帧且有穿地 |
| 42 | 原 | 连续 | 20–38 | 0.020159 | 0.004976 | 0.200807 | 12.196920 | 根与落地过线，极端蒙皮拉伸未解决 |
| 42 | 修脚链 | 连续 | 0–16、20–38 | 0.011184 | 0.011184 | 0.085850 | 1.495297 | 主跳跃完整，但初始已腾空且末端穿地 |
| 43 | 原 | 自由 | 19–59 | 2.207066 | 1.059696 | 0.296659 | 6.895760 | 初始严重穿地/翻转，不落回；失败 |
| 43 | 修脚链 | 自由 | 51–59 | 1.793887 | 0.010721 | 0.405219 | 1.430316 | 修脚链未带来落地，位移峰值反而大；失败 |
| 43 | 原 | 连续 | 24–33 | 0.196522 | 1.207392 | 0.262735 | 6.633024 | 连续根轨迹不能修正姿态/蒙皮；失败 |
| 43 | 修脚链 | 连续 | 8–18、20–38 | 0.244695 | 0.244695 | 0.202000 | 1.426563 | 边拉伸下降但末段明显穿地；失败 |

矩阵说明：修脚链将最差 p99 边长比从约 6.6–12.5 降到约 1.43–1.51，但既不保证自由根轨迹下落地，也不保证连续根轨迹下姿态无穿地。连续根轨迹只约束根，不会自动修复原拓扑的蒙皮问题。

### 等价条件与缺失对照

`control_checks.json` 中的实际检查结果：

- 两种拓扑输入锚点的根位置、根朝向逐值差均为 `0.0`，输入均为 61 帧参考。
- 两个种子的 roottrack 与 chaintrack 输出全部为 `(60,24,12)`；所有根通道逐值差均为 `0.0`，Blender 根位置最大差为 `2.98e-8`。
- 文本均为 `A sheep jumps up.`，checkpoint、60 帧、30 fps、seed 42/43 和 root-only 编辑条件一致。
- 修脚链只改四条 `Foot -> LowLeg` 父子边及相应局部坐标；网格二进制与全局绑定姿态保持不变。相同局部运动反事实检查中非脚关节位置误差为 0，说明脚链修复确实恢复脚部随腿运动，但这不等价于动作自然。
- 拓扑改变关节顺序，可能改变同 seed 下的有效采样噪声，不能把两格所有差异都解释为单一因果效应。

缺失/不可混淆之处：

1. 连续根轨迹单元使用外部七姿态引导片段的根轨迹和官方 root-only motion editing，**不是纯文本生成**；轨迹来自重定时的旧生成姿态及指定弧线，不是 Farm Animal Pack 原生动画。
2. finish 只在“修脚链 + 连续根轨迹”上制作，缺少“原拓扑 + finish”和“自由根轨迹 + finish”，不能组成第三个因素的完整因子矩阵。
3. 明确落地文本只有原拓扑 seed 42 对照；该次未形成四蹄腾空，不能据此证明文本提示在其他矩阵单元有效或无效。
4. 本轮没有额外原生动画，也没有把姿态后处理计入 UniMate 文本生成本身。

## Cow、Pig 根因与仍未通过项

数值来自既有 `outputs/metrics.json`，本轮汇总于 `cow_pig_status.json`，未新增轨迹或原生动画。

### Cow / walk_forward

- 根因之一是原拓扑四蹄挂在 root 下：base 42/43 的小腿转角全为 0，根坐标系四蹄步幅和抬脚量近 0，脚不能随腿运动。
- 修脚链后，seed 42 小腿转角恢复为 0.46–2.77°，但根坐标系步幅只有 0.0067–0.0141，接触覆盖率 1.0、无腾空，仍不是清晰交替步态。
- seed 43 小腿转角恢复为 28.00–59.24°，步幅升至 0.2391–0.4388，但支撑平均滑动速度为 0.80797、最大相邻关节角步进 22.63°，大步幅也不等于稳定行走。
- **结论：恢复脚链只证明关节可动，不代表走好；两种子均未通过连贯、交替、稳定支撑的 walk 判定。** 本轮未做额外牛步态轨迹或后处理。

### Pig / turn_around

- 原拓扑同样表现为小腿转角全 0、根坐标系四蹄步幅近 0，转身时缺少真实脚步。
- 原文本 body yaw：seed 42 为 -0.31°，seed 43 为 95.46°；明确半圈文本后分别为 -0.38° 和 90.80°。
- **约 90° 不等于完成 180°；所有结果都未达到预注册 150–210°，也没有通过踏步转身要求。** seed 43 明确文本的支撑平均滑动速度仍为 0.44991。
- 本轮未做 Pig 脚链派生资产、跨种子新采样或外加转向轨迹，因此不能宣称猪转身已修复。

## 分层归因

1. **修脚链**：派生骨架的拓扑/局部坐标修复，恢复脚部随腿运动并显著降低 Sheep 蒙皮边拉伸；不是文本模型权重更新。
2. **连续根轨迹**：外部给定根位置/朝向并进行 root-only motion editing；属于额外轨迹条件，不是无条件文本生成。
3. **finish 姿态后处理**：对 chaintrack 的旋转增量使用两种子完全相同的 smoothstep 权重，8–20 帧渐入、37–49 帧渐出，首尾回规范站姿；保留连续根轨迹和朝向，并施加统一常量垂直落地偏移。没有追加 GPU 采样。
4. 因此 finish 的改善应归为“拓扑修复 + 外部根轨迹 + 下游姿态过渡/落地”的组合，不能归为 UniMate 文本生成本身。

## 可复跑命令

以下命令只重跑导入、量化、矩阵和预览，不重新采样模型。为保护现有产物，脚本拒绝覆盖；请把输出设为一个**不存在的新目录**。所有读取仍指向本轮既有 GLB。

```bash
RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-farm-rig-5060-r01
OUT="$RUN/kimi-followup-repro"   # 必须不存在
mkdir -p "$OUT/scripts" "$OUT/logs"
cp "$RUN/kimi-followup/scripts/"*.py "$OUT/scripts/"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate unimate
export PYTHONDONTWRITEBYTECODE=1

blender -b --factory-startup --python-exit-code 1 \
  --python "$OUT/scripts/audit_skins.py" > "$OUT/logs/audit_skins.log" 2>&1
blender -b --factory-startup --python-exit-code 1 \
  --python "$OUT/scripts/audit_factorial.py" > "$OUT/logs/audit_factorial.log" 2>&1
python "$OUT/scripts/render_comparisons.py" > "$OUT/logs/render.log" 2>&1
python "$OUT/scripts/analyze_matrix.py" > "$OUT/logs/matrix.log" 2>&1
python "$OUT/scripts/verify_artifacts.py" > "$OUT/logs/verify.log" 2>&1
```

在 Windows 本机可用 `wsl -d Ubuntu-22.04 -- bash -lc '<上述命令>'` 执行。`verify_artifacts.py` 会检查源/几何/媒体 SHA256、每个片段的 60×1258×3 顶点数组、360 行逐帧 CSV、8 个矩阵单元、根轨迹等价性，并完整解码 MP4、校验画幅。

本轮实际核验结果为 `verification.json: status=PASS`：6 个预览源、8 个矩阵单元、360 行逐帧记录全部通过结构/哈希检查，两段 MP4 完整解码无错误。首次审计保留在 `logs/audit_skins.log`，其中 Blender 旧 NumPy 无法反序列化新版 `cond.npy`；随后改为从既有指标读取静息身高常量并成功执行，未绕过任何 GLB 蒙皮检查。

## 限制

- 只覆盖两个 seed、60 帧、单一地面与相机，不能推断其他动作或种子的稳健性。
- 脚部区域由权重大于 0.5 近似，穿地为顶点对平面检查，不包含自穿插、完整碰撞、接触力或足底滑动动力学。
- 边长比是蒙皮失真代理；finish 仍有最大约 1.71 的单边比和过渡穿地。
- 预览是基于真实求值蒙皮的正交软件渲染，不是材质/灯光完整的生产渲染。
- finish 的末段稳定由后处理保证；不能据此宣称模型已学会自然落地。seed 43 的过渡穿地和两种子的快速姿态过渡仍需后续处理。
