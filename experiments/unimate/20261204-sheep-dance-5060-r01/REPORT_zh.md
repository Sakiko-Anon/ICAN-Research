# UniMate 修脚链羊短动作与跳舞实验报告

## 结论与首选

本轮在本机 WSL / RTX 5060 上实际完成 **11 段纯文本生成**：首轮 4 条 prompt × seeds 42/43，另加简化摇头点蹄 prompt × seeds 42/43/44。全部为 60 帧、30 fps、原 CFG 3.0，使用同一修脚链 SheepChain 条件和本地 checkpoint；没有训练、外部动作条件、轨迹引导或姿态后处理。

- **完整目标动作通过：0/11。**
- **可辨认舞蹈通过：0/11。** 不把整体平移、普通行走、落地或近似静止称为跳舞。
- **首选仅是部分动作候选：`two_hops_quarter_turn` seed 42。** 它有两段可辨认的垂直腾空，中间落地；但第二跳到结尾仍未落地，第二次四分之一转身没有发生。它不是完整通过，也不是舞蹈。

本报告所在目录的 Windows 绝对路径：

`D:\Projects\SSH\ican\experiments\unimate\20261204-sheep-dance-5060-r01`

首选文件（以下链接相对本报告目录）：

- 实际蒙皮 MP4：[`media/primary_simple_head_tap/primary_two_hops_quarter_turn_42.mp4`](media/primary_simple_head_tap/primary_two_hops_quarter_turn_42.mp4)
- GLB：[`outputs/primary_42/samples/animated/Sheep-two_hops_quarter_turn-rep_0-0.glb`](outputs/primary_42/samples/animated/Sheep-two_hops_quarter_turn-rep_0-0.glb)
- 首选关键帧：[`media/primary_simple_head_tap/primary_two_hops_quarter_turn_42_keyframes.jpg`](media/primary_simple_head_tap/primary_two_hops_quarter_turn_42_keyframes.jpg)
- 首轮 4×2 总览 MP4：[`media/primary_simple_head_tap/primary_overview.mp4`](media/primary_simple_head_tap/primary_overview.mp4)
- 首轮总览关键帧：[`media/primary_simple_head_tap/primary_overview_keyframes.jpg`](media/primary_simple_head_tap/primary_overview_keyframes.jpg)
- 简化组总览 MP4：[`media/primary_simple_head_tap/simple_head_tap_overview.mp4`](media/primary_simple_head_tap/simple_head_tap_overview.mp4)
- 简化组总览关键帧：[`media/primary_simple_head_tap/simple_head_tap_overview_keyframes.jpg`](media/primary_simple_head_tap/simple_head_tap_overview_keyframes.jpg)

**如果验收目标限定为“跳舞”，本轮没有可推荐的成功片段。** 上述首选只是便于查看两次垂直动作的候选。

## 固定配置与条件输入

- 环境：WSL Ubuntu-22.04；NVIDIA GeForce RTX 5060 Laptop GPU；PyTorch 2.8.0+cu128；Blender 4.0.2。
- 帧数/帧率：60 帧 / 30 fps，每段 2 秒；模型配置 `max_motion_length=60`。
- CFG：3.0，与既有配置及上一轮一致。
- 每段：`num_repetitions=1`、`batch_size=1`。
- checkpoint：`/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate/outputs/unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt`
- checkpoint SHA256：`f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`
- 骨架条件：`/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-farm-rig-5060-r01/inputs/SheepChain/cond.npy`
- 条件 SHA256：`90602f9dc7cfe7e025c5bfd9070f468d31ca926bcf14f9afa4704877ed06d759`
- 对应静态 GLB：`/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-farm-rig-5060-r01/inputs/SheepChain/Sheep.glb`
- 静态 GLB SHA256：`86fb8219363f918f09e50ea387189f4a80d5a382b04a86e41b67f1907b89ec2c`

每份采样 manifest 均为 `mode="text"`、`cfg_scale=3.0`，资产路径精确指向以上 SheepChain 条件与 GLB。参数记录中 `motion_edit=false`、`inbetween=false`、`motion_expand=false`。SheepChain 摘要为静态资产、`n_clips=0`。**没有把旧 jump 动画、finish、chaintrack 或任何旧 NPY 动作用作条件输入。**

## Prompt、seed、命令与 checkpoint 对照

定义 `RUN=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01`；下表所有行的 CFG 都是 3.0，checkpoint 都是上述 `checkpoint_step_150000.pt`。每个 seed 对应一段独立输出。

| ID | 完整纯文本 prompt | seeds | 每个 seed 的实际采样/导出命令 |
|---|---|---|---|
| side_step | `A sheep performs a four-beat side-step dance in place: it steps left with its left feet, brings its right feet toward them, then steps right with its right feet and brings its left feet toward them, swaying gently on every beat.` | 42、43 | `bash $RUN/scripts/sample_primary.sh <seed>` |
| head_tap | `A sheep dances in place, shaking its head left and right and swaying its body from side to side while alternately tapping the ground with its left and right front hooves in a steady rhythm.` | 42、43 | `bash $RUN/scripts/sample_primary.sh <seed>` |
| two_hops_quarter_turn | `A sheep makes two consecutive short hops in place, landing briefly between them, and turns one quarter turn to its left during the second hop.` | 42、43 | `bash $RUN/scripts/sample_primary.sh <seed>` |
| generic_dance | `A sheep dances.` | 42、43 | `bash $RUN/scripts/sample_primary.sh <seed>` |
| simple_head_tap | `A sheep sways its head from side to side and alternately lifts its left and right front hooves.` | 42、43、44 | `bash $RUN/scripts/sample_text.sh simple_head_tap <seed> $RUN/inputs/simple_head_tap.json` |

首轮实际驱动为 seeds 42、43 顺序执行 `run_primary.sh`；简化组实际驱动为 seeds 42、43、44 顺序执行 `run_text_group.sh`。逐段完整参数、源 NPY、manifest、captions、performance、采样日志和导出日志均在各自 `outputs/<group>_<seed>/samples` 及上级目录。

`evaluation.json` 对 **每一个输出** 单独记录完整 prompt、seed、CFG、checkpoint 及哈希、条件路径、实际命令、GLB/MP4/关键帧路径、对照、推荐理由和量化指标，避免只靠上表继承全局配置。

## 预览与验收方法

1. 每段先由 UniMate 生成运动 NPY，再通过既有 `scripts/run_animate_motion.sh` 驱动 SheepChain GLB，实际导出 GLB/FBX。
2. 最终预览不是采样器自带的骨架 FK MP4。每个导出 GLB 在空 Blender 场景中重新导入，逐帧读取带 `ARMATURE` 修改器的求值网格；每段均为 60×1258 个顶点、612 个三角形。
3. 最终统一对照目录 `media/primary_simple_head_tap` 中，全部 11 段共用同一正交相机方向、投影中心及比例；图上标注组、动作 ID、seed、CFG 和完整 prompt。关键帧为 clip 0、15、29、44、59。
4. 验收依次看：目标动作能否认出、动作是否连续、骨架/蒙皮是否崩坏。根位移和普通步态不代替舞蹈语义。
5. 穿地只记录，不因轻微穿地单独否决。边长比是蒙皮失真代理，不是完整碰撞或物理应变检测。

## 逐段目视结论与量化对照

“最差 p99 边长比”为所有帧中最大的第 99 百分位当前边长/绑定姿态边长；较低不代表动作语义成功。穿地是全网格对 `z=0` 的最大穿透深度。

| 输出 / seed | 动作辨认与连续性 | 骨架、根位移与穿地 | 推荐 |
|---|---|---|---|
| side_step / 42 | 近乎站立，无左右侧步节奏；连续但极弱 | p99 1.064；根 XY 0.0642 m；穿地 0 | 不推荐 |
| side_step / 43 | 主要为后腿踢动，不是侧步；连续但语义错误 | p99 1.093；根 XY 0.0557 m；穿地 0.01163 m | 不推荐 |
| head_tap / 42 | 有轻微头和前蹄运动，无清晰交替点蹄；连续、偏弱 | p99 1.082；根 XY 0.0604 m；穿地 0 | 仅作简化方向对照 |
| head_tap / 43 | 近乎站立；连续但近似静止 | p99 1.019；根 XY 0.0467 m；穿地 0 | 不推荐 |
| two_hops_quarter_turn / 42 | 两次垂直腾空可辨认；第一跳完整，第二跳未落地结束，无第二次90°转身 | p99 1.246；根 XY 0.0869 m；穿地 0.00097 m | **部分动作首选，非完整通过** |
| two_hops_quarter_turn / 43 | 无清晰两跳或转身；连续但极弱 | p99 1.057；根 XY 0.0152 m；穿地 0 | 不推荐 |
| generic_dance / 42 | 更像低姿重心变化和腿部摆动，不是可辨认舞蹈；体态不自然 | p99 1.374；根 XY 0.1383 m；穿地 0.03626 m | 不推荐 |
| generic_dance / 43 | 更像行走和整体平移，不能把位移当舞步；有明显体态失真 | p99 1.597；根 XY 0.4700 m；穿地 0 | 不推荐 |
| simple_head_tap / 42 | 近乎站立，无清晰摇头和交替抬蹄 | p99 1.069；根 XY 0.0299 m；穿地 0 | 不推荐 |
| simple_head_tap / 43 | 有转头和抬蹄，但两前蹄均在第34帧达到峰值，不是交替；有较快姿态变化 | p99 1.131；根 XY 0.0207 m；穿地 0 | 仅作对照 |
| simple_head_tap / 44 | 近乎站立，无清晰摇头和交替抬蹄 | p99 1.008；根 XY 0.0162 m；穿地 0 | 不推荐 |

更完整的逐段文字评价见 `evaluation.json`；逐帧数值见 `per_frame_metrics_primary.csv`、`per_frame_metrics_simple_head_tap.csv` 和合并版 `per_frame_metrics_primary_simple_head_tap.csv`。

## 双跳 seed 42 的具体边界

用每只脚权重大于 0.5 的脚部顶点最低点均高于 `0.05 × 静息身高 = 0.056248 m` 作为诊断阈值：

- 片段开头 0–2 帧已经在阈值上方，不计为一次完整起跳。
- 第一主要腾空区间为 27–39 帧；40–48 帧回到阈值以下并出现中间落地。
- 第二主要腾空区间为 49–59 帧；第59帧仍在阈值上方，没有展示第二跳落地。
- 目视没有第二次90°转身。头相对根的水平朝向代理从片段首到末净变化约 3.16°；该代理不是严格的躯干朝向测量，但与目视结论一致。

因此不能把两次根高度上升直接写成“两个短跳＋第二次转身完成”。它只满足“两次明显垂直动作、中间有落地”这一部分。

## 简化扩 seed 的对照结论

首轮没有任何完整可辨认的目标舞步，故选择原 `head_tap` seed 42 中相对可见的前蹄运动方向，删去四拍、身体摇摆和触地等复合要求，改成“摇头并交替抬左右前蹄”，保留原 seeds 42/43 并增加 seed 44。

结果是：42/44 更近似静止；43 的动作增多，但左右前蹄同步抬升而非交替。**简化没有产生合格舞蹈，也没有证明增加 seed 能解决语义问题。** 未再做显式轨迹引导或姿态修复，因此没有把后处理效果混入模型能力。

## 产物索引与失败保留

- 每段统一相机 MP4/关键帧：`media/primary_simple_head_tap/<tag>.mp4` 与 `<tag>_keyframes.jpg`。
- 首轮 GLB：`outputs/primary_<seed>/samples/animated/Sheep-<case>-rep_0-0.glb`。
- 简化组 GLB：`outputs/simple_head_tap_<seed>/samples/animated/Sheep-simple_head_tap-rep_0-0.glb`。
- 每段源运动：`outputs/<group>_<seed>/samples/motions/`；FBX 与采样器原始 FK 预览也保留，但不作为最终蒙皮验收替代。
- 真实蒙皮几何缓存：`geometry/`；源与媒体哈希：`sources_*.json`、`preview_manifest_*.json`。
- 所有语义失败片段及其视频均保留，没有只保存首选。
- 两次模型启动前目录错误和一次合并预览路径变量错误没有产生模型输出，日志分别保留在 `logs_primary_driver.log`、`logs/preflight_attempt2.log`、`logs/combined_preflight_attempt1.log`。随后使用新日志和绝对路径完成，不删除这些失败记录。
- 所有本轮项目新增文件均位于 `experiments/unimate/20261204-sheep-dance-5060-r01`；未覆盖或删除上一轮结果。

## 实际命令记录

以下是本轮成功驱动的命令。脚本对已有输出拒绝覆盖；若要复跑，应复制脚本到一个新的实验目录并更新输出位置，而不是原地覆盖。

```bash
wsl -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/scripts/run_primary.sh'

wsl -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/scripts/run_text_group.sh simple_head_tap /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/inputs/simple_head_tap.json 42 43 44'

wsl -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/scripts/audit_and_render_primary.sh'
wsl -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/scripts/audit_and_render_simple.sh'
```

统一相机对照由 `render_previews.py --groups primary simple_head_tap --seeds 42 43 44` 生成；精确环境、日志重定向与完整命令可见后台驱动记录及 `logs/render_combined.log`、`scripts/render_previews.py`。

## 核验结果与限制

- `verification_primary.json`：8 个 GLB/几何源、18 个首轮媒体文件通过。
- `verification_simple_head_tap.json`：3 个 GLB/几何源、8 个简化组媒体文件通过。
- `verification_primary_simple_head_tap.json`：最终统一相机集合的 **11 个 GLB/几何源、26 个媒体文件全部 PASS**。
- 每个 GLB 的 60 帧、30 fps、条件/checkpoint 路径、哈希和有限顶点值通过检查；每个最终 MP4 完整解码无错误，均为 60 帧、30 fps、2.000 秒；关键帧图片完整可读。

这些 PASS 是文件、帧率、蒙皮读取和媒体完整性检查，不是动作质量 PASS。动作结论来自上述实际视频逐段目视与逐帧数据对照。预览为正交软件渲染，不是材质/灯光完整的生产渲染；两秒片段也不足以证明其他动作、时长或种子的稳健性。
