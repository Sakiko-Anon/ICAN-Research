# Box2Unimate_A r01 复盘与改进路线图

## 摘要

- **技术链路通过。** `20261204-video01-5060-r01` 完成了 32 次 UniMate 窗口生成和五条长序列的拼接。M7 八项技术门槛全部通过，M8 最终校验为 `PASS`。四个 GLB、两个 FBX 均通过 Blender 回读并播放了 371 帧。实验总报告仍记录为等待评审验收。证据见 `reports/FINAL_REPORT.md`、`reports/M7_REPORT.md`、`logs/m8_status.json`。
- **固定骨长交付轨道未达到本案例的腕代理保真要求。** 对同一段 371 帧、同一个裁剪前腕代理，IK-only、Linear 固定骨长 FK、四条 UniMate 固定骨长 FK 的最大腕误差分别为 **0.05150、0.23417、0.28124–0.60216** 骨架单位。归一化保留误差为零只说明指定特征值被保留。腕偏差已经出现在导出前的 FK 中。证据见 `metrics.csv`、`reports/M5_REPORT.md`、`reports/M6_REPORT.md`。
- **先用存档做 CPU 消融。** P0 验证固定骨长投影能否同时保住腕代理、骨长和时序连续性，并衡量生成结果在投影后还剩多少增益。P1 用独立人工标注检验代理和配准。P2 依据前两阶段结果决定模型侧是否值得投入。当前路线图不安排新增 GPU 工作。

下文证据路径均相对于 `experiments/Box2Unimate_A/20261204-video01-5060-r01/`。复盘依据所提供的归档摘录、CSV 行和源码片段。M2 的实现细节来自阶段报告及其引用的官方函数，所提供材料没有包含 M2 脚本正文。

## 1. 输入、代理与可达性

`video_01` 是固定相机拍摄的单段木模左臂抬起和放下。视频有 371 帧、30 fps，躯干和左臂框有 186 个 MoCap 采样。M1 按实际映射将采样放回视频时间轴，每隔两帧有一个原采样。Raw 在这些位置保留原值，中间帧的中心由线性插值得到，旋转用四元数 SLERP。Clean 另做异常替换和轻度平滑。左臂有 45 个采样的中心用跟踪点质心替换，这些值是估计。证据见 `reports/M1_REPORT.md`、`intermediate/m1/clean_flags.json`、`intermediate/m1/bbox_motion_raw_186.npz`、`intermediate/m1/bbox_motion_raw_30fps.npz`、`intermediate/m1/bbox_motion_30fps.npz`。

MoCap 147 对应视频帧 294，左臂 Raw 框中心步长为 1.126738，可见性约 0.137，跟踪点旋转质心也移动了约 0.451。跳过该帧后两侧中心仍相距约 1.142，单点去尖峰不足以解释这段变化。MoCap 167 附近可见性已回升到约 0.93，框中心仍跳约 0.48，点质心几乎不动。后一例支持长轴约 0.81 的参考框经 Kabsch 刚体搬运时，姿态变化放大了框中心位移这一假设。两个案例都缺少独立关节参考，无法确定真实腕位移、唯一成因，或这些异常对四条生成序列各自贡献了多少误差。证据见 `reports/M1_REPORT.md`。

M2 将 **Clean 左臂框中心**经相似变换作为 `Wrist_L` 的远端代理。`Elbow_L` 由固定长度二骨 IK 和上一帧肘位置参与的 pole 规则推断。肩肘旋转用 from-to swing，再做轻度四元数平滑。官方关节顺序来自 `cond.npy` 的 `joint_names`，骨长通过官方 `offsets` 和 `Animation.positions_global` 核验。根 XZ 跟随躯干，根 Y 锁在官方髋高，脊柱局部旋转、双腿和右臂采用 T-pose 先验。单靠框几何无法验证关节中心、轴向扭转或解剖限位。证据见 `reports/IK_REPORT.md`、`intermediate/m2/skeleton_mapping.json`、`intermediate/m2/ik_motion.npz`。

最终尺度 **0.496558** 由骨架臂长和框长轴等假设得到，单位为相对骨架单位。首轮尺度约 1.061 时 371/371 帧不可达，首轮结果保存在 `intermediate/m2/attempt1_s1p06/`。随后使用 `2C−S` 中点外推仍有 357/371 帧不可达。采用 Clean 框中心后，**82/371 帧（约 22.1%）**超出 M2 肩到腕可达上限，按 `Lu+Lf` 夹紧并保留全部姿势。最大可达径向超限约 **0.05142**。完成旋转求解和平滑后，实际 FK 腕到裁剪前代理的最大欧氏距离为 **0.05150**。两者分别衡量几何超限和最终腕残差。Linear 的 **37** 是窗口内夹紧槽数，重叠中的全局帧可能出现两次，且其目标来自稀疏锚点插值，不能直接与 M2 的 82 个全局姿势比较。证据见 `reports/IK_REPORT.md`、`intermediate/m2/ik_flags.json`、`reports/M3_REPORT.md`、`reports/M4_REPORT.md`、`intermediate/m4/linear_baseline/summary.json`。

## 2. 保留掩码与两条位置轨道

### 2.1 370 个特征索引与 371 个姿势索引

M3 对整段 371 个 IK 姿势做一次 `canonicalize_anim`，使用 `get_root_facing_quat` 和 `compute_rots_from_tpos`，再由 `compute_unimate_motion_feats` 生成 `(370, 22, 12)`。每个关节有 3 个位置、6 个旋转和 3 个速度通道。特征行 `i` 的位置对应姿势 `i`，速度涉及下一姿势，所以行索引为 `0…369`，姿势索引为 `0…370`。末姿势参与最后一个速度过渡；它没有独立的采样行。M5 在最后 15 次过渡中渐近原始 M3 末姿势并将其恢复到索引 370，M6 用同一末帧构造再做恢复。比较全段时应保留第 370 帧，并单列这个来自 M3 的共同末点。M3 官方 `_validate_motion` 对输入 IK 做往返验证，RIC 和 FK 的逐分量最大误差约为 `2.78e-17` 和 `2.15e-8`，门槛为 `1e-4`。这项验证覆盖适配器对输入 IK 的还原。证据见 `reports/M3_REPORT.md`、`intermediate/m3/canonical_motion.npz`、`intermediate/m3/normalization_arrays.npz`、`reports/M5_REPORT.md`、`scripts/m6_animation.py::export`。

### 2.2 归一化 keep mask 实际检查的值

M4 的 `prepare_windows` 保存 `x1_known.npy` 和布尔 `keep_mask.npy`，`run_one` 将两者传给官方采样。张量按 `(batch, joint, channel, time)` 排列，形状 `(1, 71, 12, 60)`，使用官方顺序中的 22 个实际关节。下列索引均从零开始，范围含两端。证据见 `scripts/m4_inference.py::prepare_windows`、`scripts/m4_inference.py::run_one`、`reports/M4_REPORT.md`、`reports/M5_REPORT.md`。

| 项目 | 实际范围 |
|---|---|
| 八窗的全局有效特征索引 | `0–59`、`45–104`、`90–149`、`135–194`、`180–239`、`225–284`、`270–329`、`315–369`。窗长 60，步长 45，七处重叠各 15 行。 |
| W8 末尾 | 本地槽 `0–54` 对应全局 `315–369`。槽 `55–59` 的输入重复最后有效行，mask 全为假，无观测索引。原始输出保留这五个生成槽，拼接时剔除。 |
| 两种模式的根约束 | 每个有效槽只保留 `Root_M` 高度通道 `1` 和 facing 的 6D 通道 `3–8`，共 7 个标量。 |
| Dense 腕约束 | 每个有效槽保留 `Wrist_L` 位置通道 `0–2`。 |
| Sparse 腕约束 | 保留全局索引为 8 的倍数的有效槽，并保留每窗第一个和最后一个有效槽。一处窗口边界锚点可以落在另一窗的重叠内部，两窗的局部 mask 可不同。 |
| 自由项 | 腕旋转、非根其他关节的通道、速度以及填充槽均不受该 mask 约束。根 XZ 在 M5 由源轨迹放置。 |

M4 在 32 个窗口输出上取 mask 为真处的 `max(abs(output_features − x1_known))`，在 Objaverse 统计量归一化后的空间中逐标量比较，严格门槛 `<1e-5`，实测均为 `0`。M5 拼接后重新钉住保留通道、重算速度，并在去重后的全局索引上复核。Dense 每条检查 `370×(7+3)=3700` 个标量，Sparse 和 Linear 每条检查 `370×7+61×3=2773` 个标量，均为 `0`。其中 61 是 47 个全局 8 倍数索引与 14 个额外去重边界的并集。该检查的被比较对象是 **M3 编码的 IK 特征**，所以既不覆盖裁剪前的框中心，也不约束由肩肘旋转和固定骨长推导出的 FK 腕端。证据见 `reports/M4_REPORT.md`、`reports/M5_REPORT.md`、`intermediate/m5/validation.json`、`scripts/m5_stitch.py::read_window`、`scripts/m5_stitch.py::stitch`。

### 2.3 分歧发生在导出前

M5 反归一化后分别恢复位置与旋转，并将窗口放回 M3 的整段根 XZ 轨迹。位置在重叠区用互补线性权重融合，旋转在父局部空间用最短弧四元数 SLERP。Sparse 腕位置还使用权重 16 的二阶差分惩罚，在所有保留锚点和末姿势处施加等式约束。Linear 在 M4 用相同 Sparse 锚点做全局位置线性插值，再按窗口运行二骨 IK，pole 历史从窗口边界开始。M5 的 `fit_linear_arm` 从保存的肘腕位置构造旋转，再独立融合旋转。即使 Linear 的单窗骨长正确，两种融合也可以给出不同的手腕位置。证据见 `reports/M4_REPORT.md`、`reports/M5_REPORT.md`、`scripts/m5_stitch.py::fit_linear_arm`、`scripts/m5_stitch.py::slerp`、`scripts/m5_stitch.py::stitch`。

`weighted_global_positions` 存放融合并钉住约束后的 RIC 位置。它在 M5 的编码目标处最大腕误差约 `8.94e-12`，但最大骨长偏差约 `0.24615`。`global_positions` 是 `local_rotations` 经官方 T-pose offsets 恢复的固定骨长 FK，骨长偏差约 `1e-16`，对同一编码目标的最大腕误差达 `0.57240`（Sparse 43）。位置钉住后，没有再求一组同时满足该位置与固定骨长的旋转。两条轨道因此各自兑现了不同约束。接缝也是独立指标。Linear 有最高的重叠区内旋转步长 **29.79°** 和最高的接点旋转步长 **12.64°**。接点加权位置步长的全组最高值 **0.05471** 属于 Sparse 43，Linear 对应值是 **0.050695**，归属以 M5 分序列表为准。证据见 `reports/M5_REPORT.md`、`intermediate/m5/validation.json`、`scripts/m5_stitch.py::seam_rows`。

M6 的 `export` 以 `build_anim_from_npy(..., "fk", scale_factor=1.0)` 恢复动画，补回根平移后用 `positions_global` 与 M5 比较。四条导出序列的最大坐标差实测均为 **0**，随后才由 `drive_and_export` 写盘。`import_file` 和 `verify` 验证了回读结构、层级、帧率、有效数值、动画播放与粗大网格变形。GLB 的 30 fps 帧号为 `0–370`，FBX 为 `1–371`，应按姿势索引对齐。现有回读没有把导入后 `Wrist_L` 逐帧转换回 canonical 系再与导出前作比对。已确认的腕偏差在导出前就存在，回读可能引入的附加关节误差仍待量化。证据见 `scripts/m6_animation.py::export`、`scripts/m6_animation.py::import_file`、`scripts/m6_animation.py::verify`、`reports/M6_REPORT.md`、`intermediate/m6/Box2Unimate_A_*.json`。

## 3. 同帧、同目标的量化对照

下表腕误差统一为 **371 个姿势的 `Wrist_L` 到裁剪前 Clean 臂框中心代理的欧氏距离**。代理经 M2 尺度和平移及 M3 对齐后进入共同坐标系。骨长偏差是相对 rest 骨长的最大绝对偏差。IK-only 是由同一代理驱动的确定性基线，使用全部姿势上的代理信息。Linear 与 Sparse 共用稀疏窗口锚点，适合检验稀疏补全的增益。Dense 的腕输入更密，用于评估充分位置条件下的恢复。证据见 `metrics.csv`、`reports/M7_REPORT.md`、`scripts/m7_metrics.py::evaluate`。

| 方法 | 轨道 | 腕均值 | 腕 RMS | 腕最大值 | 最大骨长偏差 |
|---|---|---:|---:|---:|---:|
| IK-only | IK canonical FK | 0.01018 | 0.01785 | 0.05150 | 1.59e-8 |
| Linear | 固定骨长 FK | 0.02861 | 0.04166 | 0.23417 | 1.39e-16 |
| Dense 42 | 固定骨长 FK | 0.14851 | 0.16164 | 0.28124 | 2.22e-16 |
| Dense 43 | 固定骨长 FK | 0.32935 | 0.35159 | 0.57578 | 1.94e-16 |
| Sparse 42 | 固定骨长 FK | 0.16038 | 0.17376 | 0.28920 | 2.22e-16 |
| Sparse 43 | 固定骨长 FK | 0.36458 | 0.38603 | 0.60216 | 1.94e-16 |
| Linear | 加权位置 | 0.02469 | 0.03313 | 0.12209 | 0.06401 |
| Dense 42 | 加权位置 | 0.01018 | 0.01785 | 0.05150 | 0.13266 |
| Dense 43 | 加权位置 | 0.01018 | 0.01785 | 0.05150 | 0.19072 |
| Sparse 42 | 加权位置 | 0.04482 | 0.05786 | 0.15158 | 0.13796 |
| Sparse 43 | 加权位置 | 0.08088 | 0.10580 | 0.30137 | 0.24614 |

固定骨长轨道上，Linear 的均值、RMS 和最大值均低于四条 UniMate 序列，IK-only 又低于 Linear。加权位置轨道上，两个 Dense 种子与 IK-only 的全段腕指标数值近似，且优于 Linear。两个 Sparse 种子的三项腕指标均劣于 Linear。四条 UniMate 的加权骨长偏差均大于 Linear。种子 43 在固定骨长轨道上的腕误差显著高于对应的种子 42，说明本次结果对种子敏感，两枚种子不足以估计其他运行的稳定性。

M5 的 `8.94e-12` 与 `0.57240` 衡量编码 IK 目标处的保留情况。表中的 `0.05150` 与 `0.60216` 来自对裁剪前代理的全段比较。M7 还单列约束帧对裁剪前代理的误差，例如 Sparse 43 加权轨道约束帧最大值为 `0.04981`，全段为 `0.30137`。Dense 与 Sparse 的约束子集密度不同，约束帧最大值应在同一帧集上才可横比。证据见 `reports/M5_REPORT.md`、`reports/M7_REPORT.md`、`metrics.csv`。

以上结果足以判定 **本片段现有固定骨长输出的代理保真失败**，并表明同条件 Sparse 没有在这项指标上超过 Linear。它们不能给真实腕肘位置、关节角、自然度或其他动作的效果排名。参考腕由输入框估计，参考肘缺少独立观测，解剖限位记为 `N/A`。比较视频覆盖 Dense 42 的 FK 示例，其他种子和轨道的结论来自量化记录。证据见 `reports/M7_REPORT.md`、`outputs/animated/Box2Unimate_A_comparison.mp4`、`reports/M6_REPORT.md`。

## 4. 已修复的执行问题与仍存残差

| 历史事件 | 已核实的处置 |
|---|---|
| M3 首轮手工 FK 分量最大误差 `1.195001` | 原 BVH 局部 offsets 继续用于构造输入动画。经 `compute_rots_from_tpos` 换基后的恢复使用由 T-pose 首帧子减父派生的 `tpos_offsets`，修正后 FK 分量最大误差约 `2.147e-8`。见 `reports/M3_REPORT.md`、`reports/CODEX_M3_NOTE.md`、`logs/codex_m3/pre_codex_first_m3_run/`。 |
| 首次 Smoke 在 `workspace-write` 下阻塞 | 历史上在 full-access 重试通过。见 `logs/codex_smoke/pre_fullaccess_blocked_20261204-224912/`、`reports/CODEX_SMOKE_NOTE.md`。 |
| M5 首次运行 `exit=1` | 修正官方 condition 在 rig key 下的字段读取。见 `logs/m5_runner.log`、`reports/CODEX_M5_NOTE.md`。 |
| M6 Blender CLI 探测缺少 Loguru | 改用已有 UniMate conda 环境中的 `bpy` 和 Loguru，六项回读通过。见 `reports/CODEX_M6_NOTE.md`、`reports/M6_REPORT.md`。 |
| M8 首轮校验失败 | 修正纳秒时间解析及八窗覆盖计算，纳入末窗五个填充槽。首轮同时捕获交付文件仍在编辑造成的校验和变化，记录验证程序 `exit=1`、外层并发脚本 `exit=2`。冻结文件后仅刷新 M7/M8 改动条目，再重验通过。见 `FAILURES.md`、`logs/m8_runner.log`、`logs/m8_status.json`。 |

仍存的研究问题是目标代理的偏差和可达性、位置与旋转不一致、接缝和种子差异，以及缺少独立关节参考。M4 历史总耗时 354.25 秒，采样合计 330.38 秒，整体 PyTorch 峰值约 433.24 MiB allocated、514.00 MiB reserved。已有两种约束密度、两枚种子和完整磁盘产物，足以先做离线归因。证据见 `reports/M4_REPORT.md`、`FAILURES.md`。

## 5. 分阶段改进路线

以下门槛是下一轮应预先登记的**暂定验收标准**，未在 r01 实测。每阶段先做小样，冻结帧集、目标、坐标变换和对照，再扩到全段。

### P0｜复用存档，验证固定骨长 IK 投影

- **输入与对照。** 使用 M2 的代理、裁剪标记和 IK-only，M3 canonical 姿势、末帧及骨架，M4 keep mask，M5 Linear 和四条 UniMate 的加权位置与原 FK。先测一个正常片段、一个夹紧片段和一个窗口接点，再扩到 371 帧。对 Linear 与四条 UniMate 应用同一个固定骨长二骨投影，只调整 `Shoulder_L`、`Elbow_L` 的局部旋转，固定各自根轨迹、肩基点和其他肢体。用连续肘 pole 和时序正则减少伸直附近的肘侧切换，以整段求解避免在窗口边界重置历史。比较 **IK-only、原 Linear FK、各自原 FK、投影后各轨道**。Dense 跟随其既有密集锚点。Sparse 与 Linear 使用相同稀疏锚点，未钉帧保留各自插值或生成的腕目标。另设全帧代理投影作为充分信息消融，单独报告。输入见 `intermediate/m2/ik_motion.npz`、`intermediate/m2/ik_flags.json`、`intermediate/m3/canonical_motion.npz`、`intermediate/m5/<序列>/stitched_motion.npz`。
- **指标。** 按原 M2 可达与夹紧分组，保持所有方法的比较帧集一致。另按实际肩位与固定骨长计算各方法对当前目标的可达性。对不可达帧，分别报告裁剪前误差、几何可达下界、裁剪后目标误差。对可达帧报告锚点与非锚点的腕均值、RMS、P95 和最大值。另测骨长、根与非操作肢体漂移、肩肘局部角步长、腕肘二阶差分、重叠区入口和出口，以及末端 15 次过渡。用同一导出前 FK 对 Blender 回读逐帧比较，按帧号校正 GLB/FBX 的起点，匹配关节和 canonical 坐标，分别报告序列化前后的腕肘及根误差。
- **暂定门槛与决策。** 导出前骨长和冻结关节位置偏差均以 `1e-6` 骨架单位为门槛。可达锚点和裁剪后锚点的腕残差先以 `1e-3` 为门槛，导入所增加的同帧关节位置最大差也先以 `1e-3` 为门槛。相对各自原 FK，腕 RMS 和 P95 都应下降。Sparse 投影后若要主张补全增益，还须在相同非锚帧上优于同样投影后的 Linear。接缝及肩肘抖动指标应无实质退化，先以各确定性对照的 P95 增幅不超过 10% 为界，并复核最大跳变。小样若出现骨长、冻结关节或回读失配，先定位该环节再扩样。若只有全帧代理投影通过，记录为后处理可恢复性，保留 IK-only 作为全帧代理可用时的交付基线。
- **本阶段有意留空。** 真实三维关节误差、人体限位、跨片段泛化和模型重训收益。

### P1｜用独立标注区分代理问题与配准问题

- **输入与对照。** 在校正后原视频上做小批次人工标注，覆盖抬起、放下、可见性高低、MoCap 147 与 167 附近，以及 M2 可达和夹紧帧。先记录可见的肩、肘、腕像素、遮挡和标注置信度，由两人独立标一部分估计一致性。预留连续片段作验证，标注员只看原视频。以 r01 的 Clean 框中心、尺度 0.496558 和现有配准为对照。先固定配准比较 Raw/Clean 框中心、跟踪点质心与可稳定识别的远端代理，再固定代理比较尺度和平移或朝向配准。统一用 P0 的确定性求解器。投影参数只用拟合集或独立相机标定估计，在验证集冻结。输入见 `reports/M1_REPORT.md`、`intermediate/m1/T_world_to_target.json`、`intermediate/m1/clean_flags.json`、`intermediate/m2/skeleton_mapping.json`。
- **指标。** 缺少独立 3D 真值时，使用同一相机模型比较腕、肘的 2D 重投影像素误差，报告中位数、P95 和标注覆盖率。按可见性、动作阶段和夹紧状态分层，同时跟踪裁剪比例、时序跳变和躯干对齐。对不可见点报告缺失，记录人工重复标注差异和配准敏感度。
- **暂定门槛与决策。** 留出可见帧上，腕重投影中位误差至少降低 10%，改善量要超过重复标注差异，肘 P95 和各主要分层不能有超出标注噪声的退化。低置信组样本不足时扩标后再判定。裁剪率下降只作为辅助证据。若只有拟合集改善，或改动尺度能降低裁剪却令留出重投影变差，维持现有基线并继续定位代理和配准。只有留出证据支持输入已足够稳定，才继续判断剩余误差是否值得模型侧投入。
- **本阶段有意留空。** 单目无法确认的深度、绝对公制尺度、真实三维腕肘误差及轴向扭转。2D 结果用于检验图像一致性。

### P2｜用等信息对照决定 UniMate 是否值得继续

- **启动条件与输入。** P0 已确认投影及回读表现，P1 已冻结通过留出验证的代理和配准，且还有确定性方法无法解释的补全缺口。当前只用存档的 Dense/Sparse 两枚种子做 CPU 误差分解，分开看位置与旋转失配、非锚帧和接缝。r01 的存档生成只能评价 r01 输入。代理或配准一旦改变，模型在新输入上的表现仍待测。模型侧候选按成本排序，先考虑在恢复阶段显式耦合固定骨长 FK 和腕约束，再考虑改变采样中的旋转约束。训练或微调留待另行立项。
- **对照与指标。** 密集条件下用同一目标的确定性全帧 IK。稀疏条件下用同一锚点、同一连续二骨 IK 和同一回读管线的 Linear，另报告未经投影的原 UniMate FK。统一帧、轨道、目标和可用信息，主要比较留出片段非锚帧的腕肘 2D 重投影、可达分层的代理误差、接缝和抖动尾部、骨长与根及非操作肢体漂移，并计入新增运行成本。
- **暂定门槛与决策。** 只有等信息比较中，腕或肘至少一项独立重投影主指标相对确定性基线改善至少 10% 且超过标注噪声，另一项及其尾部无实质退化，同时通过 P0 的骨长、稳定性和回读门槛，才值得评估进一步模型投入。增益应在两个存档种子和留出片段中方向一致。若收益只出现在可变骨长的加权轨道、输入锚点、共享末帧或单个种子，优先采用确定性 IK。稀疏输入则保留 Linear 加连续 IK 作为默认对照和交付候选。
- **本阶段有意留空。** 新模型、新代理上的重新采样结果、训练收益和跨动作统计显著性。现有记录支持选择下一项低成本验证，尚不足以宣称模型变更有效。