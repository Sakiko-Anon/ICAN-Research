# Farm Animal Pack 绵羊两关键帧 UniMate 插帧实验报告

## 结论

本轮已在本机 WSL Ubuntu-22.04 / RTX 5060 Laptop GPU 上实际完成两案例、seed 42/43 的 UniMate 两关键帧插帧，并保留 raw 与 ODE 内根端点对齐两种输出。最终总验证为 **PASS**。没有训练、安装、大下载、远端 GPU 或付费调用，也没有改动旧实验。

- **主结果：aligned**。只输入两个完整端点；端点姿态在官方 replacement 中固定，根 XZ 净位移在每一步 ODE 内由两个端点位置差约束。不是生成后硬写首尾。
- **raw：原始保留版**。使用相同两观察和官方 Euler 算术，不做根 XZ 净位移投影，用来展示原表示中“夹最后特征槽不能固定最终根 XZ”的限制。
- 每例都有同端点的关节 SLERP + 根平移线性对照；jump 另有匹配文本、无端点的 seed 42 对照。
- 两个同 seed 反事实均逐位一致：改变隐藏中段后输出最大差为 0。最终 wrapper 还消除了加载器整段落地对端点高度的间接影响。
- **PASS 只表示实际运行、端点/安全断言、GLB 蒙皮与媒体文件验证通过，不表示动作自然度通过。** 所选 UniMate 结果仍有快速姿态跳变、穿地和动作偏弱/歧义。

官方代码核查和 wrapper 变化详见 [OFFICIAL_AUDIT.md](OFFICIAL_AUDIT.md)；完整命令见 [COMMANDS.md](COMMANDS.md)。

## 输入、参考和运行范围

- 静态骨架、蒙皮 GLB 和 cond 沿用上一轮修复脚链后的 SheepChain；checkpoint 为既有 `checkpoint_step_150000.pt`。60 个特征/输出帧，30 fps，CFG 3.0，50 步固定 Euler。
- **jump**：上一轮接受的 Sheep finish 42。两端站立姿态基本相同，根沿 Z 前移 0.1；旧中段只作非唯一评分参考。因此仅靠端点无法唯一辨识跳跃，文本和对照很重要。
- **bow**：既有 Sheep graze 生成片段第 0、36 帧作为端点，前缀重采样到 60 帧。原始 Sheep.blend 没有现成转头动作，所以采用弓身/前腿屈伸案例；不是转头。
- 两者都不是新实测 Farm Animal Pack 真值；参考来源、SHA256 和端点差见 `reference_provenance.json`。没有添加中间关键帧。
- 输入 NPZ 为 61 个姿态帧，加载器产生 60 个特征帧；实际模型观察只来自独立 `references/*_endpoint_features.npy` 的槽 0、59。端点物理速度均置零，避免从隐藏相邻帧计算端点速度。

实际完成：8 个两关键帧模型输出（2 案例 × 2 模式 × 2 种子）、2 个反事实模型运行、1 个无端点文本模型运行、2 个线性对照。

## 端点误差（实际解码输出）

单位：位置为 UniMate 规范单位，角度为度。root pos 取首末较大 L2；root facing 取首末较大角；joint pos 是首末所有关节平均/最大；local rot 是首末局部关节旋转平均/最大。

| 输出 | joint pos mean | joint pos max | root pos L2 max | root facing max | local rot mean | local rot max |
|---|---:|---:|---:|---:|---:|---:|
| jump_aligned_42 | 2.46781e-08 | 2.49089e-08 | 2.49089e-08 | 4.84907e-18 | 0 | 0 |
| jump_aligned_43 | 2.4463e-08 | 2.44787e-08 | 2.44787e-08 | 4.84907e-18 | 0 | 0 |
| bow_aligned_42 | 1.09583e-09 | 3.68628e-09 | 1.29078e-09 | 2.86053e-08 | 6.13848e-08 | 9.50742e-07 |
| bow_aligned_43 | 5.77815e-10 | 3.68628e-09 | 2.46833e-10 | 2.86053e-08 | 6.13848e-08 | 9.50742e-07 |

aligned 的根位置、根朝向和姿态端点由实际采样路径满足；没有事后覆盖。raw 的根高度/朝向也固定，但最终根 XZ 误差不被最后槽约束，具体逐端点 XYZ 和 XZ 误差见 `metrics.json`。

## 内部相对参考与连续性

内部误差只描述与一个既有参考的差异，**参考不唯一，误差不等于绝对质量**。连续性为全部 60 帧的相邻关节位置/局部旋转步进。

| 输出 | 内部位置 mean | 内部局部旋转 mean ° | 最大邻帧位置步进 | 最大邻帧旋转步进 ° |
|---|---:|---:|---:|---:|
| jump_reference | 0 | 0 | 0.107485 | 15.9889 |
| jump_linear | 0.121786 | 6.43834 | 0.00169492 | 0 |
| jump_raw_42 | 0.198555 | 7.78664 | 0.175818 | 62.5379 |
| jump_aligned_42 | 0.151734 | 8.19821 | 0.168658 | 60.0707 |
| jump_raw_43 | 0.269197 | 7.91905 | 1.32455 | 48.0093 |
| jump_aligned_43 | 0.279129 | 8.41759 | 1.1762 | 40.9376 |
| jump_text_42 | 0.215815 | 8.38754 | 0.0665695 | 9.80377 |
| bow_reference | 0 | 0 | 0.0140981 | 1.66657 |
| bow_linear | 0.00490415 | 0.810919 | 0.00461032 | 0.785258 |
| bow_raw_42 | 0.0827898 | 15.1301 | 0.205994 | 61.1223 |
| bow_aligned_42 | 0.0806015 | 14.6998 | 0.203636 | 60.7883 |
| bow_raw_43 | 0.0916986 | 15.2866 | 0.203014 | 59.7009 |
| bow_aligned_43 | 0.0813376 | 14.7766 | 0.208831 | 58.6758 |

逐帧曲线数据在 `per_frame_metrics.csv`；raw、text 和全部种子的完整指标在 `metrics.json`，不以最佳种子替代全量结果。

## 无隐藏中段/根轨迹泄漏

| 案例 | 隐藏输入最大位置差 | 同 seed 输出逐位相同 | 输出最大差 |
|---|---:|---|---:|
| jump | 0.193288 | True | 0 |
| bow | 0.254263 | True | 0 |

每个模型目录还保存 `observed_x1_normalized.npy`、`observed_x1_raw.npy`、`keep_mask.npy` 和 `security_audit.json`。最终断言要求非端点归一化观察全零、观察位置/旋转与独立端点文件一致、端点物理速度为零、去噪调用为 50 次。条件字典不含 motion/GT。

第一次版本曾受加载器整段落地影响，输出保留在 `superseded/grounding_v1_outputs`。随后根投影曾误用源帧 facing，被 jump seed 43 的独立端点检查检出；该批保留在 `superseded/root_frame_v1_outputs`。本报告只来自独立端点与目标帧 facing 修正后的最终重跑。

## 可辨识度与实际蒙皮检查

### jump：展示种子 42

根高度范围 0.0663234；骨架四脚同时高于端点均值的帧数 3，最长连续 3 帧。端点几乎相同的动作歧义不能由端点误差消除。
未按内部误差选中的 seed 43 根高度范围为 1.04391、最长四脚腾空代理为 9 帧，腾空更明显但离旧参考更远；两种子不可互相替代结论。

| 蒙皮片段 | 最大穿地 | 最大邻帧顶点位移 | 最差帧 p99 边长比 | 四脚蒙皮腾空区间 |
|---|---:|---:|---:|---|
| jump_reference | 0.00867996 | 0.114183 | 1.42702 | [[20, 38]] |
| jump_linear | 2.19008e-07 | 0.00169498 | 1 | [] |
| jump_aligned_42 | 0.0278305 | 0.15852 | 1.4709 | [[5, 7]] |

直接查看五组三栏关键帧可见：UniMate 中段主要是蹲伏和短暂抬腿，未复现参考第 20–38 帧的持续腾空；末帧回位正确。

按上述规则所选 UniMate GLB：[Sheep-jump_aligned_42-rep_0-0.glb](exports/glb/jump_aligned_42/Sheep-jump_aligned_42-rep_0-0.glb)

三栏 MP4：[jump_reference_linear_unimate.mp4](media/jump_reference_linear_unimate.mp4)；关键帧：[JPG](media/jump_reference_linear_unimate_keyframes.jpg)

### bow：展示种子 42

端点差异主要在前腿：FrontFoot.L 位置差约 0.2692（向前约 0.2584、向下约 0.0743）。这不是明显转头：头-根相对净位移仅 0.0179801，相对首帧最大偏移 0.0230084，垂直净变化 0.0139188，颈局部净旋转 0.220091°。
另一 seed 43 的头-根最大内部偏移为 0.246145（本展示 seed 42 为 0.0230084），内部动作更明显；选择 42 仅因其相对旧参考误差略低。

| 蒙皮片段 | 最大穿地 | 最大邻帧顶点位移 | 最差帧 p99 边长比 | 四脚蒙皮腾空区间 |
|---|---:|---:|---:|---|
| bow_reference | 0.0177391 | 0.0147639 | 1.35279 | [] |
| bow_linear | 0.0158837 | 0.0049095 | 1.35279 | [] |
| bow_aligned_42 | 0.0213054 | 0.231577 | 1.45294 | [] |

直接查看五组三栏关键帧可见：UniMate 中段出现蹲伏和前腿交叉，末帧回位正确；这不是清晰转头动作。

按上述规则所选 UniMate GLB：[Sheep-bow_aligned_42-rep_0-0.glb](exports/glb/bow_aligned_42/Sheep-bow_aligned_42-rep_0-0.glb)

三栏 MP4：[bow_reference_linear_unimate.mp4](media/bow_reference_linear_unimate.mp4)；关键帧：[JPG](media/bow_reference_linear_unimate_keyframes.jpg)

视频三列固定为参考 / 线性 / UniMate aligned。它们来自 GLB 重新导入后的 Blender 求值蒙皮顶点，共用正交相机、比例、地面和画幅；不是骨架点图，也不是直接渲染 NPY。穿地只记录，不作一票否决。

最佳种子选择规则是两种子中内部平均关节位置误差较小者，且端点和观察审计必须通过；规则与候选值见 `exports/best_cases.json`。该规则不代表参考唯一。

## 文件与复核

- `metrics.json`：全部端点、内部、连续性、可辨识数值及安全审计。
- `exports/skin_metrics.json`：8 个 GLB 的实际求值蒙皮检查；`exports/geometry/` 保存对应顶点。
- `media/manifest.json`：三栏源 GLB、几何、相机和媒体 SHA256。
- `verification.json`：最终 PASS、文件清单和 SHA256；两段 MP4 已完整解码。
- `outputs/`：raw/aligned/反事实/text 的原始 NPY、manifest、性能与观察审计；`logs/` 保存实际运行日志。

限制：只测试一个修复后的绵羊骨架、60 帧和两个种子；参考是既有生成/处理结果而非实测真值。jump 的端点本身高度歧义，不能把与旧中段的接近程度解释为唯一正确跳跃。没有完成 bow 的无端点文本对照，本轮只实际完成 jump 文本对照。
