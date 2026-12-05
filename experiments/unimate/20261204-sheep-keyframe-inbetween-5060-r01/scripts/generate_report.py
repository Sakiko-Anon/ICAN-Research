import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
metrics = json.loads((RUN / 'metrics.json').read_text())
best = json.loads((RUN / 'exports/best_cases.json').read_text())
skin = json.loads((RUN / 'exports/skin_metrics.json').read_text())
verification = json.loads((RUN / 'verification.json').read_text())
provenance = json.loads((RUN / 'reference_provenance.json').read_text())
media = json.loads((RUN / 'media/manifest.json').read_text())
assert verification['status'] == 'PASS'


def f(value, digits=6):
    return f'{value:.{digits}g}'


def endpoint_row(tag):
    result = metrics['results'][tag]['endpoint']
    return f"| {tag} | {f(result['joint_position_mean'])} | {f(result['joint_position_max'])} | {f(max(result['root_position_l2']))} | {f(max(result['root_facing_deg']))} | {f(result['local_rotation_mean_deg'])} | {f(result['local_rotation_max_deg'])} |"


def internal_row(tag, control=False):
    source = metrics['control_results'] if control else metrics['results']
    result = source[tag]
    interior = result['internal_vs_reference']
    continuity = result['continuity']
    return f"| {tag} | {f(interior['joint_position_mean'])} | {f(interior['local_rotation_mean_deg'])} | {f(continuity['adjacent_joint_position_max'])} | {f(continuity['adjacent_local_rotation_max_deg'])} |"


lines = [
    '# Farm Animal Pack 绵羊两关键帧 UniMate 插帧实验报告',
    '',
    '## 结论',
    '',
    '本轮已在本机 WSL Ubuntu-22.04 / RTX 5060 Laptop GPU 上实际完成两案例、seed 42/43 的 UniMate 两关键帧插帧，并保留 raw 与 ODE 内根端点对齐两种输出。最终总验证为 **PASS**。没有训练、安装、大下载、远端 GPU 或付费调用，也没有改动旧实验。',
    '',
    '- **主结果：aligned**。只输入两个完整端点；端点姿态在官方 replacement 中固定，根 XZ 净位移在每一步 ODE 内由两个端点位置差约束。不是生成后硬写首尾。',
    '- **raw：原始保留版**。使用相同两观察和官方 Euler 算术，不做根 XZ 净位移投影，用来展示原表示中“夹最后特征槽不能固定最终根 XZ”的限制。',
    '- 每例都有同端点的关节 SLERP + 根平移线性对照；jump 另有匹配文本、无端点的 seed 42 对照。',
    '- 两个同 seed 反事实均逐位一致：改变隐藏中段后输出最大差为 0。最终 wrapper 还消除了加载器整段落地对端点高度的间接影响。',
    '- **PASS 只表示实际运行、端点/安全断言、GLB 蒙皮与媒体文件验证通过，不表示动作自然度通过。** 所选 UniMate 结果仍有快速姿态跳变、穿地和动作偏弱/歧义。',
    '',
    '官方代码核查和 wrapper 变化详见 [OFFICIAL_AUDIT.md](OFFICIAL_AUDIT.md)；完整命令见 [COMMANDS.md](COMMANDS.md)。',
    '',
    '## 输入、参考和运行范围',
    '',
    '- 静态骨架、蒙皮 GLB 和 cond 沿用上一轮修复脚链后的 SheepChain；checkpoint 为既有 `checkpoint_step_150000.pt`。60 个特征/输出帧，30 fps，CFG 3.0，50 步固定 Euler。',
    '- **jump**：上一轮接受的 Sheep finish 42。两端站立姿态基本相同，根沿 Z 前移 0.1；旧中段只作非唯一评分参考。因此仅靠端点无法唯一辨识跳跃，文本和对照很重要。',
    '- **bow**：既有 Sheep graze 生成片段第 0、36 帧作为端点，前缀重采样到 60 帧。原始 Sheep.blend 没有现成转头动作，所以采用弓身/前腿屈伸案例；不是转头。',
    '- 两者都不是新实测 Farm Animal Pack 真值；参考来源、SHA256 和端点差见 `reference_provenance.json`。没有添加中间关键帧。',
    '- 输入 NPZ 为 61 个姿态帧，加载器产生 60 个特征帧；实际模型观察只来自独立 `references/*_endpoint_features.npy` 的槽 0、59。端点物理速度均置零，避免从隐藏相邻帧计算端点速度。',
    '',
    '实际完成：8 个两关键帧模型输出（2 案例 × 2 模式 × 2 种子）、2 个反事实模型运行、1 个无端点文本模型运行、2 个线性对照。',
    '',
    '## 端点误差（实际解码输出）',
    '',
    '单位：位置为 UniMate 规范单位，角度为度。root pos 取首末较大 L2；root facing 取首末较大角；joint pos 是首末所有关节平均/最大；local rot 是首末局部关节旋转平均/最大。',
    '',
    '| 输出 | joint pos mean | joint pos max | root pos L2 max | root facing max | local rot mean | local rot max |',
    '|---|---:|---:|---:|---:|---:|---:|',
]
for case in ('jump', 'bow'):
    for seed in (42, 43):
        lines.append(endpoint_row(f'{case}_aligned_{seed}'))
lines += [
    '',
    'aligned 的根位置、根朝向和姿态端点由实际采样路径满足；没有事后覆盖。raw 的根高度/朝向也固定，但最终根 XZ 误差不被最后槽约束，具体逐端点 XYZ 和 XZ 误差见 `metrics.json`。',
    '',
    '## 内部相对参考与连续性',
    '',
    '内部误差只描述与一个既有参考的差异，**参考不唯一，误差不等于绝对质量**。连续性为全部 60 帧的相邻关节位置/局部旋转步进。',
    '',
    '| 输出 | 内部位置 mean | 内部局部旋转 mean ° | 最大邻帧位置步进 | 最大邻帧旋转步进 ° |',
    '|---|---:|---:|---:|---:|',
    internal_row('jump_reference', True),
    internal_row('jump_linear', True),
]
for seed in (42, 43):
    lines.append(internal_row(f'jump_raw_{seed}'))
    lines.append(internal_row(f'jump_aligned_{seed}'))
lines += [
    internal_row('jump_text_42'),
    internal_row('bow_reference', True),
    internal_row('bow_linear', True),
]
for seed in (42, 43):
    lines.append(internal_row(f'bow_raw_{seed}'))
    lines.append(internal_row(f'bow_aligned_{seed}'))
lines += [
    '',
    '逐帧曲线数据在 `per_frame_metrics.csv`；raw、text 和全部种子的完整指标在 `metrics.json`，不以最佳种子替代全量结果。',
    '',
    '## 无隐藏中段/根轨迹泄漏',
    '',
    '| 案例 | 隐藏输入最大位置差 | 同 seed 输出逐位相同 | 输出最大差 |',
    '|---|---:|---|---:|',
]
for case in ('jump', 'bow'):
    control = metrics['counterfactual_hidden_interior_controls'][case]
    lines.append(f"| {case} | {f(control['hidden_input_max_abs_position_difference'])} | {control['bitwise_identical_output']} | {f(control['max_abs_output_difference'])} |")
lines += [
    '',
    '每个模型目录还保存 `observed_x1_normalized.npy`、`observed_x1_raw.npy`、`keep_mask.npy` 和 `security_audit.json`。最终断言要求非端点归一化观察全零、观察位置/旋转与独立端点文件一致、端点物理速度为零、去噪调用为 50 次。条件字典不含 motion/GT。',
    '',
    '第一次版本曾受加载器整段落地影响，输出保留在 `superseded/grounding_v1_outputs`。随后根投影曾误用源帧 facing，被 jump seed 43 的独立端点检查检出；该批保留在 `superseded/root_frame_v1_outputs`。本报告只来自独立端点与目标帧 facing 修正后的最终重跑。',
    '',
    '## 可辨识度与实际蒙皮检查',
    '',
]
for case in ('jump', 'bow'):
    tag = best[case]['tag']
    result = metrics['results'][tag]
    rec = result['recognizability']
    lines.append(f"### {case}：展示种子 {best[case]['seed']}")
    lines.append('')
    if case == 'jump':
        lines.append(f"根高度范围 {f(rec['root_height_range'])}；骨架四脚同时高于端点均值的帧数 {rec['all_four_joint_airborne_frames']}，最长连续 {rec['all_four_joint_longest_airborne_frames']} 帧。端点几乎相同的动作歧义不能由端点误差消除。")
        other = metrics['results']['jump_aligned_43']['recognizability']
        lines.append(f"未按内部误差选中的 seed 43 根高度范围为 {f(other['root_height_range'])}、最长四脚腾空代理为 {other['all_four_joint_longest_airborne_frames']} 帧，腾空更明显但离旧参考更远；两种子不可互相替代结论。")
    else:
        lines.append(f"端点差异主要在前腿：FrontFoot.L 位置差约 0.2692（向前约 0.2584、向下约 0.0743）。这不是明显转头：头-根相对净位移仅 {f(rec['head_root_net_displacement_l2'])}，相对首帧最大偏移 {f(rec['head_root_max_excursion_from_start'])}，垂直净变化 {f(rec['head_root_net_vertical_change'])}，颈局部净旋转 {f(rec['neck_local_net_rotation_deg'])}°。")
        other = metrics['results']['bow_aligned_43']['recognizability']
        lines.append(f"另一 seed 43 的头-根最大内部偏移为 {f(other['head_root_max_excursion_from_start'])}（本展示 seed 42 为 {f(rec['head_root_max_excursion_from_start'])}），内部动作更明显；选择 42 仅因其相对旧参考误差略低。")
    lines.append('')
    lines.append('| 蒙皮片段 | 最大穿地 | 最大邻帧顶点位移 | 最差帧 p99 边长比 | 四脚蒙皮腾空区间 |')
    lines.append('|---|---:|---:|---:|---|')
    for variant_tag in (f'{case}_reference', f'{case}_linear', tag):
        row = skin[variant_tag]
        lines.append(f"| {variant_tag} | {f(row['max_ground_penetration'])} | {f(row['max_adjacent_vertex_displacement'])} | {f(row['worst_frame_p99_edge_stretch'])} | {row['all_four_skin_airborne_intervals']} |")
    lines.append('')
    if case == 'jump':
        lines.append('直接查看五组三栏关键帧可见：UniMate 中段主要是蹲伏和短暂抬腿，未复现参考第 20–38 帧的持续腾空；末帧回位正确。')
    else:
        lines.append('直接查看五组三栏关键帧可见：UniMate 中段出现蹲伏和前腿交叉，末帧回位正确；这不是清晰转头动作。')
    lines.append('')
    lines.append(f"按上述规则所选 UniMate GLB：[Sheep-{tag}-rep_0-0.glb](exports/glb/{tag}/Sheep-{tag}-rep_0-0.glb)")
    lines.append('')
    lines.append(f"三栏 MP4：[{case}_reference_linear_unimate.mp4](media/{case}_reference_linear_unimate.mp4)；关键帧：[JPG](media/{case}_reference_linear_unimate_keyframes.jpg)")
    lines.append('')
lines += [
    '视频三列固定为参考 / 线性 / UniMate aligned。它们来自 GLB 重新导入后的 Blender 求值蒙皮顶点，共用正交相机、比例、地面和画幅；不是骨架点图，也不是直接渲染 NPY。穿地只记录，不作一票否决。',
    '',
    '最佳种子选择规则是两种子中内部平均关节位置误差较小者，且端点和观察审计必须通过；规则与候选值见 `exports/best_cases.json`。该规则不代表参考唯一。',
    '',
    '## 文件与复核',
    '',
    '- `metrics.json`：全部端点、内部、连续性、可辨识数值及安全审计。',
    '- `exports/skin_metrics.json`：8 个 GLB 的实际求值蒙皮检查；`exports/geometry/` 保存对应顶点。',
    '- `media/manifest.json`：三栏源 GLB、几何、相机和媒体 SHA256。',
    '- `verification.json`：最终 PASS、文件清单和 SHA256；两段 MP4 已完整解码。',
    '- `outputs/`：raw/aligned/反事实/text 的原始 NPY、manifest、性能与观察审计；`logs/` 保存实际运行日志。',
    '',
    '限制：只测试一个修复后的绵羊骨架、60 帧和两个种子；参考是既有生成/处理结果而非实测真值。jump 的端点本身高度歧义，不能把与旧中段的接近程度解释为唯一正确跳跃。没有完成 bow 的无端点文本对照，本轮只实际完成 jump 文本对照。',
]
(RUN / 'REPORT_zh.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('REPORT_WRITTEN', RUN / 'REPORT_zh.md')
