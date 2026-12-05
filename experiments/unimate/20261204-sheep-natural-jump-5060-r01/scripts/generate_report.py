import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[2]
skin = json.loads((RUN / 'exports/skin_metrics.json').read_text())
internal = json.loads((RUN / 'metrics_internal.json').read_text())
provenance = json.loads((RUN / 'reference_provenance.json').read_text())
review = json.loads((RUN / 'visual_review.json').read_text())
best = json.loads((RUN / 'exports/best_case.json').read_text())
media = json.loads((RUN / 'media/manifest.json').read_text())
runtime = json.loads((RUN / 'logs/runtime.json').read_text())
ORDER = ['reference', 'a_42', 'a_43', 'b_42', 'b_43', 'c_slerp', 'c_smooth', 'd_42', 'd_43', 'd_slerp', 'd_smooth']
NAMES = {
    'reference': '参考 finish42', 'a_42': 'A seed42', 'a_43': 'A seed43',
    'b_42': 'B seed42', 'b_43': 'B seed43', 'c_slerp': 'C linear', 'c_smooth': 'C smooth（额外）',
    'd_42': 'D 模型 seed42', 'd_43': 'D 模型 seed43',
    'd_slerp': 'D 确定性 linear', 'd_smooth': 'D 确定性 smooth（额外）',
}
VERDICTS = {
    'accepted_synthetic_reference': '合成参考，非真值', 'fail': '不通过', 'fail_long_hover': '不通过：长滞空',
    'acceptable_but_kinked': '可辨识，顶点速度折点', 'pass_sparse_deterministic_baseline': '通过稀疏确定性基线验收',
}


def f(value):
    return f'{value:.6f}'


def intervals(value):
    return '、'.join(f'{a}–{b}' for a, b in value) if value else '无'


lines = []
add = lines.append
add('# UniMate Farm Animal Pack 绵羊自然跳跃稀疏关键帧验证')
add('')
add('## 结论')
add('')
add('**多一张腾空帧有帮助，但远远不够。** B 在 seed42 中把根峰准确带到第 28 帧，却没有生成自然起跳/触地过渡；seed43 仍发生末段高起后突降。A/B/D 的所有 UniMate 样本均未通过数值与视觉的自然跳跃验收，不能把钉住顶点或末帧回位算作成功。')
add('')
add('本轮最自然的是 **D 五稀疏姿态的确定性分段关节 SLERP + smoothstep 根平移**：四蹄主腾空为第 **20–37 帧**，根峰为第 **28 帧**，没有末段回弹或明显蒙皮破坏。它使用了额外起跳/触地锚点和平滑处理，**不是三帧 B 的原始采样结果，也不是 UniMate 生成能力通过的证明**。三帧 C 虽连续，却有 44–49 帧的长滞空，视觉上更像漂浮。')
add('')
add(f'- 最佳 GLB：`{best["project_relative_glb"]}`')
add(f'- 最佳对照：`experiments/unimate/20261204-sheep-natural-jump-5060-r01/media/best_reference.mp4`；非锚点过渡帧也列入同名 `_keyframes.jpg`。')
add('- 技术链路与动作质量分开：9 次成功模型运行（6 个主样本 + 3 个反事实）、11 个 GLB 重导入和 6 段全帧 MP4 完成；这不意味着任何 UniMate 样本自然度通过。')
add('')
add('## 输入来源与实验分组')
add('')
add(f'- 唯一动态来源：用户认可的修复版 Sheep finish 42，`{provenance["reference_source_path"]}`，SHA256 `{provenance["reference_source_sha256"]}`。它是**有外部根轨迹和姿态处理的合成参考，不是实测真值**。')
add(f'- 唯一静态资产：修脚链 SheepChain；cond SHA256 `{provenance["static_cond_sha256"]}`，GLB SHA256 `{provenance["static_glb_sha256"]}`。没有把原坏骨架 UniMate 产物或旧 graze 用作输入、参考或关键帧。')
add(f'- 既有权重 `checkpoint_step_150000.pt`，SHA256 `{runtime["checkpoint_sha256"]}`；60 帧、30 fps、prompt `A sheep jumps up.`、CFG 3.0、50 步固定 Euler、seed 42/43。')
add('- **A**：`[0,59]` 两帧。**B**：`[0,28,59]` 三帧；第 28 帧是参考实际根峰，根 Y（Blender Z）为 0.3969352543，端点高约 0.0028327459。')
add('- **C**：与 B 同三帧的确定性分段关节 SLERP + 根平移；`c_slerp` 为段内线性，`c_smooth` 为另列的 smoothstep 平滑。')
add('- **D 模型**：B 不够后独立增加第 19、39 帧起跳/触地姿态，观察帧 `[0,19,28,39,59]`。**D 确定性**：同五帧的 SLERP + 根平移，线性/smoothstep 分开列。')
add('')
add('A/B 使用相同采样器和两端点根 XZ 净位移投影，目标水平净位移相同（UniMate Z 前移约 0.1）。没有额外地面或全程根轨迹条件，也没有事后把端点硬贴到输出。投影发生在每一步 ODE replacement 内；观察槽由独立稀疏特征重建，非观察槽全零，所有观察帧物理速度置零。')
add('')
add('表示限制必须明确：RIFKE 的根 XZ 不直接存于位置通道，而由速度积分恢复。本组统一采用观察速度置零，因此 B/D 精确保住观察帧的局部关节姿态、根高度和 facing；**中间观察帧的全局根 XZ 没有被单独钉住**，只与 A 一样受端点总水平净位移约束。不能声称第 28 帧完整全局根位置都精确匹配。')
add('')
add('## 预登记判据与实际蒙皮方法')
add('')
add('判据在采样前写于 `PREREGISTERED_CRITERIA.md`，没有设最低成功率。四蹄区域为权重大于 0.5 的蒙皮顶点，腾空阈值为 0.05H=0.05624844665；主腾空须在第 0 帧后开始、末帧前结束且至少 6 帧。根峰须在 5–54 帧且比端点均值高至少 0.05H；末 3 帧须落地且主腾空后不得再次四蹄腾空。数值可辨识不等于视觉自然。')
add('')
add('每个新导出 GLB 都在 Blender 4.0.2 空场景重新导入，逐帧读取 ARMATURE 修改器求值后的 1258 个顶点和根骨。坐标为 Blender 世界 Z 向上、地面 z=0。`per_frame_skin.csv` 有 660 行（11 片段 × 60 帧），包含根 XYZ、四蹄最低/平均顶点高、逐帧腾空、根/顶点邻帧步进和边长比。')
add('')
add('## 根峰与腾空区间')
add('')
add('“全部腾空区间”保留孤立帧，防止把第 28 帧钉住藏进全段 range。')
add('')
add('| 片段 | 根峰 Z @ 帧 | 相对端点增高 | 主有效腾空 | 全部四蹄腾空区间 | 数值可辨识 |')
add('|---|---:|---:|---:|---|---|')
for tag in ORDER:
    v = skin[tag]
    add(f'| {NAMES[tag]} | {f(v["root_peak_z_blender"])} @ {v["root_peak_frame"]} | {f(v["root_peak_above_endpoint_mean"])} | {intervals([v["main_valid_airborne_interval"]] if v["main_valid_airborne_interval"] else [])} | {intervals(v["all_four_skin_airborne_intervals"])} | {"是" if v["criteria"]["numeric_identifiable_jump"] else "否"} |')
add('')
add('配对解读：')
add('')
add('- **seed42**：A 只有第 5–7 帧短抬脚，根峰仅 0.015638；B 把第 28 帧根峰升至 0.396935，但主腾空仅第 5–9 帧，第 28 帧成为另一个孤立腾空帧。说明一个顶点姿态提供了明确高度信息，却没有提供可持续的起落结构。')
add('- **seed43**：A/B 都在第 50–58 帧持续升高，随后到第 59 帧突然回端点；B 的全段根峰 0.938448 甚至发生在第 58 帧，而不是所给的第 28 帧顶点。多一张顶点没有解决这个失败模式。')
add('- **D 模型**：seed42 仍把第 28 帧孤立化；seed43 仍在末段升高后突降。增加两帧并未使模型采样通过。')
add('- **C/D 确定性**：C linear/smooth 分别为第 5–53、8–51 帧腾空，属于过长滞空；D linear/smooth 为第 20–38、20–37 帧，起落时段更接近合成参考。')
add('')
add('## 起落连续性、末段回弹与蒙皮')
add('')
add('根/顶点位移单位均为 Blender 世界单位；“至帧”表示从上一帧到该帧。轻微穿地只记录，不单独否决。')
add('')
add('| 片段 | 最大相邻根位移 @ 至帧 | 最大相邻顶点位移 @ 至帧 | 末5帧最大根高步进 | 最大穿地 @ 帧 | 最差p99边长比 / 最大边比 | 视觉结论 |')
add('|---|---:|---:|---:|---:|---:|---|')
for tag in ORDER:
    v = skin[tag]
    verdict = VERDICTS[review['reviews'][tag]['visual_naturalness']]
    add(f'| {NAMES[tag]} | {f(v["max_adjacent_root_displacement"])} @ {v["max_adjacent_root_displacement_to_frame"]} | {f(v["max_adjacent_vertex_displacement"])} @ {v["max_adjacent_vertex_displacement_to_frame"]} | {f(v["last5_max_adjacent_root_height_change"])} | {f(v["max_ground_penetration"])} @ {v["max_ground_penetration_frame"]} | {f(v["worst_frame_p99_edge_stretch"])} / {f(v["max_edge_stretch"])} | {verdict} |')
add('')
add('- B42 的最大根步进发生在 28→29，约 0.404129，直接显示顶点后的跳变；B43 为 58→59，约 0.935864。A43/B43 末 3 帧四蹄落地检查失败。')
add('- D 模型 seed43 触发明显蒙皮变形告警（最差 p99 边长比约 1.703904）；其余片段未触发预登记变形阈值，但这不排除局部穿插。')
add(f'- 最佳 D smooth 的最大穿地为 {f(skin["d_smooth"]["max_ground_penetration"])}（第 {skin["d_smooth"]["max_ground_penetration_frame"]} 帧），约为静息身高的 0.96%，予以保留而非隐去。其末 5 帧根高为 {", ".join(f(x) for x in skin["d_smooth"]["last5_root_z"])}，没有末段再腾空。')
add('- C 的数值连续性很好却仍判不自然，说明“低突跳 + 有腾空 + 回到端点”不足以证明自然跳跃；长滞空和足部收放必须同时看。')
add('')
add('## 观察保真与无泄漏检查')
add('')
add('| 模型输出 | 观察局部旋转最大误差 ° | 观察根Y最大绝对误差 | 中间观察根XZ最大误差 | 最终根XZ投影误差 |')
add('|---|---:|---:|---:|---:|')
for tag in ('a_42', 'a_43', 'b_42', 'b_43', 'd_42', 'd_43'):
    r = internal['results'][tag]
    add(f'| {tag} | {r["observed_pose_error"]["local_rotation_max_deg"]:.3g} | {r["observed_pose_error"]["root_y_abs_max"]:.3g} | {r["observed_pose_error"]["root_xz_l2_max"]:.6f} | {r["observation_audit"]["final_root_projection_error_world_xz"]:.3g} |')
add('')
add('中间根 XZ 误差只出现在有中间观察帧的 B/D，原因如上所述：本实验选择统一零速度，而不是从已知关键帧构造速度。所有观察特征文件均从各自稀疏 NPZ 独立重建，观察速度实际绝对值约 1e-10；非观察张量严格全零。')
add('')
for group, cf in internal['counterfactual_hidden_loader_controls'].items():
    add(f'- {group.upper()} 反事实：隐藏加载器位置最大差 {cf["hidden_loader_input_max_abs_position_difference"]:.6f}，同 seed 输出最大差 {cf["max_abs_output_difference"]}，逐位一致={cf["bitwise_identical_output"]}。')
add('')
add('因此完整 finish 42 的隐藏中段、地面对齐、中间根轨迹和速度没有通过加载器进入采样。完整参考只用于事先抽取声明的稀疏姿态，以及后续误差/镜头对照。')
add('')
add('## 最佳产物与媒体')
add('')
add('| 产物 | 项目相对路径 | SHA256 |')
add('|---|---|---|')
add(f'| 最佳 GLB（D smooth，非模型样本） | `{best["project_relative_glb"]}` | `{best["glb_sha256"]}` |')
add(f'| 最佳三栏 MP4 | `experiments/unimate/20261204-sheep-natural-jump-5060-r01/media/best_reference.mp4` | `{best["mp4_sha256"]}` |')
add(f'| 最佳过渡关键帧 | `experiments/unimate/20261204-sheep-natural-jump-5060-r01/media/best_reference_keyframes.jpg` | `{best["keyframes_sha256"]}` |')
for name, record in media['outputs'].items():
    if name == 'best_reference.mp4' or not name.endswith('.mp4'):
        continue
    add(f'| 对照 {name} | `experiments/unimate/20261204-sheep-natural-jump-5060-r01/media/{name}` | `{record["sha256"]}` |')
add('')
add('所有视频直接渲染 Blender 重导入后的求值蒙皮顶点，同一视频内共享正交相机、比例和地面，不是骨架点图或直接渲染 NPY。`best_reference` 的三栏为合成参考 / D linear / D smooth，额外关键帧包含 10、14、20、24、33、38、43、48、54 等非锚点。')
add('')
add('## 原始结果、复现与限制')
add('')
add('- `outputs/`：A/B/D 每种 seed 的原始 NPY、manifest、性能、观察张量和审计；反事实也保留。首次过严自检失败保留于 `logs/failures/`，没有伪装成模型质量结果。')
add('- `exports/skin_metrics.json`、`per_frame_skin.csv`：最终 Blender 重导入指标；`metrics_internal.json`、`per_frame_internal.csv`：内部观察/反事实与参考差异。')
add('- `exports/jobs.json`、`exports/manifests/` 和 `exports/glb/`：全部 11 个导出；`media/manifest.json`：源 GLB、几何、相机和媒体哈希。')
add('- `COMMANDS.md`：实际复现命令；`verification.json`：技术链路与完整文件 SHA256 清单。参考误差只作描述，不用于淘汰失败 seed。')
add('')
add(f'运行环境为本机 WSL Ubuntu-22.04 / {runtime["device"]} / Python {runtime["python"]} / PyTorch {runtime["torch"]} / Blender {runtime["blender"]}。没有训练、购买、安装下载、远端 GPU、凭据读取或项目上传。')
add('')
add('限制：仅一个修复绵羊骨架、两个 seed 和 60 帧；参考是合成处理结果。D smooth 是有额外阶段姿态和平滑的确定性基线，不是物理模拟，不能推断 UniMate 在其他骨架/动作上的自然度。穿地检查是顶点对平面，边长比只是蒙皮变形代理，不含接触力、自碰撞或完整动力学。')

(RUN / 'REPORT_zh.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('REPORT_WRITTEN', RUN / 'REPORT_zh.md')
