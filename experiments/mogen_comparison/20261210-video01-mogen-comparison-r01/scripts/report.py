from pathlib import Path
import json,numpy as np,csv
R=Path(__file__).resolve().parents[1]
def j(p):return json.loads((R/p).read_text(encoding='utf-8-sig'))
rows=j('comparison/metrics.json'); m={x['name']:x for x in rows}
a=[x for x in rows if x['route']=='A']
b=[m[n] for n in ('dense_42','dense_43','sparse_42','sparse_43','fixed_ik','linear_fixed_ik')]
assert len(a)==10
winner=a[0]; mid0=a[4];mid1=a[5]
def split(row,key):return row['proxy_split'][key]['wrist_proxy_rms_BU']
W=lambda x:split(x,'OBSERVED')
F=lambda x:split(x,'CLEAN_FILL_TOUCHED')
A=lambda x:x['source_2d_upper_projected_angle_mae_deg']
J=lambda x:x['common_joint_jerk_p95_BU_s3']
step=lambda x:x['wrist_max_step_BU']
angle=lambda x:x['upper_elev_peak_deg']+90
f=lambda x:f'{x:.3f}'
rg=lambda a,k:f'{min(k(x) for x in a):.3f} / {np.median([k(x) for x in a]):.3f} / {max(k(x) for x in a):.3f}'
line=lambda n,x:f"| {n} | {f(W(x))} | {f(F(x))} | {angle(x):.1f}° / S{x['upper_peak_S']} | {A(x):.1f}° | {f(step(x))} | {f(J(x))} |"
srows='\n'.join(line(n,x) for n,x in [('DancingBox rank 1 (W0/8 + W1/3)',winner),('DancingBox rank 5',mid0),('DancingBox rank 6',mid1),*[(x['name'],x) for x in b]])
data=j('box2unimate_a/ric_fk_diagnostics.json')
valid=winner['proxy_split']
nv=[valid[k]['n'] for k in ['OBSERVED','RESAMPLED_BETWEEN_OBSERVED','CLEAN_FILL_TOUCHED']]
sb='\n'.join(f"- {x['name']}：根节点峰值漂移 {x['root_peak_drift_BU']:.3f} BU，右腕相对根节点最大位移 {x['body']['right_arm']['peak_excursion_relative_to_root_BU']:.3f} BU，髋至上胸最大倾斜 {x['body']['torso_tilt']['peak_tilt_deg']:.1f}°，腕部最大接缝步长 {max(k['wrist_step_BU'] for k in x['windows']):.3f} BU（{'249/294 窗口过渡边界' if x['route']=='A' else '7 个实测硬接缝'}）。" for x in [winner,mid1,*b[:4]])
report=f"""# video_01 双 MoGen 对照验收

## 结论

**执行 PASS；统一初始姿态未达标，生成质量不通过。** 原始 DancingBox 和 52 关节 UniMate 均实际完成采样、X-Bot 交付与 Blender 回读。DancingBox 在选中候选上有清楚的抬落动作，代价是错误的右臂与躯干、腿部运动，且完整候选分布不稳定。两组 UniMate Dense 并未优于当轮 Linear IK：条件张量中的腕部位置保住了，旋转解码后固定骨长 FK 的腕部不服从位置条件；窗间存在大跳变。**当前不建议任一未经修正的生成路线直接做主干。** 可审计的腕代理 + 固定骨长 IK 作为工程基线，再在固定约束下加入生成先验。

## 数据与公平性

- 唯一正式条件为完整 MoCap r01 的 Clean BBox、validity 和已审查 52 关节输入；Raw、Clean 与标记分开归档。两份权重哈希均吻合。无 Pi3、SAM2 或 CoTracker3 重算，无模型权重修改，无完整的外部真值。
- 371 姿态，30 FPS；最后采样点 12.333333 秒，媒体时长 12.366667 秒。DancingBox 20 Hz 网格含 248 点，最后一点超出最后源样本 16.67ms，仅该条件端点沿用 S370。全序列一次归一化后切 W1/W2，两窗相同坐标；根和局部四元数分别拼接。10×10 配对评分后做一对一分配，保留全部候选和 10 组配对；rank 5、6 都是偶数样本的中间顺位。
- UniMate 使用同一文本、实际 52 个命名关节与拓扑、网格/图谱条件和 Mixamo 预处理；对齐到官方 BFS 顺序及模型尺度，EMA 和官方 sampler 真实运行。8 窗口分别保留所有原始张量与 mask，按对照方案舍弃后一窗口重叠 15 帧，不做事后修复。固定 FK 攻关与标准化工程导出分开；最后一姿态的关节旋转、高度保持，根位移按最后速度积分。
- 所有最终输出恢复到原 X-Bot 休止骨长，左前臂约 0.283288 BU。两条方法的 S0 **并没有达到同起始姿势**（未把姿态强改得一致）；根起点也有小幅世界坐标差异。分别保留原始世界起点和尺度，腕代理误差只做一次 S0 髋平移与固定轻微尺度对齐，没有逐帧配准、时间寻优或掩盖漂移。预览的固定居中平移单列。A 有 22/22 显式射到 X-Bot 对应控制骨，另外 30 个正蒙皮骨保留休止局部姿态，随父骨运动；保守共同比较 18 个主要关节。
- 腕指标是整体左臂框衍生的**腕部代理误差，不是 MPJPE**。最终时轴分别有 {nv[0]} 个源观测、{nv[1]} 个观测间重采样、{nv[2]} 个触及 Clean 补值的左臂帧。Dense 以 reviewed 资格表为准，具体约束帧与采样记录单独导出；既有补值不得冒充真值。A 的 BBox 支配与 B 的关节控制机制不同，公平性指源、时钟、骨架、评价一致，不是等价约束或等随机样本量。

## 定量

上臂抬角从垂下计（90° 为水平）；2D 是同一近正面投影下，与独立可见源图连接方向的差值，不是相机标定后的重投影或精度真值。源视频 16 个抽样逐帧复核，标注独立于生成；遮挡或关节边界不清不填值。接缝、轴向角速度/角加速度/jerk、脚部低高度水平漂移代理、膝腿及肩姿态详见 [metrics.json](comparison/metrics.json)。下表 Kinematics 不含手指。

| 输出 | 观测帧腕代理 RMS (BU) | 补值区间代理 RMS (BU) | 3D 上臂峰值 / 帧 | 2D 上臂方向 MAE | 单帧最大腕步长 (BU) | 共同关节位置 jerk P95 (BU/s³) |
|---|---:|---:|---:|---:|---:|---:|
{srows}

DancingBox 10 组分布（最小 / 中位 / 最大）：观测腕代理 RMS **{rg(a,W)} BU**；上臂峰值源帧 **{rg(a,lambda x:x['upper_peak_S'])}**；可见点投影上臂方向 MAE **{rg(a,A)}°**。不能只拿 rank 1 对一个随机 UniMate 结果。rank 1 是接缝及参考曲线启发式最优，**不是**按独立 2D 或腕误差选出的最佳。

{sb}

**Dense 控制失败定位。** 约束用的是归一化 RIC 腕位置三通道；最后导出则用 6D 旋转和固定偏移做 FK，不读取这三个位置通道；观察到保持张量误差 0、但旋转导出的腕与 proxy 严重分离。Dense-42/43 的独立 root-relative RIC 约 0.00049 BU，而 root-relative FK RMS 分别约 0.726/0.756 BU；还有根平面速度引入约 0.146/0.141 BU 的根轨迹 RMS。根高和 facing 通道受控，不等于从子关节旋转槽恢复的实际 pelvis 姿态受控。证据见 [ric_fk_diagnostics.json](box2unimate_a/ric_fk_diagnostics.json)，不是 Blender 回读误差造成的。

## 逐项验收

1. **DancingBox 抬起与下降：** rank 1 能生成这个动作，左腕约在 S{winner['wrist_peak_S']} 峰值、末端下降；首尾腕相对躯干仍相差 {winner['wrist_final_relative_error_BU']:.3f} BU，不能称完全复原。其他候选的峰值可落在末帧，说明提示词成功不等于节奏成功。
2. **多余身体运动：** rank 1 在 S095 抬左臂同时明显抬右臂，S225/S285 右臂仍打开；从两腿站距、脚移及躯干倾斜看，不是木偶同一固定支撑动作。没有将足部低位漂移代理当作接触真值。
3. **Dense 对 Linear：** 否。两个 Dense 的观测腕代理 RMS {W(m['dense_42']):.3f}/{W(m['dense_43']):.3f}，当轮 Linear {W(m['linear_fixed_ik']):.3f} BU。固定 IK 的代理 RMS 约 4.2e-7 BU，几乎归零是因为它优化同一目标，不表示准确恢复真实腕。
4. **Sparse：** 两组仍出现硬切切窗的可见腕突变（最大步长 {step(m['sparse_42']):.3f}/{step(m['sparse_43']):.3f} BU），不是简单线性补间误差。同步截帧中，seed42 的 Dense 和 Sparse 在 S149→S150 从双臂近垂下同时跳到展开；S285 前后则明显举起了画面左侧的角色右臂。检查七个边界并区分窗口内波动。不能靠仅平滑掩盖位置/旋转不一致。
5. **52 关节：** 是。官方模型接收带 52 个真实关节的条件对象；按关节名、父索引和同义语义核验，Blender 原生尺寸重导 GLB/FBX。并不意味着 52 关节全部被输入明确约束。
6. **实拍节奏与幅度：** 实拍 S0 与 S370 左臂下垂，S90/S105 有首次明显抬升，S135 左上臂回到近水平而腕继续上举，S285 再举，S294 腕肘受遮挡，S334 腕肘重新可见。A rank 1 更像初次抬起和末端下降，但没保住后半段肘腕节奏；Linear 的腕代理随源而变，却从近水平开始（零时刻腕代理绑定到 X-Bot 近水平的初始链），也不能判为最接近实拍。独立二维检查支持这些局部判断，**不足以给整段实体动作评出一个胜者**。
7. **连续性与合理性：** DancingBox 配对的四元数混合在本轮总体更平顺，仍有右臂、腿和躯干误动；Linear 的控制更稳定且保固定骨长，但位置 jerk P95 约 704 BU/s³，并非全身最平顺，代理和初始姿态偏置也仍在；UniMate 窗口突变显著。非校准前视网格不能证明全身无自穿透或脚接触正确，这两项未判 PASS。
8. **后续主干：** 先保留 Linear/固定 IK 作控制主干。下一轮先以初始真实下垂和少量可见的独立肩肘腕锚验证代理映射，再做「生成旋转 + 可达腕条件的固定骨长约束」消融。A 原始 MoGen 继续作文本动作语义基线；UniMate 仅在 FK 和接缝质量通过前后对照后再提主干候选。

## 证据入口

- [输入清单](inputs/source_manifest.json)、[源帧映射](inputs/frame_mapping.csv)、[动作曲线](comparison/contact_sheet/elevation_timeline.png)、[可见标注](comparison/keyframes/source_labels.csv)、[候选分布](comparison/candidate_ranking.csv)。
- [接缝与指标](comparison/metrics.json)、[Blender 回读](audit/animation_readback.json)、[候选资产清单](dancingbox/paired_assets_verification.csv)、[命令](COMMANDS.md)、[SHA256 清单](manifest.json)。
- `comparison/videos/{{DancingBox,dense_42,sparse_42,linear_fixed_ik,overview}}.mp4`，显示代表 seed42 不替代 seed43 统计；原视频没有音频处理参与比较。没有训练、覆盖历史、推送或继续下一轮。
"""
(R/'REPORT_zh.md').write_text(report,encoding='utf-8')





