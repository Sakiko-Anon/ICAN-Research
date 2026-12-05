# M7 量化评估

阶段状态 **PASS**。CPU 离线读取 r01 文件。

|序列|位置轨道|全帧腕代理最大误差|最大骨长偏差|约束帧腕代理最大误差|
|---|---|---:|---:|---:|
|ik_only|IK canonical FK|0.051499737|1.585655e-08|N/A|
|linear_baseline|official FK|0.2341665|1.3877788e-16|0.0807831050838028|
|linear_baseline|weighted|0.12208588|0.064008369|0.049806506662377195|
|dense_seed_42|official FK|0.28124335|2.220446e-16|0.2812433494449927|
|dense_seed_42|weighted|0.051499727|0.13265641|0.05149972748849536|
|dense_seed_43|official FK|0.57578|1.9428903e-16|0.575780001858501|
|dense_seed_43|weighted|0.051499727|0.19071502|0.05149972748849536|
|sparse_seed_42|official FK|0.28919762|2.220446e-16|0.28598147578117367|
|sparse_seed_42|weighted|0.15158322|0.13795547|0.049806506662377195|
|sparse_seed_43|official FK|0.60216338|1.9428903e-16|0.5969725810290337|
|sparse_seed_43|weighted|0.30137312|0.24614494|0.049806506662377195|

M5 编码 IK 目标的最大腕误差为 FK 约 0.57240（Sparse 43）及加权约 8.94e-12。Weighted 最大骨长偏差 0.24615。Linear 重叠旋转步长最高 29.79°，接点旋转步长最高 12.64°，接点加权位置步长最高 0.05471。M4 与 M5 归一化保留通道误差为零。

M2 尺度估计 0.496558，82/371 帧触及可达域裁剪，最大可达误差约 0.0514。Linear 有 37 个裁剪窗口槽（含重叠）。

Linear 在固定骨长 FK 的全帧最大腕代理误差和加权骨长误差上优于四条 UniMate 序列。Dense 两个种子在加权轨道全帧最大腕代理误差上低于 Linear，Sparse 两个种子则高于 Linear。

腕参考为 M2 Clean 臂框中心估计，经 M3 刚体对齐。全帧比较含全部 371 个姿势。约束子集的密度因条件而异。M6 使用官方固定骨长 FK。原始约束解码残差及接缝旋转记录见 intermediate/m5/validation.json 与各序列接缝 CSV。

原始观测为躯干及左臂 BBox 几何。CSV 单列 Raw/Clean 偏差与躯干 XZ 锚点偏差。肘为 IK 推断或模型补全，M2 腿及右臂为 T-pose 先验。逐关节的骨方向、二阶及三阶位置差分按轨道报告。解剖限位缺少参考，记为 N/A。接缝统计按逐关节一阶位移及区间分类。

同轨道比较可见 Linear 与 UniMate 的代理误差及骨长偏差随轨道和种子变化。评价未预设胜者。

## 验收条款

- 1 frame mapping **PASS**
- 2 anomalies and Raw/Clean **PASS**
- 3 IK tolerance and separate target error **PASS**
- 4 official 12D round trip **PASS**
- 5 normalized keep **PASS**
- 6 feature coverage **PASS**
- 7 reimport and playback **PASS**
- 8 same-condition comparison **PASS**
