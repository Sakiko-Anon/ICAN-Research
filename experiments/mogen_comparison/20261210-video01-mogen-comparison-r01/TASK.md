# video_01 双 MoGen 路线公平对照实验
Run ID: 20261210-video01-mogen-comparison-r01

唯一正式条件：20261210-video01-mocap-full-r01 的 Clean、validity、reviewed loader 和 native delivery。Raw 与 Clean 分开归档；不运行 Pi3/SAM2/CoTracker3，不使用旧 BBox、旧 fixture 或 r03 分段结果；不训练和修改权重。

- A：原始 DancingBox MoGen，prompt "a person raises their left arm and then lowers it"，seed 10，repetition 1，10 个候选，torso_idx=0、height=1.3、y_offset=0.2、camera_rot_x=-10。20 Hz 248 帧，W1 [0,196)、W2 [166,248)，30 帧重叠；共享坐标/尺度/归一化，量化配对和接缝，保留每个窗口全部候选与 22 关节 BVH；基于语义进行 X-Bot 重定向。
- B：原始 UniMate 52 关节模型/EMA/图结构，先实际采样、FK 与 Blender 回读 60 特征帧；失败停止正式生成，绝不退回 22 关节。四组 Dense/Sparse × 42/43，CFG=3，Euler=50，batch=1，60/15/45，370 特征→371 姿势；根高朝向+腕位置约束，Sparse 全局每 8 帧及窗口有效端点。另做当轮全帧、稀疏线性固定骨长 IK。
- 统一 X-Bot FBX、52 有效关节、371 输出样本 30 FPS，覆盖帧时间戳 0–12.333333 秒；媒体时长 12.366667 秒。GLB/FBX 导出回读阈值 1e-3 Blender 单位。
- 评价：保真、腕代理/根及通道条件残差（观测、重采样、补值分组）、时序、骨骼、姿态、可见标记独立复核以及未知项目。与实拍二维比较不冒充 3D 真值。完整比较候选分布；动作质量与执行分开。

