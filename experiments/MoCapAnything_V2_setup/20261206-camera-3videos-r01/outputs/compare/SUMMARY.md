# MAV2 R01 与 DancingBox 三视频对照

使用正立标准化输入复跑。三段完整视频的原始 SHA-256 在两套归档中一致。MAV2 pose 与 BVH 均覆盖源视频的全部帧，DancingBox 对照视频也覆盖全部帧。DancingBox MoCap 采样率见下表，逐采样点的对应关系以原始帧索引核验。

| 视频 | MAV2 pose / BVH（30 fps） | DancingBox 对照视频 | DancingBox MoCap | DancingBox 原始记录及 bbox 复算 |
| --- | ---: | ---: | --- | --- |
| [video01](video01/compare.md) | 371 / 371 | 371 | 186 样本，15 fps | 左臂无置零，最大中心步长约 1.127 m，发生于原始帧 294（从 0 起算）。归档记录遮挡与漂移。 |
| [video02](video02/compare.md) | 411 / 411 | 411 | 206 样本，15 fps | 腿部置零 2 次，最大中心步长约 0.278 m，发生于原始帧 306，涉及置零样本。 |
| [video03](video03/compare.md) | 362 / 362 | 362 | 362 样本，30 fps | 双臂分别置零 271 和 281 次。归档记录腿部掩膜包含支架底座。 |

三段 MAV2 的 22 个有效关节均无 NaN 或 Inf。每段的 `compare.json` 保留逐帧关节速度、加速度、jerk、21 条父子关节边的骨长方差，以及左右臂和左右腿的运动幅度曲线。`overlay_data.json` 保留两侧原生坐标和原始帧映射。

[冒烟对照](smoke/compare.md)仅使用 video01 前 32 帧，对应 DancingBox 的 16 个采样点。冒烟数值单独归档。

**wild 模式无 GT。** 各方法的输出定义、坐标及采样率不同，以上数据可用于定位异常和核验时间轴，无法确认 3D 精度或动作复现优劣。

根向上 Y<0 的帧数由 attempt A 的 17、46、61 帧降为三段各 0 帧。[同口径复算](../../metrics/attemptA_vs_upright.md)
