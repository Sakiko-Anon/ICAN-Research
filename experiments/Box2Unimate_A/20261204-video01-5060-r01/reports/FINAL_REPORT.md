# Box2Unimate_A r01 最终报告

## 1 实验目标

以同一次 video_01 运行检验从 DancingBox 框几何到 UniMate 长序列补全及动画交付的技术链路。评价范围涵盖源帧映射、约束保持、运动残差及导出回读。

## 2 数据来源

video_01 固定相机拍摄木模左臂抬起与放下。原视频与旋转校正后的 H.264 都有 371 帧，30 fps。MoCap 提供 186 帧躯干及左臂 BBox。原始文件、映射与校验值见 source_manifest.json、RUN_MANIFEST.json 和 SHA256SUMS.txt。

## 3 实际运行环境

WSL Ubuntu 22.04 与 UniMate conda。M4 使用 RTX 5060 Laptop GPU、PyTorch 2.8.0+cu128 和本地官方 checkpoint_step_150000.pt。M7/M8 使用 CPU，时间为北京时间 UTC+8。M6 使用 conda bpy 与已安装的 FFmpeg。全程沿用本地模型与缓存。

## 4 完整技术路线

M0 对齐视频、MoCap 与框映射，M1 提取 Raw/Clean 几何并重采样，M2 拟合尺度与二骨 IK，M3 生成官方规范化特征；Smoke 独立检验条件采样；M4 做 Dense、Sparse、Linear，M5 重叠拼接并恢复位置和旋转，M6 固定骨长导出，M7 对比，M8 校验和记录。

## 5 BBox 数据质量

原始 186 样本和 30 fps Raw/Clean 均保存。M1 记录左臂 MoCap 147 最大异常步长 1.126738，MoCap 167 附近约 0.48，结合可见性及跟踪点质心分歧诊断。Clean 替换为估计，原始采样及插值有独立标记。见 M1_REPORT.md 和 clean_flags.json。

## 6 IK 重建结果

腕目标是 Clean 左臂框中心代理，肘为二骨 IK 推断；尺度估计 0.496558。82/371 帧略超可达域，最大可达误差约 0.0514。对预裁剪目标的实测腕最大距离 0.051500；最大骨长误差 1.59e-8，低于 1e-6 求解容差。腿与右臂为 T-pose 先验。

## 7 UniMate Feature 适配

371 个姿势生成 370×22×12 特征，使用 objaverse 统计。M3 官方 RIC/FK 分量误差约 2.78e-17 和 2.15e-8，阈值 1e-4。首次手工 FK 失败，修正 tpos offsets 后通过。见 M3_REPORT.md、logs/m3_status.json。

## 8 In-Betweening 实际运行结果

Dense、Sparse 各 42/43 两个种子，每组合 8 窗口，共 32 次官方生成。60 帧窗口、15 帧重叠、步长 45，CFG 3.0，Euler 50 步。全部生成保留通道归一化最大误差为 0。Linear 的 37 个裁剪窗口槽含重叠，为求解残差。

## 9 长序列拼接

五条序列均覆盖全部 370 特征帧并保留 371 个姿势。Linear 最大重叠旋转步长 29.79°、接点旋转步长 12.64°、加权位置接点步长 0.05471。归一化保留误差为零。对 M5 编码 IK 腕目标，加权误差最高 8.94e-12，官方固定骨长 FK 误差最高 0.57240（Sparse 43），加权轨道骨长偏差最高 0.24615。GLB、FBX 采用固定骨长 FK。

## 10 量化评估

metrics.csv 和 M7_REPORT.md 按序列、种子、轨道、关节和来源记录。观测量是躯干及左臂框几何；腕、肘 IK、尺度和裁剪属于估计，UniMate 在未指定通道上生成补全。固定骨长 FK 相对 371 帧的预裁剪腕代理，Linear 最大误差 0.23417，UniMate 0.28124–0.60216。骨长误差方面，加权 Linear 为 0.06401、UniMate 为 0.13266–0.24614。加权 Dense 腕最大误差 0.05150，低于 Linear 0.12209；加权 Sparse 0.15158–0.30137，高于 Linear。该全帧代理统计与 M5 编码约束统计使用不同目标。解剖限位缺少参考，记 N/A。比较未预设胜者。

## 11 可视化对照

outputs/animated/Box2Unimate_A_comparison.mp4 同步原视频、BBox/IK、Linear 及 Dense 42 FK，371 帧。4 个 GLB、2 个 FBX 均有 M6 Blender 回读 JSON，覆盖 371 帧、22 关节并验证动画播放。M8 重验文件结构及视频解码。

## 12 失败案例

初次 M3 FK max 1.195，修正 tpos-offset；workspace-write 下首次 Smoke BLOCKED；首次 M5 runner exit=1，修正官方 condition 的 rig key。归档及剩余误差见 FAILURES.md。

## 13 资源消耗

M4 总计 354.25 秒，含初始化和基线。历史 CUDA 峰值 PyTorch allocated 454288896 B、reserved 538968064 B。每种子窗口采样时间合计及峰值见 metrics.csv；M7/M8 为 CPU 审计。

## 14 结论

M7 八项门槛通过，M8 本地校验结果见 logs/m8_status.json。加权与 FK 的目标保持和骨长约束存在取舍，原始观测不足以给生成关节作绝对准确度排名。整体实验等待评审验收。

## 15 下一轮改进方向

采集独立的腕肘参考及关节限位，对可见性下降和 Kabsch 搬运导致的臂框中心跳变分层评估。在固定骨长的恢复过程中同时优化腕目标及接缝，并保留与 Linear 的同条件对照。
