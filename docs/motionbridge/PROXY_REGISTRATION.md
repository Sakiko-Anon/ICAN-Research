# 如何登记新代理

先确认每个部件在整个片段内的 ID 稳定，知道真实连接，另有一个可辨方向的静态标定帧。只有 BBox 或只有轮廓、没有物理连接时无法唯一配对。上游跟踪负责跨帧主轴连续性。标定后的固定符号不会自动修复逐帧翻转。

## 两份源端描述

- ProxySpec 沿用 v0.1。part_ids 是稳定 ID，connections 是无向部件对。body_anchor 对应躯干。只有部分肢体时仍需登记它们怎样连接到躯干。独立附件的首部件可列入注册文件的 attachments，此时 topology_complete 应为 false。断链、环或无法消除的分叉都应重新检查。
- 版本 2 注册 JSON 与 ProxySpec 共享 proxy_id。morphology 取 humanoid、avian 或 quadruped。origin 是身体中心，人形宜位于髋与肩之间，四足宜位于前后肢之间。length_unit 与 ProxySpec、MotionObservation 一致。未经标尺校准的 Pi3 数据保留 uncalibrated_pi3。

以下示例描述一个部件的格式，完整文件由 [快速示例](AUTOMATIC_MAPPING.md) 生成。
```json
{
  "proximal": [0.16, 0.30, 0.0],
  "distal": [0.51, 0.28, 0.0],
  "axis": [-1, 0, 0],
  "origin": "measured endpoints"
}
```

将每段写入 part_geometry，以源部件 ID 为键，躯干只作参考。也可用 center、length、joint_anchor 和 axis。中心是几何中心，joint_anchor 必须是可信近端锚点。无近远端信息的无向轴会返回 SIGN_AMBIGUOUS。若利用相邻中心估算端点，应注明 heuristic。calibration 至少含 frame、time_s、sha256 和 quality。质量取 digital、heuristic、observed 或 verified。保留来源文件校验值和量测误差。程序验证哈希格式并计算注册内容指纹，采集者负责原始证据与文件的对应关系。

## 身体轴与标定

body_frame 提供 handedness 为 right 的 up、forward 两个三维向量，以及可选的 left 检查向量和 source 说明。用三个标定点时，可先减去同一个原点，得到向上和向前两个方向，再归一。两方向单位向量点积的绝对值须小于 0.1。按 up × forward 得到解剖左侧，和登记 left 的点积须大于 0.95。身体方向不从相机画面猜测。目标必须有可信 FrameSpec。目标静止姿态和其声明的轴不一致时可指定 mapping.target_frame，该次记录为 assisted。

设 A、B 分别为源和目标的身体基列矩阵，F 是 v0.1 从源 FrameSpec 到目标 FrameSpec 的向量变换。写入各段的校正旋转是同一个矩阵 FᵀBAᵀ 对应的 wxyz 四元数。条件构建先乘近远端符号，再施加该旋转，最后乘 F，最终方向为 BAᵀ 作用于有符号的源向量。全程不逐帧拟合，不把骨段强行对齐目标 rest，不转换未知位置尺度。

## 运行策略

```yaml
mapping:
  mode: automatic
  registration: configs/motionbridge/registrations/avian.json
  morphology: avian
  use_names: false
  allow_partial: false
  fixed_body: true
policy:
  target_fps: 30
  root_policy: reference_pose
  unobserved_limb_policy: unconstrained
  assume_neutral_twist_for_lock: true
  lock_derived_positions: true
```

这里仅针对固定躯干示范。移动代理请关闭 fixed_body，设 root_policy 为 unconstrained，取消派生位置硬锁。未映射部件不生成对应，遮挡不形成方向锁。显式概率置信度默认下限 0.5，min_direction_confidence 可调整，Pi3 启发式质量值不当作概率。绝对位置依赖固定身体假设和完整的可见近端路径。twist_observable 在只有方向时始终为 false。
