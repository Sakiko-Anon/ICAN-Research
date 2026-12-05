# 20261204-sheep-natural-jump-5060-r01 中间产物索引

- `references/`：2 帧、3 帧、5 帧独立稀疏特征输入（非观察槽全零，观察帧速度置零）
- `controls/`：3 帧（`c_slerp`、`c_smooth`）与 5 帧（`d_slerp`、`d_smooth`）确定性分段关节 SLERP + 根平移基线
- `outputs/`：A/B/D × seed 42/43 共 6 个主模型样本与 3 个反事实的原始 NPY 与观察张量审计
- `logs/failures/`：保留首次过严观察断言自检记录 `a_42_observation_assert_v1`
