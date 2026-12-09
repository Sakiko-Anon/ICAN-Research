# 中间证据

B_v03a 在 M40 校正前的原始预测位于 `../outputs/B_v03a/full/anchor_before.npz`，用于确认 M0–40 的未校正结果严格复现 B_v01。烟测保留在 `../outputs/B_v03b/smoke/`，独立复测位于 `../outputs/B_v03b/repeat/`。人工检查使用 [坐标探针](../config/identity_probes.csv) 和 [可见性依据](../config/visibility_review.csv)。Pi3 图像及点图直接读取 r01 冻结副本。