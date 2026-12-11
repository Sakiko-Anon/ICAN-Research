# video_01 分臂输入复跑 UniMate 拼接

**执行 PASS。** Dense/Sparse × Seed 42/43 均完成新的独立窗采样、余弦/SLERP 及 FK 条件滑窗，共 12 条动画。全部为 371 姿态、30 FPS、52 关节，GLB/FBX 最大回读误差 3.61e-06 BU。四条同步视频均完整解码。

在同一批 115 个有双段观测支撑的姿态上，对同一分臂腕代理评分，分臂输入令 12/12 路世界腕 RMS 下降。新结果的 RMS 为 0.589–0.685 BU。低值为 dense_43 / conditioned_sliding。余弦/SLERP 连续性通过 2/4，FK 条件滑窗通过 0/4。

## 输入与设计

B1 分段框的上臂、前臂分别有 100/186、73/186 个 15 Hz 样本通过门控，两段同时通过为 61/186。按 S=2M 保留原时轴，额外 54 个奇数姿态有双端支撑。Dense 对 115 行锁定腕 RIC，Sparse 用原每八行及逐窗首尾锚的取法锁 22 行。两者最后一个可用腕条件均在 S230。早前整臂版本的 Dense 腕条件覆盖 262 行。

用上臂中心至前臂中心的方向消除两个框主轴的符号歧义。将主轴变换到 X-Bot 坐标，再按冻结肩锚和骨长计算肘与腕。只有腕代理 RIC 位置进入模型外部约束。躯干数据沿用旧版的根高度与朝向锁，肩肘参考只用于确定性代理和评估。最长支撑段内部可插值，跨缺口的腕条件为空。前臂主轴在一帧接近垂直于中心连线，符号稳定性有限。现存可见点能与投影轴直接核对的只有 5 对，方向差为 1.17°–12.55°。这是源图像平面的方向复核。

沿用 EMA checkpoint、同一 prompt、50 步 Euler、CFG 3、60 特征窗与 15 重叠。滑窗直接沿用 12 月 10 日已选的 FK 重编码策略。每组硬切与滑窗共用同种子首窗，完整采样张量逐元素相同。两窗冒烟生成 106 姿态，随后跑正式四组。与整臂结果对照时，腕代理定义和腕条件覆盖同时改变；本轮差值不能单独归因于主轴几何。

[输入哈希](inputs/source_manifest.json) · [逐帧支撑](outputs/observations.csv) · [图像方向复核](outputs/source_visible_direction.csv)

## 轨迹和接缝

| 组 | 方法 | 旧整臂→新分臂腕 RMS（BU） | 新分臂根对齐腕 RMS（BU） | 最大接缝步（BU） | 连续性 |
| --- | --- | ---: | ---: | ---: | --- |
| dense_42 | 硬切 | 0.652 → 0.638 | 0.631 | 0.778 | REFERENCE |
| dense_42 | 余弦/SLERP | 0.653 → 0.639 | 0.634 | 0.106 | PASS |
| dense_42 | FK 滑窗 | 0.673 → 0.656 | 0.639 | 0.128 | FAIL |
| dense_43 | 硬切 | 0.673 → 0.653 | 0.572 | 0.539 | REFERENCE |
| dense_43 | 余弦/SLERP | 0.679 → 0.658 | 0.576 | 0.072 | FAIL |
| dense_43 | FK 滑窗 | 0.613 → 0.589 | 0.564 | 0.090 | FAIL |
| sparse_42 | 硬切 | 0.663 → 0.661 | 0.657 | 0.787 | REFERENCE |
| sparse_42 | 余弦/SLERP | 0.663 → 0.661 | 0.659 | 0.106 | PASS |
| sparse_42 | FK 滑窗 | 0.681 → 0.678 | 0.664 | 0.127 | FAIL |
| sparse_43 | 硬切 | 0.684 → 0.679 | 0.598 | 0.538 | REFERENCE |
| sparse_43 | 余弦/SLERP | 0.690 → 0.685 | 0.603 | 0.072 | FAIL |
| sparse_43 | FK 滑窗 | 0.620 → 0.614 | 0.589 | 0.090 | FAIL |

两个拼接方法的腕代理保持门槛共通过 8/8。比较分母分别取当前分臂硬切的 61 个原采样、54 个有双端支撑的奇数帧及合计。连续性按原 80% 降幅和硬切非接缝 P95 三倍判定。新硬切采用七个实际切点，拼接方法检查所有 112 个重叠区步。完整表另含最大加速度、jerk、非目标右腕运动和尾部未受腕条件控制的最大步长。Dense-43 同步视频的 S195 是有双端支撑的举臂帧。原片肩侧上臂已抬高，分臂和整臂三路生成的解剖左臂仍偏下，腕代理 RMS 的小幅下降未恢复这处动作。

条件滑窗重叠的 FK 最大残差 2.97e-08 BU，已锁归一化通道残差 0。所有硬切及滑窗实际保留的外部腕 RIC 行，在原特征上最大残差 3.13e-08 BU。同一组外部腕条件帧的根对齐 FK 腕 RMS 仍有 0.564–0.662 BU。导出的长尾在 S231–370 没有双段腕观测，整体播放可见该区行为，无法据此验证实拍保真。窗口执行峰值 CUDA reserved 为 478 MiB。

[指标 CSV](outputs/metrics.csv) · [逐帧轨迹](outputs/trajectories.csv) · [七处退出步](outputs/seams.csv) · [云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/XZNVf4VRUl6RwHdqpZ7cFsUInBg)

![分臂轴与生成上臂轨迹](outputs/split_angle_comparison.png)

## 交付

- dense_42 [同步视频](https://gcntfe9jqoe9.feishu.cn/file/T8uabw3ogoOFEKxfH1LcjYMDnid) · [X-Bot GLB/FBX](https://gcntfe9jqoe9.feishu.cn/file/ZvudbGv0xoTKzgxVcGncGgKGnPc) · [解码轨](https://gcntfe9jqoe9.feishu.cn/file/S4JtbM2MkoF9AZxqvYrcEGz2n7d)
- dense_43 [同步视频](https://gcntfe9jqoe9.feishu.cn/file/IeHsbfgyhoBiNIxORO4cE8xSnrd) · [X-Bot GLB/FBX](https://gcntfe9jqoe9.feishu.cn/file/ZvXYbZKefoxr1Gx0NtDcDiyHn1e) · [解码轨](https://gcntfe9jqoe9.feishu.cn/file/Xh92bEw52oME64x9rjTcwUtTnv2)
- sparse_42 [同步视频](https://gcntfe9jqoe9.feishu.cn/file/VEJ1bXIkGoZ6J3xeALecWiFZnAc) · [X-Bot GLB/FBX](https://gcntfe9jqoe9.feishu.cn/file/YwIebRjTJohKhfxT7P7cqceAneg) · [解码轨](https://gcntfe9jqoe9.feishu.cn/file/A5iFb4kg4o27gjxlquWcsSotn5c)
- sparse_43 [同步视频](https://gcntfe9jqoe9.feishu.cn/file/TDribD49CoYG7Ex5pRTc3trdniA) · [X-Bot GLB/FBX](https://gcntfe9jqoe9.feishu.cn/file/IorUb306YogVdwxumhEc3L1anUg) · [解码轨](https://gcntfe9jqoe9.feishu.cn/file/O67fb6FFBoFGe7xH5ogcZCoOnNf)

[条件与分臂代理](https://gcntfe9jqoe9.feishu.cn/file/NfrJbXSPTo2tcYxCthqcSSDInFE) · [逐组窗口张量](https://gcntfe9jqoe9.feishu.cn/drive/folder/XZNVf4VRUl6RwHdqpZ7cFsUInBg) · [压缩包内文件校验](outputs/package_index.json)
