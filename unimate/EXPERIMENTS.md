# UniMate 历史实验索引

[全项目索引](../experiments/README.md) · [新跑目录与模板](../experiments/unimate/README.md)

按原报告记录。历史脚本路径保持不变，不在旧结果目录原地复跑。

## 官方示例与跨骨架复现

- ID：`20261121-unimate-official-5090`
- 环境：AutoDL RTX 5090；本地为复现记录及回传产物
- 技术链路：报告记录官方推理与导出通过；以测试矩阵区分各案例。
- 动作质量：验证官方示例能运行，不能据此判断自定义骨架或复杂动作质量。
- 复跑前：按 05_REPRODUCTION 的先后顺序核对环境、权重与输入；历史脚本固定远端目录，先检查所有写入目标。
- 入口：[复现报告](../unimate/UniMate_Local/reports/00_SUMMARY.md) · [测试矩阵](../unimate/unimate_repro/TEST_MATRIX.csv) · [产物清单](../unimate/unimate_repro/ARTIFACT_MANIFEST.csv) · [复现步骤](../unimate/UniMate_Local/reports/05_REPRODUCTION.md) · [本地产物](../unimate/UniMate_Local/artifacts)

## 远坂凛 FBX 与双机对照

- ID：`20261121-unimate-rin-5060-vs-5090`
- 环境：本机 WSL2 RTX 5060 + AutoDL RTX 5090
- 技术链路：321 骨简化为 22 关节，两端各 3 prompt × 3 次；报告记录最大差异 ≤0.005。
- 动作质量：人体动作可用；裙发刚性化，附件骨骼裁剪导致手持道具错位。
- 复跑前：使用已审核的 22 骨 canonical 资产，固定 seed 42；本地 run_local_test.sh 和远端 run_rin_test.sh 都先检查固定输出。
- 入口：[FBX 报告](../unimate/UniMate_Local/LOCAL_FBX_TEST_REPORT.md) · [本机结果](../unimate/UniMate_Local/assets/tohsaka_rin/samples_local) · [远端回传](../unimate/UniMate_Local/assets/tohsaka_rin/samples) · [本机入口](../unimate/UniMate_Local/tools/run_local_test.sh) · [远端入口](../unimate/UniMate_Local/tools/run_rin_test.sh)

## 恐龙、鸟、动物包 19 模型批量

- ID：`20261122-unimate-batch19-5060`
- 环境：本机 WSL2 RTX 5060
- 技术链路：159 条模型–提示词配置，每条 2 次采样，报告记录 318 条成功导出。
- 动作质量：报告以抽样渲染和骨架预览评估；318 条导出成功不等于逐条通过动作语义验收。
- 复跑前：在新位置复制并修改批处理配置，检查批驱动的 ROOT、MANIFEST 及清单内输出路径。顺序为 preprocess → sample → export，先用一条冒烟。
- 入口：[批量报告](../unimate/UniMate_Local/BATCH_GENERATION_REPORT.md) · [产物路径清单](../unimate/UniMate_Local/BATCH_ARTIFACT_PATHS.txt) · [批任务参数](../unimate/work_tmp/batch_manifest.json) · [批驱动](../unimate/UniMate_Local/tools/batch_generate.py) · [审查截图](../unimate/UniMate_Local/assets/review_frames_batch)

## Alpaca 43 / 34 骨 A/B

- ID：`20261202-unimate-alpaca-ab`
- 环境：以诊断报告、运行日志及 experiment.json 为准
- 技术链路：固定 prompt、seed、权重和帧数；43→34 骨；B 动作成功映回 43 骨。
- 动作质量：删辅助骨后七个关节成为叶节点并丢失旋转，B 不可视作与 A 等价的质量对照；映回不会恢复丢失旋转。
- 复跑前：保留 A/B 输入和脚本快照；复测从 A 开始，再核对叶节点旋转槽位；不把单 Seed 的差异全部归因为删骨。
- 入口：[诊断报告](../unimate/UniMate_Local/assets/alpaca_diagnosis/ALPACA_RIG_DIAGNOSIS.md) · [配置](../unimate/UniMate_Local/assets/alpaca_diagnosis/experiment.json) · [骨骼映射](../unimate/UniMate_Local/assets/alpaca_diagnosis/ALPACA_BONE_MAPPING.csv) · [运动指标](../unimate/UniMate_Local/assets/alpaca_diagnosis/AB_MOTION_METRICS.json) · [A/B 预览](../unimate/UniMate_Local/assets/alpaca_diagnosis/comparison/AB_keyframes.png) · [历史脚本](../unimate/work_tmp)

## Farm Animal Pack 七模型 / 21 动作

- ID：`20261202-unimate-farm7`
- 环境：本机工作区；精确配置见 experiment_config.json 与日志
- 技术链路：七个模型、21 条推理与导出完成；统一 Blender 场景回导入通过。
- 动作质量：转身、嗅地及坐下等有不合格样本；部分步行滑步，Sheep 跳跃未落地。
- 复跑前：沿用 60 帧、seed 42、batch 1、repetition 1，先跑 Pig/walk_forward；随后技术、语义、足部接触分项验收。
- 入口：[测试报告](../unimate/UniMate_Local/reports/FARM_ANIMAL_UNIMATE_TEST_REPORT.md) · [实验配置](../unimate/UniMate_Local/artifacts/farm_animals/experiment_config.json) · [总览 Blender](../unimate/UniMate_Local/artifacts/farm_animals/overview/ALL_FARM_ANIMATIONS.blend) · [总览视频](../unimate/UniMate_Local/artifacts/farm_animals/overview/ALL_FARM_ANIMATIONS.mp4) · [质量评审](../unimate/UniMate_Local/artifacts/farm_animals/quality_review.json) · [运动指标](../unimate/UniMate_Local/artifacts/farm_animals/motion_metrics.json)


## 绵羊五帧插帧：采样内连续根高对照

- ID：`20261204-sheep-root-height-5060-r01`。RTX 5060；配对 seed 42/43，复用 E 基线。
- 技术链路：真实采样、反事实、60 帧 GLB / FBX 回导通过。
- 动作质量：两种子根高峰归位；H42 待解决预跳，H43 待解决落地。
- 入口：[实验报告](../experiments/unimate/20261204-sheep-root-height-5060-r01/REPORT_zh.md) · [复跑命令](../experiments/unimate/20261204-sheep-root-height-5060-r01/COMMANDS.md)


## Motion Expansion：Go2 与修骨羊长动画

- ID：`20261204-motion-expansion-5060-r01`。60 帧窗口、10 帧重叠，5 组技术通过，最长 310 帧 / 10.33 秒。
- 动作质量：四动作顺序可辨识，仍有滑步与变速。
- 入口：[实验归档](../experiments/unimate/20261204-motion-expansion-5060-r01/README.md) · [机器可读配置](../experiments/unimate/20261204-motion-expansion-5060-r01/run.json)
## 历史实验飞书云盘大文件索引

| 实验 ID | 云盘目录 | 文件名 | 大小 | SHA256 | 链接 |
|---|---|---|---:|---|---|
| `20261121-unimate-official-5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/JiGOfB4fDlgl2tdrrsScbcEmnEt) | `Eagle-an_object_flaps_its_wings-rep_0-sample0_fk.mp4` | 95.5 KB (97,812 B) | `567d50a9f6a2c91896f140a5a662cd0c8ff81336bc1788a760e261ac72fc8b5b` | [下载](https://gcntfe9jqoe9.feishu.cn/file/We2PbCUwkoEguoxYdGRcyAdanZf) |
| `20261121-unimate-rin-5060-vs-5090` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/SyZ7fH3bzlCFPHdROA3cHIOWn6e) | `Art_TohsakaRin_walks_forward-rep_0-sample0_fk.mp4` | 67.8 KB (69,434 B) | `20e311830780f685fa2c75cb8218bd57750fc5c5ce76d1c09ff5ebca2c000ec2` | [下载](https://gcntfe9jqoe9.feishu.cn/file/ICL6bTHiKobFdpx5q8EcaO8VnXf) |
| `20261122-unimate-batch19-5060` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/F9OEf3g2KlRVZWd2HPTcayRtnOd) | `20261122-unimate-batch19-5060_review_frames_part01.zip` | 15.79 MB (16,557,555 B) | `b3bc324691e37cc8eb9d4f0a15aa95267bf019c617beb531ed1e9083c0d35006` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Y6VPbXAiOo0g7Rx8iWecKbYNnBh) |
| `20261122-unimate-batch19-5060` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/F9OEf3g2KlRVZWd2HPTcayRtnOd) | `20261122-unimate-batch19-5060_review_frames_part02.zip` | 14.48 MB (15,183,132 B) | `20aa68bcd8404b73bb1b5b339ca533681489142bd4969aa97f3c9e1cbd4a2ab2` | [下载](https://gcntfe9jqoe9.feishu.cn/file/VYYtbUGJNofDM9xOqXhcv5lynd9) |
| `20261202-unimate-alpaca-ab` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/RIDffLW8NluYTsdesXncEr7unNd) | `AB_keyframes.png` | 469.3 KB (480,550 B) | `54db66d4d6dedbe1718fcebf7f9c9f2ca39cdd8135cab407acccb794808d0b6b` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Zw23b7OSFoRdntxNJoQcd4fQn9f) |
| `20261202-unimate-farm7` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/PwZtfPm0Nlt2VxduKQ0c5UVdnve) | `ALL_FARM_ANIMATIONS.blend.zip` | 3.53 MB (3,698,743 B) | `405313dc85b69346ee1373989b21d107f3ad00a984c377ba43f7dc85c95eadb7` | [下载](https://gcntfe9jqoe9.feishu.cn/file/O5vUbH41QoLfVTxm8XMclLa5nQc) |
| `20261202-unimate-farm7` | [目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/PwZtfPm0Nlt2VxduKQ0c5UVdnve) | `ALL_FARM_ANIMATIONS.mp4` | 279.1 KB (285,753 B) | `6936b887521f5c755ec14cfde601d6f281d83ece622bdf34b27baa55e93ece44` | [下载](https://gcntfe9jqoe9.feishu.cn/file/IpwjbcoOboUYEQxU5RnclzcWnFd) |

## `experiments/unimate/` 正式实验档案索引（7 轮）

| 实验 ID | 主题 | 技术链路 | 动作质量 / 边界 | 入口 |
|---|---|---|---|---|
| `20261204-farm-rig-5060-r01` | Farm Animal Pack 脚链拓扑修复与 8 格蒙皮核验 | 运行完成 | 修脚链消除极端拉伸；finish 42 为展示候选（含外部根轨迹与后处理） | [README](../experiments/unimate/20261204-farm-rig-5060-r01/README.md) · [报告](../experiments/unimate/20261204-farm-rig-5060-r01/kimi-followup/REPORT_zh.md) · [manifest](../experiments/unimate/20261204-farm-rig-5060-r01/manifest.json) |
| `20261204-motion-expansion-5060-r01` | Go2 与修骨羊 O=10 长序列扩展（最长 310 帧） | 5/5 通过 | 有限通过（顺序可辨识，仍有滑步与局部变速） | [README](../experiments/unimate/20261204-motion-expansion-5060-r01/README.md) · [报告](../experiments/unimate/20261204-motion-expansion-5060-r01/REPORT_zh.md) · [manifest](../experiments/unimate/20261204-motion-expansion-5060-r01/manifest.json) |
| `20261204-sheep-dance-5060-r01` | 修脚链羊 11 段纯文本短动作与跳舞实验 | 11/11 核验通过 | 0/11 舞蹈通过（仅 `two_hops_quarter_turn_42` 具两次腾空） | [README](../experiments/unimate/20261204-sheep-dance-5060-r01/README.md) · [报告](../experiments/unimate/20261204-sheep-dance-5060-r01/REPORT_zh.md) · [manifest](../experiments/unimate/20261204-sheep-dance-5060-r01/manifest.json) |
| `20261204-sheep-keyframe-inbetween-5060-r01` | 绵羊两关键帧插帧（raw vs ODE 内根对齐 aligned） | PASS | 两端站姿歧义下仍有姿态跳变与前腿交叉 | [README](../experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/README.md) · [报告](../experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/REPORT_zh.md) · [manifest](../experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01/manifest.json) |
| `20261204-sheep-natural-jump-5060-r01` | 绵羊自然跳跃 2/3/5 稀疏关键帧与确定性基线 | PASS | 模型样本 0/6 通过；最自然为五帧确定性基线 `d_smooth` | [README](../experiments/unimate/20261204-sheep-natural-jump-5060-r01/README.md) · [报告](../experiments/unimate/20261204-sheep-natural-jump-5060-r01/REPORT_zh.md) · [manifest](../experiments/unimate/20261204-sheep-natural-jump-5060-r01/manifest.json) |
| `20261204-sheep-observed-velocity-ablation-5060-r01` | 五稀疏帧观察物理速度单变量消融（Z vs E） | PASS | Z/E 两 seed 均不通过（E43 改善中段但末段高飞） | [README](../experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/README.md) · [报告](../experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/REPORT_zh.md) · [manifest](../experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/manifest.json) |
| `20261204-sheep-root-height-5060-r01` | 采样内连续根高约束单变量对照（E vs H） | PASS | 根高峰归位且消除末帧骤降；H42 含预跳，H43 落地未过 | [README](../experiments/unimate/20261204-sheep-root-height-5060-r01/README.md) · [报告](../experiments/unimate/20261204-sheep-root-height-5060-r01/REPORT_zh.md) · [manifest](../experiments/unimate/20261204-sheep-root-height-5060-r01/manifest.json) |
