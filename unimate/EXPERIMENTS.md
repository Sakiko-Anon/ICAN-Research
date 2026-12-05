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
