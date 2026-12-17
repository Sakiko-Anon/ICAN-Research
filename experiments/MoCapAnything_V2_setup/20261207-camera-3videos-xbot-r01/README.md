# 20261207-camera-3videos-xbot-r01 · MoCapAnything V2 三视频对照（X-Bot）

- 基线实验：`20261206-camera-3videos-r01`（Mannequin22，22 关节）
- 本轮模型：`D:\Projects\SSH\ican\provided_models\X-bot\X Bot.fbx`（Mixamo 65 骨 → `fix_fbx` 去无权重叶骨后 52 关节，SHA-256 `E775DCB3A20FE5CCC5031AD7C02AF81B349BE5B13D7B1015BB9C728A44F6E7D6`）
- 状态：已完成（三视频推理、核验、Blender 烘焙渲染、指标与预览全部 PASS）

## 阶段看板

| 阶段 | 状态 | 证据 |
|---|---|---|
| 输入与骨架准备 | PASS | 沿用 `20261206-camera-3videos-r01/inputs/normalized/` 正立输入（371/411/362，1080×1920） |
| Custom Rig 预处理 | PASS | `logs/preprocessing/preprocess_all.log`；显式指定 `front=[0,0,1]`，52 关节 |
| 参考特征编码 | PASS | `logs/preprocessing/encode_ref.log`；`image_embed (1, 257, 1024)` |
| `static_rot_joints` 修复 | PASS | `scripts/fix_xbot_static_joints.py` 清空 51 个静态旋转标记 |
| 32 帧冒烟测试 | PASS | `logs/smoke/smoke.log`；Blender `varying_curves=397` |
| 三视频完整推理 | PASS | `logs/video01..03/verification.json`（371 / 411 / 362 帧，全有限值） |
| Blender X-Bot 烘焙渲染 | PASS | `outputs/blender/video01..03/`（52 骨全映射，`varying_curves=400`） |
| 指标与三栏预览 | PASS | `metrics/summary.json`、`outputs/previews/video01..03_preview.png` |

## 复现入口

详见 [COMMANDS.md](COMMANDS.md) 与 [REPORT_zh.md](REPORT_zh.md)。
