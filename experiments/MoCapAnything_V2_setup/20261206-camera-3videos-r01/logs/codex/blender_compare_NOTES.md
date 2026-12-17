# MAV2 R01 角色动画与 DancingBox 对照

任务 ID：20261206-mav2-camera-3videos-r01（本地 TASK.md）。研究问题：实体骨骼代理的运动能否在目标角色上复现，并与 DancingBox 已归档观测对照。

开跑前基线：ICAN 7ee5a5216f51eccf762f752cc315e75ed97ddab4。实验目录已跟踪文件无改动。沿用 R01 已完成的 wild 推理、权重、输入和 seed 42，溯源见 COMMANDS.md、MANIFEST_SHA256.txt 和原运行日志。本阶段只读取预测和 DancingBox 归档，不启动模型。Blender 4.0.2 Linux 后台，Cycles CPU；时间 Asia/Shanghai。

验收：冒烟先验证前 32 帧、22 骨映射及 FBX 动画回读。完整角色动画保留 371 / 411 / 362 帧，30 fps；对照按 DancingBox 原始帧索引核对。报告区分执行与研究结论，wild 模式无 GT。

## 实际命令

在本实验目录下执行。

```bash
scripts/blender/run_bvh_to_character.sh smoke
for vid in video01 video02 video03; do
  scripts/blender/run_bvh_to_character.sh "$vid" || break
done
py="$HOME/miniconda3/envs/mocapanything_v2/bin/python"
"$py" scripts/compare/compare_dancingbox.py video01 32 --smoke
"$py" scripts/compare/compare_dancingbox.py video01 371
"$py" scripts/compare/compare_dancingbox.py video02 411
"$py" scripts/compare/compare_dancingbox.py video03 362
```

## 失败尝试与修复

- 包装首轮的参数缺省提示多了一个花括号，退出码 2，修正后启动 Blender。
- 首次冒烟在打包受损的贴图引用时失败，原日志为 `smoke_texture_failure.log`。为确认骨骼链路，下一次冒烟临时忽略无法解析的引用，32 帧 FBX 回读通过。随后启动的 video01 预览在第 147 帧终止，诊断日志为 `video01_texture_probe.log`，该预览属于调试尝试。
- 最终方案从只读 `rig/original/Box2Unimate_A_dense_seed42.fbx` 中按文件名恢复七张内嵌贴图，继续使用 `rig/processed/Mannequin22/Mannequin22.fbx` 作为目标角色，重新核验带贴图的 32 帧冒烟并从头串行渲染完整视频。FBX 回读在 30 fps 且 `anim_offset=0` 时验证帧号从 1 开始。
- 对照依据 DancingBox 自录视频 `camera_tests/CAMERA_TEST_REPORT.md`、`validation.json`、逐视频原始帧表与 bbox 归档。`FINAL_TEST_REPORT.md` 是 2026-11-22 的官方样例报告，本轮三视频来自 2026-12-03 的自录实验。

## 档案与验收边界

飞书任务视图无法在当前网页接口打开。本地 `TASK.md` 用于核对任务 ID 与研究问题。按任务 ID 预览时未匹配到实验；传入本轮目录和档案目录 ID `20261206-camera-3videos-r01` 后本地预览识别 1 条，默认状态为「未执行」，因为实验根目录缺少同步工具读取的结构化状态文件。预览证据见 `feishu_preview.log`。本轮写入范围限于用户指定子目录，未改根档案状态、未提交 Git、未同步飞书。技术核验覆盖动画、封装和时间轴。研究验收仍需要人工查看动作与源视频，wild 模式无 GT。

## 源预测朝向异常

video01 的首 / 中 / 末帧抽查显示末帧角色倒置。回查只读 BVH 的 Z/Y/X 根旋转通道，将休止姿态的 Y 向上向量旋转后，检查其 Y 分量。另用 pose 预测计算 Head_M 与 Root_M 的末帧 Y 差。以下为运动诊断，保留原预测朝向。

| 视频 | BVH 根向上向量的 Y 分量为负的帧数 | 末帧 BVH 根向上向量 Y | 末帧 pose 头根 Y 差（原生单位） |
| --- | ---: | ---: | ---: |
| video01 | 17 | -0.999 | -0.420 |
| video02 | 46 | -0.961 | -0.389 |
| video03 | 61 | -0.918 | -0.555 |

## 独立复核命令

```bash
PYTHONDONTWRITEBYTECODE=1 python3 logs/codex/verify_deliverables.py
rg 'outputs/mav2_raw_.*(pose_pred\.npy|rot6d_pred\.npy|rot6d_pred\.bvh)$' MANIFEST_SHA256.txt | sha256sum -c
```

独立复核使用 FFprobe 解码计数，并用 FFmpeg 对每个解码帧计算内容哈希。FBX 内嵌贴图按字节 SHA-256 对照原始角色资产。所有 12 个原始 pose、rot6d 和 BVH 输入均通过既有档案 SHA-256，见 `raw_inputs_sha256_check.log`。原推理环境和权重哈希见 `../environment/env_snapshot.txt`。

## 最终运行与技术验收

| 片段 | FBX 回读帧数 | 30 fps MP4 解码帧数 | 渲染耗时 | 平均每帧 |
| --- | ---: | ---: | ---: | ---: |
| 冒烟（video01 前 32 帧） | 32 | 未请求 | — | — |
| video01 | 371 | 371 | 435.13 s | 1.173 s |
| video02 | 411 | 411 | 454.23 s | 1.105 s |
| video03 | 362 | 362 | 403.63 s | 1.115 s |

四次导出均回读 22 根骨骼和 5 个蒙皮网格，无未映射骨骼，七张内嵌贴图与原始角色 FBX 的字节哈希一致。三段 MP4 均为 Cycles CPU、4 samples、540×960、30 fps，独立解码逐帧计数通过，各片段的解码帧内容哈希均互异。三个完整视频均抽看了首、中、末帧，三段末帧均见角色倒置。逐帧渲染耗时见 `../blender/video0N.log`，独立核验见 `verification.jsonl`。本地交付全部完成。
