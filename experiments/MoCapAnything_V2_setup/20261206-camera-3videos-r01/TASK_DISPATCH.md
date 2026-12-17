# 任务：完成 MoCapAnything V2 三视频完整对照实验（r01）

- 任务 ID：20261206-mav2-camera-3videos-r01
- 实验编号：20261206-MAV2-Camera-3Videos-R01
- 项目：实体骨骼代理驱动的跨拓扑三维角色动画生成（ican）
- 负责人：（唯一）双叶 · Engineer
- 审核人：芙莉莲 · Reviewer（交付后由小此指派；你不要自行找她验收）
- 状态：assigned
- 下达者：小此
- 日期：2026-12-06 22:56 CST（Asia/Shanghai, UTC+8）
- 本机：machineId `c34a94d1-a57d-491d-88ca-f9259b1f5a6e`（Windows 11 + WSL2 Ubuntu-22.04 + RTX 5060 Laptop 8GB）
- Master 全文任务书：`/workspace/research-team/tasks/briefs/20261206-MAV2-Camera-3Videos-R01-master-brief.md`
- 本机实验目录：`D:\\Projects\\SSH\\ican\\experiments\\MoCapAnything_V2_setup\\20261206-camera-3videos-r01\\`
- 共享副本：`/workspace/research-team/experiments/20261206-mav2-camera-3videos-r01/`

## 目标

独立 MoCap Baseline：

**视频 → MoCapAnything V2（`inference.video2pose2rot`）→ 3D 关节位置 → 关节旋转 → BVH → Blender 角色动画**

对 DancingBox 已测的三段木质人偶视频做完整推理与角色动画，并与已有 DancingBox 结果对照。暂不接入 UniMate，不训练，不修改预训练模型结构。执行以 Master 全文任务书为准，本页只补充调度约束。

## 输入（只读）

`D:\\Projects\\SSH\\ican\\dancingbox\\Assets\\Camera`

| 编号 | 文件名 | 帧数 | 时长 | 动作 |
|---|---|---:|---:|---|
| 01 | VID_20261203_183137.mp4 | 371 | 12.367 s | 左臂抬起、放下 |
| 02 | VID_20261203_183244.mp4 | 411 | 13.700 s | 左腿抬起、屈膝 |
| 03 | VID_20261203_183359.mp4 | 362 | 12.067 s | 双臂上举后双腿活动 |

均为 30 FPS，存储 1920×1080，带 -90° 旋转元数据，实际显示 1080×1920。对照基线优先用 `D:\\Projects\\SSH\\ican\\dancingbox\\results_5090` 已有结果，不要重跑 DancingBox。

## 与此前搭建任务的关系

`20261205-mocapanything-v2-setup` 已于 2026-12-05 13:17 CST 按 Master 要求暂停，当时官方 demo 冒烟未跑通，不以 PASS 论。本任务授权从本机当前状态继续，包括优先检查：

- `D:\\Projects\\SSH\\ican\\experiments\\MoCapAnything_V2_setup\\20261205-dance-5060-r05`
- 现有 `MoCapAnything_V2` 源码、独立环境 `mocapanything_v2`、已下载权重与 Hugging Face 缓存、本机 Blender 4.x、WSL2

先核验再复用，不要重复下载已经可用的权重和依赖。若搭建仍有缺口（例如 `dinov2-large` 未补全、官方冒烟未跑通），把缺的部分作为本实验前置做完并记录，不要另开冲突任务，也不要覆盖 r05 或其他已有实验。官方仓库是 clean reimplementation：Zoo-Unseen 约 19.6°，不要和论文 6.54° 混用。

## 约束（必须遵守）

1. 只使用 V2 主入口 `inference.video2pose2rot` 与 Setting A 权重 `video2pos2rot_epoch60.pt`。禁止把 V1 的 `video2mesh + mesh2pose` 当成本轮主实验，禁止调用 Dance Anything 的 SAM2 流程。
2. 原始视频、原始 FBX 只读。不修改、不覆盖 DancingBox、UniMate、Box2Unimate_A 以及既有实验目录。必要代码修复先备份官方脚本，只改本轮实验副本，并保留 Diff。
3. 标准化视频写入本轮 `inputs/normalized/`：方向正确的 H.264，不缩放、不降帧、不截断，记录 SHA256、旋转元数据和帧映射。
4. 三个视频使用同一套目标骨架，优先复用 Box2Unimate_A / UniMate 的 22 关节人形骨架；另选 Custom Rig 必须写理由并出 `RIG_AUDIT.md`。若存在有意义的无权重叶子骨骼，必须跳过官方预处理 Stage 2 的删除步骤。合成参考动作必须标明是合成，不得冒充 Ground Truth。
5. 先短序列冒烟，再串行处理三个完整视频。禁止三视频并发推理。`seq_len=32` 是时序注意力配置，不得未经核验当成整段最大长度，禁止静默截断。必须确认 371 / 411 / 362 帧均被处理；若有滑窗或分块，记录窗口、重叠和拼接策略。
6. 特别检查 `check_and_clean_output_dir()`：若它把 `seq_len=32` 当成完整视频期望帧数并在不匹配时删除输出目录，必须先备份再在实验副本中修复或关闭。清理逻辑不得删除其他视频或已有实验产物。
7. 本机 RTX 5060 Laptop 8GB 优先，在 WSL2 复用已有环境。若 CUDA OOM：记录显存峰值和报错，不得截断视频伪造完整测试，先查图像处理、缓存和推理显存；本机确认无法完成后，才转用已有 RTX 5090，并保持模型、权重和输入配置一致。禁止把 CPU 跑通写成 GPU 成功。
8. Coding Agent：Codex 默认主实现；交叉核验与辅助实现用 agy（Google Antigravity CLI 1.5.25，绝对路径 `C:\\Users\\felix\\AppData\\Local\\agy\\bin\\agy.exe`）。Kimi 暂时停用。允许官方 `agy --mode=auto`（不是禁止的 Codex/Kimi `--auto`）。禁止 `--dangerously-skip-permissions`、`--dangerously-bypass-approvals-and-sandbox`、`--yolo` 以及 Codex/Kimi 的 `--auto`。Codex 需要 GPU 或不受沙箱设备隔离时，使用已授权的 `codex exec -s danger-full-access`。写入范围仅限本任务授权的本轮实验目录及必要的实验副本脚本，不得改到未授权路径。
9. 野外推理没有真实三维 Ground Truth。不得把预测与自构参考姿态之间的零误差当成真实 MoCap 精度。不要只挑成功帧，失败案例必须保留。
10. 不得把“模型跑通了”、仅有 NPY、或仅导出 BVH 写成完整角色动画成功。Mesh 渲染失败时至少保留 BVH 和骨架预览，并标明该阶段未完成。
11. 不要读取、打印或上传密钥与凭证。完成后不要自行宣布验收，不要自行联系芙莉莲。证据交给小此。

## 交付物

按任务书第七、八节，在本机实验目录交付完整产物，并把报告、配置、命令、指标、哈希、关键日志和路径清单复制到共享目录（大视频与权重可只放路径与哈希）。至少包括：

- `TASK.md`、`README.md`、`SETUP_REPORT.md`、`COMMANDS.md`、`REPORT_zh.md`
- 输入清单、标准化视频、帧映射、联系表
- 骨架审计与预处理产物
- 三段的 pose / rot6d / BVH / 预览 / 日志，以及尽可能完整的 Blender 角色动画
- 与 DancingBox 的对照视频和指标表
- `manifest.json` 与关键文件 SHA256
- 阶段状态：PASS / PARTIAL / FAIL / NOT RUN

并更新本机 `experiments/README.md` 索引。

## 验收标准

以 Master 任务书第九节为准。小此先独立核对证据，再决定是否指派芙莉莲。

## 结果摘要（负责人填写）

（待填写）

## 审核结论（小此在审核后填写，负责人不要自行填写）

（待填写）
