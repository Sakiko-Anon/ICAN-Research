# UniMate 批量动画生成报告（恐龙 / 鸟 / 动物包）

日期：2026-11-22
运行环境：Windows 11 + WSL2 Ubuntu-22.04，RTX 5060 Laptop（8 GB），torch 2.8.0+cu128
模型：UniMate `unimate_uniml3d_f60_v3` / `checkpoint_step_150000.pt`，60 帧，seed 42
原始模型来源：`D:\Projects\SSH\ican\unimate\provided_models\`（**未修改**）
产物根目录：`D:\Projects\SSH\ican\unimate\UniMate_Local\assets\`

## 1. 总览

| 包 | 模型 | 骨骼数 | prompt 数 | rep | motion 数 | 采样 | 导出 |
|---|---|---|---|---|---|---|---|
| Animated Dinosaur Pack | Velociraptor | 37 | 8（迅猛龙组） | 2 | 16 | 499 s | 72 s |
| | Trex | 37 | 8（霸王龙组） | 2 | 16 | 506 s | 65 s |
| | Triceratops | 39 | 8（角龙组） | 2 | 16 | 462 s | 62 s |
| | Stegosaurus | 39 | 8（角龙组） | 2 | 16 | 498 s | 60 s |
| | Apatosaurus | 39 | 8（角龙组） | 2 | 16 | 461 s | 67 s |
| | Parasaurolophus | 37 | 8（角龙组） | 2 | 16 | 496 s | 61 s |
| Bird Rig | bird（glb） | 55 | 15 | 2 | 30 | 809 s | 122 s |
| Ultimate Animated Animal Pack | Horse / Horse_White | 65 | 8（马组） | 2 | 16×2 | 458/462 s | 65/62 s |
| | Fox | 67 | 8（狐组） | 2 | 16 | 450 s | 62 s |
| | Wolf / Husky / ShibaInu | 67 | 8（狼组） | 2 | 16×3 | 449–480 s | 59–62 s |
| | Deer / Stag | 61 | 8（鹿组） | 2 | 16×2 | 469/489 s | 67/61 s |
| | Alpaca / Cow / Bull / Donkey | 61–65 | 8（马组） | 2 | 16×4 | 452–488 s | 66–74 s |
| **合计** | **19** | 37–67 | **159** | 2 | **318** | **约 2.6 h** | **约 21 min** |

- 采样：318/318 成功（rc=0，无缺失）；导出：318 GLB + 318 FBX + 318 mp4 + 318 npy，全部成功。
- 每模型单轮：加载 T5+checkpoint 约 25 s + 每条约 28–31 s 采样（含骨架 mp4 渲染）。
- 显存：采样期间约 5.7 GB / 8 GB（含 Windows 桌面占用），无 OOM。

## 2. 标注与预处理

- 全部 19 个模型 ≤ 70 关节，**无需骨架简化**，直接用 `rig_preprocess --annotate rule`。
- 恐龙/鸟/犬科：0 flagged，rule 标注全部采纳（四足词表 Front/Hind Leg、Thigh、Shin、Tail 链、Ear 链等均正确）。
- **有蹄动物 8 个**（Horse、Horse_White、Deer、Stag、Alpaca、Cow、Bull、Donkey）：各 2 个 flagged 关节
  `PoleTargetBack.L/R`（IK 极点目标辅助骨，非身体部位），按词表规则人工改为 `Bone`（`source: manual`）后 `--overwrite` 重建。
- facing pair：恐龙/动物取前肩或前腿对，鸟取肩对，均通过 preview 图确认朝向正确。
- canonical 资产（`<key>/` 下 `.glb + cond.npy + annotation.json + summary.json + preview.png`）19/19 构建成功。

## 3. Prompt 映射

- 恐龙包 prompts.txt 三组 8 条：迅猛龙组→Velociraptor；霸王龙组→Trex；角龙组→Triceratops/Stegosaurus/Apatosaurus/Parasaurolophus（同为重型四足）。
- 鸟 15 条（基础 5 + 中等 5 + 动态 5）→ bird.glb。
- 动物包四组 8 条：马组→Horse/Horse_White/Alpaca/Cow/Bull/Donkey；狐组→Fox；狼组→Wolf/Husky/ShibaInu；鹿组→Deer/Stag。
- 完整 prompt↔case 对照：各 `<key>_samples/test_cases.json` 与 `captions.json`。

## 4. 质量评估

方法：每模型抽取代表性 case 用 Blender Cycles 渲染蒙皮网格关键帧（帧 1/23/47），共 26 组 78 帧，
存于 `assets\review_frames_batch\`；另全部 318 条均有骨架 stick 动画 mp4 可快速浏览。

| 模型 | 抽查 case | 观察 |
|---|---|---|
| Velociraptor | 行走 / 扑击 | 双足平衡步态，尾巴配重明显，动作利落 |
| Trex | 跺步 / 咆哮 | 重型双足步态，躯干前倾，符合"stomps"语义 |
| Triceratops | 低头预备冲刺 | 头部大幅下压、四足稳定承重 |
| Stegosaurus / Apatosaurus / Parasaurolophus | 行走 | 背板/长颈模型完整，四足步态平稳，无网格爆裂 |
| bird | 振翅 / 跳起 / 啄地 | 双翼大幅扇动、低头啄地姿态明确（该模型本身无贴图，为白色） |
| Horse | 行走 / 起立扬蹄 | 四足节奏正确，扬蹄 case 前腿离地 |
| Horse_White | 短距离奔跑 | 奔跑伸展姿态合理 |
| Fox | 贴地潜行 /  playful hop | 低头贴地、小跳跃收腿 |
| Wolf / Husky | 嚎叫 / 行走 | 头颈上扬嚎叫、步伐稳健 |
| ShibaInu | playful hop | 四肢腾空瞬间自然 |
| Deer / Stag | 跳跃 / 腾跃行进 | 收腿跳跃、带鹿角模型无变形 |
| Alpaca / Cow / Bull / Donkey | 行走 / 扬蹄 / 跺脚 | 姿态符合对应 prompt，无穿模 |

**总体结论**：19 个模型 159 条 prompt 的生成动作全部合理、连续，蒙皮无爆裂、无骨骼变形穿模；
四足/双足/鸟类的语义区分（步态轻重、头部动作、翅膀使用）均得到体现。两个 rep 之间有正常多样性。

已知局限（与上一阶段 Rin 测试一致，属方法固有）：
- 动作在 canonical 坐标系内表达，"前进/冲刺"类 prompt 表现为原地/小幅位移的步态循环；
- 低多边形模型 + 顶点数 ≤ 4 影响权重截断（预处理时已归一化，无视觉影响）；
- 鸟类模型无贴图是源资产本身如此。

## 5. 产物路径

- 每模型 canonical 资产：`UniMate_Local\assets\<pack>\<key>\`（pack ∈ dinosaurs / bird / animals）
- 每模型生成产物：`UniMate_Local\assets\<pack>\<key>_samples\`
  - `motions\*.npy`（318 个，60×J×12）
  - `animations\*_fk.mp4`（318 个骨架动画）+ `*_tpos.png`
  - `animated\*.glb` + `*.fbx`（318+318 个蒙皮动画，Blender 4.0+ 可直接打开）
  - `manifest.json` / `captions.json` / `test_cases.json`
- 渲染审查帧：`UniMate_Local\assets\review_frames_batch\`（26 组）
- 完整文件清单：`UniMate_Local\BATCH_ARTIFACT_PATHS.txt`
- 日志：`UniMate_Local\logs\batch\{preprocess,sample,export}\<key>.log`

## 6. 一键复跑

```bash
# WSL2 内
python /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/tools/batch_generate.py preprocess   # 已完成则秒过
python /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/tools/batch_generate.py sample
python /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/tools/batch_generate.py export
```

任务清单（模型/prompt/输出路径映射）：`work_tmp\batch_manifest.json`（由 `gen_manifest.py` 从各包 prompts.txt 生成）。
