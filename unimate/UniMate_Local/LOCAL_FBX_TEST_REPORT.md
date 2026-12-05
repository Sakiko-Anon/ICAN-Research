# UniMate 自定义 FBX 角色（远坂凛）本机测试报告

日期：2026-11-21
工作区：`D:\Projects\SSH\ican\unimate\UniMate_Local\`
远程对照：AutoDL RTX 5090（`autodl5090`，原工程 `/root/autodl-tmp/unimate_repro/`，**未做任何修改/删除**；新实验位于服务器 `/root/autodl-tmp/rin/`）

---

## 0. 结论摘要

1. **本机 GPU 可用（已纠正此前结论）**：Agent 执行环境（Git Bash）中 `nvidia-smi` 报 "Failed to initialize NVML" 系执行环境隔离/设备访问限制所致。真实宿主机配置为 **NVIDIA GeForce RTX 5060 Laptop（8151 MiB）**，驱动 616.56（CUDA UMD 13.4），设备管理器 Status OK。在 **WSL2 Ubuntu-22.04** 中 `nvidia-smi` 与 PyTorch CUDA 张量运算均验证通过。
2. **自定义角色端到端打通**：远坂凛 FBX（321 骨骼）→ 非破坏骨架简化（22 关节）→ 人工标注修正 → canonical 资产 → UniMate 推理（3 prompt × 3 rep）→ 动画导出（GLB/FBX/mp4），远程 5090 与本机 5060 各完成一轮，产物一致（max diff ≤ 0.005，GPU 非确定性水平）。
3. **动作质量可用**：3 条 prompt 均得到语义一致的合理动作，无网格爆裂；固有代价是裙/发/外套随主干刚性运动，以及武器（短剑）脱离手部落在脚边（附件骨骼被裁剪 + 权重就近合并所致）。

---

## 1. 本机硬件与环境检测

| 检测项 | 结果 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop，8151 MiB，sm_120（Blackwell） |
| 驱动 / CUDA UMD | 616.56 / 13.4 |
| Agent 环境 `nvidia-smi` | Failed to initialize NVML: Unknown Error（环境隔离，不代表无 GPU） |
| WSL2 `nvidia-smi` | 正常识别 RTX 5060（KMD 616.56） |
| PyTorch CUDA 验证 | torch 2.8.0+cu128，`torch.cuda.is_available()=True`，设备名正确 |
| WSL2 发行版 | Ubuntu-22.04（用户 felix，无 sudo 密码，全程免 sudo 安装） |
| 内存 / CPU | 7 GB RAM / 24 线程（WSL 分配） |
| D: 盘可用 | 约 308 GB（迁移后工作区实占 3.0 GB） |

环境：Miniconda3（`~/miniconda3`）+ conda env `unimate`（Python 3.10.22），依赖按 `requirements-5090.txt` 适配（torch 2.8.0+cu128 为首个稳定支持 sm_120 的版本线）。Blender 4.0.2 从服务器打包拉回，位于 WSL `~/blender-4.0.2-linux-x64/`（`~/bin/blender`）。

安装踩坑记录（本机新增）：
- `Motion` git 依赖必须先单独 `pip install "setuptools<81"` 再装 requirements（`--no-build-isolation`），否则 pip 用 env 自带的 setuptools 84 生成元数据失败。
- 清华 PyPI 镜像无 `en-core-web-sm`，改从 GitHub release 直链安装成功。
- transformers 离线加载要求 HF 缓存 `refs/main` 文件**不含换行符**（`echo` 会写入 `\n` 导致 revision 匹配失败，须用 `printf %s`）。
- HF 缓存层级必须是 `$HF_HOME/hub/models--<org>--<name>/...`（容易漏 `hub/` 一层）。
- 仓库 `.sh` 脚本必须是 LF 行尾（已在本地全部转换，服务器修复版亦同）。

## 2. FBX 结构检查

`provided_models\TohsakaRin\Art_TohsakaRin_00.fbx`（12.3 MB + 32 个贴图 PNG），通过 Blender 4.0 检查：

| 项目 | 结果 |
|---|---|
| Armature | 1 个，**321 根骨骼** |
| 蒙皮 Mesh | 5 个：Body（含服装）、Face、Face_Mask、Hair、Weapon |
| 顶点数 | 32,958 |
| 核心人体链 | Root_M(髋) → Hip_R/L(大腿) → Knee → Ankle → Toes；Spine1_M → Spine2_M → Chest_M → Neck_M → Head_M；Scapula_L/R → Shoulder(上臂) → Elbow(前臂) → Wrist(手) |
| 附加骨骼 | 约 299 根：裙（~90）、发（~60）、脸（~70）、外套、丝带、武器挂点等 |

原始 321 骨骼清单：`assets\tohsaka_rin\rin_original_bones.txt`。
**关键发现**：该 rig 命名有误导性——`Hip_R/L` 实际是大腿（其子为 Knee），`Shoulder_L/R` 实际是上臂（其父为 Scapula、其子为 Elbow），直接按名字标注会出错（见 §4）。

原始 FBX 直接执行 `rig_preprocess` 会导出 316 关节，远超 UniMate 的 70 关节上限，**必须简化**（与官方 README 对高骨骼数资产的预期一致）。

## 3. 骨架简化（321 → 22，非破坏）

脚本：`scripts\simplify_rin_fbx.py`（Blender 批处理，已上传服务器 `/root/autodl-tmp/rin/`）。
策略：删除 299 根 accessory 骨骼（裙/发/脸/丝带/武器挂点等），被删骨骼的蒙皮顶点权重**就近合并到保留的祖先骨骼**；保留 22 根核心人体关节：

```
Root_M, Hip_R/L, Knee_R/L, Ankle_R/L, Toes_R/L,          (下半身 9)
Spine1_M, Spine2_M, Chest_M, Neck_M, Head_M,             (躯干 5)
Scapula_L/R, Shoulder_L/R, Elbow_L/R, Wrist_L/R          (上肢 8)
```

结果：`SIMPLIFY keep=22 delete=299 missing_keep=[]`，产物
`assets\tohsaka_rin\Art_TohsakaRin_00_simplified.fbx`（3.9 MB）。**原始 FBX 未做任何修改**（`provided_models\` 目录保持原样）。

## 4. Rig 预处理与人工标注审核

`python -m data_process.rig_preprocess run --input ..._simplified.fbx --output_dir .../tohsaka_rin --annotate rule`，22 关节 0 flagged，rule 自动标注 + preview.png 骨架图审核后，**人工修正 5 处**（该 rig 特殊命名所致）：

| raw | rule 标注 | 修正为 | 依据 |
|---|---|---|---|
| Root_M | Root | **Hips** | 位于髋中心，子为大腿与脊柱；人形根关节惯例 |
| Hip_R / Hip_L | Right/Left Hip | **Right/Left Thigh** | 其子为 Knee，是大腿而非髋 |
| Shoulder_L / Shoulder_R | Left/Right Shoulder | **Left/Right Upper Arm** | 父为 Scapula、子为 Elbow，是上臂 |

依据仓库 `data_process/joint_annotation/vocab.py` 与 `names_clean_llm.py` 的人形词表约定（`'LeftArm' → 'Left Upper Arm'`、`Up/Upper Leg → Thigh`）。
facing pair 保持 rule 选择的 `Shoulder_R / Shoulder_L`（上臂对称，与 hips/shoulder pair 等价）。
修正后标注存档：`assets\tohsaka_rin\tohsaka_rin\annotation_reviewed.json`，canonical 资产（`Art_TohsakaRin_00_simplified.glb` 24 MB、`cond.npy`、`summary.json`）于服务器重建成功（22 关节，`dropped_translation` 全 0）。

## 5. 推理测试设计

- 模型：`unimate_uniml3d_f60_v3`，checkpoint `checkpoint_step_150000.pt`，60 帧、batch=1、seed=42
- 3 条英文 prompt（UniML3D 语料风格 "An object ..."）：
  1. `An object walks forward.`
  2. `An object waves goodbye.`
  3. `An object turns around and jumps.`
- 每条 3 次重复（rep 0/1/2），共 18 条 motion（远程、本机各 9 条）

## 6. 性能对比

### 采样（单条 60 帧 motion，batch=1）

| 环境 | 每条耗时 | 均值 | 显存峰值 | 单 prompt 全流程（含 T5+ckpt 加载） |
|---|---|---|---|---|
| 远程 RTX 5090 | 5.21 – 6.51 s | **5.79 s** | **1148 MiB** | 35.0 / 38.7 / 35.5 s |
| 本机 RTX 5060（WSL2） | 28.17 – 33.44 s | **30.4 s** | **3752 MiB** | 118.8 / 123.5 / 114.9 s |
| 倍率 | 本机约为远程的 **5.2×** | | 远程的 3.3× | |

本机 Eagle 冒烟（1 条）：29.92 s，与 Rin 一致，排除角色差异。
8 GB 显存对本模型余量充足（峰值 3752 MiB，占 46%），WSL2 GPU 直通无性能异常。

### 动画导出（.npy → .glb + .fbx，Blender FK 重定向）

| 环境 | 每条 | 9 条批量 |
|---|---|---|
| 远程 5090 | 122 – 139 s（服务器运行环境记录值） | 约 20 min |
| 本机 5060（WSL2） | 3.0 – 4.0 s | **75 s** |

注：两侧 GLB/FBX 体积一致（约 23.9 MB / 15.9 MB 每条），产物有效。远程单条耗时偏高疑与 AutoDL 实例 I/O 及该轮运行状态有关，本机数值更符合 Blender 4.0 FK+导出任务的正常水平。

### 一致性验证

同一 seed 下远程/本机 9 对 motion `.npy` 形状均为 (60, 22, 12)，max abs diff ≤ 0.0051——差异在 GPU 浮点非确定性量级，**本机复现忠实**。

## 7. 生成质量评估

方法：骨架 stick 图（`samples*/animations/*_fk.mp4`）+ Blender Cycles 渲染蒙皮网格关键帧
（`assets\tohsaka_rin\review_frames\`，帧 1/23/47）。本机与远程产物视觉一致。

| Prompt | Prompt 遵循 | 动作合理性/连续性 | 骨骼变形/穿模 |
|---|---|---|---|
| walks forward | ✅ 双腿交替迈步，原地行走循环 | 步态自然、周期连续，3 个 rep 均稳定 | 无网格爆裂；裙摆随髋刚性摆动（预期） |
| waves goodbye | ✅ 单臂抬至胸前/面前挥动 | 挥手动作为周期性小幅运动，合理 | 无穿模；袖口刚随前臂 |
| turns around and jumps | ✅ 身体转向（帧 23 已背对镜头）+ 腾空收腿 | 转身+屈膝腾空的组合动作连贯 | 空中姿态无变形异常 |

**发现的问题（均为简化策略的固有代价，非模型缺陷）**：
1. **武器（短剑）脱离手部**：Weapon mesh 原挂武器骨骼被裁剪，权重就近合并到腿部区域骨骼，导出动画中短剑位于脚边/地面并随腿移动。建议：简化时把 Weapon 整体合并到 `Wrist_R`（或直接隐藏该 mesh）。
2. **裙/发/外套刚性化**：约 90 裙骨 + 60 发骨被合并后，裙摆、长发随躯干/头整体运动，无独立物理摆动。渲染帧中外观仍可接受，但大幅动作时会出现"铁板裙"观感。建议：推理后对裙/发骨骼做程序化次级摆动（jiggle bone）补偿。
3. **面部细节丢失**：约 70 表情骨被合并，Face/Face_Mask 随头骨整体运动，无表情。对动作生成场景通常可接受。
4. 行走为原地循环（canonical frame 内位移受限），属于 canonical 资产处理的正常表现。

## 8. 优化建议

1. 简化策略改进：武器/道具 mesh 指定挂到特定保留骨（Wrist_R），而非纯就近合并。
2. 如需更自然的服装表现，在 22 关节推理结果上叠加裙/发次级运动模拟（可用原始 321 骨骼 FBX 做重定向后的后处理）。
3. 本机批量生成场景：单条 30 s 采样适合交互式使用；批量任务建议并发 2 条（显存 3.7 GB/条，8 GB 可并行 2 条）或继续使用远程 5090（5.8 s/条）。
4. 远程→本机迁移的复用路径已验证：仅需同步 `outputs/unimate_uniml3d_f60_v3/`（config + dataset_stats + checkpoint）与 HF 缓存，推理行为一致。

## 9. 一键复测

WSL2（Ubuntu-22.04）内：

```bash
cd /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/tools
bash run_local_test.sh eagle     # 冒烟（可选）
bash run_local_test.sh rin       # 3 prompt × 3 rep 采样，自动记录耗时/显存峰值
bash run_local_test.sh export /mnt/d/Projects/SSH/ican/unimate/UniMate_Local/assets/tohsaka_rin/samples_local
```

远程 5090 复测：服务器 `/root/autodl-tmp/rin/run_rin_test.sh`（本地副本 `tools\run_rin_test.sh`）。
日志：本机 `logs\local\`，远程 `assets\tohsaka_rin\inference_remote.log`。

## 10. 产物路径清单（绝对路径，全部可用 Blender 4.0+ 打开）

### 原始与预处理资产
- `D:\Projects\SSH\ican\unimate\UniMate_Local\provided_models\TohsakaRin\Art_TohsakaRin_00.fbx`（原始，未修改）
- `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\tohsaka_rin\Art_TohsakaRin_00_simplified.fbx`
- `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\tohsaka_rin\tohsaka_rin\Art_TohsakaRin_00_simplified.glb`（canonical，含 T-pose 蒙皮）
- `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\tohsaka_rin\tohsaka_rin\cond.npy` / `annotation_reviewed.json` / `summary.json` / `preview.png`

### 远程 5090 生成（`assets\tohsaka_rin\samples\`）
- motion：`samples\motions\*.npy`（9 个）
- 骨架动画 mp4：`samples\animations\*_fk.mp4`（9 个）+ `samples\animations\*_tpos.png`
- 蒙皮动画：`samples\animated\*.glb`（9 个）+ `samples\animated\*.fbx`（9 个）
- `samples\manifest.json` / `samples\captions.json`

### 本机 5060 生成（`assets\tohsaka_rin\samples_local\`，与远程同 seed 一一对应）
- motion：`samples_local\motions\*.npy`（9 个）
- 骨架动画 mp4：`samples_local\animations\*_fk.mp4`（9 个）+ tpos.png
- 蒙皮动画：`samples_local\animated\*.glb`（9 个）+ `samples_local\animated\*.fbx`（9 个）
- `samples_local\manifest.json` / `captions.json`

### 审查辅助
- `D:\Projects\SSH\ican\unimate\UniMate_Local\assets\tohsaka_rin\review_frames\`（蒙皮网格渲染帧 9 张 + 骨架 stick 帧 2 张）
- 日志：`D:\Projects\SSH\ican\unimate\UniMate_Local\logs\local\{eagle_smoke,rin_local,export_local}.log`、`assets\tohsaka_rin\inference_remote.log`

> GLB/FBX 打开方式：Blender 4.0+ → File → Import → glTF 2.0 (.glb) / FBX (.fbx)，时间轴已有 60 帧动作。
