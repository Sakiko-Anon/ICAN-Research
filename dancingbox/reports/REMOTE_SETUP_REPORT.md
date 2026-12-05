# DancingBox 远端 RTX 5090 环境准备报告（REMOTE_SETUP_REPORT）

日期：2026-11-22 ｜ 阶段：一（无 GPU 准备）｜ 服务器：AutoDL（ssh -p 40128 root@connect.bjb2.seetacloud.com）

> 当前实例处于**无 GPU 开机**状态。本阶段完成全部不依赖 GPU 的准备工作；未开启 GPU 计费实例，未执行任何 GPU 推理。

## 1. 服务器现状

| 项目 | 实际值 |
|---|---|
| 实例 | autodl-container-1f734ea7eb-7ea5a2ea |
| 系统 | Ubuntu 22.04.5 LTS（内核 5.15.0-119） |
| CPU / 内存 | 208 核 / 754 GB |
| 系统盘 `/` | 30 GB（清理 /tmp 内 16 GB pip 残留后可用约 17 GB） |
| 数据盘 `/root/autodl-tmp` | 50 GB（远端工作区所在；部署后约 30 GB 可用） |
| GPU | 无 GPU 开机状态（nvidia-smi Permission denied，符合预期） |
| **cgroup 限额（无卡模式）** | **内存 2 GB / CPU 0.5 核**（/sys/fs/cgroup 实测；754 GB/208 核为宿主数值）。导致：conda install ffmpeg 被 OOM kill、SAM2 large CPU 侧 torch.load 被 OOM kill、Cycles CPU 渲染慢。开 GPU 后实例恢复完整资源，上述均不影响阶段二 |
| Conda | miniconda3（`/root/miniconda3`），已配置清华镜像 |
| pip | 全局阿里云镜像 + 用户级腾讯镜像 |
| Blender | 4.0.2 已存在：`/root/autodl-tmp/blender-4.0.2-linux-x64/blender` |
| 既有环境 | `unimate5090`（其他项目遗留，未动；其 torch 2.8.0+cu128 证明该源可用） |
| 网络 | github.com、hf-mirror.com 直连可达；`dl.fbaipublicfiles.com` 与 hf-mirror 大文件速度仅 ~150–400 KB/s（弃用，改为本地上传）；学术加速 `/etc/network_turbo` 可用 |
| AutoDL 限制 | SSH 并发/频次受限，频繁连接会 Authentication timeout；脚本已改为单连接批量 + 重试 |

## 2. 远端工作区

```
/root/autodl-tmp/dancingbox/
├── DancingBox/            # 项目代码（含本地全部 compat fix 补丁，已核验）
│   └── step1_bbox/myvideos/008593amraiseArm.mp4   # 官方举臂视频
├── envs/
│   ├── s2motion/          # MoGen 环境（完成并验证）
│   └── s1bbox/            # MoCap 环境（完成并验证）
├── provided_models/
│   ├── CesiumMan/CesiumMan.glb
│   └── Universal Base Characters[Standard]/  （选用 Superhero_Male_FullBody.gltf）
├── scripts/               # 安装/运行/重定向/上传脚本
├── jobs/                  # 后台任务日志（jobs/<name>.log|.rc）
└── smoke/                 # 无 GPU 冒烟测试
```

## 3. 环境配置（两环境均为 Python 3.10）

| 包 | s2motion (MoGen) | s1bbox (MoCap) |
|---|---|---|
| PyTorch | **2.8.0+cu128**（sm_120/Blackwell 兼容） | **2.8.0+cu128** |
| numpy | 1.26.4（<2） | 1.26.4 |
| 关键依赖 | smplx 0.1.28、chumpy 0.70、matplotlib 3.7.5、clip(openai git)、moviepy 1.0.3、imageio-ffmpeg（其 ffmpeg 二进制软链为 env/bin/ffmpeg） | opencv-python、open3d 0.19.0、gradio 5.33.1、hydra-core、scikit-image、plyfile、safetensors、einops、flow-vis、sam2(-e)、co-tracker(-e) |
| 兼容垫片 | sitecustomize.py 恢复 np.float/int/bool/...（与本地一致） | 不需要（numpy<2 原生兼容） |

> 版本选择说明：本地 RTX 5060 用 torch 2.14.1+cu130 验证过全链路；远端选用 torch 2.8.0+cu128（该服务器既有环境已验证此构建可在同镜像下安装运行，cu128 起支持 sm_120）。脚本：`scripts/install_s2motion_remote.sh`、`install_s1bbox_remote.sh`、`fix_s2motion_remote.sh`。

GPU 可见性属于阶段二检查项（`scripts/p2_gpu_check.sh`），本阶段未验证也不声称 GPU 推理能力。

## 4. 预训练权重

| 模型 | 远端位置 | 大小 | 方式 |
|---|---|---|---|
| DancingBox MoGen | DancingBox/step2_motion/ckpt/model.pt | 167 MB | 本地上传（Google Drive 远端不可达） |
| SAM2 large（实际使用） | step1_bbox/sam2/checkpoints/sam2.1_hiera_large.pt | 857 MB | 本地上传 |
| SAM2 tiny/small/base+ | 同目录 | 149/176/309 MB | 本地上传（备用） |
| CoTracker3 offline/online | step1_bbox/co-tracker/checkpoints/*.pth | 97 MB ×2 | 本地上传 |
| Pi3 | step1_bbox/Pi3/model.safetensors | 3.83 GB | 本地上传（本地字节数与官方一致） |
| CLIP ViT-B/32 | /root/.cache/clip/ViT-B-32.pt | 338 MB | 本地上传 |

> 远端直连下载实测过慢（~150 KB/s），全部改为从本地工作区经 SFTP 上传（并行分块 4–6 MB/s）。**完整性核验：远端 8 个权重文件字节数与本地逐一相等**（本地文件已在 RTX 5060 全链路实跑验证，Pi3 字节数 3834909248 与官方一致）。MoGen model.pt 另经 CPU torch.load 实测可加载（255 keys）。SAM2/CoTracker/Pi3 的运行时加载留待阶段二（无卡模式 2 GB 内存无法完整加载大模型，属资源限制而非文件问题）。

## 5. 兼容性补丁（随代码同步，均已在本地 RTX 5060 实测）

1. `plot_script.py`：matplotlib≥3.7 `ax.lines=[]` 只读 → remove() 循环；`Axes3D(fig)` → add_subplot（否则输出空白 mp4）。
2. `testSAM2.py` / `gradio_minimal.py`：硬编码 `/home/yhc/...` → 相对路径 + `SAM2_CHECKPOINT` 环境变量。
3. `run_single_video.py`：`S1BBOX_PYTHON` 环境变量；CoTracker 显式 `--checkpoint`。
4. `pcds2bboxs.py`：`--save_vis` type=bool → str2bool（否则 "False" 被解析为 True 触发 EGL 段错误）。
5. `sitecustomize.py`（环境级，非仓库）：chumpy/MDM 旧代码 numpy≥1.24 别名兼容。

SAM2 标注：复用本地已验证的 `scripts/clicks.json`（obj0=桌面、obj1=人偶躯干、obj2=右臂，含跨部件负样本点，标注于第 0 帧；与采样 interval 无关）。如需人工重标：`python sam2/gradio_minimal.py --work-dir ../results/working_dir_008593amraiseArm --debug`。

## 6. 角色模型检查（数值检查，本地 Blender 4.0.2 headless）

**CesiumMan**（`CesiumMan.glb`，428 KB）：19 骨骼自定义命名（`Skeleton_torso_joint_1/2`、`torso_joint_3`、`Skeleton_neck_joint_1/2`、`Skeleton_arm_joint_L__4_/__3_/__2_`、`leg_joint_L_1/2/3/5`…），手臂为 A-pose（约下垂 30°），蒙皮/材质完整（3273 顶点，19 顶点组）。

**Universal Base Characters**（Quaternius CC0，选用 `Superhero_Male_FullBody.gltf`）：65 骨骼 UE Mannequin 命名（`pelvis/spine_01-03/neck_01/Head/clavicle/upperarm/lowerarm/hand/thigh/calf/foot/ball` + 手指），T-pose，7281 顶点，含眼睛/眉毛独立网格与 PBR 贴图。gltf 引用两张不存在的法线贴图（`T_Hair_1_Normal_png.png`、`T_Eye_Normal_png.png`），仅影响头发/眼睛法线细节，不影响绑定与动画。

## 7. Retargeting 方案与本地验证（重要）

脚本：`scripts/retarget_bvh.py`（Blender 4.x headless）。

方法：
- BVH（SMPL 22 关节：Hips/Spine/Spine1/Spine2/Neck/Head/L-R Shoulder/Arm/ForeArm/Hand/UpLeg/Leg/Foot/Toe）→ 骨骼名映射表（Cesium 19 骨映射 19 项；UBC 映射 22 项，手指保持 rest）。
- **躯干（Hips/Spine/Neck/Head）**：世界空间旋转增量传递（`q_delta = src_pose @ src_rest⁻¹`，`q_tgt = q_delta @ tgt_rest`）。
- **四肢**：逐骨骼方向匹配（目标骨骼指向源对应关节连线方向），自动兼容 A-pose/T-pose 与骨骼轴向差异。
- **Root**：尺度 = 双方髋-踝腿长的比值；对齐首帧最低脚掌高度与髋部 XY（解决 BVH rest 骨架沉底 1.1 m 导致的悬浮问题）。
- 导出 `.blend` + `.glb`（含动画与蒙皮），并用 Cycles（CPU）或 CYCLES_GPU/EEVEE 渲染 preview.mp4；最后**重新导入 GLB** 输出 check.json（action/fcurve 数、帧范围、手部高度采样）。

本地用 RTX 5060 端到端 BVH（30 帧）已完整验证：
- CesiumMan：scale 0.687，GLB 重导入 1 action / 190 fcurves；渲染目检站立、举臂正确、网格跟随无错位。
- UBC Superhero：scale 1.000，GLB 重导入 1 action / 650 fcurves；肢体方向与源骨架逐帧数值一致（四肢方向匹配误差为 0）；躯干前倾与源动作一致（源 MoGen 动作本身前倾低头，非绑定错误）。

## 8. 无 GPU 冒烟测试（远端，已完成 ✅）

- `smoke/rt_cesium/`：远端 Blender 4.0.2 headless + Cycles CPU 跑完整 retarget（导入→映射→烘焙→导出 GLB→渲染 mp4→GLB 重导入校验），结果 **RETARGET_OK**：scale 0.687、19 骨映射、GLB 重导入 1 action / 190 fcurves / 帧 1–30，与本地结果逐项一致（日志 `jobs/rt_smoke.log`）。
- 两环境安装后自检均通过：`s2motion`（torch 2.8.0+cu128 / numpy 1.26.4 / matplotlib 3.7.5 / chumpy / smplx / clip.load ✓ / ffmpeg ✓）、`s1bbox`（torch 2.8.0+cu128 / cv2 4.11.0 / open3d 0.19.0 / gradio 5.33.1 / sam2 / cotracker ✓）。

## 9. 待 GPU 验证项目（阶段二，需用户开启 RTX 5090 后执行）

1. `p2_gpu_check.sh`：nvidia-smi、两环境 torch.cuda、sm_120 识别、4K 矩阵乘实测。
2. `p2_mocap.sh`：Pi3（**interval=1 全帧 123**，失败则记录原始错误后降 interval=2 重试）→ SAM2 → CoTracker3 → bboxs.npy（形状/全零帧校验）。
3. `p2_mogen.sh`：MoGen 生成（prompt "raise one arm"）→ results.npy 校验 → BVH 导出（generated.bvh）→ 骨骼 preview.mp4。
4. `p2_retarget.sh`：CesiumMan 与 UBC 重定向（CYCLES_GPU，失败回退 Cycles CPU）→ .blend/.glb/preview.mp4/check.json。
5. `p2_compare.sh`：四画面同步对比视频 comparison_4way.mp4。
6. 汇总 `FINAL_TEST_REPORT.md` 并同步 `results_5090/` 回本地。

## 10. 复现与运维要点

- 远端后台任务模式：`jobs/<name>.log|.rc`（nohup），本地 `remote_bg.py start|status|log|wait`。
- SSH 限频：避免密集短连接；批量上传用 `upload_many.py`（单连接+重试）。
- 系统盘仅 30 GB：所有环境/缓存/临时文件均放 `/root/autodl-tmp`（TMPDIR、PIP_CACHE_DIR 已配置）。
- conda ffmpeg 安装曾被 OOM kill，已改用 imageio-ffmpeg 自带二进制软链（验证 `ffmpeg -version` 通过）。

## 阶段二补充（2026-11-23，开卡后推理与绑定）

GPU 开启后完成：MoCap（Pi3 interval=1 全帧 73s / SAM2 62s / CoTracker 19s / bbox 26s）、MoGen（28s，10 样本）、双角色绑定（Cesium 415s / UBC 469s，Cycles GPU）、四画面对比视频。期间发现并修复重定向脚本两处缺陷（误删 glTF Z_UP 父节点致骨架世界矩阵改变；BVH rest 基准不一致），改为首帧 T-pose 锚定（retarget_bvh.py v2）。详细结果见 results_5090/FINAL_TEST_REPORT.md。
