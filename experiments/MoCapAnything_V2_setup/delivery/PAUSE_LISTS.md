# 暂停清单（20261205-mocapanything-v2-setup）

- 暂停时点：2026-12-05 13:17:05–13:17:09 CST（Asia/Shanghai, UTC+8）
- 核对时点：2026-12-05 13:17:22 CST，以 ican 本机（machineId `c34a94d1-a57d-491d-88ca-f9259b1f5a6e`）现场文件与进程为准
- 依据：Master 经小此要求立刻暂停；已结束本任务相关进程，保留全部已有文件与日志，未删除、未覆盖、未另开新任务、未自行恢复、未自行验收、未联系芙莉莲
- 停手记录：`/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/logs/pause_stop_20261205-131705.log`

停手前仍在运行、已结束的进程：

- pid 763 `bash .../scripts/run_direct_smoke_proxy7890.sh`（已运行约 1 小时 49 分）
- pid 1307 `python .setup_work/hf-retry-resume.py download facebook/dinov2-large --max-workers 1`（已运行约 53 分）
- pid 1308 `tee logs/hf-dinov2-proxy7890.log`

13:17:09 后复查：上述进程均已退出，无残留 `codex exec` / `video2pose2rot` / 本任务下载进程。0 字节的 `pytorch_model.bin` 断点文件已原样保留。

---

## 一、已完成（已做完且可核验）

1. **官方仓库 checkout**  
   路径：`D:\Projects\SSH\ican\MoCapAnything_V2\`（WSL `/mnt/d/Projects/SSH/ican/MoCapAnything_V2`）。  
   HEAD：`c99fb22c2f6001958c73c197065322b98ca0b93b`（2026-09-04 16:43:25 +0800，`Merge pull request #42 from begininvoke/redgem/security-fix-c15d514e`）。  
   origin fetch/push：`https://github.com/phongdaot/MocapAnything.git`。分支 `main` 跟踪 `origin/main`。  
   已跟踪官方文件干净；未跟踪目录仅有本任务写入的 `.setup_work/` 与 `setup_docs/`。依据：`git rev-parse`、`git remote -v`、`git status --porcelain`、`git log -1`。

2. **独立 conda 环境**  
   名称 `mocapanything_v2`，前缀 `/home/felix/miniconda3/envs/mocapanything_v2`。Python 3.10.22，PyTorch `2.9.0+cu128`，CUDA 12.8，`torch.cuda.is_available() == True`，设备名 `NVIDIA GeForce RTX 5060 Laptop GPU`。此前 CUDA 矩阵乘法实算通过（`logs/cuda-validation.log`）。包锁定见 `setup_docs/env_lock.txt`。未把依赖装进、也未改 `unimate` 环境。

3. **官方 V2 主权重**  
   `checkpoints/video2pos2rot_epoch60.pt`，463,907,650 字节，SHA-256 `f201f553225e937c743486db05c1edf10af37dce096d0c0e8722dda90de0b28f`（13:17 现场重算与 09:52 记录一致）。来源仓库 `kehong/MoCapAnythingV2-weights`，revision `4b8c28e69aea9e39610264818d83153d59219bd6`（见早期下载日志 `logs/hf-weights.log` / `checkpoint-sha256.log`）。

4. **官方 demo 冒烟前置数据（zoo 配置所需路径）**  
   下列路径均存在：`demo/data/zoo1030`、`demo/data/zoo1030/cache/__mesh2pose1002_species_scale_cache.pkl`、`demo/data/zoo1030/characters_fix_facezplus`、`demo/data/zoo1030/bvh`、`demo/data/zoo1030/species_info_dict.npy`、`demo/data/inputs/nbg_zoo`。  
   `nbg_zoo` 五条官方视频：`Dog-2#DOG-SwimIdle_y30.mp4`、`Eagle#Eagle-Landing_y15.mp4`、`Hamster#Hamster-RollAttack_y60.mp4`、`Horse#HorseALL-FeetUp_y30.mp4`、`Jaguar#Jaguar-Run_y60.mp4`。  
   完整官方样例快照 `kehong/MoCapAnythingV2-data-sample`（revision `1a0a2db97229c797b0cd5964f4fb1b1436490aae`）仍不完整：不含 `.cache` 计 1,466 个文件，约 1.1G；不是约 25 GB 的完整训练集。

5. **官方 RMBG-1.4 权重已下完**  
   缓存：`/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf/hub/models--briaai--RMBG-1.4`。41 个文件，0 个 incomplete，合计 1,684,431,582 字节。`model.pth`、`model.safetensors`、`pytorch_model.bin`、`onnx/model.onnx` 均在 snapshot 中。日志标记 `RMBG_EXIT=0`（约 12:23，见 `experiments/MoCapAnything_V2_setup/logs/direct_smoke_proxy7890_20261205-112742.log`）。

6. **禁区未改、未越权下载/安装**  
   `logs/protected-diff.log`：`Three protected directory metadata inventories match.`（`dancingbox`、`unimate`、`experiments/Box2Unimate_A`）。未下载完整训练集，未安装 TripoSG / SAM2，未训练，未使用远程 5090，未启动下一阶段实验。

7. **Blender 可用性（渲染非硬性通过条件）**  
   本机 Blender 4.0.2 的版本检查此前通过（`logs/blender-version.log`）。渲染未启动。

8. **必须转述的官方说明（文档事实，非本机新测指标）**  
   本仓库是方法的 clean reimplementation，不是产出论文实验的原始研究代码。官方 RUN.md：Zoo-Unseen 约 19.6°（发布权重写 19.58°），论文为 6.54°，不得把仓库数字当成论文数字。

---

## 二、阻塞（暂停时卡住的事项）

**暂停当下卡在：** 官方 `facebook/dinov2-large` 快照尚未下完，因此官方 `video2pose2rot` 冒烟在 RMBG 补齐后仍未重新跑通；无 pose / 旋转 / BVH / `demo_outputs`。不是 OOM。不是 Hugging Face 登录或 403 拒绝。

现场依据（13:17:22）：

- `model.safetensors` 已完整落地，1,217,522,888 字节（blob `399fba97…`）。`config.json`、`preprocessor_config.json`、`README.md`、`.gitattributes` 已在。
- 正在下的 `pytorch_model.bin`（blob `8320e477…`）在暂停时只有 0 字节的 `.incomplete`，已原样保留。日志 `hf-dinov2-proxy7890.log` 最后进度约 13:13：`Fetching 6 files: 83%|… 5/6` 后开始下载 `pytorch_model.bin`。没有 `DINO_EXIT` 或 `SMOKE_EXIT`。
- 13:17 停手是执行 Master 的暂停要求，不是该下载自己报错退出。

此前已发生、并已尝试过的阻塞（按时间）：

1. **官方 data-sample 下载不稳定**：TLS EOF，随后 HF Xet HTTP 429（请求 ID `b3bfa468-2e77-442f-99bd-000788438a1e`，约 09:57 停在 1,049/2,645）。降低并发并锁定同一 revision 后续下，zoo 前置路径后来补齐；完整快照仍为 1,466/2,645。未换非官方镜像，未登录绕过。
2. **第一次官方 GPU 冒烟失败（10:25）**：命令 `python inference/video2pose2rot.py --config demo/configs/demo_zoo.yaml`，日志有 `Using device: cuda`；在 `BriaRMBG.from_pretrained` 拉取 `briaai/RMBG-1.4` 时对 `https://us.aws.cdn.hf.co/...` 出现 `ConnectionError`，推理退出码 1。整卡已用显存采样峰值 3342/8151 MiB（采样 200 ms），**非 OOM**，无推理产物。见 `logs/smoke-zoo.log`、`logs/smoke-exit-code.log`。
3. **Codex 自身 API 中断**：`codex exec -s danger-full-access` 在 10:30 之后长时间 `Reconnecting... waiting for network` / `failed to refresh available models`，无 `CODEX_PROCESS_EXIT`；10:52 仅结束该卡住会话，日志记 `CODEX_PROCESS_EXIT=killed_by_executor`。另一次 Codex smoke2 因自身 API 失败，`CODEX_PROCESS_EXIT=1`。
4. **本机代理与直连 HF 均出过问题**：历史死代理 `127.0.0.1:10808` 导致 `ProxyError` / 连接超时。取消该死代理后，直连 `huggingface.co` 仍多次 `ReadTimeout` / `Connection reset by peer`。11:27 因 RMBG incomplete 持续 0 字节，结束卡住的直连冒烟后，改用经验证可访问官方站点的本机代理 `127.0.0.1:7890`（`pre_hf=200`），仅用于授权的官方 Hugging Face 下载，未用非官方镜像。此后 RMBG 完整下完（`RMBG_EXIT=0`），dinov2 的 `model.safetensors` 也已下完。

---

## 三、待完成（仅在 Master / 小此授权恢复后，按优先级）

当前**不得自行恢复**。若之后授权继续，建议顺序如下。

1. **补全官方 `facebook/dinov2-large` 快照**：续下同一官方仓库，复用已有缓存；处理暂停留下的 0 字节 `pytorch_model.bin` incomplete；确认 snapshot 完整后再冒烟。不要重新下载已完整的 RMBG-1.4 与 dinov2 `model.safetensors`。
2. **重跑官方 GPU 冒烟**：`python inference/video2pose2rot.py --config demo/configs/demo_zoo.yaml`。若 5 条序列 OOM，改为该配置中的单条官方样例并写明原因；若仍 OOM，记录命令、报错与显存峰值后停止。禁止把 CPU 跑通写成 GPU 搭建成功。禁止改用 5090。
3. **归档推理产物或失败证据**：成功则核验 pose / 旋转 / BVH（骨架视频与 Blender 渲染为加分项，渲染失败不得把整个搭建标成失败）。失败则完整保留日志，不得标成 PASS。
4. **（可选，优先级低于冒烟）** 视需要补全 `kehong/MoCapAnythingV2-data-sample` 剩余文件（现 1,466/2,645）。zoo 冒烟前置路径已经齐，此项不是重跑冒烟的前置条件。
5. **按冒烟最终结果更新** `SETUP_REPORT.md`、`FAILURES.md`、`commands.md`、`SHA256SUMS.txt`、`ON_MACHINE_PATHS.md`，并同步本机 delivery 与共享复核目录，再把证据交给小此。不要自行宣布验收，不要联系芙莉莲。
