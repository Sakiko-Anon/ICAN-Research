# MoCapAnything V2 本机搭建与冒烟报告

任务 `20261205-mocapanything-v2-setup`。时间均为北京时间（UTC+08:00）。

**状态（2026-12-05 13:17 CST）：已按 Master 要求立刻暂停。部分成功，官方冒烟未完成，不以 PASS 论。未自行恢复，未自行验收。**

本仓库是方法的 **clean reimplementation**，不是产出论文实验的原始研究代码。官方 RUN.md：Zoo-Unseen 约 19.6°（发布权重写 19.58°），论文表 1 为 6.54°，不得把仓库数字当成论文数字。

## 仓库与环境

- 仓库位于 `/mnt/d/Projects/SSH/ican/MoCapAnything_V2`，HEAD 为 `c99fb22c2f6001958c73c197065322b98ca0b93b`。origin 的 fetch/push 均为 `https://github.com/phongdaot/MocapAnything.git`。`main` 跟踪 `origin/main`。13:17 复查：已跟踪官方文件干净；未跟踪目录仅 `.setup_work/`、`setup_docs/`。
- 独立环境位于 `/home/felix/miniconda3/envs/mocapanything_v2`，Python 3.10.22，PyTorch 2.9.0+cu128，CUDA 12.8 可用，设备为 NVIDIA GeForce RTX 5060 Laptop GPU。此前 CUDA 矩阵乘法实算通过。锁定信息见 `env_lock.txt`。未改 `unimate` 环境。
- 暂停时 `nvidia-smi` 整卡约 3066/8151 MiB，无本任务计算进程。

## 下载范围

- `kehong/MoCapAnythingV2-weights`：主权重 `checkpoints/video2pos2rot_epoch60.pt`，463,907,650 字节，SHA-256 `f201f553225e937c743486db05c1edf10af37dce096d0c0e8722dda90de0b28f`（13:17 现场重算一致），revision `4b8c28e69aea9e39610264818d83153d59219bd6`。
- `kehong/MoCapAnythingV2-data-sample` 至 `demo/data/`，revision `1a0a2db97229c797b0cd5964f4fb1b1436490aae`。暂停时不含 `.cache` 计 1,466 个文件，约 1.1G。`demo_zoo.yaml` 所需 `zoo1030`（scale cache / characters / bvh / species_info）与 `inputs/nbg_zoo` 五条官方视频已齐。完整 2,645 文件快照未下完。
- `briaai/RMBG-1.4` 已完整：缓存 `/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf/hub/models--briaai--RMBG-1.4`，41 个文件，0 个 incomplete，1,684,431,582 字节，`RMBG_EXIT=0`（约 12:23）。
- `facebook/dinov2-large` 未下完：`model.safetensors` 已完整 1,217,522,888 字节；`pytorch_model.bin` 在暂停时仅有 0 字节 `.incomplete`（已保留）。无 `DINO_EXIT`。
- 下载官方 Hugging Face 时：死代理 `127.0.0.1:10808` 不可用；直连多次超时/重置后，改用本机可用代理 `127.0.0.1:7890` 访问官方源（`pre_hf=200`），未用非官方镜像，未设 `HF_HUB_OFFLINE=1`。
- 未下载约 25 GB 完整训练集，未安装 TripoSG、SAM2 或 Gradio，未训练、未用 RTX 5090、未启动下一阶段实验。

## 冒烟与渲染

已执行过一次官方入口：

```bash
python inference/video2pose2rot.py --config demo/configs/demo_zoo.yaml
```

- 10:25 第一次：日志 `Using device: cuda`；拉 RMBG-1.4 时 HF CDN `ConnectionError`，退出码 1；显存采样峰值 3342/8151 MiB，非 OOM；无 `demo_outputs`。
- RMBG 补齐后，原计划在 dinov2 下完后由 `run_direct_smoke_proxy7890.sh` 自动重跑同一命令。13:17 暂停时 dinov2 快照未完，重跑未开始。仍无 pose NPY、旋转 NPY、BVH 或骨架视频。
- Blender 4.0.2 版本检查此前可通过，渲染未触发。官方五条 Zoo 配置未改成自制视频。

## 写入范围与旁证

- 未向 `dancingbox`、`unimate`、`experiments/Box2Unimate_A` 写入。`logs/protected-diff.log` 记录三份元数据清单一致。
- 暂停操作只结束本任务相关进程，未删除或覆盖已有文件。停手日志：`../experiments/MoCapAnything_V2_setup/logs/pause_stop_20261205-131705.log`。
- 三份清单见 `PAUSE_LISTS.md`。原件与副本位于本仓库 `setup_docs/`、本机 `experiments/MoCapAnything_V2_setup/delivery/`，以及共享目录 `/workspace/research-team/experiments/20261205-mocapanything-v2-setup/`。

下一步须等 Master / 小此授权后再恢复，不自行继续。
