# video01 首次完整推理失败（5060 / WSL 内存）

时间 Asia/Shanghai。

## 事实

- 启动：2026-12-07 00:04:48，`run_video01.sh` PID 403，python PID 419
- 日志确认：`Using device: cuda`，加载 `video2pos2rot_epoch60.pt`，`Mannequin22#video01: 371 frames -> 推理`
- 采样显存：约 5939 MiB / 8151 MiB（非 CUDA OOM 报错）
- 约 00:06 进程 RSS ~84% of 7.6 GiB WSL 内存
- 约 00:11 bash 记录：`419 Killed`（典型 Linux OOM killer，无 Python traceback）
- 无 `outputs/mav2_raw_video01` 产物
- 当时 `.wslconfig` 未设 `memory=`，WSL MemTotal ≈ 7.6 GiB；Windows 主机物理内存 ≈ 15.6 GiB

## 处置（非截断）

1. 备份 `.wslconfig` → `.wslconfig.bak-20261207-mav2`
2. 设置 `memory=12GB`、`swap=8GB`，`wsl --shutdown` 后核验 WSL Mem ≈ 11 GiB + Swap 8 GiB
3. 不改输入帧数，不设 `eval_seq_len`，重跑相同 `inference_video01.yaml`
4. autodl5090：本机 Clash fake-IP 污染 DNS；经 DoH 得 `106.38.204.136:40128`，直连仍被对端关闭（实例很可能未开机）。尚未作为成功退路。

## 禁止事项遵守

未截断视频、未改用 CPU 冒充 GPU、未覆盖 r05、未改原始视频/FBX。
