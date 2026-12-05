# 失败与未执行项目

时间均为北京时间。本文件更新到 2026-12-05 13:17 暂停时点。

| 阶段 | 现象与处理 |
| --- | --- |
| Conda 创建 | 初次停止在包准备阶段，以 `CONDA_REGISTER_ENVS=false` 重启后创建完成。预检更新了 `~/.conda/environments.txt` 的 mtime。 |
| PyTorch CUDA 安装 | 索引短暂 SSL EOF，pip 自动重试后装完，CUDA 实算正常。 |
| 样例下载 | 先遇 TLS EOF，后遇 HF Xet HTTP 429（请求 ID `b3bfa468-2e77-442f-99bd-000788438a1e`），约 09:57 停在 1,049/2,645。降低并发并锁定同一 revision 后续下。暂停时 1,466/2,645 文件，约 1.1G。zoo 冒烟前置路径已齐。未换非官方镜像。 |
| 第一次官方 GPU 冒烟（10:25） | `python inference/video2pose2rot.py --config demo/configs/demo_zoo.yaml`，`Using device: cuda`。拉 `briaai/RMBG-1.4` 时对 `us.aws.cdn.hf.co` 出现 `ConnectionError`，退出码 1。显存采样峰值 3342/8151 MiB，非 OOM。无推理产物。见 `logs/smoke-zoo.log`。 |
| Codex 会话 | resume 会话在 10:30 后卡在自身 API 重连，10:52 结束该会话，`CODEX_PROCESS_EXIT=killed_by_executor`。另一次 smoke2 因 Codex API 失败，`CODEX_PROCESS_EXIT=1`。 |
| 直连 HF 重试（约 11:06–11:27） | 取消死代理 `127.0.0.1:10808` 后，直连仍多次 ReadTimeout / Connection reset。RMBG incomplete 持续 0 字节超过数分钟，于 11:27:29 结束该卡住冒烟进程。 |
| 经 7890 访问官方 HF | 使用本机可用代理 `127.0.0.1:7890`（`pre_hf=200`），未用非官方镜像。RMBG-1.4 完整下完，`RMBG_EXIT=0`（约 12:23）。 |
| dinov2-large | `model.safetensors` 已完整（1,217,522,888 字节）。暂停时正在下 `pytorch_model.bin`，incomplete 为 0 字节并已保留。无 `DINO_EXIT`。不是登录拒绝，也不是 OOM。 |
| 第二次官方冒烟 | 未启动。等待 dinov2 快照完整。Master 于 13:17 要求暂停，相关进程已结束。 |
| Blender 渲染 | 未启动。4.0.2 版本检查此前可执行。 |
| 推理产物 | 暂停时仍没有 pose NPY、旋转 NPY、BVH 或骨架视频，无 `demo_outputs`。 |
| 13:17 暂停 | 按要求结束 pid 763 / 1307 / 1308，保留全部文件与日志，未删除覆盖，未另开新任务。 |

不把失败标成 PASS，不把 CPU 跑通写成 GPU 搭建成功。
