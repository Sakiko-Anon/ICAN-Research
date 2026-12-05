# 20261205-zoo-smoke-5060-r01 运行命令与复现步骤

在 WSL2 Ubuntu-22.04 中执行：

```bash
# 1. 运行 Zoo Jaguar 单样例推理与三栏骨架渲染
wsl -- bash /mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01/scripts/run.sh zoo 'Jaguar#Jaguar-Run_y60.mp4'

# 2. Windows Blender 4.5.10 回读 BVH 骨骼与曲线
# 详见 scripts/blender_readback.py 与 logs/zoo-blender-readback.log

# 3. 校验输出数组与视频解码
python scripts/verify_run.py
```

> 复现注意：请勿原地覆盖本轮输出，新建 r0X 目录并设置 `MOCAP_RUN_DIR` 后执行。
