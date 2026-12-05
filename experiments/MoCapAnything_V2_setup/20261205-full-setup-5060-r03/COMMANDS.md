# 20261205-full-setup-5060-r03 运行命令与复现步骤

```bash
# 1. 通过平台兼容渲染包装运行 Zoo 样例
BLENDER_BIN=scripts/blender_windows.sh bash ../20261205-zoo-smoke-5060-r01/scripts/run.sh zoo 'Jaguar#Jaguar-Run_y60.mp4'

# 2. 运行 Obj 与 Wild 样例
bash scripts/run_remaining_smokes.sh

# 3. 校验三配置输出与五栏视频
python scripts/verify_run.py
```
