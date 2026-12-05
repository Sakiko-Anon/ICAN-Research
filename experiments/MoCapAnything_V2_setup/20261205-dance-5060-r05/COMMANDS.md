# 20261205-dance-5060-r05 运行命令与复现步骤

```bash
# 1. 启动兼容 FFmpeg 9 (-fps_mode) 的本机服务
bash scripts/start_demo.sh

# 2. 通过 Gradio 请求 dance/n2.mp4 前 3 秒到 Jaguar 并校验音视频输出
python ../20261205-local-delivery-5060-r04/scripts/verify_web.py --dance outputs/dance
```
