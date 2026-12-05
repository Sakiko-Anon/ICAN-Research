# 20261205-local-delivery-5060-r04 运行命令与复现步骤

```bash
# 1. 运行带角色绝对路径的 Zoo Jaguar 实纹理推理与渲染
bash scripts/run_zoo.sh

# 2. 启动本机 Gradio Web Demo（监听 127.0.0.1:7860）
bash scripts/start_demo.sh

# 3. 验证 Gradio 推理与下载 ZIP (NPY/BVH/GLB/MP4)
python scripts/verify_web.py outputs/web
```

Windows PowerShell 启动交互服务：
```powershell
& 'D:\Projects\SSH\ican\MoCapAnything_V2\setup_docs\start-local-demo.ps1'
```
