# 20261205-local-delivery-5060-r04 · MoCapAnything V2 本机搭建与 Web Demo 验证

> 状态：`运行完成` | 模块：`MoCapAnything V2` | 任务 ID：`T-006` | 研究问题：`RQ-006`

## 1. 实验目标

修复 Windows Blender 角色漫反射贴图路径问题并复核 Jaguar 实纹理五栏成片，同时启动本机 Gradio Web Demo 完成代表性推理与 NPY/BVH/GLB 下载包验证。

## 2. 实验状态

- 技术链路：`completed（运行完成；Zoo Jaguar 实纹理复跑与本机 Gradio 网页推理、ZIP 下载包核验均通过；首次 Dance 请求因 FFmpeg 9 移除 -vsync 失败，已增配兼容包装并转 r05 复验）。`
- 动作质量 / 验收边界：Jaguar 双视角网格恢复豹纹漫反射贴图并完成 34 帧五栏解码；Gradio 返回 HTTP 200 且下载 ZIP 与本机 SHA-256 一致（含有限值 NPY、BVH、骨架 GLB、蒙皮 GLB 与预览 MP4）；预览 15 FPS 与 BVH 约 30 FPS 跨模块须对齐时间轴，研究精度验收留在飞书。

## 3. 执行环境

- WSL2 Python 3.10.22
- PyTorch 2.9.0+cu128
- Gradio 5.49.1
- Windows Blender 4.5.10 (角色绝对路径包装)
- NVIDIA RTX 5060 Laptop GPU
- SAM2.1 Hiera Base Plus (b7320756a13354e7530a63935656d35b2f91a290 预载)
- seed 42
- 上游代码版本：`c99fb22c2f6001958c73c197065322b98ca0b93b`

## 4. 实验流程

1. 通过 scripts/blender_windows.sh 将 --character-folder 转为绝对路径并复跑 Jaguar CLI 推理渲染
2. 同帧对照确认恢复豹纹漫反射贴图且 34 帧五栏成片完整解码
3. 通过 scripts/start_demo.sh 在 127.0.0.1:7860 启动本机 Gradio（加载 72 Zoo 正面/72 侧面/19 Obj 参考与 SAM2）
4. 运行 scripts/verify_web.py 完成 Jaguar 34 帧推理及 HTTP ZIP/NPY/BVH/GLB 校验
5. 首次 Dance 请求遇 FFmpeg 9 -vsync 错误后补充 scripts/ffmpeg_compat.sh 包装

## 5. 阶段结果

| 阶段 | 结果 | 证据 |
|---|---|---|
| Jaguar 实纹理 CLI 推理与五栏校验 | 通过（fully_verified=1，恢复豹纹贴图） | `experiments/MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/verification.json` |
| 本机 Gradio 服务与 Jaguar 下载包校验 | 通过（HTTP 200，ZIP SHA-256 一致，6 项导出完整） | `experiments/MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/logs/web-verification.log` |
| 首次 Dance Anything 请求 | 失败（FFmpeg 9 退出码 8，不识别 -vsync） | `experiments/MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/logs/dance-verification.log` |

## 6. 最终产物

### 仓库内主要产物与指标路径
- `experiments/MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/outputs/zoo/Jaguar-final.mp4`：Jaguar 实纹理五栏成片 (2000×400，34 帧)
- `experiments/MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/outputs/web/mocapanything_Jaguar.zip`：Gradio 网页导出完整动画包 (NPY/BVH/GLB/MP4)
- `experiments/MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/outputs/web/Jaguar_mesh.glb`：Web 导出蒙皮 GLB
- `experiments/MoCapAnything_V2_setup/20261205-local-delivery-5060-r04/outputs/web/Jaguar_skeleton.glb`：Web 导出骨架 GLB

### 飞书云盘大文件档案
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/NyC8f6PpblVV00dtLrJcKNQjnAg)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261205-local-delivery-5060-r04_outputs_full_part01.zip` | 8.07 MB (8,458,380 B) | `31bbda19f314c8f15c4b102ca350316ddc70855f09691c3de499c32c83afcc4b` | [下载](https://gcntfe9jqoe9.feishu.cn/file/ICIMbw5TYoHpHzxLyXhcEjJ0nGe) |
| `20261205-local-delivery-5060-r04_outputs_full_part02.zip` | 5.99 MB (6,278,922 B) | `2e86f3528fcc59077ef54992c00b17cdbfc46318f91cee81aab2695c89732cd8` | [下载](https://gcntfe9jqoe9.feishu.cn/file/ZZ5GbflOOocFRzxKgm2cAt93nfd) |
| `Jaguar-final.mp4` | 168.4 KB (172,414 B) | `71cc81750edf473c760710c3453ca29bee828c136b6b25b4f0ae34dbefc63667` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Ml3ZbAIlkoz1Mvx11jmcONenn6c) |
| `Jaguar_mesh.glb` | 2.19 MB (2,294,756 B) | `f4e0d98fc81e1ae8ed0939d9d8a665e09cdea56add6f8db7760d627d5cd984d2` | [下载](https://gcntfe9jqoe9.feishu.cn/file/RsRMbhFLaodZPRxeo5ncZwXPntn) |
| `Jaguar_req455184073_final.mp4` | 148.3 KB (151,857 B) | `5a9e9b6859a3f5f0c4c57c80522ae193ff627d473ad3c3b3849297b7b22f18ca` | [下载](https://gcntfe9jqoe9.feishu.cn/file/XwKubu5uqoKAGixGw0kcas9cnqf) |
| `Jaguar_skeleton.glb` | 65.8 KB (67,340 B) | `5d1a722a050a8fb467b81827cccaf7b9305087662396d34e69a5ea3ab2be95b6` | [下载](https://gcntfe9jqoe9.feishu.cn/file/HTbPbh1IjoTvgyxovgYcF6itnVe) |
| `mocapanything_Jaguar.zip` | 1.81 MB (1,895,695 B) | `c3584e9bd2fcdaa8c193099f105705d57d47f0e7b0af37d047690c9c4617964a` | [下载](https://gcntfe9jqoe9.feishu.cn/file/VLfWby2gPobm6XxZyZOchVt0nuh) |

## 7. 预览链接

### Jaguar 恢复豹纹漫反射贴图五栏对比帧

![Jaguar 恢复豹纹漫反射贴图五栏对比帧](outputs/zoo/Jaguar-preview.png)

### Jaguar 纹理局部对照预览

![Jaguar 纹理局部对照预览](outputs/zoo/Jaguar-texture-preview.png)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md)
- [复现命令](COMMANDS.md)
- [运行配置](run.json) · [实验清单](manifest.json) · [核验结果](verification.json)
