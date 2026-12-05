# 20261205-full-setup-5060-r03 · Zoo、Obj、Wild 官方样例端到端验证

> 状态：`运行完成` | 模块：`MoCapAnything V2` | 任务 ID：`T-006` | 研究问题：`RQ-006`

## 1. 实验目标

端到端验证官方 Zoo、Obj、Wild 三种配置各一条样例的推理、BVH 导出与 Windows Blender 4.5.10 五栏成片渲染。

## 2. 实验状态

- 技术链路：`completed_with_render_notes（运行完成；三条配置退出码均为 0，均完成五栏 2000×400 视频渲染与校验，但 Jaguar 网格因相对贴图路径未加载而呈粉色）。`
- 动作质量 / 验收边界：Zoo (34 帧)、Obj (52 帧)、Wild (60 帧) 均产出有限值 NPY、同帧数 BVH 及完整解码的五栏成片（15 FPS 预览 vs 约 30 FPS BVH）；Wild 无 GT，日志零误差为预测占位不可作精度依据；动作精度与研究验收留待独立复核，Jaguar 贴图在 r04 复核。

## 3. 执行环境

- WSL2 Ubuntu 22.04
- Python 3.10.22
- PyTorch 2.9.0+cu128
- Gradio 5.49.1 (已安装并锁定 env-lock.txt)
- Windows Blender 4.5.10 (经平台兼容临时脚本包装)
- NVIDIA RTX 5060 Laptop GPU
- seed 42
- 上游代码版本：`c99fb22c2f6001958c73c197065322b98ca0b93b`

## 4. 实验流程

1. 安装 Gradio 5.49.1 等 Web 依赖并锁定 env-lock.txt
2. 通过 scripts/blender_windows.sh 生成临时渲染脚本（将 split('/')[-1] 改为 os.path.basename）且不修改上游仓库
3. 依次运行 Zoo (Jaguar)、Obj (97e2fc5c…)、Wild (Pirrana_Act1) 推理与双视角网格渲染
4. 运行 verify_run.py 校验三个配置的 NPY、BVH 及全部 6 路视频（含 2000×400 五栏成片）

## 5. 阶段结果

| 阶段 | 结果 | 证据 |
|---|---|---|
| Zoo (Jaguar, 34 帧) 端到端校验 | 通过（fully_verified=1，退出码 0，网格呈粉色） | `experiments/MoCapAnything_V2_setup/20261205-full-setup-5060-r03/logs/zoo-verification.json` |
| Obj (97e2fc5c…, 52 帧) 端到端校验 | 通过（fully_verified=1，退出码 0） | `experiments/MoCapAnything_V2_setup/20261205-full-setup-5060-r03/logs/obj-verification.json` |
| Wild (Pirrana_Act1, 60 帧) 端到端校验 | 通过（fully_verified=1，退出码 0） | `experiments/MoCapAnything_V2_setup/20261205-full-setup-5060-r03/logs/wild-verification.json` |

## 6. 最终产物

### 仓库内主要产物与指标路径
- `experiments/MoCapAnything_V2_setup/20261205-full-setup-5060-r03/outputs/zoo/results/demo_zoo/nbg_zoo/Jaguar#Jaguar-Run_y60_final.mp4`：Zoo Jaguar 五栏成片 (2000×400，34 帧)
- `experiments/MoCapAnything_V2_setup/20261205-full-setup-5060-r03/outputs/obj/results/demo_obj/nbg_obj/97e2fc5c-50e4-5199-8632-99fa7160b126#97e2fc5c-50e4-5199-8632-99fa7160b126_y30_final.mp4`：Obj 五栏成片 (2000×400，52 帧)
- `experiments/MoCapAnything_V2_setup/20261205-full-setup-5060-r03/outputs/wild/results/demo_wild/nbg_wild/Pirrana#Pirrana_Act1_final.mp4`：Wild Pirrana 五栏成片 (2000×400，60 帧)

### 飞书云盘大文件档案
- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/NhNLfN2gplXtOrdM20jcPHLdnuf)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261205-full-setup-5060-r03_outputs_all_part01.zip` | 6.79 MB (7,118,050 B) | `622f12fcf8a2d4ff0c9f9a7ff5f874ac153b49c6a445acc97502f858fa296122` | [下载](https://gcntfe9jqoe9.feishu.cn/file/LgAUb1q1XozbQkxsCmScbiyrncf) |
| `20261205-full-setup-5060-r03_outputs_all_part02.zip` | 5.45 MB (5,714,610 B) | `5e3618079b80d27dd0c41d4834212799a69771b1ee43cd664b187f633aa460ce` | [下载](https://gcntfe9jqoe9.feishu.cn/file/KMBGb0MuroqqOYxvcOvcwoE8nUd) |
| `20261205-full-setup-5060-r03_outputs_all_part03.zip` | 6.12 MB (6,413,542 B) | `10a0d0f7b22e178df9bb08c1be1193e85d7d7906f982477888af094cf27617e4` | [下载](https://gcntfe9jqoe9.feishu.cn/file/UBwUbWW9So2cOrxOAVKcVBVXng8) |
| `20261205-full-setup-5060-r03_outputs_all_part04.zip` | 5.45 MB (5,716,374 B) | `29097cf90aee68c24c62848e277d53eb0dea318bb972b11e9ecdf0139c845f16` | [下载](https://gcntfe9jqoe9.feishu.cn/file/IORNbaZxyoV6OgxvLbrcn2NUnuc) |
| `20261205-full-setup-5060-r03_outputs_all_part05.zip` | 5.46 MB (5,724,917 B) | `afb7e36bf8b5314ac2316802d0665b7d5feb5e99907a22343c8045428644feeb` | [下载](https://gcntfe9jqoe9.feishu.cn/file/DV8GbaafdoQyNmxK4Anci9OJnSe) |
| `20261205-full-setup-5060-r03_outputs_all_part06.zip` | 9.03 MB (9,473,019 B) | `a3637de4a338aed72dda3ec12af5f544f4d41f9d88785ffb767267da12ef1b99` | [下载](https://gcntfe9jqoe9.feishu.cn/file/I5i7bpKGkonFB0xhH0fcL96Mnrh) |
| `20261205-full-setup-5060-r03_outputs_all_part07.zip` | 6.04 MB (6,337,584 B) | `a563a497700c88e06c7e23bc65c58ada53bd4776a6e970c96f86b8dca06e5be3` | [下载](https://gcntfe9jqoe9.feishu.cn/file/VvQGbFFHPobS3IxiSZ1cAe2xnng) |
| `20261205-full-setup-5060-r03_outputs_all_part08.zip` | 5.40 MB (5,661,132 B) | `7876088fbe7678c6584af3c198806db7fdfa5e37b7b3f7d261640daa59f5dbc0` | [下载](https://gcntfe9jqoe9.feishu.cn/file/NUX9bWUIvooxZSxqcz7cUoNHn1f) |
| `Obj_97e2fc5c_final.mp4` | 264.1 KB (270,454 B) | `49dad7a68b8f36f93f3dc6ef3b096298db55c1cd81ee190e329e6b0edd56935a` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Xn2AbmINTohxhVxHbmvcehsWnDb) |
| `Wild_Pirrana_Act1_final.mp4` | 268.6 KB (275,018 B) | `7bb2eda05154941346c22a9e4f8328d75a5d0ca081c2e2484f1a00191c74641c` | [下载](https://gcntfe9jqoe9.feishu.cn/file/VbsYbOkYUoI2dexYAqYc9U8Anhf) |
| `Zoo_Jaguar_final.mp4` | 155.9 KB (159,645 B) | `f53b64d6a07136bdeeeacaaae021a58e09da8eadf9bc1e30d7a54b2e51f2ea75` | [下载](https://gcntfe9jqoe9.feishu.cn/file/QnHtbzf78olsQyxmuA4cVs1vnMf) |

## 7. 预览链接

### Jaguar 五栏渲染帧（相对路径致网格呈粉色）

![Jaguar 五栏渲染帧（相对路径致网格呈粉色）](outputs/zoo/Jaguar-preview.png)

### 官方样例对照预览帧

![官方样例对照预览帧](outputs/zoo/Jaguar-official-preview.png)

### Zoo/Obj/Wild 三样例关键帧拼图

![Zoo/Obj/Wild 三样例关键帧拼图](outputs/preview_keyframes.jpg)

## 8. 实验报告及复现入口

- [完整实验报告](REPORT_zh.md)
- [复现命令](COMMANDS.md)
- [运行配置](run.json) · [实验清单](manifest.json) · [核验结果](verification.json)
