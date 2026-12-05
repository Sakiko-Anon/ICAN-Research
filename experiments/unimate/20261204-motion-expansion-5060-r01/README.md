# UniMate Motion Expansion · 2026-12-04 · RTX 5060 (`20261204-motion-expansion-5060-r01`)

**技术 5/5 通过；动作质量有限通过。** 原生分段采样，60 帧窗口、10 帧重叠、30 fps；未对输出做动作后处理。从静态 canonical 与文本生成，不带入旧羊动作。

[正式实验报告](REPORT_zh.md) · [独立验收](ACCEPTANCE_zh.md) · [配置与预登记](CONFIG.md) · [机器可读记录](run.json) · [实验档案清单](manifest.json) · [输入溯源](inputs/sources.json) · [验证与哈希](verification.json) · [实际命令](logs/commands.txt)

## 1. 实验目标

检验官方 `unimate.inference.sample --motion_expand --expand_overlap 10` 在静态 canonical 骨架（Unitree Go2 与修脚链 `SheepChain`）上的多段长序列生成、多指令串联（走→左转→走→站）与最长 310 帧（10.33 秒）稳定性。

## 2. 实验状态

- 技术链路：`5/5 通过`（A42/B42/C42/C43/D42 的 NPY、30 fps GLB/FBX 导出、Blender 双格式重导入与实际求值蒙皮 MP4 全部通过 `verification.json`）。
- 动作质量：`有限通过`（动作顺序可辨识且接缝无根重置或瞬时大跳变，但仍存在段内滑步、局部变速、Go2 右偏与少量穿地；O=20 未触发）。

## 3. 执行环境

- 主机 / GPU：WSL Ubuntu 22.04，NVIDIA GeForce RTX 5060 Laptop GPU
- 环境栈：Conda `unimate`、PyTorch 2.8.0+cu128、Blender 4.0.2、离线 T5 缓存
- 共享权重：`checkpoint_step_150000.pt`（SHA256 `f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6`）

## 4. 实验流程

1. 预检环境与输入哈希（`scripts/preflight.sh`、`inputs/sources.json`）。
2. 执行 5 组 `O=10` 原生 `motion_expand` 采样（`scripts/run_case.sh`，CFG 3.0，60 帧首段 + 后续每段追加 50 帧）。
3. 导出 30 fps GLB/FBX 并在 Blender 空场景执行双格式重导入与逐帧蒙皮求值（`scripts/export_case.sh`、`scripts/audit_roundtrip.py`）。
4. 计算接缝 ±5 帧与段级轨迹指标、渲染求值蒙皮 MP4 与关键帧，并运行全量校验（`scripts/analyze_motion.py`、`scripts/render_skin.py`、`scripts/verify_experiment.py`）。

## 5. 阶段结果与样本对照

| 样本 | 内容 | 帧数 | 预览 / 证据 |
|---|---|---:|---|
| A42 | Go2 小跑 ×3；有滑步、逐渐右偏 | 160 | [关键帧](media/A_o10_s42_keyframes.jpg) · [接缝](analysis/A_o10_s42/seam_windows.csv) |
| B42 | 修骨羊步行 ×3；第三段放慢 | 160 | [关键帧](media/B_o10_s42_keyframes.jpg) · [指标](analysis/B_o10_s42/metrics.json) |
| C42 | 羊走、左转、再走、站；约左转 73° | 210 | [关键帧](media/C_o10_s42_keyframes.jpg) · [指标](analysis/C_o10_s42/metrics.json) |
| C43 | 同 C；约左转 81°；第一接缝足部滑移告警 | 210 | [关键帧](media/C_o10_s43_keyframes.jpg) · [接缝](analysis/C_o10_s43/seam_windows.csv) |
| D42 | 羊步行 ×6；5 个接缝未见重置，第三段放慢后恢复 | 310 | [关键帧](media/D_o10_s42_keyframes.jpg) · [指标](analysis/D_o10_s42/metrics.json) |

推荐先看 D42；C43 是质量局限案例（不是技术失败）。O=20 未运行：滑步和变速并非集中在接缝。代表性的早期技术失败见 [Go2 首次导出日志](logs/A_o10_s42_export_attempt1_python_path.log)，后续已通过。完整输出保留在原来的 `outputs/`、`exports/`、`media/`；`roundtrip/` 为 Blender 回导，`analysis/` 为接缝与轨迹。未搬迁文件，以维持已验证的清单和脚本引用。

## 6. 最终产物与飞书云盘大文件档案

- 飞书云盘归档目录：[查看云盘目录](https://gcntfe9jqoe9.feishu.cn/drive/folder/JOLRfLszLl9TCFdza6fcp6Oknmf)

| 文件名 | 大小 | SHA256 | 飞书云盘链接 |
|---|---:|---|---|
| `20261204-motion-expansion-5060-r01_outputs_and_exports_part01.zip` | 9.98 MB (10,460,064 B) | `c580c4871ed85dcd7e32cba261ab98607661fc275560ce86c603048bd8e37680` | [下载](https://gcntfe9jqoe9.feishu.cn/file/WWGOb1hmro4NUtxpewpcH6yJnlw) |
| `20261204-motion-expansion-5060-r01_outputs_and_exports_part02.zip` | 5.88 MB (6,168,675 B) | `7c45705c3accc86c87eff02615790dd607f54d445a7ce10397f18b64fd9f5932` | [下载](https://gcntfe9jqoe9.feishu.cn/file/KmP1bd6LKo0IunxiUGbccwvOn0c) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.001` | 18.00 MB (18,874,368 B) | `57904fd2949258077edd029540662f9630b2d21331c99233b08261d6c199371b` | [下载](https://gcntfe9jqoe9.feishu.cn/file/FdySbDRUKoG2alxXIGqcvzo1n8f) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.002` | 18.00 MB (18,874,368 B) | `c4ae5dbe9c255a8ba9c0c5c96d7911877764dd4c965cca277c19b42cfe940d21` | [下载](https://gcntfe9jqoe9.feishu.cn/file/P7XhbRHNToS1I9xeUlOchEMfnmb) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.003` | 18.00 MB (18,874,368 B) | `ce46bfcd6cdc580087ebcf264362e767e4f2b8f6df4df1387a4ff830555c0535` | [下载](https://gcntfe9jqoe9.feishu.cn/file/XHkwbruHTo0DZQxUq0dcY6nTnkc) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.004` | 18.00 MB (18,874,368 B) | `9fab509c921e6ad14a36f8f5fee940ea4a09f1838bd79aed611a18333f815e6a` | [下载](https://gcntfe9jqoe9.feishu.cn/file/O57mbKzmZojB5Px7fSFcFQIknad) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.005` | 18.00 MB (18,874,368 B) | `1b55830e6727f89beaa41a8e8e77b914ceb297603e141ebc3f3d92a68e5f8350` | [下载](https://gcntfe9jqoe9.feishu.cn/file/EgRAb26EGoeS2pxx29QcLTZcnwf) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.006` | 18.00 MB (18,874,368 B) | `15be11217569c61af87cba62328c55f18c9a3739eb72916c3346f8866b16c0c2` | [下载](https://gcntfe9jqoe9.feishu.cn/file/DgL4bCJZwo8WiZxlcffcEnpgnIf) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.007` | 18.00 MB (18,874,368 B) | `1590b5aed67de172c57aaf0004438fc388d7c2e07ab7b4dbd2f0aae526db9502` | [下载](https://gcntfe9jqoe9.feishu.cn/file/T4HlbFqKYoTqPRxvETKcIJVPnJh) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.008` | 18.00 MB (18,874,368 B) | `6fca0e94abbb7f5aa5e9572e3c7295f67ed5c7b0ea28d911998ff42659d5f23f` | [下载](https://gcntfe9jqoe9.feishu.cn/file/QNhsbzJLUof7rUxWEnDcA06dnEh) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.009` | 18.00 MB (18,874,368 B) | `f39bd644a226ec374d95cbc692d0bd24253059b1b61c331dd6381fd8f4b774b1` | [下载](https://gcntfe9jqoe9.feishu.cn/file/JA1dbsgZOord39xC71EcsfTAndd) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.010` | 18.00 MB (18,874,368 B) | `7e1d09ff7f6d7b180f9f6390360065949b81939c018cb6689ce0422f72d01cb0` | [下载](https://gcntfe9jqoe9.feishu.cn/file/OBv9bvm7eojEbAxl3wvcNIoknUd) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_geometry.zip.011` | 7.17 MB (7,521,977 B) | `26f65c045835ae7f0946f9ba89edd0f9f553568c3dd1361fdb562288cf3c1ee8` | [下载](https://gcntfe9jqoe9.feishu.cn/file/KnKabnxxjonwlRxzJFicPdWTnmd) |
| `20261204-motion-expansion-5060-r01_roundtrip_geometry_part01.zip` | 3.29 MB (3,454,299 B) | `107bd818d13d2b0f47b7070fa64890c23fe59b1ea4cd85f3ad7cc86ff40e0256` | [下载](https://gcntfe9jqoe9.feishu.cn/file/LY8DbUR14ohRcixmnTUcQwQjn1d) |
| `A_o10_s42.mp4` | 1.09 MB (1,147,519 B) | `0713f5c1998f7c4716d6dd05733f6e2d0f170b623ec7e20dc3c2ba34e9f7efbb` | [下载](https://gcntfe9jqoe9.feishu.cn/file/RACObcFjAor3eCxzaFJc9tlfn4g) |
| `B_o10_s42.mp4` | 581.9 KB (595,839 B) | `7dc434512a2e0d2d4334e92a25ff2ecb38375e3daaac627d59f999e8ee3b6ce9` | [下载](https://gcntfe9jqoe9.feishu.cn/file/Ql45bT5TloqBNPx8CXacnF0ynxd) |
| `C_o10_s42.mp4` | 609.9 KB (624,585 B) | `ab50ad4dfbba5782587ed978f4be5f8f8df6891b20f71961e232854f5466600c` | [下载](https://gcntfe9jqoe9.feishu.cn/file/BZ5wbkREWokRIFxJfI7cLhjHnth) |
| `C_o10_s43.mp4` | 777.4 KB (796,084 B) | `f660fdae654f73b26c55af181be2ae745a3ff3fe798dd102dadbbc15b3684dab` | [下载](https://gcntfe9jqoe9.feishu.cn/file/IpNPb4N5woOIKQxYsO6cHX26nAb) |
| `D_o10_s42.mp4` | 1.14 MB (1,198,974 B) | `d20ee9a5b4ef5fc0fdbeaaa31b890c9cf56bb485d1fae5ceab86632e1f696dfb` | [下载](https://gcntfe9jqoe9.feishu.cn/file/J42RbbzZOoBfvKxAE7ucBKlnnGe) |
| `Sheep-D_walk_x6-rep_0-0.fbx` | 325.0 KB (332,812 B) | `d714fb4fcf6c75a4ba4d0794abe62043707872b396bfc9bff91578a5732cdd1a` | [下载](https://gcntfe9jqoe9.feishu.cn/file/WO50bOqiRoKnMNx96xscKI1hnXh) |
| `Sheep-D_walk_x6-rep_0-0.glb` | 292.5 KB (299,560 B) | `78965251c2a73d524d6eac6d6c15666de7237c871d1c1af987fe5d03014c59a0` | [下载](https://gcntfe9jqoe9.feishu.cn/file/ByqTbdtnLoGi53xCikOcPrwBnAg) |
| `unitree_go2-A_go2_trot_x3-rep_0-0.glb` | 8.47 MB (8,881,652 B) | `4fdd271f410ca49df339c7fb91b0e75d89e04639c98937ac8830650a43e5433d` | [下载](https://gcntfe9jqoe9.feishu.cn/file/S0NMbYNfvoHz6XxloyZcgZJ8nZc) |

## 7. 预览链接

### D42：修骨羊步行 ×6（310 帧 / 10.33 秒）关键帧预览
![D_o10_s42_keyframes](media/D_o10_s42_keyframes.jpg)

### C42：多指令串联（走→左转→走→站，210 帧）关键帧预览
![C_o10_s42_keyframes](media/C_o10_s42_keyframes.jpg)

## 8. 实验报告及复现入口（不要直接执行本归档内的原脚本）

- [正式实验报告](REPORT_zh.md) · [独立验收](ACCEPTANCE_zh.md) · [复现命令](COMMANDS.md) · [运行配置](run.json) · [实验档案清单](manifest.json)

原 [COMMANDS.md](COMMANDS.md) 保留历史执行时的绝对路径。复跑应进入新的 r02 或更高目录。用 Windows PowerShell 在本目录执行：

```powershell
python .\scripts\prepare_replay.py 20261204-motion-expansion-5060-r02
python .\scripts\prepare_replay.py 20261204-motion-expansion-5060-r02 --prepare
```

第一条只检查规划，第二条只准备新目录，不启动推理。再按**新目录**的 COMMANDS.md 检查所有写入位置，先做 Go2 冒烟确认。共享权重和 canonical 不复制。历史只记录了采样前后的 GPU 用量，真实峰值不可从这两个读数恢复。
