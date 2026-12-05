# UniMate Motion Expansion · 2026-12-04 · RTX 5060

**技术 5/5 通过；动作质量有限通过。** 原生分段采样，60 帧窗口、10 帧重叠、30 fps；未对输出做动作后处理。从静态 canonical 与文本生成，不带入旧羊动作。

[正式实验报告](REPORT_zh.md) · [独立验收](ACCEPTANCE_zh.md) · [配置与预登记](CONFIG.md) · [机器可读记录](run.json) · [输入溯源](inputs/sources.json) · [验证与哈希](verification.json) · [实际命令](logs/commands.txt)

| 样本 | 内容 | 帧数 | 预览 / 证据 |
|---|---|---:|---|
| A42 | Go2 小跑 ×3；有滑步、逐渐右偏 | 160 | [预览](media/A_o10_s42.mp4) · [接缝](analysis/A_o10_s42/seam_windows.csv) |
| B42 | 修骨羊步行 ×3；第三段放慢 | 160 | [预览](media/B_o10_s42.mp4) |
| C42 | 羊走、左转、再走、站；约左转 73° | 210 | [预览](media/C_o10_s42.mp4) |
| C43 | 同 C；约左转 81°；第一接缝足部滑移告警 | 210 | [预览](media/C_o10_s43.mp4) · [接缝](analysis/C_o10_s43/seam_windows.csv) |
| D42 | 羊步行 ×6；5 个接缝未见重置，第三段放慢后恢复 | 310 | [10.33 秒视频](media/D_o10_s42.mp4) · [GLB](exports/D_o10_s42/Sheep-D_walk_x6-rep_0-0.glb) · [FBX](exports/D_o10_s42/Sheep-D_walk_x6-rep_0-0.fbx) |

推荐先看 D42；C43 是质量局限案例（不是技术失败）。O=20 未运行：滑步和变速并非集中在接缝。代表性的早期技术失败见 [Go2 首次导出日志](logs/A_o10_s42_export_attempt1_python_path.log)，后续已通过。完整输出保留在原来的 `outputs/`、`exports/`、`media/`；`roundtrip/` 为 Blender 回导，`analysis/` 为接缝与轨迹。未搬迁文件，以维持已验证的清单和脚本引用。

## 复跑：不要直接执行本归档内的原脚本

原 [COMMANDS.md](COMMANDS.md) 保留历史执行时的绝对路径。复跑应进入新的 r02 或更高目录。用 Windows PowerShell 在本目录执行：

```powershell
python .\scripts\prepare_replay.py 20261204-motion-expansion-5060-r02
python .\scripts\prepare_replay.py 20261204-motion-expansion-5060-r02 --prepare
```

第一条只检查规划，第二条只准备新目录，不启动推理。再按**新目录**的 COMMANDS.md 检查所有写入位置，先做 Go2 冒烟确认。共享权重和 canonical 不复制。历史只记录了采样前后的 GPU 用量，真实峰值不可从这两个读数恢复。

