# ICAN 完整实验档案与可视化共享验收报告

验收日期：2026 年 12 月 5 日（北京时间）

## 1. 交付范围概览

本次升级将 [ICAN-Research](https://github.com/Sakiko-Anon/ICAN-Research) 从实验报告仓库扩展为完整的科研实验档案库，覆盖全部 **13 轮正式实验目录**、**1 个环境搭建基线**（`MoCapAnything_V2_setup`）及 **8 组前期历史实验**（合计 **22 条飞书实验记录**），未重构任何实验算法、未删除任何有效实验产物、未改动任何历史实验结论与飞书人工验收记录。

- 实验总索引：[experiments/README.md](../experiments/README.md)
- 新实验与复跑规范：[experiments/RUN_TEMPLATE.md](../experiments/RUN_TEMPLATE.md)
- 清单生成与校验工具：[tools/archive_manifest.py](../tools/archive_manifest.py)
- 飞书多维表格同步工具：[tools/feishu_sync.py](../tools/feishu_sync.py)
- 飞书云盘大文件档案总目录：[实验大文件档案 (ICAN-Research)](https://gcntfe9jqoe9.feishu.cn/drive/folder/CyfZfN87xlJ8rXdS7oBcwJoYnUf)
- 飞书实验多维表格：[Research Management Center · 实验表](https://gcntfe9jqoe9.feishu.cn/base/GjbQbGa9NaQ9L4sBNF1cvpK0nQf?table=tblRNN5L0v7cYfqD)

---

## 2. 实验目录规范与完整产物归档核验

运行 `python tools/archive_manifest.py --all --check` 返回退出码 `0`，全部 13 轮正式实验均具备标准项（`README.md`、`REPORT_zh.md`、`COMMANDS.md`、`config/`、`inputs/`、`logs/`、`intermediate/`、`outputs/`、`manifest.json`），原有目录命名与内容（如 `commands.md`、`configs/`、`reports/FINAL_REPORT.md`、`RUN_MANIFEST.json`、`kimi-followup/`、`exports/`、`media/`、`roundtrip/`）均原样保留：

| 实验目录 | 总文件数 | GitHub 归档（小型文本/日志/指标/预览图） | 本机与飞书云盘归档（大型二进制产物） | 云盘已登记大文件数 |
|---|---:|---:|---:|---:|
| `experiments/Box2Unimate_A/20261204-video01-5060-r01` | 549 | 334 个（8.5 MB） | 215 个（279.1 MB） | 21 |
| `experiments/MoCapAnything_V2_setup/20261205-zoo-smoke-5060-r01` | 144 | 22 个（0.1 MB） | 122 个（142.8 MB） | 6 |
| `experiments/MoCapAnything_V2_setup/20261205-demo-5060-r02` | 508 | 18 个（0.3 MB） | 490 个（213.8 MB） | 19 |
| `experiments/MoCapAnything_V2_setup/20261205-full-setup-5060-r03` | 663 | 39 个（2.0 MB） | 624 个（124.3 MB） | 11 |
| `experiments/MoCapAnything_V2_setup/20261205-local-delivery-5060-r04` | 291 | 26 个（0.6 MB） | 265 个（41.1 MB） | 7 |
| `experiments/MoCapAnything_V2_setup/20261205-dance-5060-r05` | 121 | 12 个（0.3 MB） | 109 个（6.8 MB） | 2 |
| `experiments/unimate/20261204-farm-rig-5060-r01` | 417 | 244 个（9.7 MB） | 173 个（23.1 MB） | 6 |
| `experiments/unimate/20261204-motion-expansion-5060-r01` | 156 | 125 个（6.9 MB） | 31 个（213.5 MB） | 22 |
| `experiments/unimate/20261204-sheep-dance-5060-r01` | 191 | 96 个（7.6 MB） | 95 个（19.4 MB） | 5 |
| `experiments/unimate/20261204-sheep-keyframe-inbetween-5060-r01` | 421 | 137 个（1.8 MB） | 284 个（20.7 MB） | 3 |
| `experiments/unimate/20261204-sheep-natural-jump-5060-r01` | 261 | 147 个（8.4 MB） | 114 个（15.7 MB） | 8 |
| `experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01` | 173 | 103 个（2.5 MB） | 70 个（8.8 MB） | 3 |
| `experiments/unimate/20261204-sheep-root-height-5060-r01` | 113 | 67 个（2.1 MB） | 46 个（6.7 MB） | 5 |

另有 8 组历史实验的 18 个代表大文件归档于飞书云盘 `Historical_Archives/`，并在 [experiments/runs.json](../experiments/runs.json)、[unimate/EXPERIMENTS.md](../unimate/EXPERIMENTS.md) 与 [dancingbox/EXPERIMENTS.md](../dancingbox/EXPERIMENTS.md) 中完整记录下载链接、字节大小与 SHA256。

---

## 3. 文件体积、缓存排除与安全检查

- **体积边界**：GitHub 新增提交单文件最大 `2.30 MB`（`primary_overview_keyframes.jpg`），无任何 `≥ 5 MB` 文件或大型二进制（`.glb`/`.fbx`/`.bvh`/`.mp4`/`.npz`/`.npy`/`.pt`/`.whl`/`.zip`）进入 Git 历史；未引入 Git LFS 或 DVC，未改写已有提交历史。
- **缓存与权重排除**：`.gitignore` 排除 `__pycache__/`、离线 wheel、Gradio/渲染临时缓存、Matplotlib 再生字体缓存（`fontlist-v*.json`）及本地共享权重目录（如 `checkpoint_step_150000.pt`、`video2pos2rot_epoch60.pt`、`flan-t5-base`）；共享权重仅在 `manifest.json` 与 `README.md` 记录路径、版本与 SHA256。
- **凭据扫描**：提交前对全部待暂存文本、配置、脚本与日志执行凭据关键字扫描，确认无密钥、Token 或远端密码泄漏。

---

## 4. 飞书多维表格关联与回读验证

1. 推送 `origin/main`（提交 `2919149`）后执行 `python tools/feishu_sync.py`，输出 `新增 0，更新 22，无变化 0`。
2. 再次执行 `python tools/feishu_sync.py --dry-run --check-remote`，输出 `新增 0，更新 0，无变化 22`，确认幂等一致。
3. 通过 Lark CLI 直接回读飞书多维表格（`tblRNN5L0v7cYfqD`）全部 22 条实验记录：
   - **21 条含实验产物的记录**（13 轮正式实验 + 8 组历史实验）均完整具备 **6/6** 关联链接：`GitHub 实验目录`、`GitHub README`、`GitHub 实验报告`、`实验产物索引`、`最终产物及预览`、`飞书云盘档案`。
   - **1 条暂停搭建基线**（`MoCapAnything_V2_setup`，未产生推理产物）具备 **4/6** 链接（目录、README、搭建报告、产物索引）。
   - **人工结论保留**：原有 17 条已评审记录的 `验收状态`（通过 / 部分通过 / 不通过 / 待验收）、`结论与边界`、`假设状态`、`复核人`、`关联任务` 与 `研究问题` 全部原样保留，零覆盖。
