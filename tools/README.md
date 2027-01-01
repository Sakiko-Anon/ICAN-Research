# 飞书实验同步

工具使用 Python 3.10+ 标准库与官方 Lark CLI。先确认个人的 `research` profile 已获目标多维表格读写权限。Windows npm 安装版会自动选用原生可执行文件，也可以用 `--cli` 指定路径。

```bash
python tools/archive_manifest.py --all --write --check
python tools/feishu_sync.py --dry-run
python tools/feishu_sync.py --dry-run --check-remote --only 20261204-motion-expansion-5060-r01
python tools/feishu_sync.py --only 20261204-motion-expansion-5060-r01
python tools/feishu_sync.py
```

`tools/archive_manifest.py` 用于刷新并校验每轮正式实验的 `manifest.json`（统计 GitHub 与云盘/本机文件清单、检查标准目录项、拦截 ≥ 5 MB 待入库大文件）。

`--dry-run` 默认只扫描本地。加 `--check-remote` 可读取 Base 并预览新增、更新或无变化。无参数同步全部能识别的实验。可用 `--directory` 指定实验根目录、模块目录或单轮目录，可多次使用 `--only`。

默认读取历史 `runs.json` 和正式实验目录。优先读取标准 `manifest.json`，并兼容 `run.json`、`RUN_MANIFEST.json`、`REPORT_zh.md`、`PLAN.md` 等档案。在需要声明执行状态或团队存储链接时，可在 `manifest.json`（`status`、`feishu_drive.folder_url`、`primary_preview`）或原 `run.json` 的 `feishu_sync` 对象里填写。同一轮的报告与指标继续留在原档案。

- 先把报告和索引推送到科研仓库。默认用本地 `origin/main` 的已提交版本生成固定 GitHub 地址。工作区版本和该提交不一致时，相关链接留待下一次同步。参数 `--archive-ref` 可选择已经推送的引用。
- 以 `实验 ID` 匹配记录。预览或同步遇到重复 ID 会报错，方便成员先核对。跨机器首次登记请由实验负责人执行，Lark CLI 的记录写入按 record ID 进行，首次创建跨机器没有原子唯一约束。
- 写入范围为档案摘要、已知运行状态、GitHub 报告和产物索引。已有实验名称、模块、代码版本、源路径和实验日期只补空值。新建且运行完成的实验进入待验收，此后的验收状态、假设状态、研究结论、复核人、飞书报告及关联字段由成员编辑。
- 验证失败时可修正后重试。超时后先做在线预览，核对飞书是否已有该 ID。若终端以 Hermes 启动且 CLI 自动选择了另一套运行环境，请在普通终端中使用已授权的独立 `research` profile。


## 云盘按模块归档

新实验的大文件放在[实验云盘](https://gcntfe9jqoe9.feishu.cn/drive/folder/CyfZfN87xlJ8rXdS7oBcwJoYnUf)内与本地 `experiments/<模块>/<实验 ID>/` 对应的目录，不在根目录平铺；`runs.json` 的早期档案保留在 `Historical_Archives/<project>/`。复跑或增量上传时，先按 manifest 或实验台账中已有的云盘文件夹链接定位，避免创建同名副本。

对 `20261220-simple-motion-comparison-r01`，使用归档的 `scripts/upload_to_feishu_drive_chunked.py`（固定指向原实验文件夹）。同目录的初版 `upload_to_feishu_drive.py` 按旧根目录查找并可能重建文件夹，仅作历史记录，不用于重传。
