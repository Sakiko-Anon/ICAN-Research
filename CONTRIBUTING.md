# 组内协作

1. 在[飞书全部科研任务](https://gcntfe9jqoe9.feishu.cn/base/GjbQbGa9NaQ9L4sBNF1cvpK0nQf?table=tblz4GhwO1RjU3Dd&view=vewAUxjRyt)认领或创建任务，关联研究问题，写明交付和验收目标。
2. 在 GitHub 克隆仓库并拉取 `main`。小修改可以直接提交，独立研究开分支，较大的功能或实验方法改动建议发 PR，附飞书任务和实验 ID。
3. 依据 [实验规范](experiments/RUN_TEMPLATE.md) 新建实验目录，先保存计划和验收标准。运行后补报告、参数、指标、版本和产物索引。
4. 用 `git status` 和 `git diff --cached` 核对内容，按路径提交并推送。关联任务可填 GitHub 链接和代码提交 SHA。若依赖工作树有本地修改，报告中写出改动和对应文件校验。
5. 按 [飞书同步](tools/README.md) 预览并同步对应 ID。组内复核在飞书实验表填写验收、假设状态及结论。

轻量流程以 `main` 为共同基线，GitHub Issues 用于具体代码问题。每周组会查看任务看板、近期实验、待验收实验和研究成果，决议记录回飞书现有组会模板。
