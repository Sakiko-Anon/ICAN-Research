# ICAN 科研协作平台搭建与验收

验收日期为 2026 年 12 月 5 日（北京时间）。

## GitHub 与工作区

在已有的私有 [ICAN-Research](https://github.com/Sakiko-Anon/ICAN-Research) 初始化 `main`。首次提交归档了技术首页、协作与 Agent 规范、环境说明、Box2UniMate_A 及其他实验脚本、配置、报告、指标、产物索引和同步工具。从独立目录完成了克隆和拉取，并在新克隆中执行同步预览。[首次提交](https://github.com/Sakiko-Anon/ICAN-Research/commit/c38cffa57ff0d79c5c6eb9bd4cae4cd673c0175e)

本机确有 UniMate 和 MoCapAnything V2 两个独立 Git 仓库，DancingBox 本机树无 Git 元数据。依赖来源、固定版本及许可记在[环境说明](environment.md)。首次提交的最大文件约 421 KiB，独立克隆的 Git pack 约 1.12 MiB。使用路径清单和凭据模式扫描检查了首次提交，排除了原始媒体、模型权重、申报书和数据集。历史文档中的部分本机路径需要原工作区和有权访问的资产。

## 飞书工作台与数据

- 回读确认[工作台](https://gcntfe9jqoe9.feishu.cn/docx/CWpRdesdJo0I6ixtFLAcleKKnYf)、[知识库](https://gcntfe9jqoe9.feishu.cn/wiki/Atppw5f6bi8X8YkBtoBc3K0dn7b)和[成员指南](https://gcntfe9jqoe9.feishu.cn/docx/NWwXdHzVTobIrvxXpK0cPfTunKc)均包含 GitHub 入口。GitHub 首页提供飞书反向入口。
- [管理中心](https://gcntfe9jqoe9.feishu.cn/base/GjbQbGa9NaQ9L4sBNF1cvpK0nQf)保留六张表和原仪表盘。对比记录 ID 和已有字段值，研究问题 8 条、任务 9 条、实验 17 条、论文 14 条、成果 5 条均与更新前一致，成员表仍为空。
- 任务看板和原仪表盘使用四种当前状态，原任务状态保存在旧字段中，常用视图已隐藏该字段。保留待验收和按模块视图，增加近期实验、按负责人及成果画册。现有标准视图未提供动态当前用户筛选，组员可从按负责人视图打开自己的分组或使用临时筛选。
- 17 条实验均已关联固定版本的 GitHub 报告，六条对应任务已关联 GitHub 实验依据。新的实验档案摘要、日期、报告和产物索引可按 ID 手动同步。

## 同步与复跑

用真实实验 `20261204-motion-expansion-5060-r01` 验收。在线预览检测到四项档案字段待更新，首次写入更新原记录，第二次写入汇总为新增 0、更新 0、无变化 1。记录 ID 保持一致，原有验收「部分通过」、假设「有限支持」及结论原文全部相同。扩展同步完成后再次在线预览，17 条均无变化。新增和重复 ID 拦截在本地模拟验证，现有飞书表中已具备全部 17 个真实实验 ID。

本机 UniMate 和 DancingBox 复跑入口的只读预检均返回 0。本次验收以协作和档案流转为范围，GPU 实验结果引用既有报告。

## 权限与留待团队确认的事项

- 经确认，已关闭 Research Hub 内 12 份云文档、管理中心和知识库首页的组织内凭链接可读。知识库仍是私有空间，其既有三个目录页也已核验链接分享关闭。管理中心使用普通权限。
- 当前飞书 Research Hub 和管理中心的显式协作者列表只有所有者，GitHub 也只有所有者、无待接受邀请。成员账号确认后按[新成员入门](onboarding.md)邀请 GitHub Collaborator，并给予飞书文件夹、管理中心及私有知识库编辑权限。由受邀成员用自己的账号验证访问、编辑和推送。
- Research Hub 保留项目原文档，私有知识库通过原有导航和工作台快捷方式访问。现有 Lark CLI 授权缺少 Wiki 移动所需的 `wiki:node:move`、`wiki:space:read`，现阶段沿用现有目录。Wiki 成员列表的直接读取还需要 `wiki:member:retrieve`。
