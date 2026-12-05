# 实际可运行命令（采样前冻结）

从 Windows 项目根目录 `D:\Projects\SSH\ican` 的 Git Bash 发起。为避免 Git Bash 把 WSL 的 `/mnt/...` 参数转换成本地路径，全部命令直接使用 `wsl.exe ... -- bash /mnt/.../scripts/<script>`，不经过 `bash -lc`。所有实验写入仅位于 `experiments/unimate/20261204-motion-expansion-5060-r01`。主实验严格按 A→B→C；D/O20/seed43 只有满足 `CONFIG.md` 条件才执行。完整 Python 参数另存为 `logs/<tag>_command.txt`，CLI/runtime 为 `logs/<tag>_sample.log`。

## 0. 预检与环境

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/preflight.sh
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/runtime.sh
```

## 1. A：Go2 trot ×3，O=10，seed42（首先执行）

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_case.sh A 42 10
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/export_case.sh A_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh audit A_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh analyze A_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh render A_o10_s42
```

A 的 NPY 必须实际为 `(160,18,12)`（保存时去掉 71 槽中的 padding；Sheep 为 24 joints），GLB/FBX 重导入必须各为 160 帧、30 fps 且动画/蒙皮有效，才能继续 B/C。若失败，保留日志并只在本目录诊断或包装修复。

## 2. B：Sheep walk ×3，O=10，seed42

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_case.sh B 42 10
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/export_case.sh B_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh audit B_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh analyze B_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh render B_o10_s42
```

## 3. C：Sheep walk / left in place / walk / stand，O=10，seed42

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_case.sh C 42 10
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/export_case.sh C_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh audit C_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh analyze C_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh render C_o10_s42
```

## 4. D（仅短链全部满足门槛）：Sheep walk ×6，O=10，seed42

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_case.sh D 42 10
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/export_case.sh D_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh audit D_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh analyze D_o10_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh render D_o10_s42
```

若未执行，报告明确写 `D deferred` 及动作/接缝原因；不得将 310 帧标成已完成。

## 5. 唯一允许的 paired O=20（仅接缝局部缺陷时；示例针对 B，同 prompt/seed）

若选择 B，O=20 总帧数从 160 变为 140，接缝从 60/110 变为 60/100；比较按 seam 对齐而非相同绝对时间。若选择其他 case，只替换 `B` 为对应字母并说明依据；不得运行多组 O20。

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_case.sh B 42 20
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/export_case.sh B_o20_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh audit B_o20_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh analyze B_o20_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh render B_o20_s42
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh compare B_o10_s42 B_o20_s42
```

## 6. 代表 case seed43（可行时仅一个；示例选择 C）

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_case.sh C 43 10
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/export_case.sh C_o10_s43
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh audit C_o10_s43
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh analyze C_o10_s43
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh render C_o10_s43
```

## 7. 最终完整验证

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-22.04 -- bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01/scripts/run_stage.sh verify
```

验证逐个读取 NPY/GLB/FBX/MP4、日志、JSON/CSV；MP4 完整解码并检查实际帧数/fps；核对权重和输入哈希、manifest prompt、帧数、Blender 重导入摘要以及产物 SHA256。人工实际查看 MP4/关键帧后，另写 `visual_review.json` 和 `REPORT_zh.md`，不以导出成功代替质量结论。
