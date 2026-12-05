# 20261204-sheep-dance-5060-r01 运行命令与复现步骤

以下为本轮实际执行命令（原脚本拒绝原地覆盖已有输出；复跑请复制到新实验目录并修改 `RUN` 输出路径）：

```bash
wsl -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/scripts/run_primary.sh'
wsl -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/scripts/run_text_group.sh simple_head_tap /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/inputs/simple_head_tap.json 42 43 44'
wsl -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/scripts/audit_and_render_primary.sh'
wsl -d Ubuntu-22.04 -- bash -lc 'bash /mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-dance-5060-r01/scripts/audit_and_render_simple.sh'
```
