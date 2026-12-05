# 失败、阻塞与残差

| 记录 | 处置与证据 |
|---|---|
| 初次手工 M3 **FAIL**，官方 FK max 1.195001197711627 | 官方特征 FK 使用从 tpos-first-frame 派生的 tpos offsets，原 BVH offsets 仍用于建立输入动画。修正后 FK 分量最大误差 2.147e-8。见 logs/codex_m3/pre_codex_first_m3_run/、reports/CODEX_M3_NOTE.md。 |
| 初次 Smoke 在 workspace-write 下 **BLOCKED** | 保留 logs/codex_smoke/pre_fullaccess_blocked_20261204-224912/。full-access 重试通过，见 reports/CODEX_SMOKE_NOTE.md。 |
| M5 首次运行 **FAIL**，exit=1 | 官方 condition 字段嵌套在 rig key 下，修正读取后通过。见 logs/m5_runner.log、reports/CODEX_M5_NOTE.md。 |
| M6 Blender CLI 的 Loguru 导入探测 exit=1 | 改用已安装的 UniMate conda bpy/Loguru，六次重导入通过。见 reports/CODEX_M6_NOTE.md。 |
| M7 八项门槛 | 均通过。解剖关节限位缺少依据，指标记 N/A。BBox 只支持框几何，真实关节角精度无法判定。 |
| M2 与 Linear IK | Clean 腕代理、IK 肘和尺度 0.496558 为估计。M2 82/371 帧裁剪，最大可达误差约 0.0514；腿与右臂维持 T-pose。Linear 37 个裁剪窗口槽含重复覆盖。 |
| M5/M6 | 加权骨长偏差最高 0.24615；编码目标腕误差加权最高 8.94e-12、固定骨长 FK 最高 0.57240（Sparse 43），随 M6 导出保留。Linear 重叠旋转步长 29.79°、接点旋转 12.64°、加权位置接点步长 0.05471。M4/M5 归一化保留通道误差为零。 |

自动日志扫描结果见 logs/failure_log_index.json，当前验证状态见 logs/m8_status.json 与 logs/m8_runner.log。

M8 首轮校验识别出校验器自身的两个问题。时间解析需兼容快照的纳秒格式，覆盖计算应使用实际运行的八个窗口，末窗含 5 个填充槽。保留首轮失败日志，修正校验器后重验。

首轮校验期间交付文件仍在编辑，校验器捕获 FAILURES.md 校验和变化，验证程序 exit=1；同时 shell 脚本并发更新导致外层命令 exit=2。后续冻结文件后仅刷新 M7/M8 已修改条目的校验和，再用入口脚本执行验证。
