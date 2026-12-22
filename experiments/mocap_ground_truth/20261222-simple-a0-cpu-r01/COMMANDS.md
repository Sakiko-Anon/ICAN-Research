# 管理员复跑

在同级新实验 ID 目录复制脚本、start.cmd 和操作说明.txt，保留原输入路径及旧档。使用 Windows PowerShell，Python 3.11 带 Tk、Pillow 13.0.0、NumPy 2.4.2、FFmpeg/FFprobe 9。以下在本轮目录执行，预览先完成首片小样，再处理其余。单独运行标注只需 Python、Tk 和 Pillow。

```powershell
python prepare.py preview
python prepare.py build
python package.py
python test.py
```

四步退出码均为 0。预览约 8 秒，批量提取约半分钟，打包及测试各约 10 秒，未用 GPU。首次探测未安装 cv2 和 Playwright，改用 FFmpeg 和 Tk。两次合成回归通过。prepare.py 仅适用于本批输入，复跑后与原 inventory.json、受控 key 比对。已分发后禁止原地重建任务。

收回原件后执行以下命令，替换为实际文件名。按别名和关节配对，与行顺序无关。

```powershell
New-Item -ItemType Directory -Force outputs
Get-FileHash inputs/A/*.json,inputs/B/*.json | Export-Csv outputs/hashes.csv
python check.py inputs/A/A_数字.json inputs/B/B_数字.json > outputs/agreement.json
```

飞书任务表共 9 项，相关 T-001（独立参考，关联实验 reczz28hiKvbIjtq、reczz28hiKvbLFHl、reczz28hiKvbKM6W）及 T-004（腕肘基准，reczz28hiKvbK4JN），研究问题记录见 run.json。未找到本轮专属 ID。GitHub 首次 ls-remote 连接 443 超时。现有同步器 MODULES 无本模块，禁止冒用别的模块。
