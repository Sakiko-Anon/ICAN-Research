# 实际运行与复现

只读原始数据和权重；新复跑应先复制这轮脚本、切换到独立实验目录，不能覆盖本轮产物。所有路径以 D:\Projects\SSH\ican（WSL: /mnt/d/Projects/SSH/ican）为根。未调用 Pi3、SAM2、CoTracker3、未提交或推送。

1. **冻结和验收数据**：WSL Ubuntu-22.04 / s1bbox。
   `/home/felix/miniconda3/envs/s1bbox/bin/python "$RUN/scripts/freeze.py" "$ROOT/unimate/UniMate_Local/UniMate/outputs/unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt"`
   输入 CSV 独立保留观测、观察帧之间的时间重采样和触及 Clean 补值三类；15→20→30 不修改源视频。
2. **DancingBox**：实际入口、参数、失败重试和 20 Hz 原生输出参见 [dancingbox/README.md](dancingbox/README.md)；Windows Blender 4.5.10，WSL s2motion，GPU 5060 Laptop。不要使用记录失败的初次 GLB。
3. **Box2UniMate_A**：见 [box2unimate_a/README.md](box2unimate_a/README.md) 及本目录下 sampler、export 和 readback 日志；WSL unimate，Windows Blender 4.5.10。只使用 named/BFS reordered 52-joint 条件，不使用 M3。
4. **量化和抽帧**：WSL s1bbox 依次执行 `python "$RUN/scripts/roster.py"`、`python "$RUN/scripts/compare.py" --skip-render`、`python "$RUN/scripts/plot.py"`。源 RGB 标注已冻结在 `comparison/keyframes/source_labels.csv`；复画标注叠在原图上的示意用 `compare.py --labels-only`。
5. **同步 X-Bot 网格预览**：Windows `blender -b -t 2 --python-exit-code 1 --python "$RUN/scripts/mesh_cache.py" -- "$RUN/comparison/mesh_cache" "$RUN/config/mesh_roster.json"`。WSL `g++ -O3 -shared -fPIC "$RUN/scripts/raster.cpp" -o "$RUN/scripts/raster.so"`，再用 s1bbox Python `mesh_render.py DancingBox dense_42 sparse_42 linear_fixed_ik` 生成 4 个配对及 1 个总览。用同一前偏 12° 正交视角、起始髋平移、同一套 X-Bot 休止高度比例。预览是网格实体，不做动作修正、时间移位、每帧对齐或美化失败样本。
6. **归档**：预览用 FFmpeg 重新封装为 H.264 / yuv420p，逐视频 ffprobe 复查时间和帧数；s1bbox Python `scripts/manifest.py` 汇总候选、回读记录和 SHA256。可重建 3D 预览缓存及编译产物不列入交付哈希。

