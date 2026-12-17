# video_01 完整 MoCap | 20261210-video01-mocap-full-r01

**执行 PASS，质量 PARTIAL，未运行生成。** [中文报告](REPORT_zh.md) · [复跑命令](COMMANDS.md) · [哈希](manifest.json)

- `bbox/bboxs_raw.npy`：含缺失 NaN 的观察支撑箱；`bbox/bboxs_clean.npy`：单独填补的加载输入；`bbox/bbox_validity.csv`：帧级来源。两对象语义与历史一致，左臂只有 134/186 帧通过本轮观测门控。
- `overlays/bbox/bbox_contact_*.jpg`：186 帧全覆盖联系表。灰盒是填补，不是真值。先看 M147 与 M167 的关键放大图。
- `downstream/dancingbox_mogen/reviewed_loader.json` 与 `downstream/box2unimate_a/native_delivery_reviewed/`：当前交付版，不使用未复核历史 fixture。
- `inputs/working_pi3/` 是新实验自己解包的可再生缓存，不是改写后的历史数据；源位置与全部文件散列在 `inputs/provenance/`。

