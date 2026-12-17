import json
from pathlib import Path
exp = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/rig")
for n in ["RIG_AUDIT_box2.json", "RIG_AUDIT_superhero.json"]:
    d = json.loads((exp / n).read_text(encoding="utf-8"))
    print("====", n)
    print("armatures", d["armature_count"], "meshes", d["mesh_count"], "actions", d["actions"], "frames", d["frame_range"])
    for a in d["armatures"]:
        names = [b["name"] for b in a["bones"]]
        print("bones", a["bone_count"], names)
    for m in d["meshes"]:
        print("mesh", m["name"], "verts", m["verts"], "vgroups", m["vertex_group_count"])
# decision note
note = exp / "RIG_AUDIT.md"
note.write_text(
"""# RIG_AUDIT — 20261206-MAV2-Camera-3Videos-R01

时间：2026-12-06 Asia/Shanghai

## 选择结论

优先复用 Box2Unimate_A / UniMate **22 关节**人形骨架。

| 候选 | 骨骼数 | Mesh | 动作 | 结论 |
|---|---:|---:|---|---|
| `Box2Unimate_A_dense_seed42.fbx`（副本在 `rig/original/`） | 22 | 5 | 有 | **选用为目标骨架** |
| `Superhero_Male_FullBody.fbx` | 65 | 3 | 见 JSON | 不采用（非 22 关节 UniMate 定义） |

## 22 关节名称（与 Box2Unimate skeleton_mapping 一致）

见 `RIG_AUDIT_box2.json` 与 `scripts/probe_joints.py` 输出。

## 预处理注意

- 官方 Stage 2 会删除无权重叶子骨骼；本轮若检测到有意义的无权重叶骨，必须跳过 Stage 2。
- Custom Rig 需要：基础 FBX（mesh+skel）+ 至少一段同骨架动作 FBX。
- `Box2Unimate_A_dense_seed42.fbx` 已含动画，可同时作为 character 与 motion 源；另复制 `Box2Unimate_A_sparse_seed42.fbx` 作为第二动作（若可用）。
- 若需合成校准动作，必须在文档中标明 **synthetic**，不得冒充 GT。
- 原始 FBX 只读；仅使用 `rig/original/` 副本。

## 证据

- `RIG_AUDIT_box2.json`
- `RIG_AUDIT_superhero.json`
""",
    encoding="utf-8",
)
print("wrote", note)
