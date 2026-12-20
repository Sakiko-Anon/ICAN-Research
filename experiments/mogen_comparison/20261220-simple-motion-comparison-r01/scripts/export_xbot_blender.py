#!/usr/bin/env python3
"""Blender script: export canonical X-Bot 52-joint motion.npz -> editable .blend, .glb, .fbx + round-trip audit.

Also exports a one-time LBS rest mesh cache (`xbot_lbs_cache.npz`) for ultra-fast C++ mesh rendering!
Run with:
  blender --background --python export_xbot_blender.py -- <exp_dir> <video_or_all>
"""
import json
import sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix, Quaternion

argv = sys.argv[sys.argv.index("--") + 1:]
EXP = Path(argv[0])
TARGET_VIDEO = argv[1] if len(argv) > 1 else "all"
RIG_GLB = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/XBot52.glb")
RIG_META_JSON = EXP / "intermediate/rig52_meta.json"

# Representative methods to export full editable .blend/.glb/.fbx (both seeds kept in .npz!)
EXPORT_TAGS = [
    "M1_dancingbox_full_s42",
    "M1_dancingbox_full_s43",
    "M2_unimate_dense_full_s42",
    "M2_unimate_dense_win60_s42",
    "M3_unimate_sparse_full_s42",
    "M3_unimate_sparse_win60_s42",
    "M4_mocapanything_v2",
    "M5_direct_ik",
    "M6_linear",
    "M7_smooth",
]


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_arm():
    return next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")


def get_points(arm, names):
    return np.asarray([(arm.matrix_world @ arm.pose.bones[n].matrix).translation[:] for n in names], dtype=np.float64)


def export_lbs_cache(rst, names):
    out_p = EXP / "intermediate/xbot_lbs_cache.npz"
    if out_p.exists():
        return
    out_p.parent.mkdir(parents=True, exist_ok=True)
    reset()
    bpy.ops.import_scene.gltf(filepath=str(RIG_GLB))
    arm = get_arm()
    arm.animation_data_clear()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)]
    name_to_idx = {n: i for i, n in enumerate(names)}
    rest_mats = np.asarray([np.array(arm.matrix_world @ arm.pose.bones[n].bone.matrix_local, dtype=np.float64) for n in names])

    verts_all = []
    faces_all = []
    colors_all = []
    weights_all = []
    v_off = 0
    for ob in meshes:
        m = ob.data
        mw = np.array(ob.matrix_world, dtype=np.float64)
        co = np.empty(len(m.vertices) * 3, dtype=np.float64)
        m.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        verts_all.append(co)

        g_map = {g.index: name_to_idx.get(g.name, -1) for g in ob.vertex_groups}
        W = np.zeros((len(m.vertices), len(names)), dtype=np.float32)
        for v in m.vertices:
            for g in v.groups:
                ji = g_map.get(g.group, -1)
                if ji >= 0 and g.weight > 0:
                    W[v.index, ji] += g.weight
        rs = W.sum(axis=1, keepdims=True)
        W = np.where(rs > 1e-6, W / np.maximum(rs, 1e-6), 0.0)
        weights_all.append(W)

        m.calc_loop_triangles()
        faces = np.asarray([np.array(t.vertices) + v_off for t in m.loop_triangles], dtype=np.int32)
        faces_all.append(faces)
        col = (140, 132, 118) if "joint" in ob.name.lower() else (206, 190, 156)
        colors_all.append(np.tile(np.asarray(col, dtype=np.uint8), (len(faces), 1)))
        v_off += len(co)

    np.savez_compressed(
        out_p,
        rest_verts=np.concatenate(verts_all, axis=0).astype(np.float32),
        faces=np.concatenate(faces_all, axis=0),
        colors=np.concatenate(colors_all, axis=0),
        weights=np.concatenate(weights_all, axis=0),
        rest_mats=rest_mats.astype(np.float32),
        joint_names=np.asarray(names),
    )
    print(f"[LBS] Saved {out_p} verts={v_off}", flush=True)


def export_one(folder: Path, rst: dict, names: list[str], save_blend: bool = True):
    npz_p = folder / "motion.npz"
    if not npz_p.exists():
        return None
    z = np.load(npz_p)
    pos = z["global_positions"].astype(np.float64)
    parents = z["parents"].astype(np.int32)
    q = z["local_rotations"].astype(np.float64)  # (T, 52, 4) wxyz
    T = len(pos)

    reset()
    bpy.ops.import_scene.gltf(filepath=str(RIG_GLB))
    arm = get_arm()
    arm.animation_data_clear()
    bpy.context.view_layer.update()
    pb = [arm.pose.bones[n] for n in names]

    # Map canonical Y-up rest heads -> Blender Z-up world rest heads
    orig = np.asarray(rst["tpos_first_frame"], dtype=np.float64)
    dest = np.asarray([(arm.matrix_world @ x.bone.matrix_local).translation[:] for x in pb], dtype=np.float64)
    u, s, vt = np.linalg.svd((orig - orig.mean(0)).T @ (dest - dest.mean(0)))
    basis = u @ vt
    if np.linalg.det(basis) < 0:
        u[:, -1] *= -1
        basis = u @ vt
    sc = float(s.sum() / ((orig - orig.mean(0)) ** 2).sum())
    off = dest.mean(0) - sc * orig.mean(0) @ basis
    rest_err = float(np.max(np.abs(sc * orig @ basis + off - dest)))
    assert rest_err < 1e-3, rest_err

    expected = sc * pos @ basis + off
    world_to_arm = arm.matrix_world.inverted()
    rest_r = [(arm.matrix_world @ x.bone.matrix_local).to_3x3().normalized() for x in pb]
    qs_m = Matrix(basis.T.tolist())

    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = T
    for t in range(T):
        scene.frame_set(t + 1)
        glob = []
        for j, x in enumerate(pb):
            g = Quaternion(q[t, j].tolist()).to_matrix()
            if parents[j] >= 0:
                g = glob[parents[j]] @ g
            glob.append(g)
            W = Matrix((sc * np.asarray(qs_m @ g @ qs_m.inverted() @ rest_r[j])).tolist()).to_4x4()
            W.translation = expected[t, j]
            x.rotation_mode = "QUATERNION"
            x.matrix = world_to_arm @ W
            if parents[j] >= 0:
                x.location = (0, 0, 0)
            x.scale = (1, 1, 1)
            bpy.context.view_layer.update()
            x.keyframe_insert("rotation_quaternion", frame=t + 1, group=x.name)
            if j == 0:
                x.keyframe_insert("location", frame=t + 1, group=x.name)
    if arm.animation_data and arm.animation_data.action:
        for fc in arm.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    scene.frame_set(1)
    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "motion.blend"))
    bpy.ops.export_scene.gltf(filepath=str(folder / "motion.glb"), export_format="GLB", export_animations=True)
    bpy.ops.export_scene.fbx(
        filepath=str(folder / "motion.fbx"),
        add_leaf_bones=False,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_simplify_factor=0,
    )

    # Read back pre-export reference points & verify GLB roundtrip
    pre = []
    for t in range(T):
        scene.frame_set(t + 1)
        pre.append(get_points(arm, names))
    pre = np.asarray(pre)

    reset()
    scene = bpy.context.scene
    scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=str(folder / "motion.glb"))
    rt = get_arm()
    post = []
    for t in range(T):
        scene.frame_set(t + 1)
        post.append(get_points(rt, names))
    post = np.asarray(post)
    glb_err = float(np.max(np.linalg.norm(post - pre, axis=-1)))
    audit = {
        "frames": int(T),
        "joints": 52,
        "rest_align_err": round(rest_err, 6),
        "glb_roundtrip_max_err": round(glb_err, 6),
        "pass": glb_err < 0.005,
        "has_blend": save_blend,
        "has_glb": True,
        "has_fbx": True,
    }
    (folder / "export_verification.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[Export] {folder.parent.name}/{folder.name}: T={T} glb_err={glb_err:.6f} pass={audit['pass']}", flush=True)
    return audit


def main():
    cfg = json.loads((EXP / "config/experiment_config.json").read_text(encoding="utf-8"))
    rst = json.loads(RIG_META_JSON.read_text(encoding="utf-8"))
    names = list(rst["joint_names"])
    export_lbs_cache(rst, names)

    videos = list(cfg["videos"].keys()) if TARGET_VIDEO == "all" else [TARGET_VIDEO]
    results = {}
    for vn in videos:
        results[vn] = {}
        for tag in EXPORT_TAGS:
            fdir = EXP / "animations" / vn / tag
            if fdir.exists():
                save_blend = tag in ("M1_dancingbox_full_s42", "M2_unimate_dense_full_s42", "M3_unimate_sparse_full_s42",
                                     "M4_mocapanything_v2", "M5_direct_ik", "M6_linear", "M7_smooth")
                results[vn][tag] = export_one(fdir, rst, names, save_blend=save_blend)
    out_sum = EXP / "metrics" / f"blender_export_audit_{TARGET_VIDEO}.json"
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    out_sum.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("=== BLENDER EXPORT DONE ===", flush=True)


if __name__ == "__main__":
    main()
