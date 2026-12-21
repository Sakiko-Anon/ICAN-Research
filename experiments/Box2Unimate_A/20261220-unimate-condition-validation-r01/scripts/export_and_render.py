#!/usr/bin/env python3
"""Blender 4.0.2 exporter for 20261220-unimate-condition-validation-r01.
Uses the exact verified pose-bone matrix + LINEAR fcurve recipe from
20261220-simple-motion-comparison-r01/scripts/export_xbot_blender.py
(glb_roundtrip_max_err ~ 1e-6 m), reading plain JSON rig52_meta.json.
"""
import json
import sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Matrix, Quaternion

argv = sys.argv[sys.argv.index("--") + 1:]
JOB_JSON = Path(argv[0])
RIG_GLB = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a/rig52/XBot52.glb")
RIG_META_JSON = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01/intermediate/rig52_meta.json")


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_arm():
    return next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")


def get_points(arm, names):
    return np.asarray([(arm.matrix_world @ arm.pose.bones[n].matrix).translation[:] for n in names], dtype=np.float64)


def export_one(npz_path, out_dir, rst, fps=30):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(npz_path)
    pos = z["global_positions"].astype(np.float64)
    parents = z["parents"].astype(np.int32)
    q = z["local_rotations"].astype(np.float64)
    names = [str(x) for x in z["joint_names"].tolist()]
    T = len(pos)

    reset()
    bpy.ops.import_scene.gltf(filepath=str(RIG_GLB))
    arm = get_arm()
    arm.animation_data_clear()
    bpy.context.view_layer.update()
    pb = [arm.pose.bones[n] for n in names]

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
    scene.render.fps = fps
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

    blend_p = out_dir / "animation.blend"
    glb_p = out_dir / "animation.glb"
    fbx_p = out_dir / "animation.fbx"
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))
    bpy.ops.export_scene.gltf(filepath=str(glb_p), export_format="GLB", export_animations=True)
    bpy.ops.export_scene.fbx(
        filepath=str(fbx_p),
        add_leaf_bones=False,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_simplify_factor=0,
    )

    pre = []
    for t in range(T):
        scene.frame_set(t + 1)
        pre.append(get_points(arm, names))
    pre = np.asarray(pre)
    src_err = float(np.max(np.linalg.norm(pre - expected, axis=-1)))

    reset()
    bpy.context.scene.render.fps = fps
    bpy.ops.import_scene.gltf(filepath=str(glb_p))
    rt = get_arm()
    post = []
    for t in range(T):
        bpy.context.scene.frame_set(t + 1)
        post.append(get_points(rt, names))
    post = np.asarray(post)
    glb_err = float(np.max(np.linalg.norm(post - pre, axis=-1)))

    report = {
        "npz": str(npz_path),
        "blend": str(blend_p),
        "glb": str(glb_p),
        "fbx": str(fbx_p),
        "frames": int(T),
        "joints": 52,
        "rest_align_err": round(rest_err, 6),
        "fk_to_blender_max_err": round(src_err, 6),
        "glb_roundtrip_max_err": round(glb_err, 6),
        "pass": (glb_err < 0.005 and src_err < 0.005),
    }
    (out_dir / "export_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Export] {out_dir.name}: T={T} src_err={src_err:.6f} glb_err={glb_err:.6f} pass={report['pass']}", flush=True)
    return report


def main():
    rst = json.loads(RIG_META_JSON.read_text(encoding="utf-8"))
    jobs = json.loads(JOB_JSON.read_text(encoding="utf-8"))
    summary = []
    for job in jobs:
        summary.append(export_one(job["npz"], job["out_dir"], rst, fps=job.get("fps", 30)))
    out_sum = Path("/mnt/d/Projects/SSH/ican/experiments/Box2UniMate_A/20261220-unimate-condition-validation-r01/metrics/blender_export_audit.json")
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== EXPORTED {len(summary)} BLENDER ASSETS ===", flush=True)


if __name__ == "__main__":
    main()
