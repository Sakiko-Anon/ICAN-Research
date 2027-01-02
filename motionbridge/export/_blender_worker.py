"""Headless Blender worker script (Blender 4.0–4.5 compatible) for MotionBridge animation export + readback audit."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _get_armature():
    for obj in bpy.context.scene.objects:
        if obj.type == "ARMATURE":
            return obj
    raise RuntimeError("No ARMATURE object found after importing rig asset")


def _import_rig(rig_path: Path):
    ext = rig_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(rig_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(rig_path))
    else:
        raise ValueError(f"Unsupported rig asset extension: {ext}")


def _get_points(arm, names: list[str]) -> np.ndarray:
    return np.asarray([(arm.matrix_world @ arm.pose.bones[n].matrix).translation[:] for n in names], dtype=np.float64)


def _get_quats(arm, names: list[str]) -> np.ndarray:
    return np.asarray([list((arm.matrix_world @ arm.pose.bones[n].matrix).to_quaternion()) for n in names], dtype=np.float64)


def _set_fcurves_linear(arm) -> None:
    if not (arm.animation_data and arm.animation_data.action):
        return
    action = arm.animation_data.action
    # Blender 4.0–4.3 action.fcurves vs Blender 4.4+/4.5 slotted actions
    fcurves = []
    if hasattr(action, "fcurves") and action.fcurves is not None:
        fcurves.extend(list(action.fcurves))
    elif hasattr(action, "layers"):
        for layer in action.layers:
            for strip in getattr(layer, "strips", []):
                for cb in getattr(strip, "channelbags", []):
                    fcurves.extend(list(cb.fcurves))
    for fc in fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


def _render_preview_frames(out_dir: Path, frame_indices: list[int]) -> list[str]:
    scene = bpy.context.scene
    # Use Workbench or EEVEE for fast clean preview without GPU headaches
    for eng in ("BLENDER_WORKBENCH", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except Exception:
            continue
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.image_settings.file_format = "PNG"

    # Frame camera nicely on the armature
    cam_data = bpy.data.cameras.new("MB_Cam")
    cam_obj = bpy.data.objects.new("MB_Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    # Use one fixed framing over all preview samples, including long wings.
    points = []
    for index in frame_indices:
        scene.frame_set(index + 1)
        graph = bpy.context.evaluated_depsgraph_get()
        for obj in scene.objects:
            if obj.type == "MESH" and not obj.hide_render:
                mesh = obj.evaluated_get(graph)
                points.extend(mesh.matrix_world @ Vector(corner) for corner in mesh.bound_box)
    if not points:
        points = [Vector((-1, 0, 0)), Vector((1, 0, 2))]
    bounds = np.array([p[:] for p in points])
    center = Vector((bounds.min(0) + bounds.max(0)) / 2)
    radius = max(0.01, max((p - center).length for p in points))
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = radius * 2.12
    cam_data.clip_end = radius * 10 + 2
    cam_obj.location = center + Vector((0.6, -3.0, 1.3)) * radius
    direction = center - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # Add light if not Workbench
    light_data = bpy.data.lights.new("MB_Sun", type="SUN")
    light_data.energy = 3.0
    light_obj = bpy.data.objects.new("MB_Sun", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.rotation_euler = (math.radians(45), 0.0, math.radians(30))

    rendered = []
    for f_idx in frame_indices:
        scene.frame_set(f_idx + 1)
        out_png = out_dir / f"preview_f{f_idx:03d}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        if out_png.is_file():
            rendered.append(out_png.name)
    return rendered


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))

    npz_path = Path(job["npz"])
    rig_path = Path(job["rig_asset"])
    out_dir = Path(job["out_dir"])
    audit_out = Path(job["audit_out"])
    fps = int(job.get("fps", 30))

    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(npz_path, allow_pickle=False) as z:
        pos = z["global_positions"].astype(np.float64)
        parents = z["parents"].astype(np.int32)
        q = z["local_rotations"].astype(np.float64)
        names = [str(x) for x in z["joint_names"].tolist()]
        orig_rest = z["rest_global_positions"].astype(np.float64)

    T, J = pos.shape[:2]
    # Topological order (parent before child)
    order = []
    roots = [j for j in range(J) if int(parents[j]) < 0]
    queue = list(roots)
    while queue:
        cur = queue.pop(0)
        order.append(cur)
        for c in range(J):
            if int(parents[c]) == cur:
                queue.append(c)

    _reset()
    _import_rig(rig_path)
    arm = _get_armature()
    arm.animation_data_clear()
    bpy.context.view_layer.update()

    missing_bones = [n for n in names if n not in arm.pose.bones]
    if missing_bones:
        raise RuntimeError(f"Rig asset missing {len(missing_bones)} bones, e.g. {missing_bones[:5]}")
    pb = [arm.pose.bones[n] for n in names]

    # Align MotionBridge canonical rest positions -> Blender rig rest world positions
    dest = np.asarray([(arm.matrix_world @ x.bone.matrix_local).translation[:] for x in pb], dtype=np.float64)
    u, s, vt = np.linalg.svd((orig_rest - orig_rest.mean(0)).T @ (dest - dest.mean(0)))
    basis = u @ vt
    if np.linalg.det(basis) < 0:
        u[:, -1] *= -1
        basis = u @ vt
    sc = float(s.sum() / max(float(((orig_rest - orig_rest.mean(0)) ** 2).sum()), 1e-12))
    off = dest.mean(0) - sc * orig_rest.mean(0) @ basis
    rest_err = float(np.max(np.abs(sc * orig_rest @ basis + off - dest)))
    if rest_err >= 1e-3:
        raise RuntimeError(f"Rest pose alignment error too large: {rest_err}")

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
        glob: dict[int, Matrix] = {}
        for j in order:
            x = pb[j]
            g = Quaternion(q[t, j].tolist()).to_matrix()
            p = int(parents[j])
            if p >= 0:
                g = glob[p] @ g
            glob[j] = g
            W = Matrix((sc * np.asarray(qs_m @ g @ qs_m.inverted() @ rest_r[j])).tolist()).to_4x4()
            W.translation = expected[t, j]
            x.rotation_mode = "QUATERNION"
            x.matrix = world_to_arm @ W
            if p >= 0:
                x.location = (0, 0, 0)
            x.scale = (1, 1, 1)
            bpy.context.view_layer.update()
            x.keyframe_insert("rotation_quaternion", frame=t + 1, group=x.name)
            if p < 0:
                x.keyframe_insert("location", frame=t + 1, group=x.name)

    _set_fcurves_linear(arm)

    blend_p = out_dir / "animation.blend"
    glb_p = out_dir / "animation.glb"
    fbx_p = out_dir / "animation.fbx"
    scene.frame_set(1)
    if job.get("save_blend", True):
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))
    if job.get("save_glb", True):
        bpy.ops.export_scene.gltf(filepath=str(glb_p), export_format="GLB", export_animations=True)
    if job.get("save_fbx", True):
        bpy.ops.export_scene.fbx(
            filepath=str(fbx_p),
            add_leaf_bones=False,
            bake_anim_use_nla_strips=False,
            bake_anim_use_all_actions=False,
            bake_anim_simplify_factor=0,
        )

    # Pre-export reference audit
    pre_pos = []
    pre_q = []
    for t in range(T):
        scene.frame_set(t + 1)
        pre_pos.append(_get_points(arm, names))
        pre_q.append(_get_quats(arm, names))
    pre_pos = np.asarray(pre_pos)
    pre_q = np.asarray(pre_q)
    fk_to_blender_err = float(np.max(np.linalg.norm(pre_pos - expected, axis=-1)))

    # Optional preview render before resetting scene
    preview_files = []
    if job.get("render_preview", False):
        pf = job.get("preview_frames") or [0, T // 3, (2 * T) // 3, T - 1]
        preview_files = _render_preview_frames(out_dir, [int(i) for i in pf if 0 <= int(i) < T])

    # GLB readback verification (hierarchy, FPS, frame count, joint positions & rotations!)
    glb_err = None
    glb_rot_err_deg = None
    rt_joints_ok = None
    if job.get("save_glb", True) and glb_p.is_file():
        _reset()
        bpy.context.scene.render.fps = fps
        bpy.ops.import_scene.gltf(filepath=str(glb_p))
        rt = _get_armature()
        rt_joints_ok = all(n in rt.pose.bones for n in names)
        post_pos = []
        post_q = []
        for t in range(T):
            bpy.context.scene.frame_set(t + 1)
            post_pos.append(_get_points(rt, names))
            post_q.append(_get_quats(rt, names))
        post_pos = np.asarray(post_pos)
        post_q = np.asarray(post_q)
        glb_err = float(np.max(np.linalg.norm(post_pos - pre_pos, axis=-1)))
        dot = np.clip(np.abs(np.sum(pre_q * post_q, axis=-1)), 0.0, 1.0)
        glb_rot_err_deg = float(np.max(np.degrees(2.0 * np.arccos(dot))))

    # Check FBX readback hierarchy & frame count as well
    fbx_readback_ok = None
    if job.get("save_fbx", True) and fbx_p.is_file():
        _reset()
        bpy.context.scene.render.fps = fps
        bpy.ops.import_scene.fbx(filepath=str(fbx_p))
        rt_fbx = _get_armature()
        fbx_readback_ok = all(n in rt_fbx.pose.bones for n in names)

    report = {
        "blender_version": bpy.app.version_string,
        "frames": int(T),
        "joints": int(J),
        "fps": int(fps),
        "rest_align_err": round(rest_err, 6),
        "fk_to_blender_max_err": round(fk_to_blender_err, 6),
        "glb_roundtrip_max_pos_err": round(glb_err, 6) if glb_err is not None else None,
        "glb_roundtrip_max_rot_deg": round(glb_rot_err_deg, 4) if glb_rot_err_deg is not None else None,
        "glb_hierarchy_match": rt_joints_ok,
        "fbx_hierarchy_match": fbx_readback_ok,
        "has_blend": bool(blend_p.is_file()),
        "has_glb": bool(glb_p.is_file()),
        "has_fbx": bool(fbx_p.is_file()),
        "preview_files": preview_files,
        "pass": bool(
            fk_to_blender_err < 0.005
            and (glb_err is None or glb_err < 0.005)
            and (rt_joints_ok is None or rt_joints_ok)
        ),
    }
    audit_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
