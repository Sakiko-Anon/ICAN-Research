"""Bake a same-hierarchy BVH onto a skinned FBX in Blender background mode."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
import time

import bpy
from mathutils import Matrix, Vector


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bvh", "fbx", "out_blend", "out_fbx"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--render_mp4", type=Path)
    parser.add_argument("--texture_fbx", type=Path, help="Optional original FBX with embedded textures")
    parser.add_argument("--res", default="540x960")
    parser.add_argument("--engine", choices=["CYCLES"], default="CYCLES")
    parser.add_argument("--samples", type=int, default=4)
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:])


def armature_import(operator, **kwargs):
    existing = set(bpy.data.objects)
    operator(**kwargs)
    imported = set(bpy.data.objects) - existing
    rig, = [obj for obj in imported if obj.type == "ARMATURE"]
    return rig, imported


def bake(source, target, frames):
    source_bones = source.pose.bones
    target_bones = target.pose.bones
    names = [bone.name for bone in target_bones if bone.name in source_bones]
    if not names:
        raise ValueError("The two armatures have no matching bone names")
    ratios = []
    rest_axes = {}
    for name in names:
        src, dst = source_bones[name], target_bones[name]
        if (src.parent and src.parent.name) != (dst.parent and dst.parent.name):
            raise ValueError(f"Parent mismatch for {name}")
        src_world = source.matrix_world @ src.bone.matrix_local
        dst_world = target.matrix_world @ dst.bone.matrix_local
        rest_axes[name] = dst_world.to_quaternion().inverted() @ src_world.to_quaternion()
        if src.parent:
            src_offset = source.matrix_world.to_3x3() @ (src.bone.head_local - src.parent.bone.head_local)
            dst_offset = target.matrix_world.to_3x3() @ (dst.bone.head_local - dst.parent.bone.head_local)
            if src_offset.length > 1e-8 and dst_offset.length > 1e-8:
                ratios.append(dst_offset.length / src_offset.length)
    scale = median(ratios)
    for obj in {target, *target.children_recursive}:
        obj.animation_data_clear()
    for bone in target_bones:
        bone.matrix_basis = Matrix.Identity(4)
        bone.rotation_mode = "QUATERNION"
    previous = {}
    for frame in range(1, frames + 1):
        bpy.context.scene.frame_set(frame)
        for name in names:
            src, dst = source_bones[name], target_bones[name]
            axis = rest_axes[name]
            rotation = axis @ src.matrix_basis.to_quaternion() @ axis.inverted()
            if name in previous:
                rotation.make_compatible(previous[name])
            previous[name] = rotation
            dst.rotation_quaternion = rotation
            dst.keyframe_insert("rotation_quaternion", frame=frame, group=name)
            if not src.parent:
                src_rest = source.matrix_world @ src.bone.matrix_local
                dst_rest = target.matrix_world @ dst.bone.matrix_local
                dst.location = dst_rest.to_3x3().inverted() @ (src_rest.to_3x3() @ src.location * scale)
                dst.keyframe_insert("location", frame=frame, group=name)
    action = target.animation_data.action
    action.name = "MAV2 " + target.name
    for curve in action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"
    return names, scale


def repair_textures(texture_fbx):
    """Restore stale texture paths from the source FBX's embedded image bytes."""
    embedded = {}
    if texture_fbx:
        from io_scene_fbx.parse_fbx import parse

        root, _ = parse(str(texture_fbx))
        objects = next(element for element in root.elems if element.id == b"Objects")
        for video in (element for element in objects.elems if element.id == b"Video"):
            fields = {element.id: element.props for element in video.elems}
            filename = fields.get(b"RelativeFilename") or fields.get(b"Filename") or fields.get(b"FileName")
            content = fields.get(b"Content")
            if filename and content and content[0]:
                name = Path(filename[0].decode().replace("\\", "/")).name
                embedded[name] = content[0]

    restored, missing = set(), set()
    for image in list(bpy.data.images):
        if image.source != "FILE" or image.packed_file or not image.users:
            continue
        name = Path(image.filepath.replace("\\", "/")).name
        if Path(bpy.path.abspath(image.filepath)).is_file():
            image.pack()
        elif name in embedded:
            image.filepath = "//" + name
            image.pack(data=embedded[name], data_len=len(embedded[name]))
            restored.add(name)
        else:
            missing.add(name)
            for material in bpy.data.materials:
                if material.node_tree:
                    for node in list(material.node_tree.nodes):
                        if node.type == "TEX_IMAGE" and node.image == image:
                            material.node_tree.nodes.remove(node)
            bpy.data.images.remove(image)
    return sorted(restored), sorted(missing)


def preview(scene, meshes, frames, args):
    width, height = map(int, args.res.lower().split("x"))
    if min(width, height, args.samples) <= 0:
        raise ValueError("Resolution and samples must be positive")
    bounds = []
    for frame in range(1, frames + 1):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for obj in meshes:
            evaluated = obj.evaluated_get(depsgraph)
            bounds.extend(evaluated.matrix_world @ Vector(corner) for corner in evaluated.bound_box)

    view = Vector((3, -8, 1.8)).normalized()
    orientation = (-view).to_track_quat("-Z", "Y")
    axes = [orientation @ Vector(axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    extents = [(min(p.dot(a) for p in bounds), max(p.dot(a) for p in bounds)) for a in axes]
    span = [high - low for low, high in extents]
    center = sum((a * ((low + high) / 2) for a, (low, high) in zip(axes, extents)), Vector())
    size = max(span)
    camera = bpy.data.objects.new("Preview Camera", bpy.data.cameras.new("Preview Camera"))
    scene.collection.objects.link(camera)
    camera.location = center + view * size * 3
    camera.rotation_euler = orientation.to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(span[0] * max(1, height / width), span[1] * max(1, width / height)) * 1.15
    camera.data.clip_start = size * 0.005
    camera.data.clip_end = size * 10
    scene.camera = camera

    scene.world = bpy.data.worlds.new("Neutral Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.19, 0.23, 0.30, 1)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.65
    for name, offset, power in (
        ("Key", (2, -3, 4), 750),
        ("Fill", (-3, -1, 2), 340),
        ("Rim", (1, 3, 3), 580),
    ):
        data = bpy.data.lights.new(name, "AREA")
        data.energy = power * size ** 2
        data.shape = "DISK"
        data.size = size * 2
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = center + Vector(offset) * size
        obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Y").to_euler()

    scene.render.engine = args.engine
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 2
    scene.render.use_persistent_data = True
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.use_file_extension = False
    scene.render.filepath = str(args.render_mp4.resolve())


def write_report(path, report):
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


def main():
    args = arguments()
    for output in (args.out_blend, args.out_fbx, args.render_mp4):
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
    bvh = args.bvh.read_text(encoding="utf-8")
    frames = int(re.search(r"^Frames:\s*(\d+)", bvh, re.M)[1])
    timing = re.search(r"^Frame Time:\s*([0-9.eE+-]+)", bvh, re.M)
    if not math.isclose(float(timing[1]), 1 / 30, rel_tol=0.001):
        raise ValueError("Expected a 30 fps MAV2 BVH")
    if sum(bool(row.strip()) for row in bvh[timing.end():].splitlines()) != frames:
        raise ValueError("BVH header disagrees with the motion row count")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start, scene.frame_end = 1, frames
    target, imported = armature_import(bpy.ops.import_scene.fbx, filepath=str(args.fbx), use_anim=False)
    restored_textures, missing_textures = repair_textures(args.texture_fbx)
    meshes = [obj for obj in imported if obj.type == "MESH"]
    skinned = [obj for obj in meshes if any(mod.type == "ARMATURE" and mod.object == target for mod in obj.modifiers)]
    if not skinned:
        raise ValueError("No mesh is skinned to the imported character")
    source, _ = armature_import(
        bpy.ops.import_anim.bvh, filepath=str(args.bvh), frame_start=1, rotate_mode="NATIVE",
        axis_forward="-Z", axis_up="Y",
    )
    if tuple(source.animation_data.action.frame_range) != (1, frames):
        raise ValueError("BVH import action range disagrees with its header")
    names, scale = bake(source, target, frames)
    unmapped_source = sorted(set(source.pose.bones.keys()) - set(names))
    unmapped_target = sorted(set(target.pose.bones.keys()) - set(names))
    bpy.data.objects.remove(source, do_unlink=True)
    scene.frame_set(1)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in imported:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.export_scene.fbx(
        filepath=str(args.out_fbx), use_selection=True, add_leaf_bones=False,
        bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
        bake_anim_simplify_factor=0, path_mode="COPY", embed_textures=True,
    )
    if args.render_mp4:
        preview(scene, meshes, frames, args)
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out_blend))
    report = {
        "scope": "32-frame smoke test" if frames == 32 else "full clip",
        "frames": frames,
        "fps": 30,
        "mapped_bone_count": len(names),
        "mapped_bones": names,
        "unmapped_bvh_bones": unmapped_source,
        "unmapped_fbx_bones": unmapped_target,
        "root_translation_scale": scale,
        "restored_texture_files": restored_textures,
        "texture_source_fbx": str(args.texture_fbx) if args.texture_fbx else None,
        "unresolved_texture_files": missing_textures,
        "skinned_mesh_count": len(skinned),
        "bvh": str(args.bvh),
        "fbx": str(args.fbx),
        "out_blend": str(args.out_blend),
        "out_fbx": str(args.out_fbx),
    }
    # Verify the exported animation by importing it into an empty scene at the same FPS.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 30
    roundtrip, objects = armature_import(bpy.ops.import_scene.fbx, filepath=str(args.out_fbx), anim_offset=0)
    action = roundtrip.animation_data.action
    start, end = map(float, action.frame_range)
    key_counts = [len(curve.keyframe_points) for curve in action.fcurves]
    animated_curves = sum(
        max(key.co.y for key in curve.keyframe_points) - min(key.co.y for key in curve.keyframe_points) > 1e-6
        for curve in action.fcurves
    )
    roundtrip_meshes = sum(
        obj.type == "MESH" and any(mod.type == "ARMATURE" and mod.object == roundtrip for mod in obj.modifiers)
        for obj in objects
    )
    report["fbx_roundtrip"] = {
        "action_range": [start, end], "bones": len(roundtrip.pose.bones),
        "skinned_meshes": roundtrip_meshes, "varying_curves": animated_curves,
        "keys_per_curve": [min(key_counts), max(key_counts)],
    }
    if (abs(start - 1) > 0.01 or abs(end - frames) > 0.01 or min(key_counts) != frames or
            not animated_curves or roundtrip_meshes != report["skinned_mesh_count"] or set(names) - set(roundtrip.pose.bones.keys())):
        write_report(args.out_blend.parent / "report.json", report)
        raise ValueError("FBX round-trip animation verification failed")

    report["render"] = {"status": "pending" if args.render_mp4 else "not requested"}
    report_path = args.out_blend.parent / "report.json"
    write_report(report_path, report)
    if args.render_mp4:
        bpy.ops.wm.open_mainfile(filepath=str(args.out_blend))
        started = time.monotonic()
        bpy.ops.render.render(animation=True)
        elapsed = time.monotonic() - started
        if not args.render_mp4.is_file() or not args.render_mp4.stat().st_size:
            raise RuntimeError("No video produced")
        report["render"] = {
            "status": "encoded", "path": str(args.render_mp4), "engine": args.engine,
            "device": "CPU", "resolution": args.res, "samples": args.samples,
            "elapsed_seconds": elapsed, "mean_seconds_per_frame": elapsed / frames,
        }
        write_report(report_path, report)


if __name__ == "__main__":
    main()
