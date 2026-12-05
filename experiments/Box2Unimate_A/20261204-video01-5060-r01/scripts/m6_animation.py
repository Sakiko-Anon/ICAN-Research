"""Export the official recovered M5 animation and verify the serialized assets."""
import json
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

UNI = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local")
sys.path.insert(0, str(UNI / "UniMate"))
from unimate.utils.motion_utils import compute_rots_from_tpos, compute_unimate_motion_feats
from Animation import positions_global, Quaternions
from data_process.mesh_animation.animate_motion import build_anim_from_npy
from data_process.mesh_animation.common import check_canonical_order, drive_and_export, load_character

WORK = Path("intermediate/m6")
OUT = Path("outputs/animated")
ASSET = UNI / "assets/tohsaka_rin/tohsaka_rin"
STEM = "Art_TohsakaRin_00_simplified"


def export(label, name):
    with np.load("intermediate/m3/canonical_motion.npz") as canonical, np.load(
        f"intermediate/m5/{label}/stitched_motion.npz"
    ) as motion:
        parents = motion["parents"]
        rotations = canonical["local_rotations"][-1:].repeat(2, axis=0)
        rest = np.broadcast_to(canonical["tpos_local_rotations"], rotations.shape).copy()
        rebased = compute_rots_from_tpos(Quaternions(rest), Quaternions(rotations), parents)
        facing = Quaternions(canonical["root_facing_quat"][-1:].repeat(2, axis=0))
        terminal = compute_unimate_motion_feats(
            canonical["global_positions"][-1:].repeat(2, axis=0), rebased, parents, facing)
        features = WORK / f"{name}_recovery.npy"
        np.save(features, np.concatenate([motion["features"], terminal]))
        cond = np.load(ASSET / "cond.npy", allow_pickle=True).item()[STEM]
        for key in ("parents", "joint_names", "tpos_offsets"):
            np.testing.assert_array_equal(motion[key], cond[key])
        anim, rest_anim, axes, _ = build_anim_from_npy(str(features), cond, "fk", scale_factor=1.0)
        target = motion["global_positions"]
        shift = target[0, 0] - anim.positions[0, 0]
        anim.positions[:, 0] += shift
        error = float(np.abs(positions_global(anim) - target).max())
        np.testing.assert_allclose(positions_global(anim), target, atol=1e-7, rtol=0)
        np.testing.assert_allclose(anim.rotations.qs, motion["local_rotations"], atol=1e-7, rtol=0)
        armature = load_character(str(ASSET / f"{STEM}.glb"))
        check_canonical_order(armature, cond["joint_names"], ASSET / "cond.npy")
        formats = ("glb", "fbx") if name.endswith("42") else ("glb",)
        drive_and_export(armature, anim, rest_anim, cond["joint_names"], float(motion["fps"]),
                         str(OUT / name), formats=formats, tpos_global_rot=axes)
        print(f"{name}: recovered FK max coordinate error vs M5 = {error:.9g}", flush=True)


def coordinates(mesh, matrix):
    vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices)
    transform = np.asarray(matrix)
    return vertices.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]


def import_file(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    # glTF time is in seconds. Seed the importer at the intended playback rate.
    # FBX sets the scene rate from file metadata.
    scene.render.fps = 30 if path.suffix == ".glb" else 24
    scene.render.fps_base = 1
    if path.suffix == ".glb":
        with path.open("rb") as file:
            magic, version, _, size, chunk = struct.unpack("<4sIII4s", file.read(20))
            assert (magic, version, chunk) == (b"glTF", 2, b"JSON")
            document = json.loads(file.read(size))
        times = [document["accessors"][sampler["input"]]
                 for action in document["animations"] for sampler in action["samplers"]]
        timing = dict(seconds=[min(x["min"][0] for x in times), max(x["max"][0] for x in times)],
                      skin_joint_counts=[len(skin["joints"]) for skin in document["skins"]])
        assert np.allclose(timing["seconds"], [0, 370 / 30], atol=1e-5)
        assert timing["skin_joint_counts"] and set(timing["skin_joint_counts"]) == {22}
        result = bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    else:
        timing = None
        result = bpy.ops.import_scene.fbx(filepath=str(path.resolve()))
    assert result == {"FINISHED"}, result
    return scene, timing


def verify(label, filename):
    path = OUT / filename
    scene, timing = import_file(path)
    with np.load(f"intermediate/m5/{label}/stitched_motion.npz") as motion:
        names = list(motion["joint_names"])
        expected = {name: names[parent] if parent >= 0 else None
                    for name, parent in zip(names, motion["parents"])}
    armature, = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    hierarchy = {bone.name: bone.parent.name if bone.parent else None
                 for bone in armature.data.bones}
    action = armature.animation_data.action
    start, end = map(float, action.frame_range)
    fps = scene.render.fps / scene.render.fps_base
    meshes = [obj for obj in scene.objects if obj.type == "MESH" and
              any(mod.type == "ARMATURE" and mod.object == armature for mod in obj.modifiers)]
    assert meshes
    rest = [coordinates(obj.data, obj.matrix_world) for obj in meshes]
    rest_diagonal = np.linalg.norm(np.ptp(np.concatenate(rest), axis=0))
    edges = [np.array([edge.vertices[:] for edge in obj.data.edges], dtype=int) for obj in meshes]
    rest_lengths = [np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) for v, e in zip(rest, edges)]
    max_diagonal = max_edge_delta = max_move = max_step = 0.0
    finite = all(np.isfinite(np.array(point.co)).all() and
                 np.isfinite(np.array(point.handle_left)).all() and
                 np.isfinite(np.array(point.handle_right)).all()
                 for curve in action.fcurves for point in curve.keyframe_points)
    first = previous = None
    for index in range(371):
        frame = round(start) + index
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        finite &= all(np.isfinite(np.asarray(bone.matrix)).all() for bone in armature.pose.bones)
        vertices = []
        for obj in meshes:
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            try:
                vertices.append(coordinates(mesh, evaluated.matrix_world))
            finally:
                evaluated.to_mesh_clear()
        points = np.concatenate(vertices)
        finite &= np.isfinite(points).all()
        if first is None:
            first = points
        if previous is not None:
            max_step = max(max_step, float(np.linalg.norm(points - previous, axis=1).max()))
        previous = points
        max_move = max(max_move, float(np.linalg.norm(points - first, axis=1).max()))
        max_diagonal = max(max_diagonal, float(np.linalg.norm(np.ptp(points, axis=0))))
        for v, e, lengths in zip(vertices, edges, rest_lengths):
            posed = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
            max_edge_delta = max(max_edge_delta, float((posed - lengths).max()))
    # Unit-independent gross blow-up screens. Edge increase is absolute relative
    # to character size so tiny or coincident rest edges do not dominate.
    explosion = bool(max_diagonal > 2 * rest_diagonal or max_edge_delta > 0.25 * rest_diagonal)
    plays = bool(len(action.fcurves) and max_move > 1e-5 and abs(end - start - 370) < 1e-3)
    passed = bool(hierarchy == expected and plays and finite and not explosion and abs(fps - 30) < 1e-5)
    result = dict(file=filename, status="PASS" if passed else "FAIL", bytes=path.stat().st_size,
                  joints=len(hierarchy), parent_hierarchy=hierarchy, hierarchy_matches=hierarchy == expected,
                  action=action.name, fcurves=len(action.fcurves), frame_range=[start, end], fps=fps,
                  gltf_file_timing=timing, evaluated_frames=371, skinned_meshes=len(meshes),
                  skinned_vertices=sum(map(len, rest)), all_finite=bool(finite), plays=plays,
                  rest_diagonal=float(rest_diagonal), max_animated_diagonal=max_diagonal,
                  max_edge_length_increase=max_edge_delta, max_vertex_displacement=max_move,
                  max_consecutive_vertex_step=max_step, gross_mesh_explosion=explosion)
    (WORK / f"{filename}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if not passed:
        raise ValueError(f"Re-import validation failed for {filename}")


if __name__ == "__main__":
    operation, label, name = sys.argv[1:]
    {"export": export, "verify": verify}[operation](label, name)
