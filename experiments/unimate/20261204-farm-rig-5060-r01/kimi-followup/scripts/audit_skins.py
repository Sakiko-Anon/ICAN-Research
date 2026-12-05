import bpy
import csv
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
RUN = OUT.parent
PROJECT = RUN.parents[2]
GEOMETRY = OUT / "geometry"
GEOMETRY.mkdir(exist_ok=True)
FEET = ["FrontFoot.L", "FrontFoot.R", "BackFoot.L", "BackFoot.R"]
FPS = 30


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source(seed, variant):
    if variant == "old":
        if seed == 42:
            return PROJECT / "unimate/UniMate_Local/artifacts/farm_animals/Sheep/jump_up/samples/animated/Sheep-jump_up-rep_0-0.glb"
        return RUN / "outputs/Sheep_jump_up_base_43/samples/animated/Sheep-jump_up-rep_0-0.glb"
    return RUN / f"outputs/Sheep_jump_up_{variant}_{seed}/samples/animated/Sheep-jump_up-rep_0-0.glb"


def intervals(mask):
    result = []
    start = None
    for i, value in enumerate(list(mask) + [False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            result.append([start, i - 1])
            start = None
    return result


def longest(mask):
    return max((b - a + 1 for a, b in intervals(mask)), default=0)


previous_metrics = json.loads((RUN / "outputs/metrics.json").read_text())
rest_height = float(previous_metrics["Sheep_jump_up_chaintrack_42"]["rest_height"])
flight_threshold = 0.05 * rest_height
landing_tolerance = 0.10 * rest_height
jobs = [(seed, variant, source(seed, variant)) for seed in (42, 43) for variant in ("old", "chaintrack", "finish")]
for seed, variant, path in jobs:
    target = GEOMETRY / f"Sheep_{variant}_{seed}.npz"
    if target.exists():
        raise FileExistsError(target)
    if not path.is_file():
        raise FileNotFoundError(path)

summaries = {}
sources = {}
rows = []
for seed, variant, glb in jobs:
    tag = f"Sheep_{variant}_{seed}"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    bpy.ops.import_scene.gltf(filepath=str(glb))
    arms = [o for o in scene.objects if o.type == "ARMATURE"]
    meshes = [o for o in scene.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
    assert len(arms) == 1 and len(meshes) == 1, (tag, len(arms), len(meshes))
    arm, obj = arms[0], meshes[0]
    action = arm.animation_data.action
    start, end = [int(round(v)) for v in action.frame_range]
    assert end - start + 1 == 60, (tag, start, end)
    me = obj.data
    me.calc_loop_triangles()
    triangles = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int32)
    raw = glb.read_bytes()
    doc = json.loads(raw[20:20 + struct.unpack_from("<I", raw, 12)[0]])
    materials = {
        m["name"]: np.array(m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])[:3])
        for m in doc["materials"]
    }
    attr = me.color_attributes.active_color
    colors = []
    for tri in me.loop_triangles:
        color = materials[me.materials[tri.material_index].name].copy()
        if attr is not None:
            indices = tri.loops if attr.domain == "CORNER" else tri.vertices
            color *= np.mean([attr.data[j].color[:3] for j in indices], axis=0)
        colors.append(color)
    foot_masks = []
    for name in FEET:
        group = obj.vertex_groups[name].index
        foot_masks.append([any(g.group == group and g.weight > 0.5 for g in v.groups) for v in me.vertices])
    foot_masks = np.array(foot_masks, dtype=bool)
    assert np.all(foot_masks.sum(axis=1) > 0), (tag, foot_masks.sum(axis=1))
    rest = np.array([list(obj.matrix_world @ v.co) for v in me.vertices], dtype=np.float32)
    edges = np.unique(np.sort(np.vstack([
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]
    ]), axis=1), axis=0)
    rest_lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    valid = rest_lengths > 1e-4
    valid_edges = edges[valid]
    valid_lengths = rest_lengths[valid]
    vertices = []
    roots = []
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(dg)
        evaluated_mesh = evaluated.to_mesh()
        assert len(evaluated_mesh.vertices) == len(me.vertices)
        vertices.append([list(evaluated.matrix_world @ v.co) for v in evaluated_mesh.vertices])
        evaluated.to_mesh_clear()
        roots.append(list(arm.matrix_world @ arm.pose.bones["root"].head))
    vertices = np.array(vertices, dtype=np.float32)
    roots = np.array(roots, dtype=np.float32)
    a, b = valid_edges.T
    strain = np.linalg.norm(vertices[:, a].astype(float) - vertices[:, b].astype(float), axis=-1) / valid_lengths
    p99 = np.percentile(strain, 99, axis=1)
    max_strain = strain.max(axis=1)
    over_15 = (strain > 1.5).mean(axis=1)
    whole_min = vertices[:, :, 2].min(axis=1)
    foot_min = np.stack([vertices[:, mask, 2].min(axis=1) for mask in foot_masks], axis=1)
    airborne = foot_min > flight_threshold
    all_airborne = airborne.all(axis=1)
    steps = np.linalg.norm(np.diff(vertices.astype(float), axis=0), axis=-1)
    max_steps = steps.max(axis=1)
    p99_steps = np.percentile(steps, 99, axis=1)
    digest = sha256(glb)
    np.savez_compressed(
        GEOMETRY / f"{tag}.npz",
        vertices=vertices,
        triangles=triangles,
        colors=np.array(colors),
        roots=roots,
        foot_masks=foot_masks,
        feet=FEET,
        source_frames=np.arange(start, end + 1),
        glb=str(glb),
        glb_sha256=digest,
        ground_z=0.0,
        rest_height=rest_height,
    )
    final3 = whole_min[-3:]
    max_penetration = float(max(0.0, -whole_min.min()))
    penetration_frame = int(whole_min.argmin())
    max_step_frame = int(max_steps.argmax()) + 1
    foot_records = {}
    for i, name in enumerate(FEET):
        foot_records[name] = {
            "weighted_vertex_count": int(foot_masks[i].sum()),
            "airborne_threshold_z": flight_threshold,
            "airborne_frames": int(airborne[:, i].sum()),
            "airborne_seconds": float(airborne[:, i].sum() / FPS),
            "longest_airborne_frames": longest(airborne[:, i]),
            "longest_airborne_seconds": longest(airborne[:, i]) / FPS,
            "airborne_intervals_clip_frames": intervals(airborne[:, i]),
            "minimum_z": float(foot_min[:, i].min()),
            "maximum_penetration": float(max(0.0, -foot_min[:, i].min())),
            "last3_minimum_z": foot_min[-3:, i].tolist(),
        }
    root_delta = np.abs(roots[-3:, 2] - roots[0, 2])
    flight_ok = bool(longest(all_airborne) >= 2)
    lowest_ok = bool(np.max(np.abs(final3)) <= landing_tolerance)
    root_ok = bool(root_delta.max() <= landing_tolerance)
    summaries[tag] = {
        "seed": seed,
        "variant": variant,
        "glb": str(glb),
        "glb_sha256": digest,
        "coordinate_system": "Blender world, z up; shared ground z=0",
        "frames": 60,
        "source_frame_range": [start, end],
        "fps": FPS,
        "vertex_count": int(vertices.shape[1]),
        "triangle_count": int(len(triangles)),
        "unique_edge_count": int(len(edges)),
        "valid_edge_count": int(len(valid_edges)),
        "rest_height": rest_height,
        "flight_threshold_z": flight_threshold,
        "landing_tolerance_z": landing_tolerance,
        "whole_mesh_initial_min_z": float(whole_min[0]),
        "whole_mesh_last3_min_z": final3.tolist(),
        "whole_mesh_last3_max_abs_min_z": float(np.abs(final3).max()),
        "max_ground_penetration": max_penetration,
        "max_ground_penetration_clip_frame": penetration_frame,
        "minimum_whole_mesh_z": float(whole_min.min()),
        "all_four_airborne_frames": int(all_airborne.sum()),
        "all_four_airborne_seconds": float(all_airborne.sum() / FPS),
        "all_four_longest_airborne_frames": longest(all_airborne),
        "all_four_longest_airborne_seconds": longest(all_airborne) / FPS,
        "all_four_airborne_intervals_clip_frames": intervals(all_airborne),
        "last3_root_height_delta_max": float(root_delta.max()),
        "max_adjacent_vertex_displacement": float(max_steps.max()),
        "max_adjacent_vertex_displacement_to_clip_frame": max_step_frame,
        "worst_frame_p99_adjacent_vertex_displacement": float(p99_steps.max()),
        "worst_frame_p99_edge_stretch": float(p99.max()),
        "worst_frame_p99_edge_stretch_clip_frame": int(p99.argmax()),
        "max_edge_stretch": float(max_strain.max()),
        "max_edge_stretch_clip_frame": int(max_strain.argmax()),
        "max_fraction_edges_over_1_5": float(over_15.max()),
        "passes_preregistered_flight": flight_ok,
        "passes_last3_lowest_point": lowest_ok,
        "passes_last3_root_height": root_ok,
        "passes_no_ground_penetration_1e-4": max_penetration <= 1e-4,
        "feet": foot_records,
    }
    sources[tag] = {
        "absolute_path": str(glb),
        "project_relative_path": str(glb.relative_to(PROJECT)),
        "sha256": digest,
        "bytes": glb.stat().st_size,
        "geometry_npz": str((GEOMETRY / f"{tag}.npz").relative_to(PROJECT)),
    }
    for i in range(60):
        rows.append({
            "tag": tag,
            "seed": seed,
            "variant": variant,
            "clip_frame": i,
            "source_frame": start + i,
            "whole_mesh_min_z": float(whole_min[i]),
            **{f"foot_min_z_{name}": float(foot_min[i, j]) for j, name in enumerate(FEET)},
            "all_four_above_flight_threshold": int(all_airborne[i]),
            "max_adjacent_vertex_displacement": None if i == 0 else float(max_steps[i - 1]),
            "p99_adjacent_vertex_displacement": None if i == 0 else float(p99_steps[i - 1]),
            "p99_edge_stretch": float(p99[i]),
            "max_edge_stretch": float(max_strain[i]),
            "fraction_edges_over_1_5": float(over_15[i]),
        })
    print("AUDITED", tag, "vertices", vertices.shape, "flight", summaries[tag]["all_four_airborne_intervals_clip_frames"], "penetration", max_penetration, "step", float(max_steps.max()), "p99 stretch", float(p99.max()))

(OUT / "metrics.json").write_text(json.dumps({
    "method": "Fresh Blender glTF import; evaluated ARMATURE-modified mesh vertices at every frame; no NPY or bone-only substitution",
    "blender_version": bpy.app.version_string,
    "ground_z": 0.0,
    "flight_definition": "Each foot's weighted (>0.5) vertices all above z=0.05*rest_height; all four feet simultaneously",
    "landing_definition": "Absolute whole-mesh lowest z in each of the last 3 frames <=0.10*rest_height; root criterion reported separately",
    "edge_stretch_definition": "Current length / reimported bind-pose length on unique triangulated-mesh edges; rest edges <=1e-4 excluded",
    "results": summaries,
}, indent=2))
(OUT / "sources.json").write_text(json.dumps(sources, indent=2))
with (OUT / "per_frame_metrics.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("WROTE", OUT / "metrics.json")
