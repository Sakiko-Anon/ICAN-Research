import bpy
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
RUN = OUT.parent
PROJECT = RUN.parents[2]
DEST = OUT / "factorial_geometry"
DEST.mkdir(exist_ok=True)
FEET = ["FrontFoot.L", "FrontFoot.R", "BackFoot.L", "BackFoot.R"]
FPS = 30


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


previous = json.loads((RUN / "outputs/metrics.json").read_text())
height = previous["Sheep_jump_up_chaintrack_42"]["rest_height"]
results = {}
for seed in (42, 43):
    for root_mode in ("unconstrained", "continuous_root"):
        for topology in ("original", "repaired_chain"):
            if root_mode == "unconstrained":
                variant = ("old" if seed == 42 else "base") if topology == "original" else "chain"
            else:
                variant = "roottrack" if topology == "original" else "chaintrack"
            tag = f"Sheep_jump_up_{variant}_{seed}"
            glb = Path(previous[tag]["glb"]) if variant != "chain" else RUN / f"outputs/{tag}/samples/animated/Sheep-jump_up-rep_0-0.glb"
            target = DEST / f"{tag}.npz"
            if target.exists():
                raise FileExistsError(target)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = bpy.context.scene
            scene.render.fps = FPS
            bpy.ops.import_scene.gltf(filepath=str(glb))
            arm = next(o for o in scene.objects if o.type == "ARMATURE")
            obj = next(o for o in scene.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers))
            start, end = [int(round(v)) for v in arm.animation_data.action.frame_range]
            assert end - start + 1 == 60
            me = obj.data
            me.calc_loop_triangles()
            triangles = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int32)
            foot_masks = []
            for name in FEET:
                group = obj.vertex_groups[name].index
                foot_masks.append([any(g.group == group and g.weight > 0.5 for g in v.groups) for v in me.vertices])
            foot_masks = np.array(foot_masks, dtype=bool)
            rest = np.array([list(obj.matrix_world @ v.co) for v in me.vertices])
            edges = np.unique(np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1), axis=0)
            lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
            valid = lengths > 1e-4
            a, b = edges[valid].T
            vertices = []
            roots = []
            for frame in range(start, end + 1):
                scene.frame_set(frame)
                dg = bpy.context.evaluated_depsgraph_get()
                evaluated = obj.evaluated_get(dg)
                evaluated_mesh = evaluated.to_mesh()
                vertices.append([list(evaluated.matrix_world @ v.co) for v in evaluated_mesh.vertices])
                evaluated.to_mesh_clear()
                roots.append(list(arm.matrix_world @ arm.pose.bones["root"].head))
            vertices = np.array(vertices, dtype=np.float32)
            roots = np.array(roots, dtype=np.float32)
            strain = np.linalg.norm(vertices[:, a].astype(float) - vertices[:, b].astype(float), axis=-1) / lengths[valid]
            p99 = np.percentile(strain, 99, axis=1)
            whole_min = vertices[:, :, 2].min(axis=1)
            foot_min = np.stack([vertices[:, mask, 2].min(axis=1) for mask in foot_masks], axis=1)
            all_airborne = (foot_min > 0.05 * height).all(axis=1)
            steps = np.linalg.norm(np.diff(vertices.astype(float), axis=0), axis=-1)
            digest = sha256(glb)
            np.savez_compressed(target, vertices=vertices, triangles=triangles, roots=roots, foot_masks=foot_masks, feet=FEET, glb=str(glb), glb_sha256=digest)
            results[tag] = {
                "seed": seed,
                "topology": topology,
                "root_mode": root_mode,
                "output_tag": tag,
                "geometry_source": str(target.relative_to(PROJECT)),
                "geometry_origin": "fresh kimi-followup Blender reimport",
                "glb": str(glb.relative_to(PROJECT)),
                "glb_sha256": digest,
                "ground_z": 0.0,
                "initial_whole_mesh_min_z": float(whole_min[0]),
                "all_four_airborne_intervals": intervals(all_airborne),
                "all_four_longest_airborne_frames": longest(all_airborne),
                "all_four_longest_airborne_seconds": longest(all_airborne) / FPS,
                "last3_whole_mesh_min_z": whole_min[-3:].tolist(),
                "last3_root_height_delta_max": float(np.abs(roots[-3:, 2] - roots[0, 2]).max()),
                "max_penetration": float(max(0.0, -whole_min.min())),
                "max_adjacent_vertex_displacement": float(steps.max()),
                "worst_frame_p99_edge_stretch": float(p99.max()),
                "max_edge_stretch": float(strain.max()),
                "edge_stretch_source": "fresh reimported bind-pose edges",
                "passes_flight": longest(all_airborne) >= 2,
                "passes_last3_lowest": bool(np.abs(whole_min[-3:]).max() <= 0.1 * height),
                "passes_last3_root": bool(np.abs(roots[-3:, 2] - roots[0, 2]).max() <= 0.1 * height),
                "passes_no_penetration_1e-4": bool(whole_min.min() >= -1e-4),
                "per_foot_min_z": {name: float(foot_min[:, i].min()) for i, name in enumerate(FEET)},
            }
            print("FACTORIAL", tag, "flight", intervals(all_airborne), "last3", whole_min[-3:].tolist(), "p99", float(p99.max()))

(OUT / "factorial_metrics.json").write_text(json.dumps({
    "method": "Fresh Blender glTF import and evaluated skinned vertices; shared ground z=0",
    "blender_version": bpy.app.version_string,
    "rest_height": height,
    "results": results,
}, indent=2))
print("WROTE", OUT / "factorial_metrics.json")
