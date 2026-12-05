import argparse
import csv
import hashlib
import json
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

OUT = Path(__file__).resolve().parents[1]
PROJECT = OUT.parents[2]
FEET = ["FrontFoot.L", "FrontFoot.R", "BackFoot.L", "BackFoot.R"]
BONES = ["root", "Body", "Head", "Neck", "FrontLowLeg.L", "FrontLowLeg.R", *FEET]
FPS = 30
REST_HEIGHT = 1.124968933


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


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=["primary"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    return parser.parse_args(argv)


args = parse_args()
jobs = []
for group in args.groups:
    for seed in args.seeds:
        sample_dir = OUT / "outputs" / f"{group}_{seed}" / "samples"
        manifest_path = sample_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        run = manifest["runs"][0]
        assert manifest["runs"][0]["seed"] == seed
        assert manifest["runs"][0]["cfg_scale"] == 3.0
        assert manifest["runs"][0]["mode"] == "text"
        assert manifest["assets"]["Sheep"]["cond_path"].endswith("20261204-farm-rig-5060-r01/inputs/SheepChain/cond.npy")
        assert manifest["assets"]["Sheep"]["canonical_glb"].endswith("20261204-farm-rig-5060-r01/inputs/SheepChain/Sheep.glb")
        for motion_name, record in manifest["samples"].items():
            assert record["kind"] == "sample"
            case = record["case_id"].removeprefix("Sheep-")
            tag = f"{group}_{case}_{seed}"
            glb = sample_dir / "animated" / f"{Path(motion_name).stem}.glb"
            if not glb.is_file():
                raise FileNotFoundError(glb)
            jobs.append({
                "group": group, "case": case, "seed": seed, "tag": tag,
                "glb": glb, "prompt": record["prompt"], "run": run,
                "cond_path": manifest["assets"]["Sheep"]["cond_path"],
                "canonical_glb": manifest["assets"]["Sheep"]["canonical_glb"],
                "motion_npy": sample_dir / "motions" / motion_name,
            })

geometry = OUT / "geometry"
geometry.mkdir(exist_ok=True)
for job in jobs:
    target = geometry / f"{job['tag']}.npz"
    if target.exists():
        raise FileExistsError(target)

summaries = {}
sources = {}
rows = []
for job in jobs:
    tag, glb = job["tag"], job["glb"]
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
    bones = []
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(dg)
        evaluated_mesh = evaluated.to_mesh()
        assert len(evaluated_mesh.vertices) == len(me.vertices)
        vertices.append([list(evaluated.matrix_world @ v.co) for v in evaluated_mesh.vertices])
        evaluated.to_mesh_clear()
        roots.append(list(arm.matrix_world @ arm.pose.bones["root"].head))
        bones.append([list(arm.matrix_world @ arm.pose.bones[name].head) for name in BONES])
    vertices = np.array(vertices, dtype=np.float32)
    roots = np.array(roots, dtype=np.float32)
    bones = np.array(bones, dtype=np.float32)
    a, b = valid_edges.T
    strain = np.linalg.norm(vertices[:, a].astype(float) - vertices[:, b].astype(float), axis=-1) / valid_lengths
    p99 = np.percentile(strain, 99, axis=1)
    max_strain = strain.max(axis=1)
    whole_min = vertices[:, :, 2].min(axis=1)
    foot_min = np.stack([vertices[:, mask, 2].min(axis=1) for mask in foot_masks], axis=1)
    foot_centers = np.stack([vertices[:, mask].mean(axis=1) for mask in foot_masks], axis=1)
    steps = np.linalg.norm(np.diff(vertices.astype(float), axis=0), axis=-1)
    max_steps = steps.max(axis=1)
    digest = sha256(glb)
    np.savez_compressed(
        geometry / f"{tag}.npz",
        vertices=vertices, triangles=triangles, colors=np.array(colors), roots=roots,
        bones=bones, bone_names=BONES, foot_centers=foot_centers,
        foot_masks=foot_masks, feet=FEET, source_frames=np.arange(start, end + 1),
        glb=str(glb), glb_sha256=digest, ground_z=0.0, rest_height=REST_HEIGHT,
        prompt=job["prompt"], seed=job["seed"], case=job["case"], group=job["group"],
    )
    foot_records = {}
    for i, name in enumerate(FEET):
        lift = foot_min[:, i] - np.median(foot_min[:5, i])
        foot_records[name] = {
            "weighted_vertex_count": int(foot_masks[i].sum()),
            "minimum_z": float(foot_min[:, i].min()),
            "maximum_z": float(foot_min[:, i].max()),
            "z_range": float(np.ptp(foot_min[:, i])),
            "maximum_penetration": float(max(0.0, -foot_min[:, i].min())),
            "lift_above_initial_median_max": float(lift.max()),
            "lift_above_initial_median_max_clip_frame": int(lift.argmax()),
            "xy_path_length": float(np.linalg.norm(np.diff(foot_centers[:, i, :2], axis=0), axis=1).sum()),
            "xy_net_displacement": float(np.linalg.norm(foot_centers[-1, i, :2] - foot_centers[0, i, :2])),
        }
    max_penetration = float(max(0.0, -whole_min.min()))
    summaries[tag] = {
        "group": job["group"], "case": job["case"], "seed": job["seed"], "prompt": job["prompt"],
        "glb": str(glb), "glb_sha256": digest, "cfg_scale": 3.0,
        "checkpoint": job["run"]["checkpoint"], "cond_path": job["cond_path"],
        "canonical_glb": job["canonical_glb"], "motion_npy": str(job["motion_npy"]),
        "frames": 60, "source_frame_range": [start, end], "fps": FPS,
        "vertex_count": int(vertices.shape[1]), "triangle_count": int(len(triangles)),
        "rest_height": REST_HEIGHT, "ground_z": 0.0,
        "max_ground_penetration": max_penetration,
        "max_ground_penetration_clip_frame": int(whole_min.argmin()),
        "minimum_whole_mesh_z": float(whole_min.min()),
        "root_xy_net_displacement": float(np.linalg.norm(roots[-1, :2] - roots[0, :2])),
        "root_xy_path_length": float(np.linalg.norm(np.diff(roots[:, :2], axis=0), axis=1).sum()),
        "root_z_range": float(np.ptp(roots[:, 2])),
        "max_adjacent_vertex_displacement": float(max_steps.max()),
        "max_adjacent_vertex_displacement_to_clip_frame": int(max_steps.argmax()) + 1,
        "worst_frame_p99_edge_stretch": float(p99.max()),
        "worst_frame_p99_edge_stretch_clip_frame": int(p99.argmax()),
        "max_edge_stretch": float(max_strain.max()),
        "max_edge_stretch_clip_frame": int(max_strain.argmax()),
        "feet": foot_records,
    }
    sources[tag] = {
        "absolute_path": str(glb), "project_relative_path": str(glb.relative_to(PROJECT)),
        "sha256": digest, "bytes": glb.stat().st_size,
        "geometry_npz": str((geometry / f"{tag}.npz").relative_to(PROJECT)),
        "motion_npy": str(job["motion_npy"].relative_to(PROJECT)),
        "prompt": job["prompt"], "seed": job["seed"], "case": job["case"], "group": job["group"],
    }
    for i in range(60):
        rows.append({
            "tag": tag, "group": job["group"], "case": job["case"], "seed": job["seed"],
            "clip_frame": i, "source_frame": start + i,
            "whole_mesh_min_z": float(whole_min[i]),
            **{f"foot_min_z_{name}": float(foot_min[i, j]) for j, name in enumerate(FEET)},
            "root_x": float(roots[i, 0]), "root_y": float(roots[i, 1]), "root_z": float(roots[i, 2]),
            "max_adjacent_vertex_displacement": None if i == 0 else float(max_steps[i - 1]),
            "p99_edge_stretch": float(p99[i]), "max_edge_stretch": float(max_strain[i]),
        })
    print("AUDITED", tag, "penetration", max_penetration, "root_xy", summaries[tag]["root_xy_net_displacement"], "p99_stretch", float(p99.max()), flush=True)

suffix = "_".join(args.groups)
(OUT / f"metrics_{suffix}.json").write_text(json.dumps({
    "method": "Fresh Blender glTF import; evaluated ARMATURE-modified mesh vertices at every frame; no NPY or bone-only substitution",
    "blender_version": bpy.app.version_string, "ground_z": 0.0, "fps": FPS,
    "edge_stretch_definition": "Current length / reimported bind-pose length on unique triangulated-mesh edges; rest edges <=1e-4 excluded",
    "results": summaries,
}, indent=2))
(OUT / f"sources_{suffix}.json").write_text(json.dumps(sources, indent=2))
with (OUT / f"per_frame_metrics_{suffix}.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("WROTE", OUT / f"metrics_{suffix}.json")
