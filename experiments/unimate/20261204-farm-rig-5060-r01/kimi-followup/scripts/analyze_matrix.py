import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
RUN = OUT.parent
PROJECT = RUN.parents[2]
OLD = PROJECT / "unimate/UniMate_Local/artifacts/farm_animals"
PREVIOUS = json.loads((RUN / "outputs/metrics.json").read_text())
FACTORIAL = json.loads((OUT / "factorial_metrics.json").read_text())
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


def matrix_row(seed, topology, root_mode):
    if root_mode == "unconstrained":
        variant = "old" if topology == "original" and seed == 42 else "base" if topology == "original" else "chain"
    else:
        variant = "roottrack" if topology == "original" else "chaintrack"
    tag = f"Sheep_jump_up_{variant}_{seed}"
    geometry_path = OUT / "factorial_geometry" / f"{tag}.npz"
    fresh = FACTORIAL["results"][tag]
    with np.load(geometry_path) as data:
        vertices = data["vertices"].astype(float)
        foot_masks = data["foot_masks"]
        feet = list(data["feet"])
        glb = Path(str(data["glb"]))
        if "roots" in data:
            roots = data["roots"]
        else:
            roots = data["heads"][:, list(data["names"]).index("root")]
    height = FACTORIAL["rest_height"]
    threshold = 0.05 * height
    whole_min = vertices[:, :, 2].min(axis=1)
    foot_min = np.stack([vertices[:, mask, 2].min(axis=1) for mask in foot_masks], axis=1)
    airborne = foot_min > threshold
    all_airborne = airborne.all(axis=1)
    steps = np.linalg.norm(np.diff(vertices, axis=0), axis=-1)
    p99_stretch = fresh["worst_frame_p99_edge_stretch"]
    max_stretch = fresh["max_edge_stretch"]
    stretch_source = fresh["edge_stretch_source"]
    return {
        "seed": seed,
        "topology": topology,
        "root_mode": root_mode,
        "output_tag": tag,
        "geometry_source": str(geometry_path.relative_to(PROJECT)),
        "geometry_origin": "fresh kimi-followup Blender reimport" if fresh else "existing Codex Blender evaluated-skin extraction",
        "glb": str(glb.relative_to(PROJECT)),
        "glb_sha256": sha256(glb),
        "ground_z": 0.0,
        "initial_whole_mesh_min_z": float(whole_min[0]),
        "all_four_airborne_intervals": intervals(all_airborne),
        "all_four_longest_airborne_frames": longest(all_airborne),
        "all_four_longest_airborne_seconds": longest(all_airborne) / FPS,
        "last3_whole_mesh_min_z": whole_min[-3:].tolist(),
        "last3_root_height_delta_max": float(np.abs(roots[-3:, 2] - roots[0, 2]).max()),
        "max_penetration": float(max(0.0, -whole_min.min())),
        "max_adjacent_vertex_displacement": float(steps.max()),
        "worst_frame_p99_edge_stretch": p99_stretch,
        "max_edge_stretch": max_stretch,
        "edge_stretch_source": stretch_source,
        "passes_flight": longest(all_airborne) >= 2,
        "passes_last3_lowest": bool(np.abs(whole_min[-3:]).max() <= 0.1 * height),
        "passes_last3_root": bool(np.abs(roots[-3:, 2] - roots[0, 2]).max() <= 0.1 * height),
        "passes_no_penetration_1e-4": bool(whole_min.min() >= -1e-4),
        "per_foot_min_z": {name: float(foot_min[:, i].min()) for i, name in enumerate(feet)},
    }


matrix = [matrix_row(seed, topology, root_mode) for seed in (42, 43) for root_mode in ("unconstrained", "continuous_root") for topology in ("original", "repaired_chain")]
(OUT / "sheep_matrix.json").write_text(json.dumps({
    "method": "60 evaluated-skin frames per clip, shared Blender ground z=0, all-four foot minimum z >5% rest height",
    "root_track_provenance": "External seven-pose guided clip with root-only official motion editing; not unguided text-to-motion",
    "results": matrix,
}, indent=2))

reference_original = np.load(RUN / "inputs/Sheep/motions/Sheep-anchor.npz")
reference_chain = np.load(RUN / "inputs/SheepChain/motions/Sheep-anchor.npz")
reference = {
    "root_position_max_abs_difference": float(np.abs(reference_original["global_positions"][:, 0] - reference_chain["global_positions"][:, 0]).max()),
    "root_facing_max_abs_difference": float(np.abs(reference_original["root_facing_quat"] - reference_chain["root_facing_quat"]).max()),
    "frame_count_original": int(len(reference_original["global_positions"])),
    "frame_count_chain": int(len(reference_chain["global_positions"])),
}
per_seed = {}
for seed in (42, 43):
    original = np.load(PREVIOUS[f"Sheep_jump_up_roottrack_{seed}"]["motion"]).astype(float)
    chain = np.load(PREVIOUS[f"Sheep_jump_up_chaintrack_{seed}"]["motion"]).astype(float)
    with np.load(RUN / "outputs/geometry" / f"Sheep_jump_up_roottrack_{seed}.npz") as a, np.load(RUN / "outputs/geometry" / f"Sheep_jump_up_chaintrack_{seed}.npz") as b:
        root_a = a["heads"][:, list(a["names"]).index("root")]
        root_b = b["heads"][:, list(b["names"]).index("root")]
    per_seed[str(seed)] = {
        "motion_shape_original": list(original.shape),
        "motion_shape_chain": list(chain.shape),
        "root_feature_3_to_8_max_abs_difference": float(np.abs(original[:, 0, 3:9] - chain[:, 0, 3:9]).max()),
        "root_feature_9_and_11_max_abs_difference": float(np.abs(original[:, 0, [9, 11]] - chain[:, 0, [9, 11]]).max()),
        "all_root_channels_max_abs_difference": float(np.abs(original[:, 0] - chain[:, 0]).max()),
        "blender_root_position_max_abs_difference": float(np.abs(root_a - root_b).max()),
        "prompt_original": PREVIOUS[f"Sheep_jump_up_roottrack_{seed}"]["prompt"],
        "prompt_chain": PREVIOUS[f"Sheep_jump_up_chaintrack_{seed}"]["prompt"],
        "checkpoint_equal": PREVIOUS[f"Sheep_jump_up_roottrack_{seed}"]["model"] == PREVIOUS[f"Sheep_jump_up_chaintrack_{seed}"]["model"],
        "asset_original": PREVIOUS[f"Sheep_jump_up_roottrack_{seed}"]["asset"],
        "asset_chain": PREVIOUS[f"Sheep_jump_up_chaintrack_{seed}"]["asset"],
    }

animal_tags = [
    "Cow_walk_forward_base_42", "Cow_walk_forward_base_43", "Cow_walk_forward_chain_42", "Cow_walk_forward_chain_43",
    "Pig_turn_around_old_42", "Pig_turn_around_base_43", "Pig_turn_around_prompt_42", "Pig_turn_around_prompt_43",
]
fields = [
    "root_delta", "root_yaw_deg", "body_yaw_deg", "lower_leg_deg", "foot_root_frame_stride",
    "foot_root_frame_lift", "grounded_pairs", "stance_mean_speed", "contact_coverage", "flight_frames",
    "longest_flight", "end_clearance", "min_clearance", "max_mesh_step", "max_joint_angle_step_deg",
]
animal_status = {tag: {key: PREVIOUS[tag][key] for key in fields} for tag in animal_tags}
(OUT / "cow_pig_status.json").write_text(json.dumps(animal_status, indent=2))
controls = {
    "reference_input_equivalence": reference,
    "per_seed_output_equivalence": per_seed,
    "fixed_conditions": {
        "prompt": "A sheep jumps up.",
        "checkpoint": PREVIOUS["Sheep_jump_up_chaintrack_42"]["model"],
        "frames": 60,
        "fps": 30,
        "seeds": [42, 43],
        "root_edit_keep_joints": ["root"],
    },
    "limitations": [
        "Continuous-root cells use an external guided root trajectory and root-only motion editing; they are not pure text-to-motion controls.",
        "No finish control with original topology or unconstrained root exists, so the finish pose blend cannot be isolated in a full factorial design.",
        "The explicit landing-prompt test exists only for original topology at seed 42 and is outside the 2x2 matrix.",
        "Topology changes joint order and can change effective sampling noise despite equal seeds and fixed root-reference features.",
    ],
}
(OUT / "control_checks.json").write_text(json.dumps(controls, indent=2))
print(json.dumps({"reference": reference, "per_seed": per_seed}, indent=2))
print("WROTE", OUT / "sheep_matrix.json", OUT / "cow_pig_status.json", OUT / "control_checks.json")
