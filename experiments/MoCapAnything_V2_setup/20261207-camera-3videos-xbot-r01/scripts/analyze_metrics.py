#!/usr/bin/env python3
"""Compute quantitative motion metrics and side-by-side previews for XBot R01."""
import json
from pathlib import Path
import numpy as np
import cv2

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01")
PREV = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01")
ZOO = EXP / "preprocessing/work/zoo"

species_info = np.load(ZOO / "species_info_dict.npy", allow_pickle=True).item()
xbot_info = species_info["XBot"]
joints_name = xbot_info["joints_name"]
J = len(joints_name)
dist_mat = xbot_info["joints_distance"]
rel_mat = xbot_info["joint_relation"]
# parent-child edges: rel_mat[child, parent] == 1 (parent) or 2 (child)
edges = []
for i in range(J):
    for j in range(J):
        if rel_mat[i, j] == 1:  # j is parent of i
            edges.append((j, i))

metrics = {"rig": "XBot", "num_joints": J, "num_edges": len(edges), "videos": {}}

(EXP / "outputs/previews").mkdir(parents=True, exist_ok=True)
(EXP / "metrics").mkdir(parents=True, exist_ok=True)

for vid, expected in [("video01", 371), ("video02", 411), ("video03", 362)]:
    pose_p = EXP / f"outputs/mav2_raw_{vid}/videos_{vid}/XBot#{vid}/XBot_XBot_pose_pred.npy"
    rot_p = EXP / f"outputs/mav2_raw_{vid}/videos_{vid}/XBot#{vid}/XBot_XBot_rot6d_pred.npy"
    blender_rep_p = EXP / f"outputs/blender/{vid}/report.json"

    pose = np.load(pose_p)[:, :J, :]  # (T, J, 3)
    rot = np.load(rot_p)[:, :J, :]

    # Velocity, acceleration, jerk
    vel = np.linalg.norm(np.diff(pose, axis=0), axis=-1) * 30.0  # m/s (approx)
    acc = np.linalg.norm(np.diff(pose, n=2, axis=0), axis=-1) * (30.0 ** 2)
    jerk = np.linalg.norm(np.diff(pose, n=3, axis=0), axis=-1) * (30.0 ** 3)

    # Bone length variance across edges
    edge_stds = []
    edge_means = []
    for p_idx, c_idx in edges:
        bl = np.linalg.norm(pose[:, c_idx, :] - pose[:, p_idx, :], axis=-1)
        edge_means.append(float(bl.mean()))
        edge_stds.append(float(bl.std()))

    # Root upward Y < 0 check (head Y < hips Y)
    head_idx = joints_name.index("mixamorig:Head")
    hips_idx = joints_name.index("mixamorig:Hips")
    inverted_frames = int(np.sum(pose[:, head_idx, 1] < pose[:, hips_idx, 1]))

    blender_rep = json.loads(blender_rep_p.read_text(encoding="utf-8")) if blender_rep_p.exists() else {}

    metrics["videos"][vid] = {
        "expected_frames": expected,
        "pose_frames": int(pose.shape[0]),
        "rot_frames": int(rot.shape[0]),
        "pose_finite": bool(np.isfinite(pose).all()),
        "rot_finite": bool(np.isfinite(rot).all()),
        "head_below_hips_frames": inverted_frames,
        "mean_joint_vel": float(vel.mean()),
        "max_joint_vel": float(vel.max()),
        "mean_joint_jerk": float(jerk.mean()),
        "max_bone_len_std": float(max(edge_stds)) if edge_stds else 0.0,
        "mean_bone_len_std": float(np.mean(edge_stds)) if edge_stds else 0.0,
        "blender_mapped_bones": blender_rep.get("mapped_bone_count"),
        "blender_fbx_roundtrip": blender_rep.get("fbx_roundtrip"),
        "blender_render_elapsed_s": blender_rep.get("render", {}).get("elapsed_seconds"),
    }

    # Build 3-panel preview at 3 timestamps (20%, 50%, 80%)
    src_mp4 = EXP / f"preprocessing/work/videos/XBot#{vid}.mp4"
    skel_mp4 = EXP / f"outputs/mav2_raw_{vid}/videos_{vid}/XBot#{vid}/XBot_XBot_pose_compare_camera.mp4"
    char_mp4 = EXP / f"outputs/blender/{vid}/{vid}_character.mp4"

    caps = [cv2.VideoCapture(str(p)) for p in (src_mp4, skel_mp4, char_mp4)]
    rows = []
    for frac in (0.2, 0.5, 0.8):
        f_idx = min(int(expected * frac), expected - 1)
        panels = []
        for cap in caps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = np.zeros((480, 270, 3), dtype=np.uint8)
            h, w = frame.shape[:2]
            target_h = 360
            target_w = max(1, int(round(w * target_h / h)))
            panels.append(cv2.resize(frame, (target_w, target_h)))
        row = np.hstack(panels)
        rows.append(row)
    for cap in caps:
        cap.release()
    # Pad rows to same width if needed and vstack
    max_w = max(r.shape[1] for r in rows)
    padded = [
        cv2.copyMakeBorder(r, 0, 0, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
        for r in rows
    ]
    grid = np.vstack(padded)
    cv2.imwrite(str(EXP / f"outputs/previews/{vid}_preview.png"), grid)

(EXP / "metrics/summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))
