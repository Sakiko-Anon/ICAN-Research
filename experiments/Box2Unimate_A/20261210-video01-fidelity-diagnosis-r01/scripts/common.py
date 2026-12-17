"""Paths and numeric conventions for the frozen video_01 audit."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
EXP = ROOT / "experiments"
MOGEN = EXP / "mogen_comparison/20261210-video01-mogen-comparison-r01"
BOX = MOGEN / "box2unimate_a"
STITCH = EXP / "Box2Unimate_A/20261210-video01-unimate-stitch-r01"
MOCAP = EXP / "dancingbox/20261210-video01-mocap-full-r01"
ADAPTER = MOCAP / "downstream/box2unimate_a"
OLD = EXP / "Box2Unimate_A/20261204-video01-5060-r01"
SOURCE = ROOT / "dancingbox/results_5090/camera_tests/video_01/input"
VIDEO = SOURCE / "processed_h264.mp4"
GROUPS = ("dense_42", "dense_43", "sparse_42", "sparse_43")
STARTS = (0, 45, 90, 135, 180, 225, 270, 315)
SEAMS = np.array((60, 105, 150, 195, 240, 285, 330))
S = np.arange(371)
ARM = ("LeftArm", "LeftForeArm", "LeftHand")
LEGS = ("LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot")
TORSO = ("Hips", "Spine", "Spine1", "Spine2")
KEYS = MOGEN / "comparison/keyframes/source_labels.csv"


def csv_read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    path = RUN / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path = RUN / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def nload(path):
    with np.load(path) as data:
        return dict(data)


def norm(value):
    return np.linalg.norm(value, axis=-1)


def rms(value):
    return float(np.sqrt(np.mean(np.square(value))))


def unit(value):
    return value / np.maximum(norm(value)[..., None], 1e-15)


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(unit(a) * unit(b), axis=-1), -1, 1)))


def idx(names, short):
    return list(names).index("mixamorig:" + short)


def qmatrix(quat):
    shape = quat.shape[:-1]
    return Rotation.from_quat(quat[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(*shape, 3, 3)


def fk(local, root, parents, offsets):
    glob = local.copy()
    xyz = np.empty((*local.shape[:2], 3))
    xyz[:, 0] = root
    for j, p in enumerate(parents[1:], start=1):
        xyz[:, j] = xyz[:, p] + glob[:, p] @ offsets[j]
        glob[:, j] = glob[:, p] @ local[:, j]
    return xyz, glob


def xyz_row(prefix, value):
    return {f"{prefix}_{axis}": float(v) if np.isfinite(v) else "" for axis, v in zip("xyz", value)}


def history_paths():
    for name in ("fixed_ik", "linear_fixed_ik", *GROUPS):
        yield name, BOX / name
    for branch in ("overlap_blend", "conditioned_sliding"):
        for name in GROUPS:
            yield f"{branch}_{name}", STITCH / branch / name
