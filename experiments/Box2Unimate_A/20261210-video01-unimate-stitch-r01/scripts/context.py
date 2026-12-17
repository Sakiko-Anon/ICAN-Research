
"""Read-only adapter to the preceding Box2UniMate_A experiment."""
import hashlib
import sys
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
HISTORY = ROOT / "experiments/mogen_comparison/20261210-video01-mogen-comparison-r01"
BOX = HISTORY / "box2unimate_a"
sys.path.insert(0, str(BOX))
import sample_52 as historical
from layout import Layout

CFG = json.loads((RUN / "config/protocol.json").read_text(encoding="utf-8-sig"))
LAYOUT = Layout(CFG["features"], CFG["window"], CFG["overlap"])
GROUPS = [f"{mode}_{seed}" for mode in CFG["modes"] for seed in CFG["seeds"]]
VIDEO = ROOT / "dancingbox/results_5090/camera_tests/video_01/input/processed_h264.mp4"


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**22), b''):
            sha.update(chunk)
    return sha.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_window(tag, lo):
    with np.load(BOX / tag / f"window_{lo:03d}.npz") as data:
        return data["features"], data["known"], data["mask"]


def save_motion(folder, pose, rig, scale, *, expected_poses=CFG["poses"], **arrays):
    n = len(pose.fk)
    assert n == expected_poses
    np.savez_compressed(folder / "motion.npz", global_positions=pose.fk,
                        local_rotations=pose.local, facing=pose.facing,
                        root=pose.root, parents=rig["parents"], joint_names=rig["joint_names"],
                        scale_to_frozen=1 / scale, fps=CFG["fps"], source_indices=np.arange(n), **arrays)



