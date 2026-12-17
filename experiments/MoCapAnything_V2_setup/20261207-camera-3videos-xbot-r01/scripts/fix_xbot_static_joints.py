#!/usr/bin/env python3
"""Clear static_rot_joints for XBot in species_info_dict.npy.

Because X Bot.fbx only contains a 2-frame static T-pose, build_species_info.py
marked all 51 non-root joints as static_rot_joints, causing Pose2RotMemoryRestModel
to overwrite all predicted rotations with the T-pose reference.
"""
from pathlib import Path
import numpy as np

p = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/preprocessing/work/zoo/species_info_dict.npy")
d = np.load(p, allow_pickle=True).item()
print("Before static_rot_joints:", len(d["XBot"]["static_rot_joints"]), d["XBot"]["static_rot_joints"][:10])
d["XBot"]["static_rot_joints"] = []
np.save(p, d)
d2 = np.load(p, allow_pickle=True).item()
print("After static_rot_joints:", d2["XBot"]["static_rot_joints"])
