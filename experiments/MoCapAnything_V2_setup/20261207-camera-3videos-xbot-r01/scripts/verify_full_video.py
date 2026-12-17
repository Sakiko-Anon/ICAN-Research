#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path
import numpy as np

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01")
vid = sys.argv[1]
expected = int(sys.argv[2])

cands = list((EXP / f"outputs/mav2_raw_{vid}").rglob("*_pose_pred.npy"))
out = {"vid": vid, "expected": expected, "pose_files": [str(p) for p in cands]}
if not cands:
    out["stage"] = "FAIL"
    out["reason"] = "no pose_pred.npy"
else:
    p = cands[0]
    pose = np.load(p)
    rotp = Path(str(p).replace("_pose_pred.npy", "_rot6d_pred.npy"))
    bvh = Path(str(p).replace("_pose_pred.npy", "_rot6d_pred.bvh"))
    rot = np.load(rotp) if rotp.exists() else None
    out["pose_shape"] = list(pose.shape)
    out["pose_frames"] = int(pose.shape[0])
    out["pose_finite"] = bool(np.isfinite(pose).all())
    if rot is not None:
        out["rot_shape"] = list(rot.shape)
        out["rot_frames"] = int(rot.shape[0])
        out["rot_finite"] = bool(np.isfinite(rot).all())
    if bvh.exists():
        m = re.search(r"Frames:\s*(\d+)", bvh.read_text(encoding="utf-8", errors="replace"))
        out["bvh_frames"] = int(m.group(1)) if m else None
    ok = (
        out["pose_frames"] == expected
        and out.get("rot_frames") == expected
        and out.get("bvh_frames") == expected
        and out["pose_finite"]
        and out.get("rot_finite", False)
    )
    out["stage"] = "PASS" if ok else "PARTIAL"

path = EXP / f"logs/{vid}/verification.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
if out["stage"] != "PASS":
    sys.exit(1)
