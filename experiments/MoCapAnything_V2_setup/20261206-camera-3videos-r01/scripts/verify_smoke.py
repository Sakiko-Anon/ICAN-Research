#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np

exp = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01")
root = exp / "outputs/mav2_raw_smoke/videos_smoke/Mannequin22#smoke32"
out = {
    "time_note": "smoke verification; smoke != full video success",
    "expected_frames": 32,
    "root": str(root),
    "files": {},
    "checks": {},
}
for name in [
    "Mannequin22_Mannequin22_pose_pred.npy",
    "Mannequin22_Mannequin22_rot6d_pred.npy",
    "Mannequin22_Mannequin22_rot6d_pred.bvh",
    "Mannequin22_Mannequin22_pose_compare_camera.mp4",
    "Mannequin22_Mannequin22_pose_compare_side.mp4",
    "Mannequin22_Mannequin22_pose_compare_image.mp4",
]:
    p = root / name
    out["files"][name] = {"exists": p.exists(), "size": p.stat().st_size if p.exists() else 0}

pose = np.load(root / "Mannequin22_Mannequin22_pose_pred.npy")
rot = np.load(root / "Mannequin22_Mannequin22_rot6d_pred.npy")
out["checks"]["pose_shape"] = list(pose.shape)
out["checks"]["rot_shape"] = list(rot.shape)
out["checks"]["pose_frames"] = int(pose.shape[0])
out["checks"]["rot_frames"] = int(rot.shape[0])
out["checks"]["pose_finite"] = bool(np.isfinite(pose).all())
out["checks"]["rot_finite"] = bool(np.isfinite(rot).all())
out["checks"]["pose_nan"] = int(np.isnan(pose).sum())
out["checks"]["rot_nan"] = int(np.isnan(rot).sum())
# bvh frame count rough
bvh = (root / "Mannequin22_Mannequin22_rot6d_pred.bvh").read_text(encoding="utf-8", errors="replace")
frames = sum(1 for ln in bvh.splitlines() if ln.strip().startswith("Frame Time:") or False)
# count motion frames: lines after motion section - simpler: Frames: N
import re
m = re.search(r"Frames:\s*(\d+)", bvh)
out["checks"]["bvh_frames"] = int(m.group(1)) if m else None
final = exp / "outputs/mav2_raw_smoke/videos_smoke/Mannequin22#smoke32_final.mp4"
out["files"]["final.mp4"] = {"exists": final.exists(), "size": final.stat().st_size if final.exists() else 0}
out["stage_mark"] = "PASS" if out["checks"]["pose_frames"] == 32 and out["checks"]["rot_frames"] == 32 and out["checks"]["pose_finite"] else "PARTIAL"
out["caveats"] = [
    "Wild mode MPJPE 0.0 in log is placeholder, not MoCap accuracy",
    "Missing pose_compare_front.mp4 caused 4-panel hstack warn; separate views kept",
    "Smoke is 32 frames only; must not claim 371/411/362 success",
]
path = exp / "logs/smoke/verification.json"
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
