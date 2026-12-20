#!/usr/bin/env python3
"""Generate clean Blender-free unified 3D/2D export & humanml263->xbot converter helper scripts."""
import json
from pathlib import Path

EXP = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261220-simple-motion-comparison-r01")
cfg = json.loads((EXP / "config/experiment_config.json").read_text(encoding="utf-8"))

# Check humanml263 retargeting script exists
retarget_bvh = Path(r"D:\Projects\SSH\ican\dancingbox\DancingBox\tools\get_bvh.py")
print("get_bvh.py exists:", retarget_bvh.exists())
