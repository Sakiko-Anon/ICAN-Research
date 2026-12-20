#!/usr/bin/env python3
"""Generate MoCapAnything V2 per-video YAML configs reusing X-Bot zoo assets."""
import json
from pathlib import Path

EXP_WIN = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261220-simple-motion-comparison-r01")
EXP_WSL = "/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01"
ZOO_WSL = "/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/preprocessing/work/zoo"
TEMPLATE = Path(r"D:\Projects\SSH\ican\experiments\MoCapAnything_V2_setup\20261207-camera-3videos-xbot-r01\config\inference_video01.yaml").read_text(encoding="utf-8")

cfg = json.loads((EXP_WIN / "config/experiment_config.json").read_text(encoding="utf-8"))
out_dir = EXP_WIN / "config/mav2"
out_dir.mkdir(parents=True, exist_ok=True)

for name in cfg["videos"]:
    txt = TEMPLATE.replace(
        'name: "MAV2 Camera 3Videos XBot R01 video01"',
        f'name: "MAV2 SimpleMotion XBot {name}"',
    ).replace(
        "/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/preprocessing/work/videos_video01",
        f"{EXP_WSL}/intermediate/mav2/videos_{name}",
    ).replace(
        "/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01/outputs/mav2_raw_video01",
        f"{EXP_WSL}/mocap/{name}/mav2_raw",
    )
    (out_dir / f"inference_{name}.yaml").write_text(txt, encoding="utf-8")
    print("Wrote", out_dir / f"inference_{name}.yaml")
