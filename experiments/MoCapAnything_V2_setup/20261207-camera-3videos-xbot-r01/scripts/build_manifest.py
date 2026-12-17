#!/usr/bin/env python3
"""Generate run.json and manifest.json for 20261207-camera-3videos-xbot-r01."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261207-camera-3videos-xbot-r01")

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

run_cfg = {
    "experiment_id": "20261207-camera-3videos-xbot-r01",
    "baseline_id": "20261206-camera-3videos-r01",
    "model_rig": "XBot (Mixamo X Bot.fbx, 65 -> 52 joints)",
    "rig_fbx_sha256": sha256(EXP / "rig/original/X Bot.fbx"),
    "checkpoint": "/mnt/d/Projects/SSH/ican/MoCapAnything_V2/checkpoints/video2pos2rot_epoch60.pt",
    "checkpoint_sha256": "f201f553225e937c743486db05c1edf10af37dce096d0c0e8722dda90de0b28f",
    "seed": 42,
    "fps": 30,
    "videos": {
        "video01": {"frames": 371, "resolution": "1080x1920"},
        "video02": {"frames": 411, "resolution": "1080x1920"},
        "video03": {"frames": 362, "resolution": "1080x1920"},
    },
    "status": "PASS",
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
}
(EXP / "run.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

key_files = [
    EXP / "README.md",
    EXP / "REPORT_zh.md",
    EXP / "COMMANDS.md",
    EXP / "run.json",
    EXP / "metrics/summary.json",
    EXP / "outputs/previews/video01_preview.png",
    EXP / "outputs/previews/video02_preview.png",
    EXP / "outputs/previews/video03_preview.png",
    EXP / "outputs/blender/video01/video01_character.mp4",
    EXP / "outputs/blender/video02/video02_character.mp4",
    EXP / "outputs/blender/video03/video03_character.mp4",
    EXP / "outputs/blender/video01/video01_character.fbx",
    EXP / "outputs/blender/video02/video02_character.fbx",
    EXP / "outputs/blender/video03/video03_character.fbx",
]
manifest = {
    **run_cfg,
    "artifacts": [
        {
            "path": str(p.relative_to(EXP)),
            "size_bytes": p.stat().st_size,
            "sha256": sha256(p),
        }
        for p in key_files if p.exists()
    ],
}
(EXP / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Wrote run.json and manifest.json with", len(manifest["artifacts"]), "artifacts")
