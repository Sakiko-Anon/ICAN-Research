import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1]
PROJECT = OUT.parents[2]
PREVIOUS = PROJECT / "experiments/unimate/20261204-farm-rig-5060-r01"
CHECKPOINT = PROJECT / "unimate/UniMate_Local/UniMate/outputs/unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt"
COND = PREVIOUS / "inputs/SheepChain/cond.npy"
CANONICAL = PREVIOUS / "inputs/SheepChain/Sheep.glb"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--groups", nargs="+", default=["primary"])
args = parser.parse_args()
suffix = "_".join(args.groups)
sources = json.loads((OUT / f"sources_{suffix}.json").read_text())
metrics = json.loads((OUT / f"metrics_{suffix}.json").read_text())["results"]
preview = json.loads((OUT / f"preview_manifest_{suffix}.json").read_text())
checks = []
for tag, source in sources.items():
    glb = PROJECT / source["project_relative_path"]
    assert glb.is_file() and sha256(glb) == source["sha256"]
    result = metrics[tag]
    assert result["frames"] == 60 and result["fps"] == 30
    assert result["cfg_scale"] == 3.0
    assert Path(result["checkpoint"]) == CHECKPOINT
    assert Path(result["cond_path"]) == COND
    assert Path(result["canonical_glb"]) == CANONICAL
    geometry = PROJECT / source["geometry_npz"]
    with np.load(geometry) as data:
        assert data["vertices"].shape == (60, 1258, 3)
        assert str(data["glb_sha256"]) == source["sha256"]
        assert str(data["prompt"]) == source["prompt"]
        assert int(data["seed"]) == source["seed"]
        assert np.isfinite(data["vertices"]).all()
    checks.append({"tag": tag, "glb_sha256": source["sha256"], "geometry_vertices": [60, 1258, 3], "status": "PASS"})

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
media_checks = []
for name, record in preview["outputs"].items():
    path = PROJECT / record["project_relative_path"]
    assert path.is_file() and sha256(path) == record["sha256"]
    if path.suffix == ".mp4":
        decoded = subprocess.run([
            ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"
        ], capture_output=True, text=True)
        assert decoded.returncode == 0 and not decoded.stderr.strip(), (path, decoded.stderr)
        frames, duration = imageio_ffmpeg.count_frames_and_secs(str(path))
        reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
        stream = next(reader)
        reader.close()
        assert int(stream["fps"]) == 30
        assert frames == 60
        assert abs(duration - 2.0) < 0.001
        media_checks.append({"path": record["project_relative_path"], "sha256": record["sha256"], "stream": stream, "decoded_frames": frames, "duration_seconds": duration, "full_decode": "PASS"})
    else:
        with Image.open(path) as image:
            image.verify()
        media_checks.append({"path": record["project_relative_path"], "sha256": record["sha256"], "image_verify": "PASS"})

result = {
    "status": "PASS", "groups": args.groups,
    "checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha256(CHECKPOINT),
    "cond": str(COND), "cond_sha256": sha256(COND),
    "canonical_glb": str(CANONICAL), "canonical_glb_sha256": sha256(CANONICAL),
    "source_checks": checks, "media_checks": media_checks,
}
path = OUT / f"verification_{suffix}.json"
if path.exists():
    raise FileExistsError(path)
path.write_text(json.dumps(result, indent=2))
print("PASS", len(checks), "GLB/geometry sources and", len(media_checks), "media files")
print("WROTE", path)
