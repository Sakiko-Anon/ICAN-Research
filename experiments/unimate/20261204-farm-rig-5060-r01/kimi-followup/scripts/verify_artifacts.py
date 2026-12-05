import csv
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1]
PROJECT = OUT.parents[3]
TARGET = OUT / "verification.json"
if TARGET.exists():
    raise FileExistsError(TARGET)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


sources = json.loads((OUT / "sources.json").read_text())
preview = json.loads((OUT / "preview_manifest.json").read_text())
metrics = json.loads((OUT / "metrics.json").read_text())["results"]
factorial = json.loads((OUT / "factorial_metrics.json").read_text())["results"]
controls = json.loads((OUT / "control_checks.json").read_text())
checks = {}
for tag, record in sources.items():
    glb = PROJECT / record["project_relative_path"]
    geometry = PROJECT / record["geometry_npz"]
    assert sha256(glb) == record["sha256"]
    assert sha256(geometry) == preview["sources"][tag]["geometry_sha256"]
    with np.load(geometry) as data:
        vertices = data["vertices"]
        assert vertices.shape == (60, 1258, 3)
        assert np.isfinite(vertices).all()
        assert str(data["glb_sha256"]) == record["sha256"]
        assert np.max(np.linalg.norm(np.diff(vertices.astype(float), axis=0), axis=-1)) > 0
    checks[tag] = {"source_sha256_ok": True, "geometry_sha256_ok": True, "evaluated_vertices_shape": [60, 1258, 3]}
for seed in (42, 43):
    result = metrics[f"Sheep_finish_{seed}"]
    assert result["passes_preregistered_flight"]
    assert result["passes_last3_lowest_point"]
    assert result["passes_last3_root_height"]
    assert result["all_four_airborne_intervals_clip_frames"] == [[20, 38]]
assert len(factorial) == 8
for seed in ("42", "43"):
    assert controls["per_seed_output_equivalence"][seed]["all_root_channels_max_abs_difference"] == 0.0
with (OUT / "per_frame_metrics.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 360
assert all(sum(row["tag"] == tag for row in rows) == 60 for tag in sources)
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
for name, record in preview["outputs"].items():
    path = PROJECT / record["project_relative_path"]
    assert sha256(path) == record["sha256"]
    if path.suffix == ".mp4":
        result = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-f", "null", "-"], capture_output=True, text=True)
        assert result.returncode == 0, (name, result.stderr)
        metadata = subprocess.run([ffmpeg, "-i", str(path)], capture_output=True, text=True)
        assert "1440x370" in metadata.stderr and "30 fps" in metadata.stderr
        checks[name] = {"sha256_ok": True, "full_decode_ok": True, "canvas": [1440, 370], "fps": 30}
    else:
        with Image.open(path) as image:
            assert image.size == (1440, 1850)
            image.verify()
        checks[name] = {"sha256_ok": True, "image_verify_ok": True, "canvas": [1440, 1850]}
report = {
    "verified_at_local": datetime.now().astimezone().isoformat(),
    "status": "PASS",
    "source_clip_count": len(sources),
    "factorial_cell_count": len(factorial),
    "per_frame_csv_rows": len(rows),
    "checks": checks,
}
TARGET.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
