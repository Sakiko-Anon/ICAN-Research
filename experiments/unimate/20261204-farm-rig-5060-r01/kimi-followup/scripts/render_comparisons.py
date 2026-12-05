import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1]
RUN = OUT.parent
PROJECT = RUN.parents[2]
GEOMETRY = OUT / "geometry"
MEDIA = OUT / "media"
MEDIA.mkdir(exist_ok=True)
W, H = 480, 370
FPS = 30
KEYFRAMES = [0, 15, 29, 44, 59]
DIRECTION = np.array([3.0, -1.3, 1.0])
DIRECTION /= np.linalg.norm(DIRECTION)
RIGHT = np.cross([0, 0, 1], DIRECTION)
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(DIRECTION, RIGHT)
BASIS = np.stack([RIGHT, UP], axis=1)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def font(size):
    for candidate in ("C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def load(seed, variant):
    tag = f"Sheep_{variant}_{seed}"
    path = GEOMETRY / f"{tag}.npz"
    with np.load(path) as data:
        result = {k: data[k] for k in ("vertices", "triangles", "colors", "glb", "glb_sha256")}
    glb = Path(str(result["glb"]))
    assert sha256(glb) == str(result["glb_sha256"]), (tag, "source GLB changed")
    result["tag"] = tag
    result["geometry_path"] = path
    return result


sets = {(seed, variant): load(seed, variant) for seed in (42, 43) for variant in ("old", "chaintrack", "finish")}
projected_min = []
projected_max = []
for data in sets.values():
    projected = data["vertices"] @ BASIS
    projected_min.append(projected.min(axis=(0, 1)))
    projected_max.append(projected.max(axis=(0, 1)))
lo = np.min(projected_min, axis=0)
hi = np.max(projected_max, axis=0)
scale = min((W - 42) / (hi[0] - lo[0]), (H - 98) / (hi[1] - lo[1]))
center = (hi + lo) / 2


def project(vertices):
    xy = (vertices @ BASIS - center) * scale
    return np.stack([W / 2 + xy[..., 0], H / 2 + 18 - xy[..., 1]], axis=-1)


def panel(data, frame, label):
    image = Image.new("RGB", (W, H), (236, 240, 242))
    draw = ImageDraw.Draw(image)
    for value in np.arange(-4, 4.1, 0.25):
        for line in (
            [[value, -4, 0], [value, 4, 0]],
            [[-4, value, 0], [4, value, 0]],
        ):
            draw.line([tuple(x) for x in project(np.array(line))], fill=(210, 218, 220))
    vertices = data["vertices"][frame]
    triangles = data["triangles"]
    points = vertices[triangles]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light = np.array([2.0, -3.0, 5.0])
    light /= np.linalg.norm(light)
    lambert = np.abs(normals @ light)
    colors = np.clip(((data["colors"] * 0.88 + 0.012) * (0.42 + 0.58 * lambert[:, None])) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
    flat = project(vertices).round().astype(int).tolist()
    order = np.argsort(points.mean(1) @ DIRECTION)
    for face in order:
        draw.polygon([tuple(flat[j]) for j in triangles[face]], fill=tuple(colors[face].tolist()))
    draw.rectangle((0, 0, W, 37), fill=(32, 47, 57))
    draw.text((12, 5), label, font=font(18), fill="white")
    draw.text((12, H - 24), f"clip {frame:02d}/59   {frame / FPS:.2f}s   ground z=0", font=font(14), fill=(41, 60, 68))
    return image


labels = {
    "old": "Old topology / free root",
    "chaintrack": "Foot chain + fixed root",
    "finish": "Finish = chaintrack + pose blend",
}
manifest = {
    "method": "Orthographic software rendering of freshly reimported, Blender-evaluated skinned vertices",
    "ground_z": 0.0,
    "fps": FPS,
    "canvas_per_panel": [W, H],
    "comparison_canvas": [3 * W, H],
    "keyframes_clip_indices": KEYFRAMES,
    "camera": {
        "type": "orthographic",
        "direction_toward_camera": DIRECTION.tolist(),
        "right": RIGHT.tolist(),
        "up": UP.tolist(),
        "pixels_per_world_unit": float(scale),
        "projected_center": center.tolist(),
        "shared_across_all_six_clips": True,
    },
    "sources": {},
    "outputs": {},
}
for key, data in sets.items():
    manifest["sources"][data["tag"]] = {
        "glb_absolute_path": str(data["glb"]),
        "glb_project_relative_path": str(Path(str(data["glb"])).relative_to(PROJECT)),
        "glb_sha256": str(data["glb_sha256"]),
        "geometry_absolute_path": str(data["geometry_path"]),
        "geometry_project_relative_path": str(data["geometry_path"].relative_to(PROJECT)),
        "geometry_sha256": sha256(data["geometry_path"]),
    }

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
for seed in (42, 43):
    stem = f"Sheep_old_chaintrack_finish_{seed}"
    movie = MEDIA / f"{stem}.mp4"
    sheet_path = MEDIA / f"{stem}_keyframes.jpg"
    if movie.exists() or sheet_path.exists():
        raise FileExistsError(f"Refusing to overwrite {movie} or {sheet_path}")
    selected = [sets[(seed, variant)] for variant in ("old", "chaintrack", "finish")]
    process = subprocess.Popen([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-n",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{3 * W}x{H}",
        "-framerate", str(FPS), "-i", "pipe:0", "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie),
    ], stdin=subprocess.PIPE)
    sheet = Image.new("RGB", (3 * W, H * len(KEYFRAMES)))
    for frame in range(60):
        image = Image.new("RGB", (3 * W, H))
        for column, (variant, data) in enumerate(zip(("old", "chaintrack", "finish"), selected)):
            image.paste(panel(data, frame, f"{labels[variant]} / seed {seed}"), (W * column, 0))
        process.stdin.write(image.tobytes())
        if frame in KEYFRAMES:
            sheet.paste(image, (0, KEYFRAMES.index(frame) * H))
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"ffmpeg failed for {movie}")
    sheet.save(sheet_path, quality=94)
    for path in (movie, sheet_path):
        manifest["outputs"][path.name] = {
            "absolute_path": str(path),
            "project_relative_path": str(path.relative_to(PROJECT)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "source_tags": [data["tag"] for data in selected],
        }
    print("RENDERED", movie, sha256(movie))

(OUT / "preview_manifest.json").write_text(json.dumps(manifest, indent=2))
print("WROTE", OUT / "preview_manifest.json")
