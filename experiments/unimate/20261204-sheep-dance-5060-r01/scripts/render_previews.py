import argparse
import hashlib
import json
import subprocess
import textwrap
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1]
PROJECT = OUT.parents[2]
FPS = 30
W, H = 520, 430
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


parser = argparse.ArgumentParser()
parser.add_argument("--groups", nargs="+", default=["primary"])
parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
args = parser.parse_args()
suffix = "_".join(args.groups)
media = OUT / "media" / suffix
media.mkdir(parents=True, exist_ok=True)

sets = {}
for group in args.groups:
    for seed in args.seeds:
        for path in sorted((OUT / "geometry").glob(f"{group}_*_{seed}.npz")):
            with np.load(path) as data:
                result = {k: data[k] for k in (
                    "vertices", "triangles", "colors", "glb", "glb_sha256",
                    "prompt", "seed", "case", "group"
                )}
            glb = Path(str(result["glb"]))
            assert sha256(glb) == str(result["glb_sha256"]), (path, "source GLB changed")
            result.update(tag=path.stem, geometry_path=path)
            sets[path.stem] = result
if not sets:
    raise RuntimeError("No geometry found")

projected_min = []
projected_max = []
for data in sets.values():
    projected = data["vertices"] @ BASIS
    projected_min.append(projected.min(axis=(0, 1)))
    projected_max.append(projected.max(axis=(0, 1)))
lo = np.min(projected_min, axis=0)
hi = np.max(projected_max, axis=0)
scale = min((W - 36) / (hi[0] - lo[0]), (H - 142) / (hi[1] - lo[1]))
center = (hi + lo) / 2


def project(vertices):
    xy = (vertices @ BASIS - center) * scale
    return np.stack([W / 2 + xy[..., 0], H / 2 + 43 - xy[..., 1]], axis=-1)


def panel(data, frame):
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
    draw.rectangle((0, 0, W, 101), fill=(32, 47, 57))
    draw.text((10, 5), f"{data['group']} / {data['case']} / seed {int(data['seed'])} / CFG 3.0", font=font(16), fill="white")
    prompt = str(data["prompt"])
    draw.multiline_text((10, 29), textwrap.fill(prompt, width=72), font=font(12), fill=(225, 235, 240), spacing=2)
    draw.text((10, H - 24), f"clip {frame:02d}/59   {frame / FPS:.2f}s   ground z=0", font=font(14), fill=(41, 60, 68))
    return image


def encode(path, frames):
    if path.exists():
        raise FileExistsError(path)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    process = subprocess.Popen([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-n",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{frames[0].width}x{frames[0].height}",
        "-framerate", str(FPS), "-i", "pipe:0", "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ], stdin=subprocess.PIPE)
    for image in frames:
        process.stdin.write(image.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")


manifest = {
    "method": "Orthographic software rendering of freshly reimported, Blender-evaluated skinned vertices; no motion post-processing",
    "ground_z": 0.0, "fps": FPS, "canvas_per_panel": [W, H],
    "keyframes_clip_indices": KEYFRAMES,
    "camera": {
        "type": "orthographic", "direction_toward_camera": DIRECTION.tolist(),
        "right": RIGHT.tolist(), "up": UP.tolist(), "pixels_per_world_unit": float(scale),
        "projected_center": center.tolist(), "shared_across_all_clips_in_manifest": True,
    },
    "sources": {}, "outputs": {},
}
for tag, data in sets.items():
    manifest["sources"][tag] = {
        "glb_absolute_path": str(data["glb"]),
        "glb_project_relative_path": str(Path(str(data["glb"])).relative_to(PROJECT)),
        "glb_sha256": str(data["glb_sha256"]),
        "geometry_project_relative_path": str(data["geometry_path"].relative_to(PROJECT)),
        "geometry_sha256": sha256(data["geometry_path"]),
        "prompt": str(data["prompt"]), "seed": int(data["seed"]),
    }

for tag, data in sets.items():
    movie = media / f"{tag}.mp4"
    sheet_path = media / f"{tag}_keyframes.jpg"
    if movie.exists() or sheet_path.exists():
        raise FileExistsError(f"Refusing to overwrite {movie} or {sheet_path}")
    frames = [panel(data, frame) for frame in range(60)]
    encode(movie, frames)
    sheet = Image.new("RGB", (W * len(KEYFRAMES), H))
    for column, frame in enumerate(KEYFRAMES):
        sheet.paste(frames[frame], (W * column, 0))
    sheet.save(sheet_path, quality=94)
    for path in (movie, sheet_path):
        manifest["outputs"][path.name] = {
            "absolute_path": str(path), "project_relative_path": str(path.relative_to(PROJECT)),
            "sha256": sha256(path), "bytes": path.stat().st_size, "source_tags": [tag],
        }
    print("RENDERED", movie, flush=True)

for group in args.groups:
    tags = [tag for tag in sets if tag.startswith(f"{group}_")]
    cases = []
    for tag in tags:
        case = str(sets[tag]["case"])
        if case not in cases:
            cases.append(case)
    group_seeds = sorted({int(sets[tag]["seed"]) for tag in tags})
    grid = {}
    for seed in group_seeds:
        for case in cases:
            tag = f"{group}_{case}_{seed}"
            if tag not in sets:
                raise KeyError(tag)
            grid[(seed, case)] = sets[tag]
    movie = media / f"{group}_overview.mp4"
    sheet_path = media / f"{group}_overview_keyframes.jpg"
    if movie.exists() or sheet_path.exists():
        raise FileExistsError(f"Refusing to overwrite {movie} or {sheet_path}")
    frames = []
    sheet = Image.new("RGB", (W * len(cases), H * len(group_seeds) * len(KEYFRAMES)))
    for frame in range(60):
        image = Image.new("RGB", (W * len(cases), H * len(group_seeds)))
        for row, seed in enumerate(group_seeds):
            for column, case in enumerate(cases):
                image.paste(panel(grid[(seed, case)], frame), (W * column, H * row))
        frames.append(image)
        if frame in KEYFRAMES:
            sheet.paste(image, (0, KEYFRAMES.index(frame) * H * len(group_seeds)))
    encode(movie, frames)
    sheet.save(sheet_path, quality=94)
    for path in (movie, sheet_path):
        manifest["outputs"][path.name] = {
            "absolute_path": str(path), "project_relative_path": str(path.relative_to(PROJECT)),
            "sha256": sha256(path), "bytes": path.stat().st_size,
            "source_tags": [data["tag"] if "tag" in data else tag for tag, data in sets.items() if tag in tags],
        }
    print("RENDERED", movie, flush=True)

manifest_path = OUT / f"preview_manifest_{suffix}.json"
if manifest_path.exists():
    raise FileExistsError(manifest_path)
manifest_path.write_text(json.dumps(manifest, indent=2))
print("WROTE", manifest_path)
