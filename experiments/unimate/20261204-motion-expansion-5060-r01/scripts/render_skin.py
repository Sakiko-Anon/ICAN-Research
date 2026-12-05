import hashlib
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RUN = Path('/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01')
tag = sys.argv[1]
job = json.loads((RUN / 'jobs' / f'{tag}.json').read_text(encoding='utf-8'))
metrics = json.loads((RUN / 'analysis' / tag / 'metrics.json').read_text(encoding='utf-8'))
media = RUN / 'media'
media.mkdir(exist_ok=True)
with np.load(RUN / 'roundtrip' / tag / 'geometry.npz') as data:
    geometry = {key: data[key] for key in ('vertices', 'triangles', 'colors', 'roots', 'rest', 'glb', 'glb_sha256')}
vertices = geometry['vertices']
triangles = geometry['triangles']
colors_base = geometry['colors'].astype(float)
roots = geometry['roots'].astype(float)
rest = geometry['rest'].astype(float)
T = len(vertices)
FPS = int(job['fps'])
W, H = 512, 420
DIRECTION = np.array([3.0, -4.0, 2.4])
DIRECTION /= np.linalg.norm(DIRECTION)
RIGHT = np.cross([0, 0, 1], DIRECTION)
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(DIRECTION, RIGHT)
BASIS = np.stack([RIGHT, UP], axis=1)
rest_projected = rest @ BASIS
rest_span = np.ptp(rest_projected, axis=0)
REST_CENTER_OFFSET = (rest_projected.min(axis=0) + rest_projected.max(axis=0)) / 2 - roots[0] @ BASIS
SCALE = min((W - 90) / max(rest_span[0], 0.1), (H - 155) / max(rest_span[1], 0.1))
FONT_PATH = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')


def font(size):
    return ImageFont.truetype(str(FONT_PATH), size) if FONT_PATH.is_file() else ImageFont.load_default()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha256(Path(str(geometry['glb']))) == str(geometry['glb_sha256'])
segment_starts = job['segment_starts']
segment_ends = segment_starts[1:] + [T]
per_frame_yaw = []
import csv
with (RUN / 'analysis' / tag / 'per_frame.csv').open(newline='', encoding='utf-8') as handle:
    per_frame_yaw = [float(row['yaw_deg_unwrapped']) for row in csv.DictReader(handle)]


def render(frame):
    image = Image.new('RGB', (W, H), (236, 240, 242))
    draw = ImageDraw.Draw(image)
    center = roots[frame] @ BASIS + REST_CENTER_OFFSET

    def project(points):
        xy = (points @ BASIS - center) * SCALE
        return np.stack([W / 2 + xy[..., 0], H / 2 + 6 - xy[..., 1]], axis=-1)

    root_x, root_y = roots[frame, :2]
    for offset in np.arange(-6, 6.01, 0.5):
        gx = np.floor(root_x * 2) / 2 + offset
        gy = np.floor(root_y * 2) / 2 + offset
        for line in (
            [[gx, root_y - 6, 0], [gx, root_y + 6, 0]],
            [[root_x - 6, gy, 0], [root_x + 6, gy, 0]],
        ):
            draw.line([tuple(x) for x in project(np.array(line))], fill=(205, 214, 218), width=1)
    if frame > 0:
        trail = np.concatenate([roots[:frame + 1, :2], np.zeros((frame + 1, 1))], axis=1)
        draw.line([tuple(x) for x in project(trail)], fill=(55, 135, 180), width=2)
    current = vertices[frame]
    points = current[triangles]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light = np.array([2.0, -3.0, 5.0])
    light /= np.linalg.norm(light)
    lambert = np.abs(normals @ light)
    colors = np.clip(((colors_base * 0.88 + 0.012) * (0.42 + 0.58 * lambert[:, None])) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
    flat = project(current).round().astype(int).tolist()
    order = np.argsort(points.mean(1) @ DIRECTION)
    for face in order:
        draw.polygon([tuple(flat[index]) for index in triangles[face]], fill=tuple(colors[face].tolist()))
    segment = int(np.searchsorted(segment_starts, frame, side='right') - 1)
    near_seam = next((s for s in job['first_new_frames'] if abs(frame - s) <= 5), None)
    draw.rectangle((0, 0, W, 53), fill=(32, 47, 57))
    draw.text((9, 4), f'{tag}  frame {frame}/{T - 1}  t={frame / FPS:.3f}s', font=font(15), fill='white')
    prompt = job['prompts'][segment]
    draw.text((9, 26), f'seg {segment} [{segment_starts[segment]},{segment_ends[segment]}): {prompt}', font=font(12), fill='white')
    draw.text((9, H - 51), f'root Blender XYZ=({roots[frame, 0]:.3f},{roots[frame, 1]:.3f},{roots[frame, 2]:.3f})', font=font(12), fill=(41, 60, 68))
    draw.text((9, H - 34), f'yaw={per_frame_yaw[frame]:.1f} deg  actual evaluated GLB skin  {FPS} fps', font=font(12), fill=(41, 60, 68))
    if near_seam is not None:
        draw.text((9, H - 17), f'SEAM {near_seam} neighborhood: frame offset {frame - near_seam:+d}', font=font(12), fill=(170, 50, 40))
    else:
        draw.text((9, H - 17), 'blue=root ground trail; fixed world axes; camera follows root', font=font(12), fill=(41, 60, 68))
    return image


movie = media / f'{tag}.mp4'
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
process = subprocess.Popen([
    ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
    '-pixel_format', 'rgb24', '-video_size', f'{W}x{H}', '-framerate', str(FPS),
    '-i', 'pipe:0', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart', str(movie),
], stdin=subprocess.PIPE)
keyframes = {0, T - 1}
for start, end in zip(segment_starts, segment_ends):
    keyframes.update((start, end - 1))
for seam in job['first_new_frames']:
    keyframes.update((seam - 5, seam - 1, seam, seam + 1, seam + 5))
keyframes = sorted(frame for frame in keyframes if 0 <= frame < T)
sheet_columns = 4
sheet_rows = (len(keyframes) + sheet_columns - 1) // sheet_columns
sheet = Image.new('RGB', (sheet_columns * W, sheet_rows * H), (236, 240, 242))
for frame in range(T):
    image = render(frame)
    process.stdin.write(image.tobytes())
    if frame in keyframes:
        index = keyframes.index(frame)
        sheet.paste(image, ((index % sheet_columns) * W, (index // sheet_columns) * H))
process.stdin.close()
if process.wait():
    raise RuntimeError(f'ffmpeg failed for {movie}')
sheet_path = media / f'{tag}_keyframes.jpg'
sheet.save(sheet_path, quality=93)
manifest = {
    'tag': tag,
    'method': 'Actual GLB reimported in Blender; every frame uses ARMATURE-modifier evaluated mesh vertices. Software orthographic shading only; no motion edits, smoothing, retiming or aesthetic replacement.',
    'camera': 'Fixed world orientation, root-following center; blue ground trail retains world displacement.',
    'fps': FPS, 'frames': T, 'duration_seconds': T / FPS,
    'source_glb': str(geometry['glb']), 'source_glb_sha256': str(geometry['glb_sha256']),
    'video': str(movie), 'video_sha256': sha256(movie), 'video_bytes': movie.stat().st_size,
    'keyframes': str(sheet_path), 'keyframe_indices': keyframes,
    'keyframes_sha256': sha256(sheet_path), 'canvas': [W, H],
}
(media / f'{tag}_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
print('RENDERED', tag, 'frames', T, 'fps', FPS, 'video', movie, flush=True)
