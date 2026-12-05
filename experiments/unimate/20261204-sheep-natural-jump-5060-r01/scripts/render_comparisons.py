import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[2]
GEOMETRY = RUN / 'exports/geometry'
MEDIA = RUN / 'media'
MEDIA.mkdir(exist_ok=True)
W, H = 420, 360
FPS = 30
KEYFRAMES = [0, 7, 19, 28, 39, 50, 58, 59]
KEYFRAMES_BY_VIDEO = {'best_reference': [0, 10, 14, 20, 24, 28, 33, 38, 43, 48, 54, 59]}
DIRECTION = np.array([3.0, -1.3, 1.0])
DIRECTION /= np.linalg.norm(DIRECTION)
RIGHT = np.cross([0, 0, 1], DIRECTION)
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(DIRECTION, RIGHT)
BASIS = np.stack([RIGHT, UP], axis=1)
LABELS = {
    'reference': 'Reference finish42 (synthetic)',
    'a_42': 'A endpoints seed42', 'a_43': 'A endpoints seed43',
    'b_42': 'B +apex28 seed42', 'b_43': 'B +apex28 seed43',
    'd_42': 'D model 5 poses seed42', 'd_43': 'D model 5 poses seed43',
    'c_slerp': 'C 3-pose SLERP linear', 'c_smooth': 'C 3-pose smoothstep (extra)',
    'd_slerp': 'D 5-pose SLERP linear', 'd_smooth': 'D 5-pose smoothstep (extra)',
}
VIDEOS = {
    'ab_seed42': ['reference', 'a_42', 'b_42', 'c_slerp'],
    'ab_seed43': ['reference', 'a_43', 'b_43', 'c_slerp'],
    'c_reference_controls': ['reference', 'c_slerp', 'c_smooth'],
    'd_seed42': ['reference', 'b_42', 'd_42', 'd_slerp', 'd_smooth'],
    'd_seed43': ['reference', 'b_43', 'd_43', 'd_slerp', 'd_smooth'],
    'best_reference': ['reference', 'd_slerp', 'd_smooth'],
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def font(size):
    path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default()


def load(tag):
    path = GEOMETRY / f'{tag}.npz'
    with np.load(path) as data:
        result = {key: data[key] for key in ('vertices', 'triangles', 'colors', 'roots', 'glb', 'glb_sha256')}
    glb = Path(str(result['glb']))
    assert sha256(glb) == str(result['glb_sha256'])
    result['tag'] = tag
    result['geometry_path'] = path
    return result


def camera_for(data_sets):
    projected_min = []
    projected_max = []
    for data in data_sets:
        projected = data['vertices'] @ BASIS
        projected_min.append(projected.min(axis=(0, 1)))
        projected_max.append(projected.max(axis=(0, 1)))
    lo = np.min(projected_min, axis=0)
    hi = np.max(projected_max, axis=0)
    scale = min((W - 42) / (hi[0] - lo[0]), (H - 105) / (hi[1] - lo[1]))
    return scale, (hi + lo) / 2


def panel(data, frame, label, scale, center):
    def project(vertices):
        xy = (vertices @ BASIS - center) * scale
        return np.stack([W / 2 + xy[..., 0], H / 2 + 18 - xy[..., 1]], axis=-1)

    image = Image.new('RGB', (W, H), (236, 240, 242))
    draw = ImageDraw.Draw(image)
    for value in np.arange(-4, 4.1, 0.25):
        for line in ([[value, -4, 0], [value, 4, 0]], [[-4, value, 0], [4, value, 0]]):
            draw.line([tuple(x) for x in project(np.array(line))], fill=(210, 218, 220))
    vertices = data['vertices'][frame]
    triangles = data['triangles']
    points = vertices[triangles]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light = np.array([2.0, -3.0, 5.0])
    light /= np.linalg.norm(light)
    lambert = np.abs(normals @ light)
    colors = np.clip(((data['colors'] * 0.88 + 0.012) * (0.42 + 0.58 * lambert[:, None])) ** (1 / 2.2) * 255, 0, 255).astype(np.uint8)
    flat = project(vertices).round().astype(int).tolist()
    order = np.argsort(points.mean(1) @ DIRECTION)
    for face in order:
        draw.polygon([tuple(flat[index]) for index in triangles[face]], fill=tuple(colors[face].tolist()))
    draw.rectangle((0, 0, W, 37), fill=(32, 47, 57))
    draw.text((10, 5), label, font=font(16), fill='white')
    draw.text((10, H - 39), f'clip {frame:02d}/59  {frame / FPS:.2f}s  ground z=0', font=font(13), fill=(41, 60, 68))
    draw.text((10, H - 21), f'root z={data["roots"][frame, 2]:.4f}', font=font(13), fill=(41, 60, 68))
    return image


manifest = {
    'method': 'Orthographic software rendering of freshly reimported Blender-evaluated skinned vertices; no NPY skeleton-only rendering.',
    'fps': FPS,
    'keyframes_clip_indices_default': KEYFRAMES,
    'keyframes_clip_indices_by_video': KEYFRAMES_BY_VIDEO,
    'canvas_per_panel': [W, H],
    'camera_direction_toward_camera': DIRECTION.tolist(),
    'camera_shared_within_each_video': True,
    'sources': {},
    'outputs': {},
}
all_tags = sorted({tag for tags in VIDEOS.values() for tag in tags})
loaded = {tag: load(tag) for tag in all_tags}
for tag, data in loaded.items():
    manifest['sources'][tag] = {
        'glb': str(data['glb']),
        'glb_sha256': str(data['glb_sha256']),
        'geometry': str(data['geometry_path']),
        'geometry_sha256': sha256(data['geometry_path']),
    }
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
for name, tags in VIDEOS.items():
    selected = [loaded[tag] for tag in tags]
    keyframes = KEYFRAMES_BY_VIDEO.get(name, KEYFRAMES)
    scale, center = camera_for(selected)
    movie = MEDIA / f'{name}.mp4'
    sheet_path = MEDIA / f'{name}_keyframes.jpg'
    process = subprocess.Popen([
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
        '-pixel_format', 'rgb24', '-video_size', f'{len(tags) * W}x{H}', '-framerate', str(FPS),
        '-i', 'pipe:0', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(movie),
    ], stdin=subprocess.PIPE)
    sheet = Image.new('RGB', (len(tags) * W, H * len(keyframes)))
    for frame in range(60):
        image = Image.new('RGB', (len(tags) * W, H))
        for column, (data, tag) in enumerate(zip(selected, tags)):
            image.paste(panel(data, frame, LABELS[tag], scale, center), (W * column, 0))
        process.stdin.write(image.tobytes())
        if frame in keyframes:
            sheet.paste(image, (0, keyframes.index(frame) * H))
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f'ffmpeg failed for {movie}')
    sheet.save(sheet_path, quality=94)
    for path in (movie, sheet_path):
        manifest['outputs'][path.name] = {
            'path': str(path),
            'project_relative_path': str(path.relative_to(PROJECT)),
            'sha256': sha256(path),
            'bytes': path.stat().st_size,
            'source_tags': tags,
            'pixels_per_world_unit': float(scale),
            'projected_center': center.tolist(),
            'canvas': [len(tags) * W, H] if path.suffix == '.mp4' else [len(tags) * W, H * len(keyframes)],
            'keyframes': keyframes,
        }
    print('RENDERED', movie, sha256(movie), flush=True)
(RUN / 'media/manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('MEDIA_COMPLETED', len(VIDEOS))
