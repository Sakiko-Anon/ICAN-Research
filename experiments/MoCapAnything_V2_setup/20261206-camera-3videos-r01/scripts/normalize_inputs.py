#!/usr/bin/env python3
import csv, hashlib, json, subprocess, os, sys
from pathlib import Path

exp = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01")
cam = Path("/mnt/d/Projects/SSH/ican/dancingbox/Assets/Camera")
(exp / "inputs/normalized").mkdir(parents=True, exist_ok=True)
(exp / "inputs/frame_mapping").mkdir(parents=True, exist_ok=True)
(exp / "inputs/contact_sheets").mkdir(parents=True, exist_ok=True)
(exp / "logs/environment").mkdir(parents=True, exist_ok=True)

import imageio_ffmpeg
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
print("ffmpeg", ffmpeg)

videos = [
    ("01", "VID_20261203_183137.mp4", 371, "left arm up/down"),
    ("02", "VID_20261203_183244.mp4", 411, "left leg lift/bend"),
    ("03", "VID_20261203_183359.mp4", 362, "both arms then legs"),
]

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def count_frames(path: Path) -> int:
    # Prefer OpenCV if available; else decode via ffmpeg null muxer
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        cap.release()
        return n, w, h, fps
    except Exception as e:
        print("cv2 failed", e)
    cmd = [ffmpeg, "-i", str(path), "-map", "0:v:0", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    text = r.stderr
    # parse "frame=  371"
    import re
    m = list(re.finditer(r"frame=\s*(\d+)", text))
    n = int(m[-1].group(1)) if m else -1
    return n, -1, -1, -1

rows = []
for vid, name, frames, action in videos:
    src = cam / name
    h = sha256(src)
    # rotation metadata probe via ffmpeg
    probe = subprocess.run([ffmpeg, "-i", str(src)], capture_output=True, text=True)
    probe_txt = probe.stderr
    (exp / "logs/environment" / f"probe_{vid}.log").write_text(probe_txt, encoding="utf-8")
    out = exp / "inputs/normalized" / f"{vid}_{name}"
    # Source has rotate=-90 display matrix; force transpose=2 for upright 1080x1920.
    # No scale, keep all frames, 30fps encode. Use -vsync 0 / fps_mode passthrough if supported.
    cmd = [
        ffmpeg, "-y", "-noautorotate", "-i", str(src),
        "-vf", "transpose=2",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        "-pix_fmt", "yuv420p", "-an",
        "-fps_mode", "passthrough",
        str(out),
    ]
    print("RUN", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    (exp / "logs/environment" / f"normalize_{vid}.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        cmd = [
            ffmpeg, "-y", "-noautorotate", "-i", str(src),
            "-vf", "transpose=2",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-an",
            str(out),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        (exp / "logs/environment" / f"normalize_{vid}.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
        print("retry rc", r.returncode)
    if not out.exists():
        raise SystemExit(f"normalize failed for {vid}")
    oh = sha256(out)
    n, w, hgt, fps = count_frames(out)
    sn, sw, sh, sfps = count_frames(src)
    mapping = {
        "id": vid,
        "src": str(src),
        "src_sha256": h,
        "src_frames_probe": sn,
        "src_wh_fps": [sw, sh, sfps],
        "normalized": str(out),
        "norm_sha256": oh,
        "norm_frames": n,
        "norm_wh_fps": [w, hgt, fps],
        "expected_frames": frames,
        "action": action,
        "transform": "ffmpeg -noautorotate -vf transpose=2 (compensate store rotate -90); no intended scale/fps/trim",
        "frame_mapping": "1:1 source_frame_i -> normalized_frame_i",
        "rotate_metadata_notes": "see probe log",
    }
    (exp / "inputs/frame_mapping" / f"{vid}_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    # contact sheet frame0 + mid + last
    for label, expr in [("frame0", "eq(n\\,0)"), ("mid", f"eq(n\\,{max(frames//2,0)})"), ("last", f"eq(n\\,{max(frames-1,0)})")]:
        dst = exp / "inputs/contact_sheets" / f"{vid}_{label}.png"
        subprocess.run([ffmpeg, "-y", "-i", str(out), "-vf", f"select={expr}", "-vframes", "1", str(dst)], capture_output=True)
    rows.append({k: mapping[k] for k in ["id","src","src_sha256","expected_frames","action","normalized","norm_sha256","norm_frames"]})
    print(vid, "frames", n, "expected", frames, "size", w, hgt)

with open(exp / "inputs/input_manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
(exp / "inputs/input_manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print("DONE")
