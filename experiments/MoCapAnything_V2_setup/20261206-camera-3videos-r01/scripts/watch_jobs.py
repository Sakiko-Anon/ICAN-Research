#!/usr/bin/env python3
import os, subprocess, time
from pathlib import Path
exp = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01")
print("TIME", subprocess.check_output(["date"], text=True).strip())
# processes
ps = subprocess.check_output(["ps", "-ef"], text=True)
keys = ("video2pose2rot", "render_bvh", "run_pipeline", "run_smoke", "preprocess", "resume_from", "blender")
print("===LIVE===")
for line in ps.splitlines():
    if any(k in line for k in keys) and "watch_jobs" not in line and "grep" not in line:
        print(line)
# gpu
try:
    print("===GPU===", subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu","--format=csv,noheader"], text=True).strip())
except Exception as e:
    print("gpu err", e)
smoke_out = exp/"outputs/mav2_raw_smoke/videos_smoke"
print("===SMOKE FILES===")
if smoke_out.exists():
    for p in sorted(smoke_out.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".npy",".bvh",".mp4",".obj",".log"}:
            if p.suffix == ".obj":
                continue
            print(p.relative_to(exp), p.stat().st_size)
    objs = list((smoke_out/"Mannequin22#smoke32/camera/mesh").glob("*.obj")) if (smoke_out/"Mannequin22#smoke32/camera/mesh").exists() else []
    print("camera mesh objs", len(objs))
    side = list((smoke_out/"Mannequin22#smoke32/side/mesh").glob("*.obj")) if (smoke_out/"Mannequin22#smoke32/side/mesh").exists() else []
    print("side mesh objs", len(side))
# smoke log end
slog = exp/"logs/smoke/smoke.log"
if slog.exists():
    lines = slog.read_text(encoding="utf-8", errors="replace").splitlines()
    print("===SMOKE LOG TAIL===")
    for ln in lines[-25:]:
        print(ln)
# pre log end
plog = exp/"logs/preprocessing/resume_stage6plus.log"
if plog.exists():
    lines = plog.read_text(encoding="utf-8", errors="replace").splitlines()
    print("===PRE LOG TAIL===")
    for ln in lines[-15:]:
        print(ln)
# pid files
for name in ["logs/preprocessing/resume.pid","logs/smoke/smoke.pid"]:
    p = exp/name
    if p.exists():
        pid=p.read_text().strip()
        alive = Path(f"/proc/{pid}").exists()
        print(f"PIDFILE {name}={pid} alive={alive}")
