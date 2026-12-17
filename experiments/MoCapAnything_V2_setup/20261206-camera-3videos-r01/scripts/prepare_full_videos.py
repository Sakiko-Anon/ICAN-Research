#!/usr/bin/env python3
"""Prepare per-video configs and a serial runner. Does NOT launch GPU work."""
from pathlib import Path
import textwrap

exp = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01")
base = (exp / "config/inference.yaml").read_text(encoding="utf-8")
videos = [
    ("video01", "Mannequin22#video01.mp4", 371),
    ("video02", "Mannequin22#video02.mp4", 411),
    ("video03", "Mannequin22#video03.mp4", 362),
]
runner = ["#!/usr/bin/env bash", "set -eo pipefail",
          'source /home/felix/miniconda3/etc/profile.d/conda.sh',
          'conda activate mocapanything_v2',
          f'EXP={exp}',
          'REPO=/mnt/d/Projects/SSH/ican/MoCapAnything_V2',
          'ZOO=$EXP/preprocessing/work/zoo',
          'export PYTHONPATH=$REPO HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf',
          'export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890',
          'export MOCAP_SKIP_CLEAN=1',
          'export BLENDER_BIN=""',
          'cd "$REPO"',
          'ln -sfn "$ZOO" "$REPO/zoo"',
          ]
for vid, fname, frames in videos:
    vdir = exp / "preprocessing/work" / f"videos_{vid}"
    vdir.mkdir(parents=True, exist_ok=True)
    src = exp / "preprocessing/work/videos" / fname
    dst = vdir / fname
    if src.exists() and not dst.exists():
        dst.write_bytes(src.read_bytes()) if False else None
    # use symlink/copy via shell in runner
    cfg = base
    cfg = cfg.replace(
        "/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/preprocessing/work/videos",
        f"/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/preprocessing/work/videos_{vid}",
    )
    cfg = cfg.replace(
        "/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/outputs/mav2_raw",
        f"/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/outputs/mav2_raw_{vid}",
    )
    (exp / "config" / f"inference_{vid}.yaml").write_text(cfg, encoding="utf-8")
    runner += [
        f'echo "==== {vid} expected_frames={frames} $(date) ===="',
        f'mkdir -p "$EXP/preprocessing/work/videos_{vid}" "$EXP/logs/{vid}" "$EXP/outputs/mav2_raw_{vid}"',
        f'cp -f "$EXP/preprocessing/work/videos/{fname}" "$EXP/preprocessing/work/videos_{vid}/"',
        f'nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$EXP/logs/{vid}/vram_before.txt"',
        f'python "$EXP/patches/inference/video2pose2rot.py" --config "$EXP/config/inference_{vid}.yaml" 2>&1 | tee "$EXP/logs/{vid}/infer.log"',
        f'echo EXIT_{vid}=$? | tee -a "$EXP/logs/{vid}/infer.log"',
        f'nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$EXP/logs/{vid}/vram_after.txt"',
        f'# TODO verify frames == {frames} before next video',
    ]
runner_path = exp / "scripts/run_full_serial.sh"
runner_path.write_text("\n".join(runner) + "\n", encoding="utf-8")
runner_path.chmod(0o755)
print("wrote configs and", runner_path)
