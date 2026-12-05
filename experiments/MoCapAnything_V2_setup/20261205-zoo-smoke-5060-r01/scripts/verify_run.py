"""Decode and measure official NPY, BVH and video outputs from a run."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def one(directory, pattern):
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"{directory}: expected one {pattern}, got {len(matches)}")
    return matches[0]


def video(path):
    result = subprocess.run(
        [FFMPEG, "-nostdin", "-v", "info", "-xerror", "-i", str(path), "-map", "0:v:0",
         "-progress", "pipe:1", "-nostats", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    frames = re.findall(r"^frame=(\d+)$", result.stdout, re.MULTILINE)
    streams = [line.strip() for line in result.stderr.splitlines() if "Video:" in line]
    if not frames or not streams:
        raise ValueError(f"Cannot identify decoded frames: {path}")
    dimensions = re.search(r"\s(\d+)x(\d+)[, ]", streams[0])
    if not dimensions:
        raise ValueError(f"Cannot identify decoded frame dimensions: {path}")
    width, height = map(int, dimensions.groups())
    return {"frames": int(frames[-1]), "width": width, "height": height,
            "stream": streams[0], "bytes": path.stat().st_size}


def verify_sample(directory):
    pose = np.load(one(directory, "*_pose_pred.npy"), allow_pickle=False)
    rotation = np.load(one(directory, "*_rot6d_pred.npy"), allow_pickle=False)
    if (pose.ndim != 3 or rotation.ndim != 3 or pose.shape[:2] != rotation.shape[:2]
            or pose.shape[-1] != 3 or rotation.shape[-1] != 6
            or not pose.shape[0] or not np.isfinite(pose).all() or not np.isfinite(rotation).all()):
        raise ValueError("Invalid poses or rotations")
    bvh = one(directory, "*_rot6d_pred.bvh")
    motion = bvh.read_text().split("MOTION", 1)[1].splitlines()
    lines = [line.strip() for line in motion if line.strip()]
    frames = int(lines[0].split(":", 1)[1])
    frame_time = float(lines[1].split(":", 1)[1])
    if frames != pose.shape[0] or len(lines[2:]) != frames or not math.isfinite(frame_time) or frame_time <= 0:
        raise ValueError("BVH motion header or frame count differs from exported poses")
    evidence = {
        "pose_shape": list(pose.shape),
        "rotation_shape": list(rotation.shape),
        "bvh": {"frames": frames, "fps": 1 / frame_time,
                "sha256": hashlib.sha256(bvh.read_bytes()).hexdigest()},
        "videos": {},
        "video_errors": {},
    }
    expected = {
        "input_panel": (directory, "*_pose_compare_image.mp4"),
        "skeleton_camera": (directory, "*_pose_compare_camera.mp4"),
        "skeleton_side": (directory, "*_pose_compare_side.mp4"),
        "mesh_camera": (directory / "camera", "*_rot6d_pred.mp4"),
        "mesh_side": (directory / "side", "*_rot6d_pred.mp4"),
        "final": (directory.parent, f"{directory.name}_final.mp4"),
    }
    for label, (folder, pattern) in expected.items():
        try:
            metadata = video(one(folder, pattern))
            if metadata["frames"] != frames:
                raise ValueError(f'Decoded {metadata["frames"]} frames, expected {frames}')
            evidence["videos"][label] = metadata
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            evidence["video_errors"][label] = str(error)
    if not evidence["video_errors"]:
        videos = evidence["videos"]
        final = videos["final"]
        expected_width = sum(
            item["width"] * final["height"] / item["height"]
            for label, item in videos.items() if label != "final"
        )
        if abs(final["width"] - expected_width) > 5:
            evidence["video_errors"]["final"] = "Final width does not match the five decoded panels"
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    samples = {}
    errors = {}
    for path in sorted(args.result_root.iterdir()):
        if path.is_dir():
            try:
                samples[path.name] = verify_sample(path)
            except (OSError, ValueError, IndexError) as error:
                errors[path.name] = str(error)
    full = sum(not sample["video_errors"] for sample in samples.values())
    print(json.dumps({"expected": args.expected, "verified_exports": len(samples),
                      "fully_verified": full, "samples": samples, "errors": errors}, indent=2))
    return int(full != args.expected or len(samples) != args.expected or bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
