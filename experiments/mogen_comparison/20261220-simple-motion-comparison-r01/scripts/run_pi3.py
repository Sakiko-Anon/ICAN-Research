#!/usr/bin/env python3
"""Run Pi3 with aspect-ratio-preserving resize (672x378 for 16:9) + VRAM/time logging."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

PI3_DIR = Path("/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step1_bbox/Pi3")
sys.path.insert(0, str(PI3_DIR))

from pi3.models.pi3 import Pi3
from pi3.utils.basic import write_ply


def load_video_aspect_preserving(path: Path, interval: int, pixel_limit: int = 255000):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    sources = []
    source_indices = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % interval == 0:
            sources.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            source_indices.append(idx)
        idx += 1
    total_frames = idx
    cap.release()
    if not sources:
        raise RuntimeError(f"No frames loaded from {path}")

    W_orig, H_orig = sources[0].size
    scale = math.sqrt(pixel_limit / (W_orig * H_orig))
    k = max(1, round(W_orig * scale / 14))
    m = max(1, round(H_orig * scale / 14))
    while (k * 14) * (m * 14) > pixel_limit:
        if (k * 14) / (m * 14) > W_orig / H_orig:
            k -= 1
        else:
            m -= 1
    TARGET_W, TARGET_H = max(1, k) * 14, max(1, m) * 14
    to_tensor = transforms.ToTensor()
    tensors = [to_tensor(im.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)) for im in sources]
    return torch.stack(tensors, dim=0), source_indices, total_frames, (W_orig, H_orig), (TARGET_W, TARGET_H)


def save_point_maps(res, saving_path: Path, imgs, save_ply: bool = False):
    world_points_all = res["points"][0]
    world_points_conf_all = res["conf"][0].squeeze(-1)
    point_map_save_dir = saving_path / "point_maps"
    point_map_save_dir.mkdir(parents=True, exist_ok=True)
    # (x-right, y-down, z-forward) -> (x-right, y-up, z-back)
    rot = torch.tensor(
        [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        device=world_points_all.device,
        dtype=world_points_all.dtype,
    )
    world_points_all = (world_points_all @ rot.T).to(torch.float32).cpu().numpy()
    world_points_conf_all = world_points_conf_all.to(torch.float32).cpu().numpy()
    for i in range(world_points_all.shape[0]):
        tosave = {
            "world_points": world_points_all[i][np.newaxis, np.newaxis],
            "world_points_conf": world_points_conf_all[i][np.newaxis, np.newaxis],
        }
        np.save(point_map_save_dir / f"{i:05d}.npy", tosave, allow_pickle=True)
        if save_ply and i in (0, world_points_all.shape[0] - 1):
            write_ply(
                world_points_all[i],
                imgs[i].permute(1, 2, 0),
                str(point_map_save_dir / f"{i:05d}.ply"),
            )


def save_images(images, saving_path: Path):
    saving_path.mkdir(parents=True, exist_ok=True)
    arr = images.permute(0, 2, 3, 1).cpu().numpy()
    for i in range(arr.shape[0]):
        Image.fromarray((arr[i] * 255).astype(np.uint8)).save(
            saving_path / f"{i:05d}.jpg", quality=95
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=Path, required=True)
    p.add_argument("--save_path", type=Path, required=True)
    p.add_argument("--interval", type=int, default=4)
    p.add_argument("--ckpt", type=Path, default=PI3_DIR / "model.safetensors")
    p.add_argument("--pixel_limit", type=int, default=255000)
    p.add_argument("--save_ply", action="store_true")
    p.add_argument("--meta_out", type=Path, required=True)
    args = p.parse_args()

    # Clear old point_maps/images_processed if overwriting
    for sub in ("images_processed", "point_maps"):
        d = args.save_path / sub
        if d.exists():
            import shutil
            shutil.rmtree(d)
    args.save_path.mkdir(parents=True, exist_ok=True)
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()

    print(f"[Pi3] Loading model for {args.data_path.name} interval={args.interval}", flush=True)
    model = Pi3().to(device).eval()
    from safetensors.torch import load_file
    weight = load_file(str(args.ckpt))
    model.load_state_dict(weight)
    del weight

    imgs, source_indices, total_frames, (wo, ho), (w, h) = load_video_aspect_preserving(
        args.data_path, interval=args.interval, pixel_limit=args.pixel_limit
    )
    imgs = imgs.to(device)
    print(f"[Pi3] Loaded {len(source_indices)}/{total_frames} frames: {wo}x{ho} -> {w}x{h}", flush=True)
    save_images(imgs, args.save_path / "images_processed")

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
        res = model(imgs[None])

    save_point_maps(res, args.save_path, imgs, save_ply=args.save_ply)
    cam_poses = None
    if "camera_poses" in res and res["camera_poses"] is not None:
        cam_poses = res["camera_poses"][0].to(torch.float32).cpu().numpy()
        np.save(args.save_path / "camera_poses.npy", cam_poses)

    (args.save_path / "frame_mapping.json").write_text(
        json.dumps(
            {
                "video": args.data_path.name,
                "total_source_frames": total_frames,
                "interval": args.interval,
                "n_mocap_frames": len(source_indices),
                "source_indices": source_indices,
                "timestamps_s": [round(i / 30.0, 6) for i in source_indices],
                "orig_size": [wo, ho],
                "proc_size": [w, h],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = time.monotonic() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res = torch.cuda.max_memory_reserved() / (1024 ** 2)
    meta = {
        "video": args.data_path.name,
        "interval": args.interval,
        "n_frames": len(source_indices),
        "total_source_frames": total_frames,
        "orig_size": [wo, ho],
        "proc_size": [w, h],
        "elapsed_s": round(elapsed, 3),
        "peak_allocated_mib": round(peak_alloc, 2),
        "peak_reserved_mib": round(peak_res, 2),
        "has_camera_poses": cam_poses is not None,
        "dtype": str(dtype),
        "device": torch.cuda.get_device_name(0),
    }
    args.meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Pi3] DONE: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
