#!/usr/bin/env python3
"""Run CoTracker3 offline with query points sampled inside each SAM2 segment mask."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

COTRACKER_DIR = Path("/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step1_bbox/co-tracker")
sys.path.insert(0, str(COTRACKER_DIR))
from cotracker.predictor import CoTrackerPredictor

CKPT = COTRACKER_DIR / "checkpoints/scaled_offline.pth"


def sample_queries_from_masks(masks: np.ndarray, max_per_obj: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_frames, n_objs, h, w = masks.shape
    queries = []
    obj_ids = []
    for o in range(n_objs):
        ys, xs = np.where(masks[0, o])
        if len(xs) == 0:
            # Find first non-empty frame for this object
            nz = np.where(masks[:, o].sum(axis=(1, 2)) > 0)[0]
            if len(nz) == 0:
                continue
            t0 = int(nz[0])
            ys, xs = np.where(masks[t0, o])
        else:
            t0 = 0
        # Subsample evenly across the mask
        n_take = min(max_per_obj, len(xs))
        idx = rng.choice(len(xs), size=n_take, replace=False)
        for k in idx:
            queries.append([float(t0), float(xs[k]), float(ys[k])])
            obj_ids.append(o)
    return np.asarray(queries, dtype=np.float32), np.asarray(obj_ids, dtype=np.int32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", type=Path, required=True)
    p.add_argument("--masks_npz", type=Path, required=True)
    p.add_argument("--out_npz", type=Path, required=True)
    p.add_argument("--meta_out", type=Path, required=True)
    p.add_argument("--max_per_obj", type=int, default=80)
    args = p.parse_args()

    frame_files = sorted(args.images_dir.glob("*.jpg"), key=lambda p: int(p.stem))
    frames = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in frame_files], axis=0)
    video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().cuda()  # (1, T, 3, H, W)

    z = np.load(args.masks_npz)
    masks = z["masks"]
    labels = z["labels"].tolist()
    queries_np, obj_ids = sample_queries_from_masks(masks, max_per_obj=args.max_per_obj)
    queries = torch.from_numpy(queries_np)[None].cuda()  # (1, N, 3)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()

    model = CoTrackerPredictor(checkpoint=str(CKPT)).cuda().eval()
    with torch.inference_mode():
        pred_tracks, pred_visibility = model(video, queries=queries, backward_tracking=True)

    tracks_xy = pred_tracks[0].cpu().numpy()        # (T, N, 2)
    visible = pred_visibility[0].cpu().numpy()      # (T, N)

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        tracks_xy=tracks_xy,
        visible=visible,
        queries=queries_np,
        obj_ids=obj_ids,
        labels=np.asarray(labels),
    )

    elapsed = time.monotonic() - t0
    per_obj = {}
    for o, name in enumerate(labels):
        sel = obj_ids == o
        vis_frac = float(visible[:, sel].mean()) if sel.any() else 0.0
        per_obj[name] = {"n_queries": int(sel.sum()), "mean_visible_frac": round(vis_frac, 4)}

    meta = {
        "n_frames": int(frames.shape[0]),
        "n_queries": int(len(obj_ids)),
        "elapsed_s": round(elapsed, 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2),
        "per_object": per_obj,
    }
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)
    args.meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[CoTracker3] DONE: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
