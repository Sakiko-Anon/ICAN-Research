#!/usr/bin/env python3
"""Run DancingBox native MoGen (M1) using split-limb 3D BBox hints.

Resamples MoCap BBoxes to native 20 Hz without speed warping, runs official
`custom_generate_sequence.main()` with seed 42 & 43 (single window <= 196 frames @ 20Hz),
and saves native 20 Hz BVH + resampled 30 Hz NPZ/BVH metadata.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DB_DIR = Path("/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step2_motion")
CKPT = DB_DIR / "ckpt/model.pt"
CKPT_SHA = "a26c94636a11dafe056e20129180bdcb6fcc0b7ea7402e90abd8f741c49d7581"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=Path, required=True)
    p.add_argument("--video", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_samples", type=int, default=1)
    args = p.parse_args()

    cfg = json.loads((args.exp_dir / "config/experiment_config.json").read_text(encoding="utf-8"))
    vcfg = cfg["videos"][args.video]
    prompt = vcfg["prompt"]
    nb_frames = int(vcfg["nb_frames"])
    duration_s = (nb_frames - 1) / 30.0

    pi3_dir = args.exp_dir / "mocap" / args.video / "pi3_work"
    bbox_dir = args.exp_dir / "mocap" / args.video / "bbox_split"
    fm = json.loads((pi3_dir / "frame_mapping.json").read_text(encoding="utf-8"))
    src_t = np.asarray(fm["timestamps_s"], dtype=np.float64)
    bboxes_clean = np.load(bbox_dir / "bboxs_clean.npy").astype(np.float64)  # (N_m, K, 8, 3)
    labels = json.loads((bbox_dir / "mocap_summary.json").read_text(encoding="utf-8"))["labels"]
    torso_idx = labels.index("torso")

    # Resample to DancingBox native 20 Hz grid covering EXACT same duration (NO speed change!)
    n_20 = int(round(duration_s * 20.0)) + 1
    n_20 = max(20, min(196, n_20))  # All 6 videos are <= 7.4s => <= 148 frames @ 20Hz (single window!)
    dst_t = np.arange(n_20, dtype=np.float64) / 20.0
    t_clamped = np.clip(dst_t, src_t[0], src_t[-1])
    K = bboxes_clean.shape[1]
    hint_20 = np.empty((n_20, K, 8, 3), dtype=np.float32)
    for k in range(K):
        for c in range(8):
            for d in range(3):
                hint_20[:, k, c, d] = np.interp(t_clamped, src_t, bboxes_clean[:, k, c, d])

    out_dir = args.exp_dir / "intermediate" / args.video / f"dancingbox_m1_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    hint_path = out_dir / "raw_hint_20hz.npy"
    np.save(hint_path, hint_20)

    assert CKPT.exists(), f"Missing {CKPT}"
    sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    assert sha == CKPT_SHA, f"CKPT SHA mismatch: {sha}"

    os.chdir(DB_DIR)
    sys.path.insert(0, str(DB_DIR))
    import torch
    from sample import custom_generate_sequence as s

    # Record denormalized HumanML263 features & disable slow matplotlib plotting
    orig_recover = s.recover_from_ric
    def record_recover(data, *a, **kw):
        np.save(out_dir / "denormalized_humanml263.npy", data.detach().cpu().numpy())
        return orig_recover(data, *a, **kw)
    s.recover_from_ric = record_recover
    s.plot_3d_motion = lambda *a, **kw: None
    s.plot_3d_motion_extract_data = lambda *a, **kw: None

    # Note: our bboxes are ALREADY aligned to Y-up via fit_split_bboxes.py -> camera_rot_x = 0!
    cli_args = [
        "--model_path", str(CKPT),
        "--no_dataset",
        "--text_prompt", prompt,
        "--num_samples", str(args.num_samples),
        "--num_repetitions", "1",
        "--seed", str(args.seed),
        "--hint_path", str(hint_path),
        "--torso_idx", str(torso_idx),
        "--target_height", "1.3",
        "--y_offset", "0.2",
        "--camera_rot_x", "0",
        "--no_align_direction",
        "--rotation_idx", "0",
        "--output_dir", str(out_dir / "official"),
    ]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    sys.argv = [sys.argv[0], *cli_args]
    s.main()
    elapsed = time.monotonic() - t0
    meta = {
        "video": args.video,
        "seed": args.seed,
        "prompt": prompt,
        "n_20hz": n_20,
        "n_boxes": K,
        "labels": labels,
        "torso_idx": torso_idx,
        "elapsed_s": round(elapsed, 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2),
        "camera_rot_x": 0,
        "note": "Split-limb boxes already aligned to Y-up; single window (<=196 frames @ 20Hz).",
    }
    (out_dir / "status.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DBox MoGen] DONE {args.video} s{args.seed}: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
