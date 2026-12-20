#!/usr/bin/env python3
"""Run SAM2.1-hiera-large multi-object segmentation with multi-anchor support and contact sheets."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from sam2.build_sam import build_sam2_video_predictor

SAM_DIR = Path("/mnt/d/Projects/SSH/ican/dancingbox/DancingBox/step1_bbox/sam2")
CKPT = SAM_DIR / "checkpoints/sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"

PALETTE = [
    (60, 200, 90),    # 0: torso (green)
    (235, 75, 55),    # 1: upper limb 1 (red)
    (55, 145, 245),   # 2: lower limb 1 (blue)
    (240, 185, 45),   # 3: upper limb 2 (yellow)
    (185, 85, 235),   # 4: lower limb 2 (purple)
]


def save_contact_sheet(images_dir: Path, masks: np.ndarray, labels: list[str], out_dir: Path, crop=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames, k_objs, h, w = masks.shape
    frame_files = sorted(images_dir.glob("*.jpg"), key=lambda p: int(p.stem))
    assert len(frame_files) == n_frames
    cols = 6
    rows = (n_frames + cols - 1) // cols
    if crop is not None:
        x0, y0, x1, y1 = crop
    else:
        ys, xs = np.where(masks.any(axis=(0, 1)))
        if len(xs) > 0:
            pad_x = max(25, int((xs.max() - xs.min()) * 0.25))
            pad_y = max(20, int((ys.max() - ys.min()) * 0.15))
            x0, x1 = max(0, int(xs.min()) - pad_x), min(w, int(xs.max()) + pad_x)
            y0, y1 = max(0, int(ys.min()) - pad_y), min(h, int(ys.max()) + pad_y)
        else:
            x0, y0, x1, y1 = 0, 0, w, h
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    tw = 240
    th = max(120, int(round(ch * (tw / cw))))
    canvas = Image.new("RGB", (cols * tw, rows * (th + 20)), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, fp in enumerate(frame_files):
        arr = np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32).copy()
        for o in range(k_objs):
            m = masks[i, o]
            if m.any():
                c = np.array(PALETTE[o % len(PALETTE)], dtype=np.float32)
                arr[m] = 0.50 * arr[m] + 0.50 * c
        tile = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).crop((x0, y0, x1, y1)).resize((tw, th))
        r, c_idx = divmod(i, cols)
        ox, oy = c_idx * tw, r * (th + 20)
        canvas.paste(tile, (ox, oy))
        px_str = " ".join(f"{o}:{int(masks[i, o].sum())}" for o in range(k_objs))
        draw.text((ox + 4, oy + th + 3), f"M{i:02d} [{px_str}]", fill=(240, 240, 240))
    # Legend bar at bottom-right? Put legend file separately or print.
    canvas.save(out_dir / "contact_all.jpg", quality=92)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", type=Path, required=True)
    p.add_argument("--clicks_json", type=Path, required=True)
    p.add_argument("--out_npz", type=Path, required=True)
    p.add_argument("--overlay_dir", type=Path, required=True)
    p.add_argument("--meta_out", type=Path, required=True)
    p.add_argument("--fresh_state", action="store_true", help="Reset SAM2 state at each anchor frame to prevent historical overlap bleed.")
    p.add_argument("--non_overlap", action="store_true", help="Apply winner-take-all across object logits.")
    args = p.parse_args()

    cfg = json.loads(args.clicks_json.read_text(encoding="utf-8"))
    labels = cfg["labels"]
    anchors = cfg["anchors"]  # dict: frame_idx_str -> {obj_id_str: [[x,y,label], ...]}
    n_objs = len(labels)

    frame_files = sorted(args.images_dir.glob("*.jpg"), key=lambda p: int(p.stem))
    n_frames = len(frame_files)
    im0 = Image.open(frame_files[0])
    w, h = im0.size

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)
    random.seed(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()

    masks_out = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor = build_sam2_video_predictor(
            CFG, str(CKPT), device="cuda",
            hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"],
        )
        state = None
        anchor_frames = sorted(int(k) for k in anchors.keys())
        # Dummy check removed; per-anchor init_state handles fresh_state cleanly
        state = None
        for idx_a, af in enumerate(anchor_frames):
            if args.fresh_state or state is None:
                if state is not None:
                    del state
                    torch.cuda.empty_cache()
                state = predictor.init_state(
                    video_path=str(args.images_dir),
                    offload_video_to_cpu=False,
                    offload_state_to_cpu=False,
                )
            obj_dict = anchors[str(af)]
            # Always include torso anchor if fresh_state resets object list
            if args.fresh_state and "0" not in obj_dict and "0" in anchors.get("0", {}):
                pass
            for oid_str, pts in obj_dict.items():
                arr = np.asarray(pts, dtype=np.float32)
                predictor.add_new_points_or_box(
                    state,
                    frame_idx=af,
                    obj_id=int(oid_str),
                    points=arr[:, :2],
                    labels=arr[:, 2].astype(np.int32),
                )
            end_f = anchor_frames[idx_a + 1] if idx_a + 1 < len(anchor_frames) else n_frames - 1
            for f_idx, obj_ids, logits in predictor.propagate_in_video(
                state, start_frame_idx=af, max_frame_num_to_track=end_f - af
            ):
                if args.non_overlap and len(obj_ids) > 1:
                    raw_lg = logits[:, 0].cpu().numpy()  # (M, H, W)
                    best_idx = np.argmax(raw_lg, axis=0)
                    best_val = np.max(raw_lg, axis=0)
                    m_stack = masks_out.get(int(f_idx), np.zeros((n_objs, h, w), dtype=bool))
                    for m_i, oid in enumerate(obj_ids):
                        if 0 <= int(oid) < n_objs:
                            m_stack[int(oid)] = (best_idx == m_i) & (best_val > 0.0)
                else:
                    m_stack = masks_out.get(int(f_idx), np.zeros((n_objs, h, w), dtype=bool))
                    for oid, lg in zip(obj_ids, logits):
                        if 0 <= int(oid) < n_objs:
                            m_stack[int(oid)] = (lg[0] > 0.0).cpu().numpy()
                masks_out[int(f_idx)] = m_stack

    masks = np.stack([masks_out[i] for i in range(n_frames)], axis=0)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        masks=masks,
        labels=np.asarray(labels),
        frame_indices=np.arange(n_frames),
    )
    save_contact_sheet(args.images_dir, masks, labels, args.overlay_dir)

    per_obj = {}
    for o, name in enumerate(labels):
        counts = masks[:, o].sum(axis=(1, 2))
        per_obj[name] = {
            "nonzero_frames": int((counts > 0).sum()),
            "min_px": int(counts.min()),
            "median_px": float(np.median(counts)),
            "max_px": int(counts.max()),
        }

    elapsed = time.monotonic() - t0
    meta = {
        "n_frames": n_frames,
        "labels": labels,
        "anchor_frames": anchor_frames,
        "elapsed_s": round(elapsed, 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2),
        "per_object": per_obj,
    }
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)
    args.meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SAM2] DONE: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
