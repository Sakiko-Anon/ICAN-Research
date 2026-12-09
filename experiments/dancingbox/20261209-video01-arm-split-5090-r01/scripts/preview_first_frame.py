#!/usr/bin/env python3
"""First-frame SAM2 annotation preview for arm-split smoke. Experiment-local only."""
import os
import argparse
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

def keep_largest_cc_bool(mask_bool: np.ndarray) -> np.ndarray:
    labeled, n_cc = ndimage.label(mask_bool.astype(bool), structure=np.ones((3, 3)))
    if n_cc == 0:
        return np.zeros_like(mask_bool, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == sizes.argmax()


def overlay_mask(ax, mask, color, alpha=0.45):
    h, w = mask.shape[-2:]
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    rgba[mask.astype(bool)] = (*color, alpha)
    ax.imshow(rgba)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sam2-root", required=True, help="path to DancingBox/step1_bbox/sam2")
    ap.add_argument("--tag", default="preview")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, args.sam2_root)
    sys.path.insert(0, os.path.join(args.sam2_root, ".."))
    from sam2.build_sam import build_sam2_video_predictor

    device = torch.device("cuda")
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt = os.environ.get(
        "SAM2_CHECKPOINT",
        os.path.join(args.sam2_root, "checkpoints", "sam2.1_hiera_large.pt"),
    )
    cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    predictor = build_sam2_video_predictor(cfg, ckpt, device=device)

    work_dir = args.work_dir
    video_dir = os.path.join(work_dir, "images_processed")
    clicks_file = os.path.join(work_dir, "clicks.json")
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    frame_names = sorted(
        [p for p in os.listdir(video_dir) if os.path.splitext(p)[1].lower() in {".jpg", ".jpeg"}],
        key=lambda p: int(os.path.splitext(p)[0]),
    )
    assert frame_names, "no frames"
    img0 = np.array(Image.open(os.path.join(video_dir, frame_names[0])))

    with open(clicks_file) as f:
        clicks = json.load(f)

    inference_state = predictor.init_state(video_path=video_dir)
    predictor.reset_state(inference_state)

    masks = {}
    masks_cc = {}
    for obj_id, clicks_seq in clicks.items():
        points = np.array([[c[0], c[1]] for c in clicks_seq], dtype=np.float32)
        labels = np.array([c[2] for c in clicks_seq], dtype=np.int32)
        _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=int(obj_id),
            points=points,
            labels=labels,
        )
        # last added object mask
        m = (out_mask_logits[-1] > 0.0).detach().cpu().numpy()
        if m.ndim == 3:
            m = m[0]
        masks[int(obj_id)] = m.astype(bool)
        masks_cc[int(obj_id)] = keep_largest_cc_bool(m)

    # Save per-object and combined overlays
    colors = {
        0: (1.0, 1.0, 0.0),
        1: (0.2, 0.8, 0.2),
        2: (1.0, 0.2, 0.2),
        3: (0.2, 0.4, 1.0),
    }
    # combined
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img0)
    ax.set_title(f"{args.tag} first-frame all objs (threshold)")
    for oid, m in masks.items():
        overlay_mask(ax, m, colors.get(oid, (1, 0, 1)))
        # points
        seq = clicks[str(oid)]
        pts = np.array([[c[0], c[1]] for c in seq])
        labs = np.array([c[2] for c in seq])
        ax.scatter(pts[labs == 1, 0], pts[labs == 1, 1], c="lime", s=40, marker="*", edgecolors="k")
        ax.scatter(pts[labs == 0, 0], pts[labs == 0, 1], c="red", s=30, marker="x")
    ax.axis("off")
    fig.savefig(os.path.join(out_dir, f"{args.tag}_frame0_all.png"), bbox_inches="tight", dpi=120)
    plt.close(fig)

    # arm-only pair for B (2 upper, 3 forearm)
    if 2 in masks and 3 in masks:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, title, show in [
            (axes[0], "ID2 upper (thr)", masks[2]),
            (axes[1], "ID3 forearm (thr)", masks[3]),
            (axes[2], "both + overlap", None),
        ]:
            ax.imshow(img0)
            if show is not None:
                overlay_mask(ax, show, colors[2] if title.startswith("ID2") else colors[3])
            else:
                overlay_mask(ax, masks[2], colors[2], 0.4)
                overlay_mask(ax, masks[3], colors[3], 0.4)
                overlap = masks[2] & masks[3]
                overlay_mask(ax, overlap, (1.0, 1.0, 0.0), 0.7)
            ax.set_title(title)
            ax.axis("off")
        fig.savefig(os.path.join(out_dir, f"{args.tag}_frame0_arm_split.png"), bbox_inches="tight", dpi=120)
        plt.close(fig)

        inter = int((masks[2] & masks[3]).sum())
        a2, a3 = int(masks[2].sum()), int(masks[3].sum())
        metrics = {
            "upper_area": a2,
            "forearm_area": a3,
            "overlap_area": inter,
            "upper_cc_area": int(masks_cc[2].sum()),
            "forearm_cc_area": int(masks_cc[3].sum()),
            "overlap_cc_area": int((masks_cc[2] & masks_cc[3]).sum()),
        }
        with open(os.path.join(out_dir, f"{args.tag}_frame0_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        print("METRICS", json.dumps(metrics))

    # peak vram
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"TORCH_PEAK_ALLOC_MIB={peak:.1f}")
    print("PREVIEW_OK", args.tag)


if __name__ == "__main__":
    main()
