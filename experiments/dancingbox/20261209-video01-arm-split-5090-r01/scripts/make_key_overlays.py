#!/usr/bin/env python3
"""Copy/build keyframe overlays for source frames 0,54,88,106,134 -> mocap 0,27,44,53,67."""
import os, argparse, shutil
from PIL import Image, ImageDraw, ImageFont

MAP = [(0,0),(54,27),(88,44),(106,53),(134,67)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--group", required=True)
    args = ap.parse_args()
    seg = os.path.join(args.work_dir, "images_segmented")
    os.makedirs(args.out_dir, exist_ok=True)
    missing = []
    for src, mocap in MAP:
        src_png = os.path.join(seg, f"{mocap:06d}.png")
        dst = os.path.join(args.out_dir, f"{args.group}_src{src:03d}_mocap{mocap:03d}.png")
        if not os.path.isfile(src_png):
            missing.append(src_png)
            continue
        shutil.copy2(src_png, dst)
        print("OK", dst)
    if missing:
        raise SystemExit("MISSING " + ",".join(missing))
    print("KEY_OVERLAYS_OK", args.group)

if __name__ == "__main__":
    main()
