#!/usr/bin/env python3
"""Draw zoomed coordinate grids over Pi3 images_processed/00000.jpg for exact SAM2 click picking."""
import json
from pathlib import Path
from PIL import Image, ImageDraw

EXP = Path(r"D:\Projects\SSH\ican\experiments\mogen_comparison\20261220-simple-motion-comparison-r01")
cfg = json.loads((EXP / "config/experiment_config.json").read_text(encoding="utf-8"))

for name in cfg["videos"]:
    img_path = EXP / "mocap" / name / "pi3_work" / "images_processed" / "00000.jpg"
    if not img_path.exists():
        print("MISSING:", img_path)
        continue
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    # Crop around the mannequin region (full height, horizontal center-left covering tpose arms)
    x0, y0, x1, y1 = int(w * 0.12), 0, int(w * 0.72), h
    if name == "tpose-arms":
        x0, x1 = int(w * 0.10), int(w * 0.75)
    crop = im.crop((x0, y0, x1, y1))
    scale = 2
    big = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.NEAREST)
    d = ImageDraw.Draw(big)
    for gx in range((x0 // 20) * 20, x1 + 1, 20):
        px = (gx - x0) * scale
        col = (255, 255, 0) if gx % 40 == 0 else (180, 180, 180)
        d.line([(px, 0), (px, big.height)], fill=col, width=1)
        if gx % 40 == 0:
            d.text((px + 2, 2), str(gx), fill=(255, 255, 0))
            d.text((px + 2, big.height - 14), str(gx), fill=(255, 255, 0))
    for gy in range((y0 // 20) * 20, y1 + 1, 20):
        py = (gy - y0) * scale
        col = (0, 255, 255) if gy % 40 == 0 else (180, 180, 180)
        d.line([(0, py), (big.width, py)], fill=col, width=1)
        if gy % 40 == 0:
            d.text((2, py + 2), str(gy), fill=(0, 255, 255))
            d.text((big.width - 28, py + 2), str(gy), fill=(0, 255, 255))
    out = EXP / "mocap" / name / "frame0_grid.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    big.save(out, quality=92)
    print(f"Saved {out} (orig={w}x{h}, crop=({x0},{y0},{x1},{y1}))")
