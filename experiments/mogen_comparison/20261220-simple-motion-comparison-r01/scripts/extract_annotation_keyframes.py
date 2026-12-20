#!/usr/bin/env python3
"""Extract evenly-spaced + window-boundary original video keyframes for human annotation."""
import csv
import json
from pathlib import Path
import cv2

EXP = Path("/mnt/d/Projects/SSH/ican/experiments/mogen_comparison/20261220-simple-motion-comparison-r01")
SRC = Path("/mnt/d/Projects/SSH/ican/Input_Videos/Simple_Test")
cfg = json.loads((EXP / "config/experiment_config.json").read_text(encoding="utf-8"))

out_root = EXP / "comparisons" / "annotation_keyframes"
out_root.mkdir(parents=True, exist_ok=True)
rows = []

for name, vcfg in cfg["videos"].items():
    vpath = SRC / vcfg["file"]
    vdir = out_root / name
    vdir.mkdir(parents=True, exist_ok=True)
    n = int(vcfg["nb_frames"])
    wlo, whi = vcfg["unimate_window"]
    picks = sorted(set(list(range(0, n, 15)) + [wlo, whi - 1, n - 1]))
    cap = cv2.VideoCapture(str(vpath))
    for idx in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok:
            continue
        fp = vdir / f"S{idx:03d}.jpg"
        cv2.imwrite(str(fp), fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows.append({
            "video": name,
            "source_frame": idx,
            "timestamp_s": round(idx / 30.0, 4),
            "in_unimate_win60": wlo <= idx < whi,
            "image_path": str(fp.relative_to(EXP)).replace("\\", "/"),
            "shoulder_angle_deg_manual": "",
            "elbow_angle_deg_manual": "",
            "hip_angle_deg_manual": "",
            "knee_angle_deg_manual": "",
            "occlusion_flag_manual": "",
            "notes": "",
        })
    cap.release()
    print(f"Extracted {len(picks)} keyframes for {name}")

with (out_root / "manual_annotation_template.csv").open("w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    wr.writerows(rows)
print("Wrote", out_root / "manual_annotation_template.csv")
