#!/usr/bin/env python3
"""Check complete frame/object coverage and compare saved points with masks."""
import argparse
import json
from pathlib import Path

import numpy as np

from verify_mask_consistency import largest_cc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    root = args.work_dir
    frames = set(range(68))
    objects = set(map(int, json.loads((root / "clicks.json").read_text())))
    images = {int(p.stem): p for p in (root / "images_processed").glob("*.jpg")}
    segments = np.load(root / "video_segments.npy", allow_pickle=True).item()
    output = root / "point_maps_segmented"
    expected_pairs = {(frame, obj) for frame in frames for obj in objects}
    expected_npy = {f"{frame:06d}_{obj}.npy" for frame, obj in expected_pairs}
    assert set(images) == set(segments) == frames
    assert {int(p.stem) for p in (root / "images_segmented").glob("*.png")} == frames
    assert {p.name for p in output.glob("*.npy")} == expected_npy
    assert {int(p.stem) for p in output.glob("*.ply")} == frames

    different = []
    point_mismatches = []
    empty = []
    arm_overlap = []
    for frame, masks in sorted(segments.items()):
        assert set(masks) == objects
        point_map = np.load(root / "point_maps" / images[frame].with_suffix(".npy").name,
                            allow_pickle=True).item()
        if {2, 3} <= objects:
            overlap = int(np.count_nonzero(masks[2] & masks[3]))
            if overlap:
                arm_overlap.append([frame, overlap])
        for obj, raw_mask in sorted(masks.items()):
            raw_mask = np.asarray(raw_mask, dtype=bool).squeeze(axis=0)
            cc_mask = largest_cc(raw_mask)
            dropped = int(np.count_nonzero(raw_mask & ~cc_mask))
            if dropped:
                different.append([frame, obj, dropped])
            if not cc_mask.any():
                empty.append([frame, obj])
            saved = np.load(output / f"{frame:06d}_{obj}.npy", allow_pickle=True).item()
            for key in ("world_points", "world_points_conf"):
                if not np.array_equal(saved[key], point_map[key][0, 0][cc_mask], equal_nan=True):
                    point_mismatches.append([frame, obj, key])
    report = {
        "frames": len(frames),
        "frame_object_pairs": len(expected_pairs),
        "threshold_differs_from_cc": different,
        "saved_points_differ_from_cc": point_mismatches,
        "empty_masks": empty,
        "arm_mask_overlap_pixels": arm_overlap,
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"frames={len(frames)} pairs={len(expected_pairs)} "
          f"threshold_cc_differences={len(different)} "
          f"saved_point_mismatches={len(point_mismatches)} empty={len(empty)}")
    if point_mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
