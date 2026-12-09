#!/usr/bin/env python3
"""Compare video_segments.npy threshold masks vs largest-CC masks used for segmented point clouds."""
import os, argparse, json
import numpy as np
from scipy import ndimage

def largest_cc(mask_bool):
    labeled, n = ndimage.label(mask_bool.astype(bool), structure=np.ones((3,3)))
    if n == 0:
        return np.zeros_like(mask_bool, dtype=bool)
    sizes = np.bincount(labeled.ravel()); sizes[0]=0
    return labeled == sizes.argmax()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--frames", default="0,27,44,53,67")
    args = ap.parse_args()
    vs_path = os.path.join(args.work_dir, "video_segments.npy")
    vs = np.load(vs_path, allow_pickle=True).item()
    frames = [int(x) for x in args.frames.split(",")]
    report = {"video_segments_path": vs_path, "note": "testSAM2 writes video_segments from raw threshold (logits>0); point_maps_segmented uses keep_largest_cc on logits before thresholding-equivalent mask_logits>0", "frames": {}}
    all_equal = True
    for fi in frames:
        if fi not in vs:
            report["frames"][str(fi)] = {"error": "missing"}
            all_equal = False
            continue
        fr = {}
        for oid, mask in vs[fi].items():
            m = np.squeeze(mask).astype(bool)
            cc = largest_cc(m)
            same = bool(np.array_equal(m, cc))
            fr[str(int(oid))] = {
                "thr_area": int(m.sum()),
                "cc_area": int(cc.sum()),
                "identical": same,
                "thr_minus_cc": int((m & ~cc).sum()),
            }
            if not same:
                all_equal = False
            # also check saved segmented npy existence
            npy = os.path.join(args.work_dir, "point_maps_segmented", f"{fi:06d}_{int(oid)}.npy")
            fr[str(int(oid))]["seg_npy_exists"] = os.path.isfile(npy)
        report["frames"][str(fi)] = fr
    report["all_checked_frames_thr_equals_cc"] = all_equal
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print("VERIFY_DONE identical_all=", all_equal)

if __name__ == "__main__":
    main()
