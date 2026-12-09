"""Validate retained masks, metrics, repeat and current source file integrity."""
import argparse
import csv
import json

import numpy as np

from provenance import HERE, ROOT, digest, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--attempt", default="full")
    parser.add_argument("--repeat", default="repeat")
    args = parser.parse_args()
    audit = HERE / "audit"
    assert len(mapping()) == 68
    with (audit / "frame_metrics.csv").open(encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    assert len(metrics) == 6*2*68
    with (audit / "baseline_metrics.csv").open(encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 4*2*68
    with (audit / "visibility_annotations.csv").open(encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 68
    for tag in ("B_v03a", "B_v03b", "B_v03c"):
        full = HERE / f"outputs/{tag}/{args.attempt}"
        with np.load(full/"threshold_masks.npz") as raw, np.load(full/"largest_cc_masks.npz") as cc:
            assert np.array_equal(raw["mocap"], cc["mocap"])
            assert np.array_equal(raw["ids"], cc["ids"])
            assert raw["masks"].dtype == cc["masks"].dtype == np.bool_
            assert raw["masks"].shape == cc["masks"].shape == (68,4,504,504)
            assert not np.any(cc["masks"] & ~raw["masks"])
            with np.load(full/"point_clouds_lcc.npz") as point:
                assert point["frame_obj"].shape == (136,2)
                assert point["offsets"].shape == (137,)
                assert point["offsets"][-1] == len(point["xyz"]) == len(point["xy"]) == len(point["confidence"])
                for (frame,obj), start, end in zip(
                    point["frame_obj"],point["offsets"][:-1],point["offsets"][1:],strict=True
                ):
                    x,y = point["xy"][start:end].T
                    assert np.all(cc["masks"][frame,obj,y,x])
                    assert np.isfinite(point["xyz"][start:end]).all()
        for kind in ("threshold","largest_cc"):
            assert len(list((HERE/f"overlays/{tag}/frames/{kind}").glob("*.png"))) == 68
        print(f"{tag}: checked both mask representations, 136 point slices and both 68-frame overlay sequences")
    primary = HERE / f"outputs/B_v03b/{args.attempt}/threshold_masks.npz"
    repeat = HERE / f"outputs/B_v03b/{args.repeat}/threshold_masks.npz"
    assert digest(primary) == digest(repeat)
    print(f"B_v03b independently reproduced, NPZ SHA256={digest(primary)}")
    if args.check_sources:
        inventory = json.loads((audit / "source_inventory.json").read_text(encoding="utf-8"))
        for name, expected in inventory["sha256"].items():
            assert digest(ROOT/name) == expected, name
        print(f"Verified source inventory unchanged after evaluation: {len(inventory['sha256'])} files")


if __name__ == "__main__":
    main()