
"""Generate an arbitrary length with normalized XBot52 conditions and a boolean keep mask."""
import argparse
import re
from pathlib import Path

import numpy as np
from accelerate.utils import set_seed

from conditioned import Sampler, max_abs
from context import CFG, RUN, dump, save_motion
from layout import Layout
from window_stitch import decode, encode


def pack_observation(normalized, mask, shape, start, end):
    """Use the official B,J,D,T canvas; protect only real external values and the pad."""
    size = end-start
    known = np.zeros(shape, np.float32)
    keep = np.zeros(shape, bool)
    joints = normalized.shape[1]
    known[0, :joints, :, :size] = normalized[start:end].transpose(1, 2, 0)
    keep[0, :joints, :, :size] = mask[start:end].transpose(1, 2, 0)
    if size < shape[-1]:
        known[0, :joints, :, size:] = known[0, :joints, :, size-1, None]
        keep[0, :joints, :, size:] = True
    return known, keep


def generate(sampler, normalized, mask, layout, method, out, seed):
    set_seed(seed)
    end = layout.end(0)
    known, keep = pack_observation(normalized, mask, sampler.shape, 0, end)
    first = sampler.sample(known, keep)
    first_error = max_abs((first-known)[keep])
    parts = [sampler.features(first, end)]
    np.savez_compressed(out/"window_000.npz", features=parts[0], sampled_normalized=first,
                        external_values=known, keep_mask=keep)
    windows = []
    for lo in layout.starts[1:]:
        packed = pack_observation(normalized, mask, sampler.shape, lo, layout.end(lo))
        sampled, meta = sampler.next(out.name, lo, parts[-1], method, out, packed=packed, layout=layout)
        parts.append(sampled)
        windows.append(meta)
    features = layout.splice(parts)
    pose = decode(features, sampler.parents, sampler.offsets)
    save_motion(out, pose, sampler.rig, sampler.scale, expected_poses=layout.features+1,
                model_features=features, ric=pose.ric, fk_reencoded_features=encode(pose, sampler.parents))
    max_residual = max([first_error] + [w["combined_normalized_abs"] for w in windows])
    dump(out/"status.json", dict(first_keep_max=first_error, sampler_keep_max=max_residual, seed=seed,
                                 method=method, feature_frames=layout.features, poses=len(pose.fk),
                                 starts=layout.starts, windows=windows))
    assert max_residual < CFG["acceptance"]["hard_condition_normalized_abs_lt"]
    print("EXTERNAL SERIES COMPLETE", pose.fk.shape, "keep abs max", max_residual, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="NPZ with normalized and keep_mask [T,52,12], and joint_names [52]")
    p.add_argument("tag", help="New directory name under conditioned_sliding")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--method", choices=("raw","fk"), default="fk")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.tag):
        p.error("tag must contain only letters, digits, underscores and hyphens")
    with np.load(args.input) as source:
        normalized, mask, names = source["normalized"], source["keep_mask"], source["joint_names"]
    if (normalized.ndim != 3 or normalized.shape[1:] != (CFG["joints"],12)
            or mask.shape != normalized.shape or mask.dtype != bool or not np.isfinite(normalized).all()):
        p.error("Expected finite [T,52,12] normalized features and matching boolean mask")
    layout = Layout(len(normalized),CFG["window"],CFG["overlap"])
    set_seed(args.seed)
    sampler = Sampler()
    if not np.array_equal(names, sampler.rig["joint_names"]):
        p.error("joint_names must match the frozen XBot52 BFS order")
    out = RUN/"conditioned_sliding"/args.tag
    out.mkdir(exist_ok=False)
    generate(sampler, normalized, mask, layout, args.method, out, args.seed)


if __name__ == "__main__":
    main()
