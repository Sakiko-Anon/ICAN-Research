"""Re-run independent windows, cosine/SLERP, and FK-conditioned sliding."""
import argparse
import time

import numpy as np
import torch
from accelerate.utils import set_seed

from conditioned import Sampler, max_abs
from context import CFG, GROUPS, LAYOUT, RUN, dump, save_motion
from external import generate, pack_observation
from layout import Layout
from window_stitch import aligned_windows, blend, decode, encode


def independent(sampler, normalized, mask, seed, tag, layout, directory):
    set_seed(seed)
    parts, residuals = [], []
    for lo in layout.starts:
        end = layout.end(lo)
        known, keep = pack_observation(normalized, mask, sampler.shape, lo, end)
        actual = sampler.sample(known,keep)
        error = max_abs((actual-known)[keep])
        assert error < CFG["acceptance"]["hard_condition_normalized_abs_lt"]
        features = sampler.features(actual,end-lo)
        parts.append(features)
        residuals.append(error)
        np.savez_compressed(directory/f"window_{lo:03d}.npz", features=features,
                            sampled_normalized=actual, known=known, mask=keep)
        print(tag,"hard",lo,"keep",error,flush=True)
    f = layout.splice(parts)
    decoded = decode(f,sampler.parents,sampler.offsets)
    save_motion(directory,decoded,sampler.rig,sampler.scale,expected_poses=layout.features+1,
                model_features=f,ric=decoded.ric)
    dump(directory/"status.json",{"tag":tag,"max_sampler_keep":max(residuals),"starts":layout.starts,
                                 "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                                 "peak_reserved_bytes":torch.cuda.max_memory_reserved()})
    return parts,decoded


def run_group(sampler, conditions, tag, stage):
    mode, seed = tag.split("_")
    seed = int(seed)
    layout = Layout(105,CFG["window"],CFG["overlap"]) if stage=="smoke" else LAYOUT
    norm, mask = conditions["normalized"][:layout.features],conditions[mode][:layout.features]
    torch.cuda.reset_peak_memory_stats()
    hard, merged, sliding = [RUN/m/(tag if stage=="formal" else "smoke_"+tag)
                            for m in ("hard_cut","overlap_blend","conditioned_sliding")]
    for path in (hard,merged,sliding):
        path.mkdir(exist_ok=False)
    start = time.monotonic()
    windows, pose = independent(sampler,norm,mask,seed,tag,layout,hard)
    aligned = aligned_windows(windows,pose,layout,sampler.parents,sampler.offsets)
    blended = blend(aligned,pose,layout,sampler.parents,sampler.offsets)
    reencoded = encode(blended,sampler.parents)
    outside_overlap = np.ones(layout.features+1,dtype=bool)
    for lo in layout.starts[1:]:
        outside_overlap[lo:lo+layout.overlap] = False
    position_error = max_abs(blended.fk[outside_overlap]-pose.fk[outside_overlap])/sampler.scale
    assert position_error < CFG["acceptance"]["offline_non_overlap_FK_BU_lt"]
    save_motion(merged,blended,sampler.rig,sampler.scale,expected_poses=layout.features+1,
                fk_reencoded_features=reencoded,ric=blended.fk)
    dump(merged/"status.json",{"tag":tag,"non_overlap_max_BU":position_error})
    generate(sampler,norm,mask,layout,"fk",sliding,seed)
    first_hard=np.load(hard/"window_000.npz")["sampled_normalized"]
    first_sliding=np.load(sliding/"window_000.npz")["sampled_normalized"]
    np.testing.assert_array_equal(first_hard,first_sliding)
    dump(sliding/"run_timing.json",dict(seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                       peak_reserved_bytes=torch.cuda.max_memory_reserved(),first_window_matches_hard=True))
    print("GROUP COMPLETE", tag, stage, flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("smoke","formal"))
    p.add_argument("groups",nargs="+",choices=GROUPS)
    args=p.parse_args()
    conditions=dict(np.load(RUN/"inputs/conditions.npz"))
    assert conditions["normalized"].shape==(370,52,12)
    sampler=Sampler()
    assert np.array_equal(conditions["joint_names"],sampler.rig["joint_names"])
    for tag in args.groups:
        run_group(sampler,conditions,tag,args.stage)


if __name__=="__main__":
    main()
