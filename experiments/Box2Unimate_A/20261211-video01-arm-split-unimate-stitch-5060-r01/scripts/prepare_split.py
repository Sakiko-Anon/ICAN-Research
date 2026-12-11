"""Use the observed split arm axes as a fixed-length wrist proxy."""
import csv

import numpy as np
from scipy.spatial.transform import Rotation

from context import BOX, CFG, LAYOUT, ROOT, RUN, VIDEO, digest, dump, historical, save_motion
from window_stitch import build_pose, decode, encode

EXP = ROOT / "experiments"
INPUT = EXP / "dancingbox" / CFG["input_run"]
OLD = EXP / "Box2Unimate_A" / CFG["baseline"]
LEGACY = EXP / "Box2Unimate_A/20261204-video01-5060-r01/intermediate/m1/T_world_to_target.npz"
MOCAP = EXP / "dancingbox/20261210-video01-mocap-full-r01/downstream/box2unimate_a"
ARM = ("mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand")


def unit(a):
    mag = np.linalg.norm(a, axis=-1, keepdims=True)
    assert np.all(mag > 1e-10)
    return a / mag


def direction_rotation(rest, target):
    rest, target = unit(rest), unit(target)
    axis = np.cross(rest, target)
    dot = rest @ target
    if dot < -1 + 1e-10:
        axis = unit(np.cross(rest, np.eye(3)[np.argmin(abs(rest))]))
        return Rotation.from_rotvec(np.pi * axis)
    return Rotation.from_quat(np.r_[axis, 1 + dot])


def main():
    path = INPUT / CFG["input"]
    boxes = np.load(path)
    visibility = list(csv.DictReader((INPUT/"audit/frame_metrics.csv").open(encoding="utf-8", newline="")))
    assert boxes.shape == (186, 3, 8, 3)
    valid_m = np.isfinite(boxes).all(axis=(2,3))
    for i, row in enumerate(visibility):
        m, obj = divmod(i, 3)
        assert (int(row["M"]), int(row["S"])) == (m, 2*m)
        assert valid_m[m,obj] == (row["status"] == "OBSERVATION_SUPPORTED")
    paired = valid_m[:,1:].all(axis=1)
    assert valid_m.sum(axis=0).tolist() == [186,100,73] and paired.sum() == 61
    indices = np.flatnonzero(paired)
    obs = boxes[paired,1:]
    centers = obs.mean(axis=2)
    major = unit(obs[:,:,4]-obs[:,:,0])
    delta = unit(centers[:,1]-centers[:,0])
    alignment = np.sum(major*delta[:,None,:], axis=-1)
    major *= np.where(alignment < 0, -1, 1)[...,None]
    # Canonical change of basis from the historical adapter and its exported rig.
    b = np.load(MOCAP/"delivery_reviewed/xbot_ik_condition.npz")
    canonical = np.load(MOCAP/"native_delivery_reviewed/xbot_motion_features.npz")
    a = b["global_positions"][0]
    c = canonical["canonical_global_positions"][0]
    u, _, vt = np.linalg.svd((a-a.mean(0)).T@(c-c.mean(0)))
    canonical_rotation = (u@vt).T
    basis = canonical_rotation @ np.load(LEGACY)["R"]
    assert np.linalg.det(basis) > .999999
    s = np.arange(CFG["poses"])
    left_m,right_m = s//2,(s+1)//2
    valid = paired[left_m] & paired[right_m]
    assert int(valid[::2].sum()) == 61 and not valid[232:].any()
    measured = np.full((186,2,3), np.nan)
    measured[indices] = major@basis.T
    targets = np.full((len(s),2,3), np.nan)
    targets[valid] = unit(measured[left_m[valid]]+measured[right_m[valid]])
    f, mean, std, rig, whole_valid, scale = historical.inputs()
    names, parents, offsets = (rig[key] for key in ("joint_names","parents","tpos_offsets"))
    shoulder, elbow, wrist = (names.index(name) for name in ARM)
    base = decode(f, parents, offsets)
    local = base.local.copy()
    for frame in np.flatnonzero(valid):
        hierarchy = []
        p = parents[shoulder]
        while p >= 0:
            hierarchy.append(p)
            p = parents[p]
        parent_rotation = Rotation.identity()
        for j in reversed(hierarchy):
            parent_rotation *= Rotation.from_quat(local[frame,j,[1,2,3,0]])
        u_rot = direction_rotation(offsets[elbow],targets[frame,0])
        f_rot = direction_rotation(offsets[wrist],targets[frame,1])
        local[frame,shoulder] = (parent_rotation.inv()*u_rot).as_quat()[[3,0,1,2]]
        local[frame,elbow] = (u_rot.inv()*f_rot).as_quat()[[3,0,1,2]]
    ref = build_pose(base.root, local, base.facing, parents, offsets)
    for to, origin, direction in ((elbow,shoulder,0),(wrist,elbow,1)):
        np.testing.assert_allclose(unit(ref.fk[valid,to]-ref.fk[valid,origin]),targets[valid,direction],atol=1e-8)
    # Read wrist RIC from official encoding. Retain historical root height/facing
    # and keep every wrist channel false outside the measured pair support.
    ref_features = encode(ref,parents)
    conditioned = f.copy()
    conditioned[valid[:-1],wrist,:3] = ref_features[valid[:-1],wrist,:3]
    normalized = ((conditioned-mean)/std).astype("f4")
    eligible = np.flatnonzero(valid[:-1])
    sparse = set(eligible[eligible%8==0])
    for lo in LAYOUT.starts:
        within = eligible[(eligible>=lo)&(eligible<LAYOUT.end(lo))]
        if len(within):
            sparse.update((within[0],within[-1]))
    masks = {}
    for mode, frames in (("dense",eligible),("sparse",sorted(sparse))):
        keep = np.zeros_like(normalized, dtype=bool)
        keep[:,0,[1,3,4,5,6,7,8]] = True
        keep[frames,wrist,:3] = True
        assert not keep[~valid[:-1],wrist].any()
        masks[mode] = keep
    np.savez_compressed(RUN/"inputs/conditions.npz", normalized=normalized, dense=masks["dense"],
                        sparse=masks["sparse"], joint_names=names, valid=valid, whole_valid=whole_valid,
                        ref_ric_wrist=ref_features[:,wrist,:3], target_dir=targets)
    save_motion(RUN/"inputs",ref,rig,scale,valid=valid)
    with (RUN/"outputs/observations.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file,lineterminator="\n")
        writer.writerow(("S","M_left","M_right","both_links_supported","dense_wrist_condition",
                         "sparse_wrist_condition","upper_from_down_deg","forearm_from_down_deg"))
        for i in s:
            theta=np.degrees(np.arccos(np.clip(-targets[i,:,1],-1,1))) if valid[i] else ("","")
            writer.writerow((i,left_m[i],right_m[i],int(valid[i]),int(i in eligible),int(i in sparse),*theta))
    sources = [path, INPUT/"audit/frame_metrics.csv", INPUT/"manifest.json", VIDEO, OLD/"config/protocol.json",
               OLD/"inputs/frozen_tensor.npz", LEGACY, MOCAP/"delivery_reviewed/xbot_ik_condition.npz",
               MOCAP/"native_delivery_reviewed/xbot_motion_features.npz", BOX/"rig52/cond.npy",
               BOX/"rig52/XBot52.glb",historical.E/"dataset_stats.npy",historical.E/"config.json",
               historical.E/"checkpoints/checkpoint_step_150000.pt"]
    hashes = {str(x.relative_to(ROOT)):digest(x) for x in sources}
    assert list(hashes.values())[-1] == CFG["checkpoint_sha256"]
    report = dict(data_hashes=hashes,observed_15hz=valid_m.sum(axis=0).tolist(),paired_15hz=int(paired.sum()),
                  paired_30hz=int(valid.sum()),odd_bracketed=int(valid[1::2].sum()),
                  last_supported_S=int(np.flatnonzero(valid)[-1]),dense_rows=len(eligible),sparse_rows=len(sparse),
                  min_major_axis_center_cos=abs(alignment).min(axis=0).tolist(),
                  below_cos_0_2=(abs(alignment)<.2).sum(axis=0).tolist(),
                  input_scale=float(scale),bbox_yup_to_canonical=basis.tolist(),
                  original_dense_rows=int(whole_valid[:-1].sum()),scene_frames=len(s))
    dump(RUN/"inputs/source_manifest.json",report)
    print(report,flush=True)


if __name__ == "__main__":
    main()
