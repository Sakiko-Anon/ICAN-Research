"""Replay the archived Dense-42 geometry and isolate the forearm FK mismatch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
EXP = RUN.parents[1]
CFG = json.loads((RUN/"config/protocol.json").read_text(encoding="utf-8-sig"))
BASE = EXP/"Box2Unimate_A"/CFG["baseline"]
STITCH = EXP/"Box2Unimate_A/20261210-video01-unimate-stitch-r01"
MOCAP = EXP/"dancingbox/20261210-video01-arm-split-full-5060-r01"
MOGEN = EXP/"mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a"
STEPS = ("hard_cut", "overlap_blend", "conditioned_sliding")
COLORS = ("#b44639", "#4167a6", "#1c775b")


def data(path):
    with np.load(path) as z:
        return dict(z)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_csv(name, rows):
    with (RUN/"outputs"/name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8", newline="\n")


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v/norm(v)[...,None]


def angle(a, b):
    # atan2 is well-conditioned when comparing reconstructed identical axes.
    return np.degrees(np.arctan2(norm(np.cross(a,b)),(a*b).sum(axis=-1)))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def fk(quaternions, root, offsets, parents):
    """Apply saved WXYZ local quaternions in the frozen parent order."""
    local = Rotation.from_quat(quaternions[..., [1,2,3,0]].reshape(-1,4)).as_matrix()
    glob = local.reshape(*quaternions.shape[:2],3,3)
    xyz = np.empty((*root.shape[:-1],len(parents),3))
    xyz[:,0] = root
    for j,p in enumerate(parents[1:],1):
        xyz[:,j] = xyz[:,p] + glob[:,p]@offsets[j]
        glob[:,j] = glob[:,p]@glob[:,j]
    return xyz


def visible_runs(support):
    return [part for part in np.split(support, np.flatnonzero(np.diff(support) > 1)+1) if len(part)]


def render_chart(ref, tracks, masks, indices, xyz_errors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s,e,w=indices
    valid=masks["valid"]
    t=np.arange(len(valid))/30
    parts=visible_runs(np.flatnonzero(valid))
    fig, ax=plt.subplots(3,1,figsize=(11.5,8.2),sharex=True,layout="constrained")
    for a in ax:
        for p in parts:
            a.axvspan((p[0]-.5)/30,(p[-1]+.5)/30,color="#eadcf0",alpha=.65,zorder=0)
        a.grid(axis="y",alpha=.22)
        a.set_xlim(0,370/30)
    for j, coord in zip((0,1),("X","Y")):
        ax[0].plot(t,np.where(valid,ref[:,w,j],np.nan),color=("#9b2b80","#672b70")[j],label=coord,lw=1.9)
        ax[0].scatter(t[valid],ref[valid,w,j],color=("#9b2b80","#672b70")[j],s=5)
    ax[0].set_ylabel("Pink point X / Y (BU)")
    ax[0].legend(loc="upper right",frameon=False,ncols=2)
    down=np.array([0,-1,0])
    target=angle(ref[:,w]-ref[:,e],down)
    ax[1].scatter(t[valid],target[valid],label="Split reference",color="#911c77",s=11,zorder=3)
    for (method,xyz),color in zip(tracks.items(),COLORS):
        label=method.replace("_"," ").title()
        ax[1].plot(t,angle(xyz[:,w]-xyz[:,e],down),label=label,color=color,lw=1.25)
        ax[2].plot(t,np.where(valid,xyz_errors[method],np.nan),color=color,lw=1.55,label=label)
    ax[1].set_ylabel("Forearm angle to down (deg)")
    ax[1].legend(loc="upper right",frameon=False,ncols=2,fontsize=8)
    ax[2].set_ylabel("FK wrist to proxy (BU)")
    ax[2].set_xlabel("Source time (s)")
    ax[2].legend(loc="upper right",frameon=False,ncols=3,fontsize=8)
    fig.suptitle("Dense-42 | pink wrist target, forearm direction, and skeleton response",fontweight="bold")
    fig.savefig(RUN/"outputs/forearm_diagnostics.png",dpi=150)
    plt.close(fig)


def main(smoke):
    c = data(BASE/"inputs/conditions.npz")
    a = data(BASE/"inputs/motion.npz")
    frozen = data(STITCH/"inputs/frozen_tensor.npz")
    names, parents = a["joint_names"].tolist(), a["parents"]
    sh, el, wr = (names.index("mixamorig:"+x) for x in ("LeftArm","LeftForeArm","LeftHand"))
    assert (sh,el,wr)==(15,18,20) and parents[wr]==el and parents[el]==sh
    assert np.array_equal(c["joint_names"],frozen["names"]) and np.array_equal(parents,frozen["parents"])
    ratio = float(a["scale_to_frozen"])
    ref = a["global_positions"]*ratio
    valid = c["valid"]
    support = np.flatnonzero(valid)
    dense = c["dense"]
    assert len(support)==115 and support[-1]==230
    assert np.array_equal(np.argwhere(dense[:,wr,:3].all(axis=-1))[:,0],support)
    assert not dense[:,el].any() and not dense[:,1:,3:9].any()
    observed = np.stack([ref[:,el]-ref[:,sh],ref[:,wr]-ref[:,el]],axis=1)
    observed_lengths = norm(observed)
    length_error = np.max(abs(observed_lengths - norm(frozen["offsets"][[el,wr]])*ratio))
    ref_angles = angle(observed[valid],c["target_dir"][valid])
    anchored = fk(a["local_rotations"],a["root"],frozen["offsets"],parents)*ratio
    np.testing.assert_allclose(anchored,ref,atol=1e-8)
    assert ref_angles.max()<1e-6
    if smoke:
        print("S0, S195, S230 confirmed",ref[[0,195,230],wr].tolist(),"direction rebuild deg",ref_angles.max())
        return

    # The renderer shares X/Y and the same scale across all six model panels and all four groups.
    short = ("Hips","Spine","Spine1","Spine2","Neck","Head","LeftShoulder","LeftArm","LeftForeArm","LeftHand",
             "RightShoulder","RightArm","RightForeArm","RightHand","LeftUpLeg","LeftLeg","LeftFoot","LeftToeBase",
             "RightUpLeg","RightLeg","RightFoot","RightToeBase")
    joints=[names.index("mixamorig:"+name) for name in short]
    landscape=[]
    for group in ("dense_42","dense_43","sparse_42","sparse_43"):
        for method in STEPS:
            for source in (BASE/method, MOGEN if method=="hard_cut" else STITCH/method):
                z=data(source/group/"motion.npz")
                landscape.append(z["global_positions"][:,joints,:2]*float(z["scale_to_frozen"]))
    all_xy=np.concatenate(landscape,axis=0)
    low = np.minimum(all_xy.min(axis=(0,1)),[-1,-.10])
    high = np.maximum(all_xy.max(axis=(0,1)),[1,1.85])
    pixel_scale = min(195/(high[0]-low[0]),288/(high[1]-low[1]))
    screen = (ref[:,wr,:2]-(low+high)/2)*[pixel_scale,-pixel_scale]+[110,258]

    point = ref[:,wr]
    local_point = point-ref[:,sh]
    left,right=support[:-1],support[1:]
    diff=right-left
    across=point[right]-point[left]
    d=norm(across)
    xy=norm((screen[right]-screen[left]))
    delta_segment=observed[right]-observed[left]
    rows=[]
    for i,(first,last) in enumerate(zip(left,right)):
        drift=ref[last,sh]-ref[first,sh]
        np.testing.assert_allclose(across[i],drift+delta_segment[i].sum(axis=0),atol=1e-12)
        rows.append(dict(from_S=int(first),to_S=int(last),elapsed_frames=int(diff[i]),blank_frames=int(diff[i]-1),
                         wrist_distance_BU=d[i],screen_distance_px=xy[i],wrist_distance_shoulder_relative_BU=norm(local_point[last]-local_point[first]),
                         shoulder_shift_BU=norm(drift),upper_term_BU=norm(delta_segment[i,0]),
                         forearm_term_BU=norm(delta_segment[i,1]),upper_turn_deg=angle(observed[first,0],observed[last,0]),
                         forearm_turn_deg=angle(observed[first,1],observed[last,1])))
    save_csv("marker_transitions.csv",rows)

    keyframes = sorted(set([0,30,33,34,35,79,80,90,105,150,178,195,230,231,320])
                       | {int(x) for x in (left[np.argmax(d)],right[np.argmax(d)])})
    ancestors=[]
    p=el
    while p>=0:
        ancestors.append(int(p))
        p=parents[p]
    rms_table, frame_rows, track_positions, all_errors = [], [], {}, {}
    for method in STEPS:
        z=data(BASE/method/"dense_42/motion.npz")
        out=z["global_positions"]*ratio
        np.testing.assert_allclose(fk(z["local_rotations"],z["root"],frozen["offsets"],parents)*ratio,out,atol=1e-8)
        output_dir=out[:,wr]-out[:,el]
        world=norm(out[:,wr]-point)
        fk_rel=norm((out[:,wr]-out[:,0])-(point-ref[:,0]))
        fore_angle=angle(output_dir[valid],observed[valid,1])
        upper_angle=angle(out[valid,el]-out[valid,sh],observed[valid,0])
        ablation={}
        for label, joints_ in (("elbow_local_only",[el]),("shoulder_and_elbow_local",[sh,el]),("full_ancestor_chain_local",ancestors)):
            q=z["local_rotations"].copy()
            q[:,joints_]=a["local_rotations"][:,joints_]
            p=fk(q,z["root"],frozen["offsets"],parents)*ratio
            # Keep the generated root and compare against the same root-relative target.
            err=norm((p[:,wr]-p[:,0])-(point-ref[:,0]))
            ablation[label+"_RMS_BU"]=rms(err[valid])
            ablation[label+"_forearm_error_mean_deg"]=float(angle(p[valid,wr]-p[valid,el],observed[valid,1]).mean())
        ric_err=None
        if "model_features" in z:
            ric_err=norm((z["ric"][:,wr]*ratio-out[:,0])-(point-ref[:,0]))
        qref=Rotation.from_quat(a["local_rotations"][valid][:,[sh,el]][...,[1,2,3,0]].reshape(-1,4))
        qout=Rotation.from_quat(z["local_rotations"][valid][:,[sh,el]][...,[1,2,3,0]].reshape(-1,4))
        qdelta=np.degrees((qout.inv()*qref).magnitude()).reshape(-1,2)
        row=dict(method=method,frames=int(valid.sum()),wrist_absolute_RMS_BU=rms(world[valid]),wrist_root_relative_RMS_BU=rms(fk_rel[valid]),
                 decoded_RIC_root_relative_RMS_BU=rms(ric_err[valid]) if ric_err is not None else "",
                 upper_axis_error_mean_deg=float(upper_angle.mean()),forearm_axis_error_mean_deg=float(fore_angle.mean()),
                 forearm_axis_error_p95_deg=float(np.percentile(fore_angle,95)),
                 shoulder_local_delta_median_deg=float(np.median(qdelta[:,0])),
                 elbow_local_delta_median_deg=float(np.median(qdelta[:,1])),**ablation)
        rms_table.append(row)
        track_positions[method]=out
        all_errors[method]=world
        for s in keyframes:
            frame_rows.append(dict(S=s,seconds=s/30,has_proxy=int(valid[s]),method=method,
                                   proxy_screen_x_in_panel_px=screen[s,0] if valid[s] else "",
                                   proxy_screen_y_in_panel_px=screen[s,1] if valid[s] else "",
                                   world_wrist_gap_BU=world[s] if valid[s] else "",
                                   root_aligned_wrist_gap_BU=fk_rel[s] if valid[s] else "",
                                   target_forearm_from_down_deg=angle(observed[s,1],[0,-1,0]) if valid[s] else "",
                                   FK_forearm_from_down_deg=angle(output_dir[s],[0,-1,0]),
                                   FK_forearm_to_target_deg=angle(output_dir[s],observed[s,1]) if valid[s] else ""))
    save_csv("rotation_ablation.csv",rms_table)
    save_csv("keyframes.csv",frame_rows)
    stats=dict(visible_runs=[(int(p[0]),int(p[-1])) for p in visible_runs(support)],
               reference_bone_length_error=float(length_error),reference_direction_error_deg=float(ref_angles.max()),
               scale_px_per_BU=float(pixel_scale), blank_frames=int((~valid).sum()),reappearances=int((diff>1).sum()),
               adjacent_p95_BU=float(np.percentile(d[diff==1],95)),
               max_adjacent=rows[int(np.argmax(np.where(diff==1,d,-1)))],
               max_gap=rows[int(np.argmax(np.where(diff>1,d,-1)))],
               longest_gap=rows[int(np.argmax(diff))],
               summary=rms_table)
    dump(RUN/"outputs/summary.json",stats)
    dump(RUN/"inputs/source_checksums.json",{p.relative_to(ROOT).as_posix():digest(p) for p in
         [BASE/"outputs/dense_42_comparison.mp4",BASE/"inputs/motion.npz",BASE/"inputs/conditions.npz",
          BASE/"scripts/prepare_split.py",BASE/"scripts/render.py",STITCH/"inputs/frozen_tensor.npz",
          MOCAP/"bbox/bboxs_observation_supported.npy",MOCAP/"audit/frame_metrics.csv",
          ROOT/"unimate/UniMate_Local/UniMate/unimate/utils/motion_utils.py",
          *(BASE/m/"dense_42/motion.npz" for m in STEPS)]})
    render_chart(ref,track_positions,c,(sh,el,wr),all_errors)
    print("Reviewed",len(support),"supported poses and",len(rows),"transitions.")
    print("Largest adjacent move",stats["max_adjacent"],"; largest reappearance move",stats["max_gap"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args().smoke)
