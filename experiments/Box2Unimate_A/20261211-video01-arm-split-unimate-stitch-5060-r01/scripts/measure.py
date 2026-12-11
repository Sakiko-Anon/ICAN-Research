"""Evaluate new motions and the frozen whole-arm series against the same split proxy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
EXP = RUN.parents[1]
CFG = json.loads((RUN/"config/protocol.json").read_text(encoding="utf-8-sig"))
OLD = EXP/"Box2Unimate_A"/CFG["baseline"]
BOX = EXP/"mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a"
GROUPS = ("dense_42","dense_43","sparse_42","sparse_43")
METHODS = ("hard_cut","overlap_blend","conditioned_sliding")
STARTS = np.arange(45,316,45)
SEAMS = STARTS + 15
TRANSITIONS = np.concatenate([np.arange(i,i+16) for i in STARTS])


def distance(v):
    return np.linalg.norm(v,axis=-1)


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def direction_error(v, u):
    return np.degrees(np.arccos(np.clip((v*u).sum(axis=-1)/(distance(v)*distance(u)),-1,1)))


def positions(path):
    with np.load(path/"motion.npz") as data:
        assert data["fps"]==30 and np.array_equal(data["source_indices"],np.arange(371)), path
        assert np.isfinite(data["global_positions"]).all()
        return data["global_positions"]*data["scale_to_frozen"]


def historical_path(method,group):
    return (BOX if method=="hard_cut" else OLD/method)/group


def write_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        wr=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def check_export(path, xyz, bones, parents):
    info = path/"export_verification.json"
    if not info.is_file():
        return {"export":"NOT_CHECKED","glb_roundtrip_max_BU":"","fbx_roundtrip_max_BU":""}
    record=json.loads(info.read_text())
    assert record["pass_roundtrip"] and record["frames"]==371 and record["joints"]==52
    errors={}
    for fmt in ("glb","fbx"):
        with np.load(path/f"readback_{fmt}.npz") as payload:
            p = payload["global_positions"]
        original = p[..., [0,2,1]] * [1,1,-1]
        err = distance(original-xyz).max()
        assert err < CFG["acceptance"]["export_euclidean_BU_lt"], (path,fmt,err)
        assert np.max(np.abs(distance(p[:,1:]-p[:,parents[1:]])-bones)) < 1e-5
        errors[f"{fmt}_roundtrip_max_BU"]=float(err)
    return {"export":"PASS",**errors}


def main(groups):
    conditions=dict(np.load(RUN/"inputs/conditions.npz"))
    valid=conditions["valid"]
    source=np.arange(371)
    names=conditions["joint_names"].tolist()
    sh,el,wr,right_wrist=[names.index("mixamorig:"+x) for x in ("LeftArm","LeftForeArm","LeftHand","RightHand")]
    reference=positions(RUN/"inputs")
    _, parents, offsets, scale = [np.load(OLD/"inputs/frozen_tensor.npz")[k] for k in ("names","parents","offsets","scale")]
    bones=distance(offsets[1:])/scale
    target=reference[:,wr]
    reference_relative=target-reference[:,0]
    score_rows, trajectories, seam_rows=[],[],[]
    for group in groups:
        mode=group.split("_")[0]
        mask=conditions[mode][:,wr,0]
        support = {"all":valid,"observed":valid&(source%2==0),"bracketed":valid&(source%2==1)}
        hard=positions(RUN/"hard_cut"/group)
        hard_steps=distance(np.diff(hard[:,wr],axis=0))
        hard_max=float(hard_steps[SEAMS-1].max())
        p95=float(np.percentile(hard_steps[~np.isin(source[1:],SEAMS)],95))
        hard_wrist_error=distance(hard[:,wr]-target)
        for method in METHODS:
            path=RUN/method/group
            xyz=positions(path)
            old=positions(historical_path(method,group))
            relative=xyz[:,wr]-xyz[:,0]
            wr_world=distance(xyz[:,wr]-target)
            wr_relative=distance(relative-reference_relative)
            old_world=distance(old[:,wr]-target)
            old_relative=distance(old[:,wr]-old[:,0]-reference_relative)
            direction_u=xyz[:,el]-xyz[:,sh]
            direction_f=xyz[:,wr]-xyz[:,el]
            arm_elevation=direction_error(direction_u,np.array([0,-1.,0]))
            u_error=direction_error(direction_u[valid],conditions["target_dir"][valid,0])
            f_error=direction_error(direction_f[valid],conditions["target_dir"][valid,1])
            right=xyz[:,right_wrist]-xyz[:,0]
            steps=distance(np.diff(xyz[:,wr],axis=0))
            acc=distance(np.diff(xyz[:,wr],n=2,axis=0))*30**2
            jerk=distance(np.diff(xyz[:,wr],n=3,axis=0))*30**3
            edge_set=SEAMS if method=="hard_cut" else TRANSITIONS
            seam_peak=int(edge_set[np.argmax(steps[edge_set-1])])
            continuity_reduction=1-steps[seam_peak-1]/hard_max
            seam_ratio=steps[seam_peak-1]/p95
            measures={k:rms(wr_world[v]) for k,v in support.items()}
            retention={k:measures[k]/rms(hard_wrist_error[v])-1 for k,v in support.items()}
            length_error=float(np.max(np.abs(distance(xyz[:,1:]-xyz[:,parents[1:]])-bones)))
            assert length_error < 1e-5
            with np.load(path/"motion.npz") as z:
                if method=="overlap_blend":
                    feature_error=""
                    physical_ric=""
                else:
                    ric=z["model_features"][:,wr,:3]
                    feature_error=float(np.max(distance((ric-conditions["ref_ric_wrist"])[mask]))/scale)
                    physical_ric=rms(distance((z["ric"][:,wr]*z["scale_to_frozen"]-xyz[:,0]-reference_relative)[:-1][mask]))
                    assert feature_error < 1e-5
            export=check_export(path,xyz,bones,parents)
            score_rows.append(dict(group=group,method=method,supported_poses=int(valid.sum()),source_wrist_condition_rows=int(mask.sum()),
                                   world_wrist_RMS_BU=measures["all"],root_relative_wrist_RMS_BU=rms(wr_relative[valid]),
                                   whole_arm_old_world_wrist_RMS_BU=rms(old_world[valid]),
                                   whole_arm_old_root_relative_wrist_RMS_BU=rms(old_relative[valid]),
                                   old_vs_new_change_BU=measures["all"]-rms(old_world[valid]),
                                   upper_direction_mean_error_deg=float(np.mean(u_error)),
                                   forearm_direction_mean_error_deg=float(np.mean(f_error)),
                                   joint_bone_length_max_error_BU=length_error,
                                   upper_S0_deg=arm_elevation[0],upper_S370_deg=arm_elevation[-1],
                                   upper_full_peak_deg=float(arm_elevation.max()),upper_full_peak_S=int(arm_elevation.argmax()),
                                   right_wrist_RMS_excursion_BU=rms(distance(right-right[0])),
                                   unsupported_tail_left_wrist_max_step_BU=float(steps[230:].max()),
                                   cut_region_max_wrist_BU=float(steps[seam_peak-1]),cut_region_max_S=seam_peak,
                                   reduction_vs_new_hard=float(continuity_reduction),ratio_to_new_hard_noncut_p95=float(seam_ratio),
                                   global_max_wrist_step_BU=float(steps.max()),max_acceleration_BU_s2=float(acc.max()),
                                   max_jerk_BU_s3=float(jerk.max()),hard_noncut_p95_BU=p95,
                                   continuous=("REFERENCE" if method=="hard_cut" else
                                     "PASS" if continuity_reduction>=.8 and seam_ratio<=3 else "FAIL"),
                                   proxy_retention=("REFERENCE" if method=="hard_cut" else
                                     "PASS" if max(retention.values())<=.05 else "FAIL"),
                                   observed_proxy_RMS_BU=measures["observed"],bracketed_proxy_RMS_BU=measures["bracketed"],
                                   measured_lock_RIC_max_BU=feature_error,measured_lock_decoded_RIC_RMS_BU=physical_ric,
                                   requested_anchor_FK_RMS_BU=rms(wr_relative[:-1][mask]),**export))
            for s in source:
                trajectories.append(dict(group=group,method=method,S=s,has_split_support=int(valid[s]),
                                         wrist_world_error_BU=wr_world[s] if valid[s] else "",
                                         wrist_root_relative_error_BU=wr_relative[s] if valid[s] else "",
                                         old_world_error_same_proxy_BU=old_world[s] if valid[s] else "",
                                         upper_elevation_deg=arm_elevation[s],wrist_step_BU=steps[s-1] if s else ""))
            for cut in SEAMS:
                seam_rows.append(dict(group=group,method=method,S=int(cut),step_BU=steps[cut-1],
                                      prior_step_BU=steps[cut-2],following_step_BU=steps[cut],
                                      between_supported_poses=bool(valid[cut-1] and valid[cut])))
    write_csv(RUN/"outputs/metrics.csv",score_rows)
    write_csv(RUN/"outputs/trajectories.csv",trajectories)
    write_csv(RUN/"outputs/seams.csv",seam_rows)
    print(f"Evaluated {len(score_rows)} motions across {valid.sum()} shared split-proxy frames.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups",nargs="*",metavar="GROUP")
    args=p.parse_args()
    if set(args.groups)-set(GROUPS):
        p.error(f"Expected groups from {GROUPS}")
    main(args.groups or GROUPS)
