"""Compare projected split-box axes against the existing visible 2D keypoints."""
import csv
import hashlib
import json

import numpy as np

from measure import BOX, CFG, EXP, GROUPS, METHODS, RUN, direction_error, historical_path, write_csv

MOCAP = EXP/"dancingbox"/CFG["input_run"]
AUDIT = EXP/"Box2Unimate_A/20261210-video01-fidelity-diagnosis-r01/source_audit/transform_matrices.json"
LABELS = BOX.parent/"comparison/keyframes/source_labels.csv"


def project(p, xyz):
    out=xyz@p[:,:3].T+p[:,3]
    return out[...,:2]/out[...,2:3]


def verify_frozen_geometry():
    run_source=json.loads((RUN/"inputs/source_manifest.json").read_text(encoding="utf8"))
    original=json.loads((MOCAP/"manifest.json").read_text(encoding="utf-8-sig"))
    archive_hashes={x["path"]:x["sha256"] for x in original["files"]}
    root=RUN.parents[2]
    for name in (CFG["input"],"audit/frame_metrics.csv"):
        key=(MOCAP/name).relative_to(root).as_posix()
        assert run_source["data_hashes"][key]==archive_hashes[name], name
    axes=np.load(RUN/"inputs/conditions.npz")["target_dir"]
    both=np.isfinite(axes[1:]).all(axis=(1,2)) & np.isfinite(axes[:-1]).all(axis=(1,2))
    angles=direction_error(axes[1:][both],axes[:-1][both])
    summary={label:{"adjacent_supported_steps":int(both.sum()),
                    "p95_deg":float(np.percentile(angles[:,j],95)),
                    "max_deg":float(angles[:,j].max()),
                    "max_destination_S":int(np.flatnonzero(both)[angles[:,j].argmax()]+1)}
             for j,label in enumerate(("upper_arm","forearm"))}
    checks={"source_box_and_gate_match_archived_sha256":True,"axis_adjacent_steps":summary}
    (RUN/"outputs/input_verification.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf8")


def main():
    verify_frozen_geometry()
    geometry=np.load(MOCAP/CFG["input"])
    fitted=json.loads(AUDIT.read_text(encoding="utf8"))["camera_fits"]
    camera=[np.array(f["bbox_basis_to_source_pixels"]) for f in fitted]
    valid=np.load(RUN/"inputs/conditions.npz")["valid"]
    rows=[]
    with LABELS.open(encoding="utf-8-sig",newline="") as file:
        for row in csv.DictReader(file):
            s=int(row["S"])
            if not valid[s]:
                continue
            left,right=s//2,(s+1)//2
            boxes=(geometry[left,1:]+geometry[right,1:])/2
            centers=boxes.mean(axis=1)
            axes=boxes[:,4]-boxes[:,0]
            axes*=np.where(axes@(centers[1]-centers[0])<0,-1,1)[:,None]
            p=(camera[left]+camera[right])/2
            for j,(a,b) in enumerate((("shoulder","elbow"),("elbow","wrist"))):
                if not all(row[key+"_status"]=="VISIBLE_ESTIMATE" for key in (a,b)):
                    continue
                pixel=np.array([[float(row[key+"_x_px"]),float(row[key+"_y_px"])] for key in (a,b)])
                points=project(p,centers[j]+np.array([-0.5,0.5])[:,None]*axes[j])
                src=pixel[1]-pixel[0]
                pred=points[1]-points[0]
                rows.append({"S":s,"segment":f"{a}_to_{b}","projected_x_px":pred[0],"projected_y_px":pred[1],
                             "reviewed_x_px":src[0],"reviewed_y_px":src[1],
                             "image_direction_error_deg":direction_error(src,pred)})
    write_csv(RUN/"outputs/source_visible_direction.csv",rows)
    root=RUN.parents[2]
    files=[AUDIT,LABELS,MOCAP/"masks/B1.npz",BOX/"sample_52.py"]
    files.extend(historical_path(method, group)/"motion.npz" for method in METHODS for group in GROUPS)
    tracked={}
    for path in files:
        with path.open("rb") as f:
            tracked[path.relative_to(root).as_posix()]=hashlib.file_digest(f,"sha256").hexdigest()
    (RUN/"inputs/diagnostic_source_hashes.json").write_text(json.dumps(tracked,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
