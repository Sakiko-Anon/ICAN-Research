import csv,json,sys,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1];R=P.parents[2]
V=R/"dancingbox/results_5090/camera_tests/video_01/mocap"
def bounds(inds):
    a=[]
    for i in inds:
        if a and i==a[-1][1]+1:a[-1][1]=int(i)
        else:a.append([int(i),int(i)])
    return a
def describe(a):
    x=np.linalg.norm(np.diff(a.mean(axis=2),axis=0),axis=-1)
    result=[]
    for k in range(2):
        m=np.flatnonzero(np.isfinite(x[:,k])); y=x[m,k]
        result.append(dict(adjacent_pairs=len(y),median=float(np.median(y)),p95=float(np.percentile(y,95)),maximum=float(y.max()),max_at_M=int(m[np.argmax(y)]+1)))
    return result
def main():
    pack={}
    names={"historical":"bboxs_original_20261203","candidate":"bboxs_candidate_before_gating","observed":"bboxs_raw","clean":"bboxs_clean"}
    arr={k:np.load(P/f"bbox/{v}.npy") for k,v in names.items()}
    raw=arr["observed"];cl=arr["clean"]
    rows=list(csv.DictReader((P/"bbox/bbox_validity.csv").open()))
    oldt=np.load(V/"tracks.npy",allow_pickle=True).item()
    print("historical track labels",oldt["obj_id_nums"])
    n=oldt["obj_id_nums"]; start=int(n[0]+n[1]);oldv=oldt["pred_visibility"][0,:,start:start+n[2]].astype(bool)
    with np.load(P/"tracks/online_128_186.npz") as p:
        assert p["tracks"].shape==(186,262,2)
        assert p["object_id"].tolist()==[0]*189+[1]*73
        assert np.array_equal(p["query"][:,0],np.zeros(262))
        assert np.isfinite(p["tracks"]).all()
        model_visible=p["visibility"]
    with np.load(P/"tracks/xyz_correspondence.npz") as p:
        assert np.array_equal(np.isfinite(p["xyz"]).all(-1),p["accepted"])
        assert not (p["accepted"]&~model_visible).any()
        accepted=p["accepted"]
    fcnt=189
    pack["tracking_mean_accepted"]=[float(accepted[:,:fcnt].mean()),float(accepted[:,fcnt:].mean())]
    pack["tracking_accepted_min_per_part"]=[int(accepted[:,:fcnt].sum(1).min()),int(accepted[:,fcnt:].sum(1).min())]
    pack["history_first_pose_detection_order"]=["torso (historical SAM ID 1)","doll left arm (historical SAM ID 2)"]
    pack["step_statistics"]={k:describe(a) for k,a in arr.items()}
    for j,nm in enumerate(["torso","left_arm"]):
        rj=rows[j::2]
        finite=np.isfinite(raw[:,j]).all((1,2))
        assert finite.tolist()==[r["status"]=="OBSERVED" for r in rj]
        assert np.array_equal(raw[finite,j],cl[finite,j])
        for name,q in [("observed",finite),("unobserved",~finite)]:
            pack[f"{nm}_{name}_intervals_M"]=bounds(np.flatnonzero(q))
        pack[f"{nm}_fill_source_counts"]={k:sum(r["clean_source"]==k for r in rj) for k in ["OBSERVED","INTERPOLATED","ESTIMATED_NEAREST"]}
    pack["critical"]=[]
    for i in range(143,152):
        pack["critical"].append(i)
    pack["critical"]+=list(range(163,171))
    tables=[]
    series={k:a.mean(axis=2) for k,a in arr.items()}
    for i in pack["critical"]:
        row={"M":i,"S":2*i,"legacy_left_arm_visible":int(oldv[i].sum()),"new_arm_visible":int(model_visible[i,fcnt:].sum()),"new_arm_accepted":int(accepted[i,fcnt:].sum()),"status":rows[2*i+1]["status"],"reason":rows[2*i+1]["reason"],"clean_source":rows[2*i+1]["clean_source"]}
        for k,v in series.items():
            step=np.linalg.norm(v[i,1]-v[i-1,1]);row[k+"_step"]=None if not np.isfinite(step) else float(step)
        tables.append(row)
    pack["critical"]=tables
    with (P/"audit/abnormal_windows.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(tables[0]));w.writeheader();w.writerows(tables)
    (P/"audit/quality_comparison.json").write_text(json.dumps(pack,indent=2))
    print(json.dumps(pack,indent=2))
if __name__=="__main__":main()
