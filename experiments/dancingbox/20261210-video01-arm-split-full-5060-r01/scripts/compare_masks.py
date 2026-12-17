import csv,json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]
R03=P.parent/"20261209-video01-arm-split-5060-r03"
def stats(a):
    area=a.sum((2,3))
    g=(a[:,2]&a[:,3]).sum((1,2))
    sm=np.minimum(area[:,2],area[:,3])
    r=g/np.maximum(sm,1)
    return area,g,r
report={}
orig=np.load(R03/"outputs/masks/B1/full/threshold_masks.npz")["masks"]
for t in [a for a in sys.argv[1:]]:
    a=np.load(P/f"masks/{t}.npz")["masks"]
    n,g,r=stats(a);m=[]
    prev=None
    for i in range(len(a)):
        loc=[]
        for id in (2,3):
            y,x=np.where(a[i,id]);loc.extend([float(x.mean()),float(y.mean())] if len(x) else [None,None])
        dl=None if prev is None or prev[2] is None or loc[2] is None else float(np.linalg.norm(np.array(loc[2:])-prev[2:]))
        prev=loc
        m.append(dict(M=i,S=2*i,upper_px=int(n[i,2]),forearm_px=int(n[i,3]),intersection_px=int(g[i]),overlap=float(r[i]),forearm_center_step_px=dl))
    with (P/f"audit/mask_{t}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(m[0]));w.writeheader();w.writerows(m)
    report[t]={"zeros":(n==0).sum(0).tolist(),"major_overlap":int((r>=.25).sum()),"major_m":[i for i in range(186) if r[i]>=.25],"major_M40_67":int((r[40:68]>=.25).sum()),"r03_M0_39_xor":int(np.count_nonzero(orig[:40]^a[:40])),"r03_M40_67_xor":int(np.count_nonzero(orig[40:68]^a[40:68])),"forearm_areas_key":{k:m[k]["forearm_px"] for k in (39,40,46,47,53,67,84,104,124,147,153,167,175,185)}}
(P/"audit/mask_variant_comparison.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
