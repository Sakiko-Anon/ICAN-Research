from pathlib import Path
import csv,json,sys
import numpy as np
P=Path(__file__).resolve().parents[1]
tag=sys.argv[1]
with np.load(P/f"masks/{tag}.npz") as z: a=z["masks"]
with np.load(P/"masks/base.npz") as z: base=z["masks"]
with np.load(P/"tracks/online_128_186.npz") as z:
    q=z["query"];ids=z["object_id"]
assert a.shape==(186,2,504,504) and np.array_equal(a[0],base[0])
assert np.all(a[0,ids,q[:,2].astype(int),q[:,1].astype(int)])
review=json.loads((P/"config/sam2/visibility_review.json").read_text())
assert review["tag"]==tag
spec=review["arm_uncertain_ranges"]
overlap=(a[:,0]&a[:,1]).sum(axis=(1,2))
area=a.sum(axis=(2,3))
rows=[]
for i in range(186):
    comments=[reason for lo,hi,reason in spec if lo<=i<=hi]
    sm=any(lo<=i<=hi for lo,hi in review.get("torso_uncertain_ranges",[]))
    arm="UNCERTAIN" if comments else "VISIBLE"
    torso="UNCERTAIN" if sm else "VISIBLE"
    if min(area[i]) and overlap[i]/min(area[i])>=.10:
        arm="UNCERTAIN";torso="UNCERTAIN";comments+=["inter_identity_overlap"]
    if not area[i,1]:arm="UNCERTAIN";comments+=["nonempty_physical_arm_not_proven_by_model_failure"]
    if not area[i,0]:torso="UNCERTAIN";comments+=["torso_mask_empty"]
    rows.append(dict(M=i,S=2*i,torso=torso,left_arm=arm,torso_pixels=area[i,0],left_arm_pixels=area[i,1],overlap_pixels=overlap[i],reason=";".join(comments) or "visible_identity_on_contact_sheet; not dense human GT"))
with (P/"audit/segmentation_review.csv").open("w",newline="") as f:
    d=csv.DictWriter(f,list(rows[0]));d.writeheader();d.writerows(rows)
gate=json.loads((P/"audit/identity_gate.json").read_text())
gate.update(masks=tag,remaining_ambiguity=spec,verified_query_pixels_from_same_M0=True,frame0_query_counts=np.bincount(ids).tolist(),selection=review["selection"],side_convention="doll anatomical left, appears image-right when viewed from front",quality_pass=False)
(P/"audit/identity_gate.json").write_text(json.dumps(gate,indent=2))
print(tag,"M0 exact",len(q),"uncertain torso/arm",[sum(r[k]=="UNCERTAIN" for r in rows) for k in ["torso","left_arm"]])
