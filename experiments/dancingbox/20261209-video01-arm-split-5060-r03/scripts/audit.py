import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw
P=Path(__file__).resolve().parents[1]
H=P.parent/"20261209-video01-arm-split-5060-r02"
S=P.parent/"20261209-video01-arm-split-5090-r01"/"intermediate/pi3_shared"
REF=json.loads((H/"config/reference_polygons.json").read_text())
keyframes=[38,39,40,41,42,44,45,46,47,48,49,50,53,58,62,67]
base=H/"outputs/B_v03b/full/threshold_masks.npz"
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()
def write_csv(name,rows):
    with (P/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def dump(name,data): (P/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,default=lambda o:o.item())+"\n",encoding="utf8")
def cc(mask):
    lab,n=ndimage.label(mask,structure=np.ones((3,3),int))
    if not n:return mask,0
    counts=np.bincount(lab.ravel());counts[0]=0
    return lab==counts.argmax(),n
def xy(mask):
    yy,xx=np.where(mask)
    return np.array([xx.mean(),yy.mean()]) if xx.size else None
ref={}
def region(m,k,poly):
    a=Image.new("1",(504,504));ImageDraw.Draw(a).polygon([tuple(v) for v in poly],fill=1)
    ref[m,k]=np.asarray(a)
for row in csv.DictReader((H/"config/identity_probes.csv").open()):
    if not row["mocap"]: continue
    m=int(row["mocap"]);x,y=int(row["x"]),int(row["y"]); k=row["role"]
    # 3x3 interior sample, not a full object outline.
    region(m,k,[(x-1,y-1),(x+1,y-1),(x+1,y+1),(x-1,y+1)])
for m,spec in REF.items():
    if "palm_core" in spec: region(int(m),"palm",spec["palm_core"])
for m,ps in {46:{"forearm":(371,115),"palm":(458,75),"hand":(395,126)},41:{"forearm":(393,130)},45:{"forearm":(387,111)}}.items():
    for k,(x,y) in ps.items():region(m,k,[(x-1,y-1),(x+1,y-1),(x+1,y+1),(x-1,y+1)])
def ratio(mask,region):return float((mask&region).sum()/region.sum())
def variants():
    paths={"Baseline":base}
    for tag in ["A1","A2","B1","B2"]:
        path=P/f"outputs/masks/{tag}/full/threshold_masks.npz"
        if path.exists():paths[tag]=path
    with np.load(base) as z: hist=z["masks"][:40]
    for tag,path in paths.items():
        with np.load(path) as z:
            raw,ids=z["masks"],list(z["ids"]); assert np.array_equal(raw[:40,:4],hist) and list(z["mocap"])==list(range(68))
        yield tag,path,{obj:raw[:,i] for i,obj in enumerate(ids) if obj>=2}
def metrics(ms,tag):
    out=[];check=[]
    for kind in ["threshold","LCC"]:
        largest={obj:np.stack([cc(a)[0] for a in frames]) for obj,frames in ms.items()}
        masks=ms if kind=="threshold" else largest
        prev={}
        for m in range(68):
            a,b=masks[2][m],masks[3][m];overlap=int((a&b).sum());min_area=min(a.sum(),b.sum())
            for obj,frames in masks.items():
                ma=frames[m]; center=xy(ma);area=int(ma.sum())
                before,prev_area=prev.get(obj,(None,None))
                out.append(dict(version=tag,kind=kind,M=m,S=2*m,obj=obj,area=area,components=cc(ma)[1],center_x=None if center is None else center[0],center_y=None if center is None else center[1],center_step_px=None if before is None or center is None else float(np.linalg.norm(center-before)),area_change_fraction=None if not prev_area else (area-prev_area)/prev_area,upper_forearm_intersection_px=overlap,major_overlap=bool(min_area and overlap/min_area>=.25),overlap_23_with_4_px=None if 4 not in masks else int(((a|b)&masks[4][m]).sum())))
                prev[obj]=center,area
                for k in ["upper","forearm","palm","hand"]:
                    if (m,k) in ref:
                        ar=ref[m,k]
                        check.append(dict(version=tag,kind=kind,M=m,S=2*m,obj=obj,region=k,annotated_px=int(ar.sum()),covered_px=int((ma&ar).sum()),coverage=ratio(ma,ar),fraction_of_mask=None if not area else float((ma&ar).sum()/area),evaluability="NA_historical" if obj==4 and m<40 else "annotated_probe"))
    return out,check,largest
def overlay(ms,tag):
    for m in keyframes:
        im=Image.open(S/f"images_processed/{m:05d}.jpg").convert("RGB")
        x=np.asarray(im).astype(float).copy()
        for obj,c in [(2,[50,240,50]),(3,[250,60,60]),(4,[90,150,255])]:
            if obj not in ms:continue
            a=ms[obj][m];x[a]=.52*x[a]+.48*np.asarray(c)
        im=Image.fromarray(x.astype("uint8"));draw=ImageDraw.Draw(im)
        for k,c in [("upper","lime"),("forearm","white"),("hand","yellow"),("palm","cyan")]:
            a=ref.get((m,k))
            if a is not None: 
                py,px=np.where(a & ~ndimage.binary_erosion(a))
                draw.point(list(zip(px.tolist(),py.tolist())),fill=c)
        for obj,frames in ms.items():
            center=xy(frames[m])
            if center is None:continue
            cx,cy=center;draw.ellipse((cx-3,cy-3,cx+3,cy+3),outline="white",width=1)
        draw.rectangle((0,0,235,16),fill="black");draw.text((4,2),f"{tag} M{m} S{2*m} RGB threshold",fill="white")
        folder=P/"overlays"/("baseline" if tag=="Baseline" else f"comparisons/{tag}");folder.mkdir(parents=True,exist_ok=True)
        im.save(folder/f"M{m:02d}.png")
def geo(tag,ms):
    output=[];cloud={}
    for m in range(68):
        p=np.load(S/f"point_maps/{m:05d}.npy",allow_pickle=True).item()
        xyz,conf=(p[k][0,0] for k in ("world_points","world_points_conf")); assert xyz.shape==(504,504,3) and conf.shape==(504,504)
        for obj in (2,3):
            mask=ms[obj][m].copy()
            exclude=ref.get((m,"palm"),np.zeros((504,504),bool))|ref.get((m,"hand"),np.zeros((504,504),bool))
            # Known contaminated pixels are excluded; unannotated pixels are not certified clean.
            removed=int((mask&exclude).sum());mask &= ~exclude
            iy,ix=np.where(mask & np.isfinite(xyz).all(axis=-1))
            pts=xyz[iy,ix]; confv=conf[iy,ix]; c=confv[np.isfinite(confv)]
            info=dict(version=tag,M=m,S=2*m,obj=obj,finite_xyz_n=len(pts),finite_conf_n=len(c),positive_conf_n=int((c>0).sum()),known_contaminated_px_removed=removed,registration="NOT_EVALUATED_NO_VALIDATED_CORRESPONDENCE")
            if len(c):info.update(zip(["conf_min","conf_p05","conf_median","conf_p95","conf_max"],map(float,np.percentile(c,[0,5,50,95,100]))))
            if len(pts)>=3:
                loc=pts.mean(axis=0,dtype=np.float64);cen=pts-loc
                _,_,basis=np.linalg.svd(cen,full_matrices=False); ax=cen@basis.T
                sp=np.percentile(ax,95,axis=0)-np.percentile(ax,5,axis=0)
                dist=np.linalg.norm(cen,axis=1);med=np.median(dist);mad=np.median(np.abs(dist-med))
                info.update(centroid_xyz=loc.tolist(),pca_axes=basis.tolist(),p05_p95_span=sp.tolist(),radial_mad_outlier_fraction=float((dist>med+4.5*1.4826*mad).mean()) if mad>0 else None)
            output.append(info)
            cloud[f"M{m:02d}_ID{obj}_xyz"]=pts;cloud[f"M{m:02d}_ID{obj}_logit"]=confv
            cloud[f"M{m:02d}_ID{obj}_xy"]=np.column_stack((ix,iy)).astype("uint16")
    np.savez_compressed(P/f"outputs/pointclouds/{tag}.npz",**cloud)
    return output
rows=[];checks=[];summ={};groups={}
for tag,path,ms in variants():
    rs,ks,lcc=metrics(ms,tag);rows+=rs;checks+=ks;groups[tag]=lcc
    d={"threshold_npz_sha256":sha(path)}
    for kind in ("threshold","LCC"):
        fr=[r for r in rs if r["kind"]==kind and r["obj"]==3 and r["M"]>=40]
        v={str(r["M"]):r for r in fr if r["M"] in [40,46,47,53,67]}
        sel=[k for k in ks if k["kind"]==kind and k["obj"]==3 and k["M"]>=40]
        probes={str(m):{k["region"]:k["coverage"] for k in sel if k["M"]==m} for m in keyframes if m>=40}
        hold=[probes[str(m)] for m in (53,67)]
        d[kind]={"major_overlap":sum(r["major_overlap"] for r in fr),"peak_intersection":max(r["upper_forearm_intersection_px"] for r in fr),"selected_frame_stats":v,"keyframe_probe_fractions":probes,"holdout_palm_mean":sum(p["palm"] for p in hold)/2,"holdout_forearm_mean":sum(p["forearm"] for p in hold)/2}
    summ[tag]=d
    overlay(ms,tag)
write_csv("audit/frame_metrics.csv",rows)
write_csv("audit/keyframe_checks.csv",checks)
dump("audit/summary.json",summ)
write_csv("config/reference_regions.csv",[dict(M=m,S=2*m,region=k,kind="conservative_polygon" if k=="palm" and m in (53,67) else "3x3_core_probe",coordinates=np.column_stack(np.where(a)[::-1]).tolist()) for (m,k),a in ref.items()])
vis=list(csv.DictReader((H/"audit/visibility_annotations.csv").open(encoding="utf-8-sig")))
for row in vis:
    row["r03_review"]="Reused r02 visibility; keyframes checked on raw; no segmentation fill"
write_csv("audit/visibility_annotations.csv",vis)
if len(sys.argv)>1:
    chosen=sys.argv[1]
    rr=geo("Baseline",groups["Baseline"])+geo(chosen,groups[chosen]);write_csv("audit/geometry.csv",rr)
    dump("outputs/geometry/registration_status.json",{"estimated":False,"reason":"World coordinate arrays exist, but there are no validated same-surface correspondences across the changing occlusion. Shape-only nearest-neighbor ICP on partial smooth rods is underconstrained; no inlier rate or residual reported as evidence of stiffness.","confidence":"raw stored values; no confidence gate","outlier_proxy":"radial 4.5 robust sigma (MAD); not estimated physical contamination"})
for tag,d in summ.items():
    k=d["threshold"]; print(tag,k["major_overlap"],k["peak_intersection"],k["holdout_palm_mean"],k["holdout_forearm_mean"],{m:(x["area"],x["center_step_px"]) for m,x in k["selected_frame_stats"].items()},flush=True)


