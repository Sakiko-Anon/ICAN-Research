import csv,json,sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
P=Path(__file__).resolve().parents[1]
F=P.parent/"20261210-video01-mocap-full-r01"
S=F/"inputs/working_pi3"
LABELS=["torso","left_upper_arm","left_forearm"]
OFFS=np.array([[a,b,c] for a in [-.5,.5] for b in [-.5,.5] for c in [-.5,.5]])
def digest(a): return np.linalg.norm(a,axis=-1)
def intervals(x):
    r=[]
    for i in x:
        if r and i==r[-1][1]+1:r[-1][1]=int(i)
        else:r.append([int(i),int(i)])
    return r
def dump(p,*rows):
    with p.open("w",newline="") as f:
        wr=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)));wr.writeheader();wr.writerows(rows)
def cc(m):
    lab,n=ndimage.label(m,structure=np.ones((3,3),int))
    if not n:return 0,n
    return int(np.bincount(lab[m]).max()),n
def fit(cloud,prev):
    cn=np.median(cloud,axis=0); dist=digest(cloud-cn);md=np.median(dist);sig=1.4826*np.median(np.abs(dist-md))
    cloud=cloud[dist<=md+4.5*max(sig,1e-6)]
    if len(cloud)<30:return None
    e,b=np.linalg.eigh(np.cov(cloud.T));e=e[::-1];b=b[:,::-1]
    if np.linalg.det(b)<0:b[:,2]*=-1
    if prev is not None:
        b=max((b*np.array(sign) for sign in [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]),key=lambda v:np.trace(prev.T@v))
    dv=(cloud-cn)@b;lo,hi=np.percentile(dv,[2,98],axis=0)
    c=cn+(lo+hi)*.5@b.T;d=hi-lo
    return c,d,b,len(cloud),e
def register(x,y,extent):
    if len(x)<8:return None
    x=x.astype(float);y=y.astype(float)
    train=np.arange(len(x))%4!=0
    xc=x[train].mean(0);yc=y[train].mean(0)
    a=x[train]-xc;b=y[train]-yc
    if np.linalg.svd(a,compute_uv=False)[1]<.025*extent:return None
    u,_,vt=np.linalg.svd(a.T@b);q=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    err=digest((x[~train]-xc)@q+yc-y[~train])
    return len(err),float(np.median(err)),float(np.sqrt(np.mean(err**2))),float((err<=.10*extent).mean())
def main(tag):
    cfg=json.loads((P/"config/track_review.json").read_text());assert cfg["mask_variant"]==tag
    with np.load(P/f"masks/{tag}.npz") as z: masks=z["masks"][:,1:4].copy()
    with np.load(F/"masks/corrected.npz") as z: masks[:,0]=z["masks"][:,0]
    with np.load(P/"tracks/cotracker_online.npz") as z: tr,visible,parts,anchors=(z[k] for k in ("tracks_xy","model_visible","obj","anchor"))
    qs=[np.flatnonzero(parts==i) for i in range(3)]
    align=json.loads((F/"inputs/provenance/legacy_ground_alignment.json").read_text());assert align["verified_same_historical_bbox_basis"]
    q=np.array(align["world_to_yup"])
    models=np.full((186,3,8,3),np.nan);result=models.copy()
    ps=np.full(tr.shape[:2]+(3,),np.nan,dtype=np.float32);conf_out=np.full(tr.shape[:2],np.nan,np.float32)
    eligible=np.zeros_like(visible); support=np.zeros_like(visible)
    prev_axis=[None]*3; prev_candidate=[None]*3; ref=[None]*3; centers=np.full((186,3,3),np.nan)
    first_step=np.full((186,3),np.nan)
    rows=[]; regs=[]
    for i in range(186):
        p=np.load(S/f"point_maps/{i:05d}.npy",allow_pickle=True).item();x,c=p["world_points"][0,0],p["world_points_conf"][0,0]
        xyzok=np.isfinite(x).all(-1)
        xx,yy=np.clip(np.nan_to_num(np.round(tr[i]),nan=0),0,503).astype(int).T
        inb=(np.isfinite(tr[i]).all(axis=-1)&np.all((tr[i]>=0)&(tr[i]<=503),axis=-1))
        g=masks[i]
        overlap=int((g[1]&g[2]).sum())
        rate=overlap/max(1,min(int(g[1].sum()),int(g[2].sum())))
        union=g.sum(0)
        for j,ii in enumerate(qs):
            m=g[j]; lcc,nc=cc(m);cloud_ok=m & (union==1) & xyzok
            pass_mask=visible[i,ii]&inb[ii]&xyzok[yy[ii],xx[ii]]&cloud_ok[yy[ii],xx[ii]]
            take=ii[pass_mask];eligible[i,take]=True
            ps[i,take]=x[yy[take],xx[take]]@q.T;conf_out[i,take]=c[yy[take],xx[take]]
            possible=np.unique(anchors[take]);cohort=None
            for k in reversed(possible):
                select=take[anchors[take]==k]
                if len(select)>=6:
                    cohort=int(k);support[i,select]=True;break
            tp=int(support[i,ii].sum())
            status="OBSERVATION_SUPPORTED"; why=[]
            for lo,hi,reason,state in cfg["reviews"].get(LABELS[j],[]):
                if lo<=i<=hi:
                    status=state;why.append(reason)
            if j and rate>=.25:
                if status=="OBSERVATION_SUPPORTED":status="UNCERTAIN"
                why.append("r03_major_raw_overlap")
            if not m.any():
                if status=="OBSERVATION_SUPPORTED":status="UNCERTAIN"
                why.append("empty_mask_not_proof_of_occlusion")
            if tp<6:
                if status=="OBSERVATION_SUPPORTED":status="UNCERTAIN"
                why.append("under_6_accepted_correspondences_in_one_query_cohort")
            yp=x[cloud_ok]@q.T
            b=fit(yp,prev_axis[j]) if len(yp)>=40 else None
            row={"M":i,"S":2*i,"object":LABELS[j],"seg_px":int(m.sum()),"largest_cc_px":lcc,"components":nc,
                 "arm_intersection":overlap,"arm_overlap_smaller_fraction":rate,"finite_exclusive_xyz_n":len(yp),"model_visible":int(visible[i,ii].sum()),"accepted":len(take),"support_cohort":cohort,"support_tracks":tp}
            val=c[cloud_ok];val=val[np.isfinite(val)]
            if len(val):row.update(raw_confidence_p10=float(np.percentile(val,10)),raw_confidence_median=float(np.median(val)),raw_confidence_p90=float(np.percentile(val,90)))
            if b is None:
                if status=="OBSERVATION_SUPPORTED":status="UNCERTAIN"
                why.append("insufficient_3d_support")
            else:
                cen,ext,axis,n,e=b
                if i==0:ref[j]=float(ext[0])
                u=ref[j] or float(ext[0])
                prev=prev_candidate[j]
                step=None if prev is None else float(digest(cen-prev[0]))
                ang=None if prev is None else float(np.degrees(Rotation.from_matrix(prev[1].T@axis).magnitude()))
                if step is not None and step>.50*u:
                    if status=="OBSERVATION_SUPPORTED":status="UNCERTAIN"
                    why.append("unexplained_candidate_center_step_gt_half_initial_major_axis")
                if ext[0]<.38*u or ext[0]>1.70*u:
                    if status=="OBSERVATION_SUPPORTED":status="UNCERTAIN"
                    why.append("extents_inconsistent_with_initial_visible_support")
                points=ps[i,support[i] & (parts==j)]
                frac=float((np.abs((points-cen)@axis)>ext*.68).any(1).mean()) if len(points) else None
                if frac is not None and frac>.35:
                    if status=="OBSERVATION_SUPPORTED":status="UNCERTAIN"
                    why.append("in_mask_tracks_disagree_with_cloud")
                if i and cohort is not None:
                    match=np.flatnonzero(support[i] & eligible[i-1] & (parts==j))
                    rr=register(ps[i-1,match],ps[i,match],u)
                    regs.append(dict(M=i,S=2*i,object=LABELS[j],anchor_M=cohort,common=len(match),heldout_count=None if rr is None else rr[0],median_residual=None if rr is None else rr[1],rms_residual=None if rr is None else rr[2],heldout_inlier_fraction=None if rr is None else rr[3]))
                    if rr is not None and rr[1]>.19*u:
                        if status=="OBSERVATION_SUPPORTED":status="UNCERTAIN"
                        why.append("high_heldout_rigid_residual")
                prev_axis[j]=axis;prev_candidate[j]=(cen,axis);centers[i,j]=cen
                models[i,j]=cen+(OFFS*ext)@axis.T
                if step is not None:first_step[i,j]=step
                row.update(center_x=cen[0],center_y=cen[1],center_z=cen[2],size_major=ext[0],size_mid=ext[1],size_minor=ext[2],pca_axis=axis[:,0].tolist(),rotation=axis.ravel().tolist(),center_step=step,rotation_step_deg=ang,fit_cloud_n=n,track_outside_bbox_fraction=frac,roll_identified=False)
                if status=="OBSERVATION_SUPPORTED":result[i,j]=models[i,j]
            row.update(status=status,reason=";".join(why) if why else "mask_and_tracks_support_fit_not_true_pose")
            rows.append(row)
    # No interpolation, no copying or combining two segments for missing output.
    valid=np.isfinite(result).all(axis=(2,3))
    best=np.isfinite(models).all(axis=(2,3));assert len(rows)==558
    np.save(P/"bbox/bboxs_candidate.npy",models);np.save(P/"bbox/bboxs_observation_supported.npy",result)
    np.savez_compressed(P/"tracks/xyz_provenance.npz",xyz=ps,pc_confidence=conf_out,eligible=eligible,support_cohort_mask=support)
    dump(P/"audit/frame_metrics.csv",*rows)
    if regs:dump(P/"audit/registration.csv",*regs)
    s={"mask_variant":tag,"torso_mask_source":"previous full whole-arm experiment corrected ID1 reference; r03 B1 auxiliary ID1 not accepted as torso","shape":list(result.shape),"frame_rate":15,"mapping":"S=2M","objects":LABELS,"possible_candidate_frames":best.sum(0).tolist(),"observation_supported":valid.sum(0).tolist(),"both_arm_links_supported":int((valid[:,1]&valid[:,2]).sum()),"both_arm_links_supported_M":intervals(np.flatnonzero(valid[:,1]&valid[:,2])),"invalid_intervals":{nm:intervals(np.flatnonzero(~valid[:,j])) for j,nm in enumerate(LABELS)},"quality_status_counts":{name:{flag:sum(r["object"]==name and r["status"]==flag for r in rows) for flag in ["OBSERVATION_SUPPORTED","UNCERTAIN","OCCLUDED"]} for name in LABELS},"raw_major_overlap_frames":sum(r["object"]=="left_forearm" and r["arm_overlap_smaller_fraction"]>=.25 for r in rows),"raw_peak_overlap_px":max(r["arm_intersection"] for r in rows),"candidate_center_step_max":[float(np.nanmax(first_step[:,j])) for j in range(3)],"accepted_tracking_point_counts":[[int(eligible[:,ii].sum(1).min()),int(eligible[:,ii].sum(1).max())] for ii in qs],"registration_pairs":sum(r["heldout_count"] is not None for r in regs),"quality":"PARTIAL if missing segments; no independent metric truth, no downstream generation"}
    (P/"audit/summary.json").write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
if __name__=="__main__":main(sys.argv[1])

