import csv,json,sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation,Slerp
P=Path(__file__).resolve().parents[1];R=P.parents[2]
S=P/"inputs/working_pi3";V=R/"dancingbox/results_5090/camera_tests/video_01"
CORNERS=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda o:o.item()))
def csvsave(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for a in rows for k in a)));w.writeheader();w.writerows(rows)
def mad(z): return 1.4826*np.median(np.abs(z-np.median(z)))
def largest(a):
    lab,n=ndimage.label(a,structure=np.ones((3,3)))
    if n==0:return a,n
    counts=np.bincount(lab.ravel());counts[0]=0
    return lab==counts.argmax(),n
def fit(cloud,edge_hint,prev):
    ctr=np.median(cloud,axis=0)
    distance=np.linalg.norm(cloud-ctr,axis=-1)
    cloud=cloud[distance<=np.median(distance)+4.5*max(mad(distance),1e-6)]
    assert len(cloud)>=30
    vals,vec=np.linalg.eigh(np.cov(cloud.T))
    a=vec[:,::-1]
    if a[:,0]@edge_hint<0:a[:,0]*=-1
    if np.linalg.det(a)<0:a[:,2]*=-1
    if prev is not None:
        options=[a*np.array([1,s,s]) for s in (1,-1)]
        a=max(options,key=lambda q:float(np.trace(prev.T@q)))
    xyz=(cloud-ctr)@a
    lo,hi=np.percentile(xyz,[2,98],axis=0)
    return ctr+(.5*(lo+hi))@a.T,hi-lo,a,(vals[::-1]/max(vals[-1],1e-10)).tolist(),len(cloud)
def norm(v):return float(np.linalg.norm(v))
def main(tag,track):
    gate=json.loads((P/"audit/identity_gate.json").read_text())
    assert gate["masks"]==tag and gate["tracker_allowed"]
    overrides={int(r["M"]):r for r in csv.DictReader((P/"audit/segmentation_review.csv").open())}
    with np.load(P/f"masks/{tag}.npz") as z: m=z["masks"]
    with np.load(P/f"tracks/{track}.npz") as z: a,vis,ids,q=[z[k] for k in ("tracks","visibility","object_id","query")]
    assert m.shape==(186,2,504,504) and a.shape[0]==186
    hist=np.load(V/"mocap/bboxs.npy"); orig_centers=hist.mean(axis=2)
    pts=np.full(a.shape[:2]+(3,),np.nan,dtype=np.float32); confidence=np.full(a.shape[:2],np.nan,dtype=np.float32); accepted=np.zeros_like(vis)
    raw=np.full_like(hist,np.nan); candidate=np.full_like(hist,np.nan); clean=np.full_like(hist,np.nan)
    cs=np.full((186,2,3),np.nan); ex=cs.copy(); rot=np.full((186,2,3,3),np.nan)
    rows=[]; trackrows=[]; prev=[None,None]; prev_step=[None,None]; cbase=[None,None]; exbase=[None,None]
    aligns=json.loads((P/'inputs/provenance/legacy_ground_alignment.json').read_text())
    assert aligns['verified_same_historical_bbox_basis']
    Q=np.array(aligns['world_to_yup'])
    for i in range(186):
        p=np.load(S/f"point_maps/{i:05d}.npy",allow_pickle=True).item()
        xyz, conf=p["world_points"][0,0],p["world_points_conf"][0,0]
        xy=a[i]
        pix=np.clip(np.rint(np.nan_to_num(xy,nan=-1)),0,503).astype(int); xx,yy=pix.T
        bounds=np.isfinite(xy).all(axis=1)&np.all((xy>=0)&(xy<=503),axis=1)
        fin=np.isfinite(xyz[yy,xx]).all(axis=1)
        torso_center=np.median(xyz[m[i,0]&np.isfinite(xyz).all(axis=-1)],axis=0)@Q.T
        for ob in (0,1):
            mask=m[i,ob]; lcc,num=largest(mask)
            idx=ids==ob
            other=m[i,1-ob]
            owned=vis[i]&bounds&fin&idx&mask[yy,xx]&~other[yy,xx]
            accepted[i,owned]=True;pts[i,owned]=xyz[yy[owned],xx[owned]]@Q.T
            confidence[i,owned]=conf[yy[owned],xx[owned]]
            both=owned & accepted[i-1] if i else np.zeros_like(owned)
            delta=np.linalg.norm(a[i,both]-a[i-1,both],axis=-1) if i and both.any() else []
            xyz_delta=np.linalg.norm(pts[i,both]-pts[i-1,both],axis=-1) if i and both.any() else []
            fiterr=None
            trow={"M":i,"S":2*i,"obj":ob,"total_queries":int(idx.sum()),"visible":int((vis[i]&idx).sum()),"visible_fraction":float((vis[i]&idx).sum()/idx.sum()),"accepted":int(owned.sum()),"joint_visible_previous":int(both.sum()),"median_step_2d_px":float(np.median(delta)) if len(delta) else None,"p95_step_2d_px":float(np.percentile(delta,95)) if len(delta) else None,"median_step_3d":float(np.median(xyz_delta)) if len(xyz_delta) else None,"query_reinitializations":0}
            if both.sum()>=8:
                st=pts[i-1,both].astype(float);en=pts[i,both].astype(float)
                # Interleaved holdout, no same-point fitting error used as a validation score.
                test=np.arange(len(st))%4==0
                ss,ee=st[~test].mean(0),en[~test].mean(0)
                u,_,vt=np.linalg.svd((st[~test]-ss).T@(en[~test]-ee))
                U=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
                fiterr=float(np.median(np.linalg.norm((st[test]-ss)@U+ee-en[test],axis=-1)))
            trow["heldout_median_3d_rigid_residual"]=fiterr
            trackrows.append(trow)
            usable=mask & ~other & np.isfinite(xyz).all(axis=-1)
            # Preserve disconnected visible fragments; depth outlier rejection is for geometry, never a mask edit.
            rawp=xyz[usable]@Q.T
            status="OBSERVED"; reason=[]
            if not mask.any():status="OCCLUDED";reason.append("empty_mask_not_a_measurement")
            if int(owned.sum())<5 and status=="OBSERVED":status="UNCERTAIN";reason.append("less_than_5_visible_inside_own_mask")
            if int(usable.sum())<40 and status=="OBSERVED":status="UNCERTAIN";reason.append("insufficient_cloud")
            visflag=overrides[i]["torso" if ob==0 else "left_arm"]
            if visflag!="VISIBLE":
                status=visflag
                reason.append(overrides[i]["reason"])
            overlap=int((mask&other).sum())
            if mask.sum() and overlap/max(1,min(mask.sum(),other.sum()))>=.10:
                if status=="OBSERVED":status="UNCERTAIN"
                reason.append("overlap")
            row={"M":i,"S":2*i,"obj":ob,"label":["torso","left_arm"][ob],"n_points":int(usable.sum()),"area":int(mask.sum()),"lcc_area":int(lcc.sum()),"components":num,"overlap_pixels":overlap,"original_center_step":None if not i else norm(orig_centers[i,ob]-orig_centers[i-1,ob])}
            if len(rawp)>=40 and np.isfinite(torso_center).all():
                hint=np.median(rawp,axis=0)-torso_center if ob else np.array([0,1,0])
                if norm(hint)<1e-5:hint=np.array([0,1,0])
                try:
                    keep,ee,rr,spectrum,numused=fit(rawp,hint,prev[ob])
                except (AssertionError,np.linalg.LinAlgError):
                    status="UNCERTAIN" if status=="OBSERVED" else status;reason.append("fit_failed")
                else:
                    cs[i,ob]=keep;ex[i,ob]=ee;rot[i,ob]=rr
                    if i==0: cbase[ob]=keep;exbase[ob]=ee
                    step=None if not i or not np.isfinite(cs[i-1,ob]).all() else norm(keep-cs[i-1,ob]); ang=None if prev_step[ob] is None or not np.isfinite(rot[i-1,ob]).all() else float(np.degrees(Rotation.from_matrix(rot[i-1,ob].T@rr).magnitude()))
                    prev_step[ob]=step;prev[ob]=rr
                    denom=max(float(exbase[ob][0]),1e-6) if exbase[ob] is not None else max(float(ee[0]),1e-6)
                    frame_track=pts[i,owned]
                    outside=None if not len(frame_track) else float((np.abs((frame_track-keep)@rr)>1.35*ee/2).any(axis=1).mean())
                    if step is not None and step>0.55*denom:
                        if status=="OBSERVED":status="UNCERTAIN"
                        reason.append("large_adjacent_3d_step")
                    if outside is not None and outside>.35:
                        if status=="OBSERVED":status="UNCERTAIN"
                        reason.append("mask_track_cloud_disagreement")
                    if ee[0]<.40*denom or ee[0]>1.65*denom:
                        if status=="OBSERVED":status="UNCERTAIN"
                        reason.append("support_extent_far_from_reference")
                    if fiterr is not None and fiterr>.25*denom:
                        if status=="OBSERVED":status="UNCERTAIN"
                        reason.append("large_track_rigid_residual_diagnostic")
                    if i in (147,167) and status=="OBSERVED":
                        status="UNCERTAIN";reason.append("prior_critical_frame_no_independent_3d_reference")
                    b=keep+(CORNERS*ee)@rr.T
                    candidate[i,ob]=b
                    if status=="OBSERVED":raw[i,ob]=b
                    row.update(center_x=keep[0],center_y=keep[1],center_z=keep[2],size_major=ee[0],size_middle=ee[1],size_minor=ee[2],rotation_rowmajor=json.dumps(rr.ravel().tolist()),candidate_center_step=step,candidate_rotation_change_deg=ang,fit_used_points=numused,spectrum=json.dumps(spectrum),outside_bbox_track_fraction=outside)
            if status=="OBSERVED" and not np.isfinite(raw[i,ob]).all():status="UNCERTAIN";reason.append("missing_geometry")
            row.update(status=status,reason=";".join(reason) or "visible_support_and_tracking",n_tracks=int(owned.sum()),clean_source="")
            rows.append(row)
    fills=[]
    for j in range(2):
        valid=np.isfinite(raw[:,j]).all(axis=(1,2)); keep=np.where(valid)[0]
        assert len(keep)>=2,(j,valid.sum())
        slerp=Slerp(keep,Rotation.from_matrix(rot[keep,j]))
        for i in range(186):
            row=rows[2*i+j]
            if valid[i]:
                clean[i,j]=raw[i,j];row["clean_source"]="OBSERVED";row["source_left_M"]=row["source_right_M"]=i
            else:
                left=int(keep[keep<i][-1]) if (keep<i).any() else int(keep[0])
                right=int(keep[keep>i][0]) if (keep>i).any() else int(keep[-1])
                if left==right: clean[i,j]=raw[left,j];method="ESTIMATED_NEAREST"
                else:
                    u=(i-left)/(right-left);rr=slerp([i]).as_matrix()[0]
                    cen=(1-u)*cs[left,j]+u*cs[right,j];size=(1-u)*ex[left,j]+u*ex[right,j]
                    clean[i,j]=cen+(CORNERS*size)@rr.T;method="INTERPOLATED"
                row.update(clean_source=method,source_left_M=left,source_right_M=right);fills.append((i,j,method))
    assert np.isfinite(clean).all() and raw.shape==(186,2,8,3)
    for name,obj in [("bboxs",raw),("bboxs_raw",raw),("bboxs_candidate_before_gating",candidate),("bboxs_clean",clean)]:
        np.save(P/f"bbox/{name}.npy",obj)
    np.savez_compressed(P/"tracks/xyz_correspondence.npz",xyz=pts,pi3_confidence_at_point=confidence,accepted=accepted)
    csvsave(P/"bbox/bbox_validity.csv",rows);csvsave(P/"audit/frame_metrics.csv",rows);csvsave(P/"audit/tracking_metrics.csv",trackrows)
    for j in (0,1):
        np.savez_compressed(P/f"masks/{['torso','left_arm'][j]}.npz",mask=m[:,j],M=np.arange(186),S=np.arange(186)*2)
    center=clean.mean(axis=2); step=np.r_[np.full((1,2),np.nan),np.linalg.norm(np.diff(center,axis=0),axis=-1)]
    summary={"shape":list(raw.shape),"objects":["torso","left_arm"],"observed":[sum(r["obj"]==j and r["status"]=="OBSERVED" for r in rows) for j in range(2)],"status_counts":[{k:sum(r["obj"]==j and r["status"]==k for r in rows) for k in ["OBSERVED","OCCLUDED","UNCERTAIN","INVALID"]} for j in range(2)],"masked_queries_per_obj":np.bincount(ids).tolist(),"clean_fills_count":len(fills),"clean_step_max_by_part":np.nanmax(step,axis=0).tolist(),"critical":[dict(rows[i*2+1],clean_center_step=float(step[i,1])) for i in [146,147,148,166,167,168]],"scale":"Pi3 units; not independently calibrated meters","quality":"PARTIAL","tracker_attempt":track,"masks":tag,"ground_alignment":aligns}
    dump(P/"audit/summary.json",summary);print(json.dumps(summary,indent=2,default=lambda o:o.item()))
if __name__=="__main__":main(sys.argv[1],sys.argv[2])

