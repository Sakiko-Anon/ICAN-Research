from pathlib import Path
import numpy as np, csv, json, argparse, hashlib
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
OLD=ROOT/"experiments/Box2Unimate_A/20261204-video01-5060-r01"
VID=ROOT/"dancingbox/results_5090/camera_tests/video_01/mocap"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(v):return v/max(np.linalg.norm(v),1e-12)
def align(a,b):
    a,b=unit(a),unit(b)
    q=np.r_[np.cross(a,b),1+np.dot(a,b)]
    if np.linalg.norm(q)<1e-10:
        axis=unit(np.cross(a,np.eye(3)[np.argmin(abs(a))]))
        return Rotation.from_rotvec(np.pi*axis).as_matrix()
    return Rotation.from_quat(q).as_matrix()
def interpolate(x):
    y=np.empty((371,)+x.shape[1:],float); y[::2]=x; y[1::2]=(x[:-1]+x[1:])/2; return y
def ik(s,target,L1,L2,pole):
    delta=target-s; n=np.linalg.norm(delta); direction=unit(delta) if n>1e-10 else np.array([1.,0,0])
    reach=np.clip(n,abs(L1-L2)+1e-6,L1+L2-1e-6)
    axis=pole-direction*np.dot(pole,direction)
    if np.linalg.norm(axis)<1e-8:axis=np.cross(direction,np.eye(3)[np.argmin(abs(direction))])
    k=(L1**2-L2**2+reach**2)/(2*reach)
    return s+k*direction+np.sqrt(max(0,L1**2-k**2))*unit(axis),s+reach*direction,int(abs(reach-n)>1e-8)
def main():
    p=argparse.ArgumentParser();p.add_argument("--fixture",action="store_true");p.add_argument("--out",required=True,type=Path);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    d=HERE.parents[1]/"bbox"; rp=d/"bboxs.npy";cp=d/"bboxs_clean.npy";vp=d/"bbox_validity.csv"
    if a.fixture:rp=cp=VID/"bboxs.npy"
    raw,clean=map(np.load,(rp,cp));assert raw.shape==clean.shape==(186,2,8,3) and np.isfinite(clean).all()
    mapping=list(csv.DictReader((VID/"mocap_frame_mapping.csv").open(encoding="utf-8-sig")))
    assert len(mapping)==186
    for m,r in enumerate(mapping):
        assert int(r["mocap_frame"])==m and int(r["processed_frame"])==int(r["original_frame"])==2*m and abs(float(r["timestamp_seconds"])-m/15)<1e-6
    if a.fixture: status={(m,j):("HISTORICAL_FIXTURE_UNVERIFIED","historical_input_only") for m in range(186) for j in range(2)}
    else:
        rows=list(csv.DictReader(vp.open(encoding="utf-8-sig")))
        status={(int(r["M"]),int(r["obj"])):(r["status"],r["clean_source"]) for r in rows}
        assert len(rows)==len(status)==372
        for m in range(186):
            for j in range(2):
                assert np.isfinite(raw[m,j]).all()==(status[m,j][0]=="OBSERVED")
    rig=json.loads((HERE/"xbot_rest52.json").read_text())
    names=rig["names"];parents=np.array(rig["parents"]);rest=np.array(rig["rest"],float)
    assert len(names)==52 and parents[0]==-1 and all(0<=k<i for i,k in enumerate(parents) if i)
    s,e,w=[next(i for i,name in enumerate(names) if name.split(":")[-1]==n) for n in ("LeftArm","LeftForeArm","LeftHand")]
    L1=np.linalg.norm(rest[e]-rest[s]);L2=np.linalg.norm(rest[w]-rest[e]);assert min(L1,L2)>0
    # The historical calibrated Pi3 basis is reused only for the same archived coordinate system.
    basis=np.load(OLD/"intermediate/m1/T_world_to_target.npz")["R"]
    assert np.allclose(basis@basis.T,np.eye(3),atol=1e-6) and np.linalg.det(basis)>0
    cr=interpolate(raw);cl=interpolate(clean)
    centers=cl.mean(axis=-2)
    relative=(centers[:,1]-centers[:,0])@basis.T
    valid=np.where(np.isfinite(raw).all(axis=(1,2,3)))[0]; assert valid.size
    k=2*int(valid[0])
    corners=clean[k//2,1];diameter=np.linalg.norm(corners[:,None]-corners[None,:],axis=-1).max()
    scale=(L1+L2)/diameter
    # Continuously follow center only; do not extrapolate an unobservable distal point from a symmetric box.
    target=rest[s]+0.95*(rest[w]-rest[s])+scale*(relative-relative[k])
    root_delta=scale*(centers[:,0]-centers[k,0])@basis.T
    offsets=rest.copy();offsets[1:]-=rest[parents[1:]]
    T=12 if a.smoke else 371
    pos=np.repeat(rest[None],T,axis=0); local=np.zeros((T,52,4));local[:,:,0]=1
    err=[];clips=[];pole=np.array([0.,0.,-1.]);provenance=[]
    for t in range(T):
        gl=np.broadcast_to(np.eye(3),(52,3,3)).copy()
        ell,wri,clip=ik(rest[s],target[t],L1,L2,pole)
        gl[s]=align(rest[e]-rest[s],ell-rest[s]);gl[e]=align(rest[w]-rest[e],wri-ell)
        pos[t,e]=ell;pos[t,w]=wri
        for j in range(w,52):
            if j!=w:pos[t,j]=pos[t,parents[j]]+gl[parents[j]]@offsets[j];gl[j]=gl[parents[j]]
            else:gl[j]=gl[e]
        for j in (s,e):
            q=Rotation.from_matrix(gl[parents[j]].T@gl[j]).as_quat()
            local[t,j]=q[[3,0,1,2]]
        err.append(float(np.linalg.norm(wri-target[t])));clips.append(clip)
    pos += root_delta[:T,None,:]
    target += root_delta
    for t in range(371):
        left,right=t//2,(t+1)//2
        for j in (0,1):
            sx,cx=status[left,j];sy,cy=status[right,j]
            provenance.append(dict(frame=t,source=t,timestamp_s=t/30,object=j,left_M=left,right_M=right,left_status=sx,right_status=sy,left_clean_source=cx,right_clean_source=cy,raw_valid=bool(np.isfinite(cr[t,j]).all()),timeline_source="ORIGINAL_SAMPLE" if left==right else "INTERPOLATED_15_TO_30",wrist="ESTIMATED_BBOX_CENTER_PROXY",elbow="INFERRED_TWO_BONE_IK"))
    # Round-trip consumer check: reconstruct 52-joint FK from emitted local quaternions.
    from scipy.spatial.transform import Rotation as Rot
    fk=np.empty_like(pos);gr=np.empty((T,52,3,3))
    for j,parent in enumerate(parents):
        r=Rot.from_quat(local[:,j,[1,2,3,0]]).as_matrix()
        gr[:,j]=r if parent<0 else gr[:,parent]@r
        fk[:,j]=pos[:,0] if parent<0 else fk[:,parent]+np.einsum("tij,j->ti",gr[:,parent],offsets[j])
    delta=float(np.max(abs(fk-pos)));assert delta<1e-7,delta
    assert np.max(abs(np.linalg.norm(pos[:,1:]-pos[:,parents[1:]],axis=-1)-np.linalg.norm(offsets[1:],axis=-1)))<1e-7
    a.out.mkdir(parents=True,exist_ok=False)
    np.save(a.out/"bbox_raw_15fps.npy",raw);np.save(a.out/"bbox_clean_15fps.npy",clean);np.save(a.out/"bbox_raw_30fps.npy",cr);np.save(a.out/"bbox_clean_30fps.npy",cl)
    np.savez_compressed(a.out/"xbot_ik_condition.npz",joint_names=names,parents=parents,tpos_first_frame=rest,tpos_offsets=offsets,tpos_local_rotations=np.broadcast_to([1.,0,0,0],(52,4)),root_translation=pos[:,0],global_positions=pos,local_rotations=local,wrist_proxy=target[:T],ik_clamped=clips,ik_wrist_error=err,source_indices=np.arange(T),fps=30)
    with (a.out/"source_mapping_30fps.csv").open("w",newline="") as f: wri=csv.DictWriter(f,fieldnames=provenance[0]);wri.writeheader();wri.writerows(provenance)
    meta=dict(fixture=a.fixture,smoke=a.smoke,raw_sha256=sha(rp),clean_sha256=sha(cp),validity_sha256=None if a.fixture else sha(vp),fbx_sha256=sha(ROOT/"provided_models/X-Bot/X Bot.fbx"),total_frames=371,condition_frames=T,effective_weighted_joints=52,fps=30,clamped=sum(clips),fk_roundtrip_max=delta,anchor_source_frame=k,scale=scale,upper_length=L1,forearm_length=L2,wrist_model="95% rest reach anchor plus arm center displacement relative to torso; unobserved joint proxy",elbow_model="two-bone analytic IK with fixed rest lengths; no true elbow observations",non_operated_joints="rest rotations; root follows torso translation",compatibility="pre-feature IK condition; historical M3 hardcodes 22-joint reference, does not accept this asset unmodified")
    (a.out/"verification.json").write_text(json.dumps(meta,indent=2));print(json.dumps(meta))
if __name__=="__main__":main()

