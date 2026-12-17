from sample_52 import *
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(P))
from prepare import ik,align
f,mean,std,rig,v,k=inputs()
z=np.load(P/"delivery_reviewed/xbot_ik_condition.npz")
native=np.load(P/"native_delivery_reviewed/xbot_motion_features.npz")
names=rig["joint_names"]; par=np.asarray(rig["parents"]); order=[z["joint_names"].tolist().index(x) for x in names]
starts=[0,45,90,135,180,225,270,315];a=set(range(0,370,8))
for lo in starts:
    ok=np.where(v[lo:min(370,lo+60)])[0]+lo
    if len(ok):a.update((ok[0],ok[-1]))
anchors=np.array(sorted(i for i in a if v[i]));assert len(anchors)>1
sh,el,wr=[names.index("mixamorig:"+x) for x in ("LeftArm","LeftForeArm","LeftHand")]
raw=z["wrist_proxy"]; tar=np.stack([np.interp(np.arange(371),anchors,raw[anchors,j]) for j in range(3)],axis=1)
ref=z["global_positions"][:,order].copy()
rest=z["tpos_first_frame"][order]; offset=z["tpos_offsets"][order]
q=z["local_rotations"][:,order]
# Map the frozen adapter coordinates to its official canonical feature coordinates.
A=ref[0];C=native["canonical_global_positions"][0,order];u,s,vt=np.linalg.svd((A-A.mean(0)).T@(C-C.mean(0)));rot=u@vt;assert np.linalg.det(rot)>0
trans=C.mean(0)-A.mean(0)@rot;assert np.max(abs(A@rot+trans-C))<1e-6
ls=np.linalg.norm(offset,axis=-1)
S=ref.copy();Q=q.copy()
for t in range(371):
    e,w,_=ik(S[t,sh],tar[t],ls[el],ls[wr],[0.,0.,-1.])
    m0=align(rest[el]-rest[sh],e-S[t,sh]);m1=align(rest[wr]-rest[el],w-e)
    Q[t,sh]=Rotation.from_matrix(m0).as_quat()[[3,0,1,2]]
    Q[t,el]=Rotation.from_matrix(m0.T@m1).as_quat()[[3,0,1,2]]
    S[t,el]=e;S[t,wr]=w
    ds={wr}
    for j in range(wr+1,52):
        if par[j] in ds:ds.add(j);S[t,j]=S[t,par[j]]+m1@offset[j]
for tag,A,qq in (("fixed_ik",ref,q),("linear_fixed_ik",S,Q)):
    o=D/tag;o.mkdir(exist_ok=False)
    assert np.max(abs(np.linalg.norm(A[:,1:]-A[:,par[1:]],axis=-1)-ls[1:]))<1e-7
    np.savez(o/"motion.npz",global_positions=(A@rot+trans)*k,local_rotations=qq,joint_names=names,parents=par,scale_to_frozen=1/k,fps=30,source_indices=np.arange(371),wrist_proxy=(raw@rot+trans)*k,valid_wrist=v,anchor_frames=anchors)
np.savez(D/"comparison_proxy.npz",wrist_proxy=(raw@rot+trans)*k,valid_wrist=v,anchors=anchors)
print("fixed and linear CPU PASS",len(anchors),int(v.sum()))
