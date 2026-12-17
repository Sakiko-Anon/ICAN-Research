from sample_52 import *
from Animation import positions_global
from unimate.utils.motion_utils import recover_unimate_joint_pos_from_ric,recover_unimate_anim_from_rot,recover_unimate_root_quat_and_pos
from scipy.spatial.transform import Rotation
def rms(x):return float(np.sqrt(np.mean(np.sum(x*x,axis=-1))))
def peak(x):return float(np.linalg.norm(x,axis=-1).max())
def axis(q):return Rotation.from_quat(q[:,[1,2,3,0]])
f,mu,sd,r,v,k=inputs()
names=r["joint_names"];p=np.asarray(r["parents"]);j=names.index("mixamorig:LeftHand")
L=np.linalg.norm(r["tpos_offsets"][1:],axis=-1)/k
z=np.load(P/"native_delivery_reviewed/xbot_motion_features.npz"); ix=[z["joint_names"].tolist().index(x) for x in names]
ref=z["canonical_global_positions"][:,ix]
proxy=np.load(D/"comparison_proxy.npz")["wrist_proxy"]/k
W=D.parents[3]
stats={}
for name in ("dense_42","dense_43","sparse_42","sparse_43"):
    A=D/name
    if not (A/"status.json").exists():continue
    meta=json.loads((A/"status.json").read_text());parts=[np.load(A/f"window_{w['start']:03d}.npz")["features"] for w in meta["windows"]]
    F=np.concatenate([parts[0]]+[a[15:] for a in parts[1:]])
    F=np.concatenate([F,F[-1:]],axis=0)
    ric=recover_unimate_joint_pos_from_ric(F)/k
    anim=recover_unimate_anim_from_rot(F,p,r["tpos_offsets"])
    fk=positions_global(anim)/k
    assert np.array_equal(fk.shape,ref.shape)
    dq=axis(anim.rotations.qs[:,0])*axis(np.asarray(recover_unimate_root_quat_and_pos(F[:,0])[0].qs))
    vec=dq.apply(np.tile([0.,0.,1.],(len(F),1)))
    yaw_deg=np.rad2deg(np.arctan2(vec[:,0],vec[:,2]))
    masked=np.array([i for i in range(370) if any(i in m["anchors"] for m in meta["windows"])])
    dr=fk[:,0]-ref[:,0]
    r1=ric[:,j]-proxy; r2=fk[:,j]-proxy
    st=dict(ric_abs_rms_proxy=rms(r1[v]),fk_abs_rms_proxy=rms(r2[v]),ric_root_rel_rms_proxy=rms((r1-dr)[v]),fk_root_rel_rms_proxy=rms((r2-dr)[v]),ric_fk_wrist_rms=rms((ric[:,j]-fk[:,j])[v]),source_valid_count=int(v.sum()),masked_frame_count=int(masked.size),max_exact_condition_error=max(m["kept_error"] for m in meta["windows"]),valid_root_horizontal_rms=rms(dr[v][:,[0,2]]),root_height_abs_max=float(np.max(abs(dr[:,1]))),pelvis_vs_facing_delta_rotation_deg_p95=float(np.percentile(np.rad2deg(dq.magnitude()),95)),pelvis_vs_facing_delta_yaw_max=float(np.max(abs(yaw_deg))),fk_bone_length_max=float(np.max(abs(np.linalg.norm(fk[:,1:]-fk[:,p[1:]],axis=-1)-L))),fk_start_end_wrist_proxy=np.linalg.norm(r2[[0,-1]],axis=-1).tolist(),ric_start_end_wrist_proxy=np.linalg.norm(r1[[0,-1]],axis=-1).tolist(),source_start_end_valid=v[[0,-1]].tolist())
    st["masked_ric_root_rel_rms_proxy"]=rms((r1-dr)[masked])
    st["masked_fk_root_rel_rms_proxy"]=rms((r2-dr)[masked])
    st["modeled_root_height_abs_max"]=float(np.max(abs(dr[:-1,1])))
    st["terminal_pose_provenance"]="held final rotation and height; integrate last root XZ velocity; no terminal feature anchor"
    if (A/"readback_glb.npz").exists():
        q=np.load(A/"readback_glb.npz")["global_positions"]
        st["readback_bone_length_max"]=float(np.max(abs(np.linalg.norm(q[:,1:]-q[:,p[1:]],axis=-1)-L)))
    stats[name]=st
(D/"ric_fk_diagnostics.json").write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))

