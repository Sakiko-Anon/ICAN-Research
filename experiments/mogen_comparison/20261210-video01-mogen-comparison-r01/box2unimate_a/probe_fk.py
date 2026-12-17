from sample_52 import *
from unimate.utils.motion_utils import recover_unimate_joint_pos_from_ric,recover_unimate_anim_from_rot
from Animation import positions_global
f,mu,sd,r,v,k=inputs(); names=r["joint_names"]; ix=names.index("mixamorig:LeftHand")
z=np.load(P/"native_delivery_reviewed/xbot_motion_features.npz"); order=[z["joint_names"].tolist().index(x) for x in names]
ref=z["canonical_global_positions"][:370,order]*k
for key,X in (("frozen",f),("dense_slot0",np.load(D/"dense_42/window_000.npz")["features"])):
    length=len(X); ric=recover_unimate_joint_pos_from_ric(X); fk=positions_global(recover_unimate_anim_from_rot(X,r["parents"],r["tpos_offsets"]))
    a=ref[:length]; valid=v[:length]
    print(key,"ref",a[0,ix],"ric",ric[0,ix],"fk",fk[0,ix],"root fk",fk[0,0],"root ref",a[0,0])
    def rms(x):return np.sqrt(np.mean(np.sum(x[valid]**2,axis=-1)))
    print("RIC abs",rms(ric[:,ix]-a[:,ix]),"FK abs",rms(fk[:,ix]-a[:,ix]),"RIC body",rms(ric[:,ix]-ric[:,0]-a[:,ix]+a[:,0]),"FK body",rms(fk[:,ix]-fk[:,0]-a[:,ix]+a[:,0]))
