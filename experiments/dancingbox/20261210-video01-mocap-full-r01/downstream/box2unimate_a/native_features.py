import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[5]
UNI=ROOT/"unimate/UniMate_Local/UniMate"
sys.path.insert(0,str(UNI))
from Animation import Animation,positions_global
from Quaternions import Quaternions
from data_process.utils.skeleton import canonicalize_anim,get_root_facing_quat
from unimate.utils.motion_utils import compute_rots_from_tpos,compute_unimate_motion_feats
from unimate.dataset.transforms import apply_normalization
from unimate.dataset.mixture.dataset import _validate_motion
def main():
    directory=Path(sys.argv[1]);out=Path(sys.argv[2])
    z=np.load(directory/"xbot_ik_condition.npz")
    p=z["parents"]; j=len(p); assert j==52
    offsets=z["tpos_offsets"]; local=z["local_rotations"]; n=len(local)
    coord=np.broadcast_to(offsets,(n,j,3)).copy();coord[:,0]=z["root_translation"]
    anim=Animation(rotations=Quaternions(local),positions=coord,offsets=offsets,parents=p,orients=Quaternions.id(0))
    fk=positions_global(anim);delta=float(np.max(abs(fk-z["global_positions"])));assert delta<1e-6,delta
    names=z["joint_names"].tolist()
    face=[next(i for i,name in enumerate(names) if name.split(":")[-1]==part) for part in ("RightUpLeg","LeftUpLeg")]
    c,_,_,_=canonicalize_anim(anim,face,body_axis=False,root_pose_init_xz=None,ground_height=None,scale_method="diameter",scale_factor=1.0)
    pos=positions_global(c);facing=get_root_facing_quat(pos,face,body_axis=False)
    rebased=compute_rots_from_tpos(Quaternions(np.broadcast_to(z["tpos_local_rotations"],local.shape).copy()),c.rotations,p)
    feat=np.asarray(compute_unimate_motion_feats(pos,rebased,p,facing))
    assert feat.shape==(n-1,52,12) and np.isfinite(feat).all()
    valid, reason = _validate_motion(feat, parents=p, offsets=offsets, gt_global_positions=pos)
    assert valid, reason
    stats=UNI/"outputs/unimate_uniml3d_f60_v3/dataset_stats.npy"; m=np.load(stats,allow_pickle=True).item()["mixamo"]
    means=np.tile(m["mean_local"],(j,1));means[0]=m["mean_root"]
    std=np.tile(m["std_local"],(j,1));std[0]=m["std_root"]
    norm=apply_normalization(feat,means,std);assert np.isfinite(norm).all()
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"xbot_motion_features.npz",features=feat,normalized=norm,canonical_global_positions=pos,joint_names=names,parents=p,mean=means,std=std,source_indices=z["source_indices"][:-1],fps=30)
    meta=dict(feature_shape=list(feat.shape),native_fk_max_error=delta,stats_profile="mixamo",stats_sha256=hashlib.sha256(stats.read_bytes()).hexdigest(),sampling_run=False,model_graph_condition_verified=False)
    (out/"verification.json").write_text(json.dumps(meta,indent=2));print(meta)
if __name__=="__main__":main()

