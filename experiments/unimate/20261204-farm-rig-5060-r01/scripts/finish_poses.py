"""Create a separate presentation clip with a neutral stance and the inferred mid-air poses."""
import json
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from unimate.utils.motion_utils import (recover_unimate_anim_from_rot,recover_unimate_root_quat_and_pos,
    fk_global_positions,compute_cont6d_params,compute_rifke,compute_local_velocity)
from Quaternions import Quaternions
run=Path(__file__).resolve().parents[1]
c=np.load(run/'inputs/SheepChain/cond.npy',allow_pickle=True).item()['Sheep']
floor=json.loads((run/'logs/rest_floor.json').read_text())['rest_floor_blender_z']
for seed in [42,43]:
    orig=run/'outputs'/f'Sheep_jump_up_chaintrack_{seed}'/'samples/motion_edit'
    dst=run/'outputs'/f'Sheep_jump_up_finish_{seed}'/'samples'
    (dst/'motions').mkdir(parents=True)
    path=next((orig/'motions').glob('*-rep_0-0.npy'))
    m=np.load(path);n=len(m)
    a=recover_unimate_anim_from_rot(m.astype(float),c['parents'],c['tpos_offsets'])
    def smooth(x):
        x=np.clip(x,0,1)
        return x*x*(3-2*x)
    t=np.arange(n)
    weight=smooth((t-8)/12)*smooth((49-t)/12)
    q=a.rotations.qs
    rr=Rotation.from_quat(np.roll(q,-1,axis=-1).reshape(-1,4))
    rv=rr.as_rotvec().reshape(n,-1,3)*weight[:,None,None]
    quat=np.roll(Rotation.from_rotvec(rv.reshape(-1,3)).as_quat().reshape(q.shape),1,axis=-1)
    rotations=Quaternions(quat)
    facing,root=recover_unimate_root_quat_and_pos(m[:,0].astype(float))
    root[:,1]-=root[0,1]+floor
    pos=fk_global_positions(rotations,c['parents'],c['tpos_offsets'],root)
    feat=m.copy()
    feat[:,:,:3]=compute_rifke(pos,facing)
    feat[:,:,3:9]=compute_cont6d_params(pos,rotations,c['parents'],facing)[0]
    feat[:-1,:,9:]=compute_local_velocity(pos,facing)
    feat[-1,:,9:]=0
    # Keep the original sampled global trajectory features precisely in XZ/facing.
    feat[:,0,3:9]=m[:,0,3:9];feat[:,0,[9,11]]=m[:,0,[9,11]]
    np.save(dst/'motions'/path.name,feat)
    manifest=json.loads((orig/'manifest.json').read_text())
    manifest['samples']={path.name:manifest['samples'][path.name]}
    manifest['postprocess']=dict(method='neutral stance blend',parent=str(path),pose_weight=weight.tolist(),constant_y_offset=float(root[0,1]-m[0,0,1]),additional_gpu_sampling=False)
    (dst/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (dst/'captions.json').write_text(json.dumps({path.name:'A sheep jumps up.'}))
    print(seed,manifest['postprocess']['constant_y_offset'])
