import json
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from unimate.utils.motion_utils import recover_unimate_anim_from_rot, recover_unimate_joint_pos_from_rot
run=Path(__file__).resolve().parents[1]
old=run.parents[2]/'unimate/UniMate_Local/artifacts/farm_animals/Sheep'
asset=run/'inputs/Sheep'
asset.mkdir(exist_ok=False)
for name in ['cond.npy','Sheep.glb','summary.json']:
    shutil.copy2(old/'canonical'/name,asset/name)
(asset/'motions').mkdir()
a=np.load(asset/'cond.npy',allow_pickle=True).item()['Sheep']
m=np.load(next((old/'jump_up/samples/motions').glob('*.npy'))).astype(float)
c=np.load(run/'outputs/geometry/Sheep_jump_up_old_42.npz')
v=c['vertices']
sole=np.min(v[:,np.any(c['foot_masks'],axis=0),2],axis=1)
p=a['parents']
t=np.arange(61)
indices=np.rint(np.interp(t,[0,12,19,29,39,46,59,60],[2,25,38,47,38,25,2,2])).astype(int)
u=np.clip((t-19)/20,0,1)
height=4*0.38*u*(1-u)
anim=recover_unimate_anim_from_rot(m,p,a['tpos_offsets'])
pos=recover_unimate_joint_pos_from_rot(m,p,a['tpos_offsets'])[indices].copy()
pos[:,:,1]+=(height-sole[indices])[:,None]
pos[:,:,0]-=pos[:,0:1,0].copy()
pos[:,:,2]+=(0.10*u-pos[:,0,2])[:,None]
def rot(q): return Rotation.from_quat(np.roll(q,-1,axis=-1))
q=anim.rotations.qs[indices]
local=np.empty_like(q)
for j,parent in enumerate(p):
    rest=rot(a['tpos_local_rotations'][j])
    delta=rot(q[:,j])
    if parent>=0:
        pg=rot(a['tpos_global_rotations'][parent])
        delta=pg.inv()*delta*pg
    local[:,j]=np.roll((delta*rest).as_quat(),1,axis=-1)
np.savez(asset/'motions/Sheep-anchor.npz',global_positions=pos,local_rotations=local,root_facing_quat=anim.orients.qs[indices],fps=30)
(asset/'guide.json').write_text(json.dumps(dict(frames=[0,12,19,29,39,46,59],source_indices=indices.tolist(),height=height.tolist(),source=str(old/'jump_up'),floor='lowest skin vertex assigned >0.5 weight to one of four feet')))
(run/'inputs/guide_cases.json').write_text(json.dumps([dict(asset=str(asset),id='jump_up',clip='anchor',prompt='A sheep jumps up.')]))