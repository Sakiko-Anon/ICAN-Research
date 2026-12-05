"""Kinematic counterfactual: use one observed local rotation sequence, without resampling."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from unimate.utils.motion_utils import recover_unimate_anim_from_rot, fk_global_positions
from Quaternions import Quaternions
run=Path(__file__).resolve().parents[1]
old=run.parents[2]/'unimate/UniMate_Local/artifacts/farm_animals'
rows=[]
for animal,act,bundle in [('Cow','walk_forward','Cow'),('Sheep','jump_up','SheepChain')]:
    a=np.load(old/animal/'canonical/cond.npy',allow_pickle=True).item()[animal]
    b=np.load(run/'inputs'/bundle/'cond.npy',allow_pickle=True).item()[animal]
    na=list(a['joint_names']);nb=list(b['joint_names'])
    order=[na.index(n) for n in nb]
    for seed in (42,43):
        folder=(old/animal/act) if seed==42 else (run/'outputs'/f'{animal}_{act}_base_{seed}')
        m=np.load(next((folder/'samples/motions').glob('*-rep_0-0.npy'))).astype(float)
        anim=recover_unimate_anim_from_rot(m,a['parents'],a['tpos_offsets'])
        root=anim.positions[:,0]
        rot=anim.rotations
        qa=rot.qs;qb=qa[:,order].copy()
        pa=fk_global_positions(rot,a['parents'],a['tpos_offsets'],root)
        pb=fk_global_positions(Quaternions(qb),b['parents'],b['tpos_offsets'],root)
        rid=Rotation.from_quat(np.roll(qa[:,0],-1,axis=-1)).inv()
        feet=['FrontFoot.L','FrontFoot.R','BackFoot.L','BackFoot.R']
        def excursions(pos,names): return [float(np.ptp(rid.apply(pos[:,names.index(n)]-root)[:,2])) for n in feet]
        other=[k for k,n in enumerate(nb) if n not in feet]
        err=float(np.abs(pb[:,other]-pa[:,[order[k] for k in other]]).max())
        assert err<1e-7
        rows.append(dict(animal=animal,seed=seed,before=excursions(pa,na),reparent_only=excursions(pb,nb),max_nonfoot_position_error=err))
(run/'outputs/fixed_motion.json').write_text(json.dumps(rows,indent=2))
print(rows)