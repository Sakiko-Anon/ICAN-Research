import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from unimate.utils.motion_utils import recover_unimate_anim_from_rot, recover_unimate_joint_pos_from_rot

run=Path(__file__).resolve().parents[1]
project=run.parents[2]
old=project/'unimate/UniMate_Local/artifacts/farm_animals'
records={}
def yaw(vec):
    angle=np.unwrap(np.arctan2(vec[:,0],vec[:,2]))
    return float(np.rad2deg(angle[-1]-angle[0]))
def qrot(q):
    return Rotation.from_quat(np.roll(q,-1,axis=-1))
def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
for path in sorted((run/'outputs/geometry').glob('*.npz')):
    tag=path.stem
    animal,rest=tag.split('_',1)
    action,variant,seed=rest.rsplit('_',2)
    directory=old/animal/action if variant=='old' else run/'outputs'/tag
    sample=directory/'samples'
    if (sample/'inbetween').is_dir(): sample=sample/'inbetween'
    if (sample/'motion_edit').is_dir(): sample=sample/'motion_edit'
    mf=json.loads((sample/'manifest.json').read_text())
    asset=Path(mf['assets'][animal]['cond_path'])
    cond=np.load(asset,allow_pickle=True).item()[animal]
    names=list(cond['joint_names'])
    mp=next((sample/'motions').glob('*-rep_0-0.npy'))
    motion=np.load(mp).astype(float)
    c=np.load(path)
    # Blender (+X,-Y,+Z) -> canonical (+X,+Y,+Z).
    def canonical(v): return v[..., [0,2,1]] * [1,1,-1]
    heads=canonical(c['heads'][:,[list(c['names']).index(n) for n in names]])
    verts=canonical(c['vertices'])
    pos=recover_unimate_joint_pos_from_rot(motion,cond['parents'],cond['tpos_offsets'])
    wrong=recover_unimate_joint_pos_from_rot(motion,cond['parents'],cond['offsets'])
    anim=recover_unimate_anim_from_rot(motion,cond['parents'],cond['tpos_offsets'])
    q=anim.rotations.qs
    root_rot=qrot(q[:,0]); forward=root_rot.apply([0,0,1])
    root=pos[:,0]; face=cond['face_joint_idxs']
    right=cond['tpos_first_frame'][face['r_hip']]-cond['tpos_first_frame'][face['l_hip']]
    rest_forward=np.cross([0,1,0],right); rest_forward/=np.linalg.norm(rest_forward)
    heading=heads[:,names.index('Shoulders')]-heads[:,names.index('Hips')]
    h=np.ptp(cond['tpos_first_frame'][:,1])
    support=[]; sole=[]; strokes=[]; swings=[]; shin=[]; floors=[]; trajectories=[]
    for i,name in enumerate(c['feet']):
        mask=c['foot_masks'][i]
        fv=verts[:,mask]
        idx=np.argsort(fv[0,:,1])[:max(1,round(0.2*mask.sum()))]
        foot=fv[:,idx].mean(axis=1)
        trajectories.append(foot)
        floors.append(fv[:,:,1].min(1))
        sole.append(foot[:,1])
        j=names.index(name)
        inroot=root_rot.inv().apply(pos[:,j]-root)
        strokes.append(float(np.ptp(inroot[:,2])))
        swings.append(float(np.ptp(inroot[:,1])))
        ro=qrot(q[:,names.index(name.replace('Foot','LowLeg'))])
        shin.append(float(np.rad2deg((ro[0].inv()*ro).magnitude()).max()))
    floors=np.array(floors).T; floor0=floors[0].min()
    # Shared ground plane from the first-frame lowest hoof. Contact proxy uses a fixed 3% height band.
    contact=floors < floor0+0.03*h
    traj=np.stack(trajectories,axis=1)
    delta=np.linalg.norm(np.diff(traj[:,:,[0,2]],axis=0),axis=-1)
    stance=contact[:-1] & contact[1:]
    ever_clear=(floors.min(1)-floor0)>0.05*h
    longest=max((len(segment) for segment in ''.join('1' if x else ' ' for x in ever_clear).split()),default=0)
    def corr(a,b):
        if min(a.std(),b.std()) < 1e-8: return None
        return float(np.corrcoef(a,b)[0,1])
    ref=next((old/animal/action/'samples/motions').glob('*.npy'))
    rec=dict(animal=animal,action=action,variant=variant,seed=int(seed),prompt=list(json.loads((sample/'captions.json').read_text()).values())[0],
        model=mf['runs'][0]['checkpoint'],asset=str(asset),frames=len(motion),fps=30,glb=str(c['glb']),motion=str(mp),logs=str(directory),sha256=filehash(mp),
        equal_old_npy=bool(np.array_equal(motion,np.load(ref))) if variant!='chain' else None,
        max_fk_blender_error=float(np.linalg.norm(heads-pos,axis=-1).max()),old_offsets_fk_blender_error=float(np.linalg.norm(heads-wrong,axis=-1).max()),
        root_delta=(root[-1]-root[0]).tolist(),root_yaw_deg=yaw(forward),body_yaw_deg=yaw(heading),forward_rest=rest_forward.tolist(),rest_height=h,
        lower_leg_deg=shin,foot_root_frame_stride=strokes,foot_root_frame_lift=swings,fore_hind_lr_vertical_corr=[corr(sole[0],sole[1]),corr(sole[2],sole[3])],
        grounded_pairs=int(stance.sum()),stance_mean_speed=float(delta[stance].mean()*30) if stance.any() else None,contact_coverage=contact.mean(),
        flight_frames=int(ever_clear.sum()),longest_flight=longest,peak_clearance=float((floors.min(1)-floor0).max()),end_clearance=float((floors.min(1)-floor0)[-1]),
        last3_clearance_max=float(np.max(abs(floors.min(1)[-3:]-floor0))),last3_root_height_delta_max=float(np.max(abs(root[-3:,1]-root[0,1]))),
        min_clearance=float(floors.min()-floor0),max_joint_step=float(np.linalg.norm(np.diff(pos,axis=0),axis=-1).max()),
        max_mesh_step=float(np.linalg.norm(np.diff(verts,axis=0),axis=-1).max()),max_joint_angle_step_deg=float(np.rad2deg(2*np.arccos(np.clip(abs(np.sum(q[1:]*q[:-1],axis=-1)),0,1))).max()))
    records[tag]=rec
(run/'outputs/metrics.json').write_text(json.dumps(records,indent=2))
for t,r in records.items():
    print(t, 'yaw %.2f/%.2f'%(r['root_yaw_deg'],r['body_yaw_deg']), 'root',np.round(r['root_delta'],3),'shin',np.round(r['lower_leg_deg'],1),'stride',np.round(r['foot_root_frame_stride'],3),'slip',round(r['stance_mean_speed'] or 0,4),'flight/end',r['longest_flight'],round(r['end_clearance'],3),'FK error',r['max_fk_blender_error'])