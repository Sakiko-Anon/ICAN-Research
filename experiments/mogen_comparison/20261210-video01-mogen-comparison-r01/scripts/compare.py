from pathlib import Path
import argparse,csv,json,numpy as np,cv2
from scipy.spatial.transform import Rotation
R=Path(__file__).resolve().parents[1]; P=R.parents[2]
C=R/'comparison'; VIDEO=P/'dancingbox/results_5090/camera_tests/video_01/input/processed_h264.mp4'
LABELS=list(csv.DictReader((C/'keyframes/source_labels.csv').open(encoding='utf-8-sig')))
MAP=list(csv.DictReader((R/'inputs/frame_mapping.csv').open()))
COMMON=['Hips','Spine','Spine1','Spine2','Neck','Head','LeftArm','LeftForeArm','LeftHand','RightArm','RightForeArm','RightHand','LeftUpLeg','LeftLeg','LeftFoot','RightUpLeg','RightLeg','RightFoot']
SEAMS={'A':[249,294], 'B':[60,105,150,195,240,285,330]}
def canonical(name):
 n=str(name).split(':')[-1]
 return {'Root_M':'Hips','Shoulder_L':'LeftShoulder','Elbow_L':'LeftForeArm','Wrist_L':'LeftHand','Shoulder_R':'RightShoulder','Elbow_R':'RightForeArm','Wrist_R':'RightHand'}.get(n,n)
def load(spec):
 f=np.load(R/spec['path'],allow_pickle=False)
 def get(*keys):
  for k in keys:
   if k in f:return f[k]
  raise KeyError((keys, f.files))
 p=get('positions','global_positions','joints','world_positions').astype(float)
 n=np.array([canonical(v) for v in get('names','joint_names')])
 par=get('parents'); idx={j:i for i,j in enumerate(n)}
 assert p.shape==(371,52,3) and len(idx)==52 and np.isfinite(p).all() and all(j in idx for j in COMMON), (p.shape,n)
 q=next((f[k] for k in ('quaternions','local_quaternions','local_rotations') if k in f),None)
 if q is not None:
  if q.shape!=(371,52,4) or not np.isfinite(q).all():q=None
  elif spec.get('quat_order','wxyz')=='wxyz': q=q[..., [1,2,3,0]]
 if spec.get('up_axis','Z')=='Y':
  p=p[..., [0,2,1]]*np.array([1,-1,1])
 return p,idx,par,q
def norm(a,axis=-1):return np.linalg.norm(a,axis=axis)
def atang(v):
 return np.rad2deg(np.arctan2(v[...,2],norm(v[...,:2])))
def med(a):return float(np.median(a))
def maxf(a):return float(np.max(a))
def unit(v):return v/np.maximum(norm(v)[...,None],1e-9)
def project(v,lat):
 return np.stack((v@lat,-v[...,2]),axis=-1)
def deg(v,w):
 return np.rad2deg(np.arccos(np.clip((unit(v)*unit(w)).sum(axis=-1),-1,1)))
def audit(spec,d,proxy):
 p,idx,parents,q=d
 J=lambda s:p[:,idx[s]]
 root=J('Hips'); sh=J('LeftArm'); el=J('LeftForeArm'); wr=J('LeftHand')
 lat=sh[0]-J('RightArm')[0]; lat[2]=0;lat=unit(lat)
 ext=atang(el-sh); wrist=atang(wr-sh)
 best=int(np.argmax(wrist)); longest=0; cur=0
 for yes in wrist>=wrist[best]-10:
  cur=cur+1 if yes else 0;longest=max(cur,longest)
 lower=J('LeftHand')-J('LeftForeArm')
 common=np.asarray([idx[j] for j in COMMON])
 geometry={'world_forearm_BU':float(norm(wr[0]-el[0])),'raw_initial_root_world_BU':root[0].tolist(),'raw_initial_left_arm_elev_deg':float(atang(el[0]-sh[0]))}
 raw_root=root.copy()
 edges=np.flatnonzero(parents>=0)
 lengths=norm(p[:,edges]-p[:,parents[edges]])
 err={}
 spl={}
 if proxy is not None:
  # Common rig alignment once at frame 0. No time shift, no trajectory-dependent fitting.
  scale=proxy['forearm']/geometry['world_forearm_BU']; shift=proxy['root'][0]-scale*root[0]
  pe=norm(scale*wr+shift-proxy['wrist'])
  root_res=norm(scale*root+shift-proxy['root']); rh=np.abs((scale*root+shift)[:,2]-proxy['root'][:,2])
  geometry.update(scale_to_common_proxy=scale,translation_to_common_proxy=shift.tolist(),reference_forearm_BU=proxy['forearm'])
  root_rot=None
  if spec['route'] in ('B','IK') and q is not None and proxy['root_quat'] is not None:
   root_rot=deg(q[:,idx['Hips']],proxy['root_quat'])
   root_rot=2*np.minimum(root_rot,180-root_rot)

  angle=deg(sh-J('RightArm'),proxy['shoulder_axis'])
  for tag in ('OBSERVED','RESAMPLED_BETWEEN_OBSERVED','CLEAN_FILL_TOUCHED'):
   sel=np.asarray([x['bbox_time_status_left_arm']==tag for x in MAP])
   err[tag]={'n':int(sel.sum()),'wrist_proxy_rms_BU':float(np.sqrt(np.mean(pe[sel]**2))), 'root_xyz_rms_BU':float(np.sqrt(np.mean(root_res[sel]**2))), 'root_height_rms_BU':float(np.sqrt(np.mean(rh[sel]**2))), 'shoulder_axis_diff_deg_not_root_yaw':med(angle[sel])}
  if root_rot is not None: geometry['root_orientation_residual_p95_deg']=float(np.percentile(root_rot,95))
  for tag in ('wrist','root'):
   e=pe if tag=='wrist' else root_res
   spl[tag]={'rms_BU':float(np.sqrt(np.mean(e**2))),'max_BU':maxf(e)}
 speed=norm(np.diff(p[:,common],axis=0))*30
 jerk=norm(np.diff(p[:,common],n=3,axis=0))*30**3
 wr_steps=norm(np.diff(wr,axis=0))
 swings={}
 for j,k in [('torso_tilt','Spine2'),('right_arm','RightHand'),('left_foot','LeftFoot'),('right_foot','RightFoot')]:
  V=J(k)-root
  swings[j]={'peak_excursion_relative_to_root_BU':maxf(norm(V-V[0]))}
  if 'foot' in j:
   foot=J(k); v=foot[:,:2]-foot[0,:2]; near=foot[:,2] <= np.percentile(foot[:,2],25)+.015
   swings[j].update(world_horizontal_excursion_near_floor_BU=maxf(norm(v[near])),near_floor_frames=int(near.sum()))
  if j=='torso_tilt':swings[j]['peak_tilt_deg']=maxf(90-atang(V))
 angle_stats={}
 if q is not None:
  rot=Rotation.from_quat(q[:,common].reshape(-1,4)).as_quat().reshape(q[:,common].shape)
  inc=(Rotation.from_quat(rot[:-1].reshape(-1,4)).inv()*Rotation.from_quat(rot[1:].reshape(-1,4))).as_rotvec().reshape(370,len(common),3)
  ang=np.rad2deg(inc)*30
  angle_stats={'angular_speed_p95_deg_s':float(np.percentile(norm(ang),95)),'angular_accel_p95_deg_s2':float(np.percentile(norm(np.diff(ang,axis=0))*30,95)),'angular_jerk_p95_deg_s3':float(np.percentile(norm(np.diff(ang,n=2,axis=0))*900,95))}
  bend=180-deg(el-sh,wr-el)
  angle_stats['left_elbow_bend_max_deg']=maxf(bend)
 score=[]
 for row in LABELS:
  s=int(row['S'])
  rec={'S':s}
  for a,b,v in [('shoulder','elbow',el[s]-sh[s]),('elbow','wrist',lower[s]),('shoulder','wrist',wr[s]-sh[s])]:
   if row[a+'_x_px'] and row[b+'_x_px']:
    dv=np.array([float(row[b+'_x_px'])-float(row[a+'_x_px']),float(row[b+'_y_px'])-float(row[a+'_y_px'])])
    rec[a+'_'+b+'_direction_error_deg']=float(deg(project(v,lat),dv))
    rec[a+'_'+b+'_source_image_elev_deg']=float(np.rad2deg(np.arctan2(-dv[1],abs(dv[0]))))
    vv=project(v,lat)
    rec[a+'_'+b+'_projected_XBot_elev_deg']=float(np.rad2deg(np.arctan2(-vv[1],abs(vv[0]))))
  score.append(rec)
 se=[dict(S=s,max_common_step_BU=maxf(speed[max(0,s-1):s+1])/30,wrist_step_BU=float(wr_steps[s-1]),wrist_step_p95_clip_BU=float(np.percentile(wr_steps,95))) for s in SEAMS.get(spec['route'],[])]
 axis_angles=[x['shoulder_elbow_direction_error_deg'] for x in score if 'shoulder_elbow_direction_error_deg' in x]
 return dict(name=spec['name'],route=spec['route'],**geometry,fps=30,frames=371,common_joints=len(common),wrist_elev_start_deg=float(wrist[0]),wrist_elev_peak_deg=maxf(wrist),wrist_peak_S=best,wrist_peak_time_s=best/30,wrist_peak_hold_frames_within_10deg=longest,wrist_elev_end_deg=float(wrist[-1]),wrist_end_minus_start_deg=float(wrist[-1]-wrist[0]),upper_elev_peak_deg=maxf(ext),upper_peak_S=int(np.argmax(ext)),wrist_final_relative_error_BU=float(norm((wr-root)[-1]-(wr-root)[0])),root_end_drift_BU=float(norm(root[-1]-root[0])),root_peak_drift_BU=maxf(norm(root-root[0])),bone_length_max_drift_BU=maxf(np.ptp(lengths,axis=0)),common_joint_speed_p95_BU_s=float(np.percentile(speed,95)),common_joint_jerk_p95_BU_s3=float(np.percentile(jerk,95)),wrist_max_step_BU=maxf(wr_steps),source_2d_upper_projected_angle_mae_deg=float(np.mean(axis_angles)) if axis_angles else None,source_2d=score,windows=se,proxy_split=err,proxy_full=spl,body=swings,**angle_stats)
def draw(v,d,name):
 p,idx,parents,q=d; a=p[v]; origin=p[0,idx['Hips']]
 lat=p[0,idx['LeftArm']]-p[0,idx['RightArm']];lat[2]=0;lat=unit(lat)
 # Fixed common screen scale/centering, orthographic projection, identical for all routes.
 screen=project(a-origin,lat)
 xy=np.rint(screen*155+[140,188]).astype(int)
 img=np.full((324,280,3),248,np.uint8); cv2.line(img,(0,318),(280,318),(220,220,220),1)
 fingers=('Thumb','Index','Middle','Ring','Pinky')
 rev={i:j for j,i in idx.items()}
 for j,k in enumerate(parents):
  if k<0 or any(s in rev[j] for s in fingers):continue
  color=(45,65,190) if rev[j].startswith('Left') and any(x in rev[j] for x in ('Arm','Hand')) else ((155,95,55) if rev[j].startswith('Right') and any(x in rev[j] for x in ('Arm','Hand')) else (70,70,70))
  cv2.line(img,xy[k],xy[j],color,3,cv2.LINE_AA);cv2.circle(img,xy[j],3,color,-1,cv2.LINE_AA)
 cv2.putText(img,name,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.54,(10,10,10),1,cv2.LINE_AA)
 cv2.putText(img,f'{v:03d}  {v/30:05.2f}s',(8,313),cv2.FONT_HERSHEY_SIMPLEX,.42,(60,60,60),1,cv2.LINE_AA)
 return img
def render(selected,loaded,annotations_only=False):
 cap=cv2.VideoCapture(str(VIDEO)); assert cap.isOpened()
 labels={int(x['S']):x for x in LABELS}
 names=[x['name'] for x in selected]
 writers={k:cv2.VideoWriter(str(C/'videos'/('skeleton_'+k+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),30,(560,324)) for k in names}
 overview=cv2.VideoWriter(str(C/'videos/skeleton_overview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(280*(len(names)+1),324)) if names else None
 assert all(w.isOpened() for w in writers.values()) and (overview is None or overview.isOpened())
 for v in range(371):
  ok,rgb=cap.read();assert ok,v
  if v in labels:
   marked=rgb.copy()
   for j,col in [('shoulder',(60,180,255)),('elbow',(50,240,70)),('wrist',(255,100,60))]:
    row=labels[v]; x=row[j+'_x_px']
    if x:cv2.circle(marked,(int(x),int(row[j+'_y_px'])),14,col,4,cv2.LINE_AA)
   crop=marked[195:1100,335:1055];cv2.imwrite(str(C/f'keyframes/source_labels_S{v:03}.jpg'),crop)
  if names:
   tile=np.full((324,280,3),248,np.uint8)
   tile[:,49:231]=cv2.resize(rgb,(182,324))
   cv2.putText(tile,'SOURCE',(7,23),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,20,20),1)
   if MAP[v]['bbox_time_status_left_arm']=='CLEAN_FILL_TOUCHED':cv2.putText(tile,'fill',(237,312),cv2.FONT_HERSHEY_SIMPLEX,.42,(25,60,210),1)
   dest=[tile]+[draw(v,loaded[k],k) for k in names]
   overview.write(np.hstack(dest))
   for k,df in zip(names,dest[1:]):writers[k].write(np.hstack([tile,df]))
 assert not cap.read()[0];cap.release()
 for w in writers.values():w.release()
 if overview:overview.release()
def main():
 a=argparse.ArgumentParser();a.add_argument('--labels-only',action='store_true');a.add_argument('--roster',default='config/roster.json');a.add_argument('--skip-render',action='store_true')
 args=a.parse_args()
 if args.labels_only:render([],{});return
 config=json.loads((R/args.roster).read_text(encoding='utf-8-sig'))
 loaded={r['name']:load(r) for r in config['runs']}
 proxy=None
 if config.get('proxy'):
  f=np.load(R/config['proxy'])
  base=loaded[config['proxy_root_run']]
  b,bi,*_=base
  proxy={'wrist':f[config.get('proxy_field','wrist_proxy_world')],'root':b[:,bi['Hips']],'shoulder_axis':b[:,bi['LeftArm']]-b[:,bi['RightArm']],'forearm':float(norm(b[0,bi['LeftHand']]-b[0,bi['LeftForeArm']])),'root_quat':base[3][:,bi['Hips']] if base[3] is not None else None}
  assert proxy['wrist'].shape==(371,3) and np.isfinite(proxy['wrist']).all()
 out=[audit(r,loaded[r['name']],proxy) for r in config['runs']]
 (C/'metrics.json').write_text(json.dumps(out,indent=2))
 fields=sorted({k for x in out for k,v in x.items() if not isinstance(v,(dict,list))})
 extra=['wrist_rms_observed_BU','wrist_rms_resampled_BU','wrist_rms_filled_BU','root_height_rms_observed_BU']
 with (C/'metrics.csv').open('w',newline='') as f:
  cw=csv.DictWriter(f,fields+extra);cw.writeheader()
  for o in out:
   line={k:o.get(k) for k in fields}
   for k,t in zip(extra[:3],['OBSERVED','RESAMPLED_BETWEEN_OBSERVED','CLEAN_FILL_TOUCHED']):
    line[k]=o['proxy_split'].get(t,{}).get('wrist_proxy_rms_BU')
   line[extra[-1]]=o['proxy_split'].get('OBSERVED',{}).get('root_height_rms_BU')
   cw.writerow(line)
 if not args.skip_render:render([r for r in config['runs'] if r.get('preview')],loaded)
if __name__=='__main__':main()


