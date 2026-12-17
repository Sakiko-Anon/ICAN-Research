from pathlib import Path
from hashlib import sha256
import csv,json,numpy as np,sys
R=Path(__file__).resolve().parents[1]
P=R.parents[2]
S=P/'experiments/dancingbox/20261210-video01-mocap-full-r01'
n=S/'downstream/box2unimate_a/native_delivery_reviewed'
B=S/'bbox'
def hash(p):
 h=sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
paths={
 'raw':B/'bboxs_raw.npy','clean':B/'bboxs_clean.npy','flags':B/'bbox_validity.csv',
 'loader':S/'downstream/dancingbox_mogen/reviewed_loader.json',
 'condition':n/'xbot_motion_features.npz','condition_audit':n/'verification.json',
 'reviewed_proxy':S/'downstream/box2unimate_a/delivery_reviewed/xbot_ik_condition.npz',
 'xbot':P/'provided_models/X-Bot/X Bot.fbx',
 'video':P/'dancingbox/results_5090/camera_tests/video_01/input/processed_h264.mp4',
 'dancingbox_checkpoint':P/'dancingbox/DancingBox/step2_motion/ckpt/model.pt',
 'unimate_checkpoint':Path(sys.argv[1])}
expect={
 'clean':'e68b0c88f634f1599d4e31680c3d22c140a270f2a37f5d3b3ed6bdc481d0a0a5',
 'video':'d7b88a64c07897921aabf212275d05bae4dec943e23531712b52ddbd6c5050ef',
 'dancingbox_checkpoint':'a26c94636a11dafe056e20129180bdcb6fcc0b7ea7402e90abd8f741c49d7581',
 'unimate_checkpoint':'f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6'}
meta={}
for key,p in paths.items():
 m=dict(path=str(p),exists=p.is_file(),expected=expect.get(key))
 if m['exists']:
  m.update(bytes=p.stat().st_size,sha256=hash(p))
  m['verified']=m['expected'] is None or m['expected']==m['sha256']
 meta[key]=m
 print(key,m,flush=True)
(R/'inputs/source_manifest.json').write_text(json.dumps(meta,indent=2))
assert all(v.get('verified') for v in meta.values())
flags={(int(x['M']),int(x['obj'])):x for x in csv.DictReader(paths['flags'].open(encoding='utf-8-sig'))}
raw=np.load(paths['raw']); clean=np.load(paths['clean'])
assert raw.shape==clean.shape==(186,2,8,3) and np.isfinite(clean).all()
assert len(flags)==372 and all(flags[m,o]['label']==['torso','left_arm'][o] and int(flags[m,o]['S'])==2*m for m in range(186) for o in range(2))
z=np.load(paths['condition']); f=[k for k in z.files if z[k].shape==(370,52,12)]
assert f and np.isfinite(z[f[0]]).all()
with (R/'inputs/frame_mapping.csv').open('w',newline='') as fp:
 wr=csv.writer(fp);wr.writerow(['S','time_s','left_M','right_M','alpha_M','bbox_time_status_torso','bbox_time_status_left_arm','left_A20','right_A20','alpha_A20'])
 for s in range(371):
  l=s//2; rr=(s+1)//2
  def stat(o):
   if any(flags[m,o]['status']!='OBSERVED' for m in (l,rr)): return 'CLEAN_FILL_TOUCHED'
   return 'OBSERVED' if l==rr else 'RESAMPLED_BETWEEN_OBSERVED'
  wr.writerow([s,s/30,l,rr,(s%2)/2,stat(0),stat(1),s*2//3,(s*2+2)//3,(s*2%3)/3])
for fpath in ['raw','clean','flags']:
 dst=R/'inputs'/paths[fpath].name
 if dst.exists(): assert hash(dst)==meta[fpath]['sha256']
 else:
  import shutil
  shutil.copyfile(paths[fpath],dst)

