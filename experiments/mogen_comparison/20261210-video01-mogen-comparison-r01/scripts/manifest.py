from pathlib import Path
import csv,json,numpy as np
from hashlib import sha256
R=Path(__file__).resolve().parents[1]
def j(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def hash(p):
 h=sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
metrics=j(R/'comparison/metrics.json')
src=j(R/'inputs/source_manifest.json')
a=[v for v in metrics if v['route']=='A']
B=[v for v in metrics if v['route']=='B']
ik=[v for v in metrics if v['route']=='IK']
def rr(x):return x['proxy_split']['OBSERVED']['wrist_proxy_rms_BU']
rows={x['name']:x for x in metrics}
pair=[]
for m in a:
 rank=int(m['name'].split('_')[1][4:])
 pair.append(dict(rank=rank,median_order_stat=rank in (5,6),winner=rank==1,
  w0=int(m['name'].split('_')[3]),w1=int(m['name'].split('_')[5]),
  observed_proxy_rms_BU=rr(m),wrist_peak_source_frame=m['wrist_peak_S'],upper_peak_source_frame=m['upper_peak_S'],end_wrist_relative_error_BU=m['wrist_final_relative_error_BU'],projected_2d_upper_direction_mae_deg=m['source_2d_upper_projected_angle_mae_deg'],right_wrist_max_root_relative_displacement_BU=m['body']['right_arm']['peak_excursion_relative_to_root_BU'], common_joint_jerk_p95_BU_s3=m['common_joint_jerk_p95_BU_s3']))
if pair:
 with (R/'comparison/candidate_ranking.csv').open('w',newline='') as f:
  wr=csv.DictWriter(f,list(pair[0]));wr.writeheader();wr.writerows(pair)
Areads=[]; Breads=[]; Bskins=[]
pair_assets=list(csv.DictReader((R/'dancingbox/paired_assets_verification.csv').open(encoding='utf-8-sig')))
assert len(pair_assets)==20 and all(x['status']=='PASS' and int(x['frames'])==371 and int(x['positive_weight_joints'])==52 for x in pair_assets)
for f in sorted((R/'box2unimate_a').rglob('skin_verification.json')):
 Bskins.append({'path':str(f.relative_to(R)),**j(f)})
for f in sorted((R/'dancingbox').rglob('roundtrip_verified.json')):
 Areads.append({'path':str(f.relative_to(R)),**j(f)})
for f in sorted((R/'dancingbox').rglob('retarget_audit.json')):
 Areads.append({'path':str(f.relative_to(R)),**j(f)})
for f in sorted((R/'box2unimate_a').rglob('export_verification.json')):
 Breads.append({'path':str(f.relative_to(R)),**j(f)})
(R/'audit/animation_readback.json').write_text(json.dumps(dict(A=Areads,A_assets=pair_assets,B=Breads,B_skin=Bskins),indent=2))
mapping=next((f for f in sorted((R/'dancingbox').rglob('retarget_audit.json'))),None)
if mapping:
 ref=j(mapping)
 (R/'audit/skeleton_mapping.json').write_text(json.dumps(dict(source=str(mapping.relative_to(R)),route_A=ref,scope='22 explicitly mapped HumanML joints; 52 weighted output bones; 18 conservative body correspondences in shared kinematics; nonmapped fingers rest-local.'),indent=2))
summary={'inputs_verified':all(x['verified'] for x in src.values()),'A_pairs':len(a),'B_cases':len(B),'IK_cases':len(ik),'A_observed_proxy_rms_BU_min_median_max':([float(fn([rr(x) for x in a])) for fn in (np.min,np.median,np.max)] if a else None),'A_upper_peak_S_min_median_max':([float(fn([x["upper_peak_S"] for x in a])) for fn in (np.min,np.median,np.max)] if a else None),'A_body_common_joint_count':18,'comparison_not_true_3d_accuracy':True,'per_route_quality_review':'REPORT_zh.md','rows':{x['name']:{'observed_proxy_rms_BU':rr(x),'upper_peak_S':x['upper_peak_S'],'max_wrist_step_BU':x['wrist_max_step_BU'],'observed_2d_direction_mae_deg':x['source_2d_upper_projected_angle_mae_deg']} for x in B+ik}}
conditions={}
for name in ['dense_42','dense_43','sparse_42','sparse_43']:
 sp=R/'box2unimate_a'/name/'status.json'
 if not sp.exists():continue
 st=j(sp); w=st['windows']
 conditions[name]={'modeled_windows':len(w),'unique_anchored_feature_samples':len(set(q for x in w for q in x['anchors'])),'max_normalized_kept_channel_abs_error':max(x['kept_error'] for x in w),'terminal_feature_sample_inferred':True,'source':'box2unimate_a/'+name+'/status.json'}
(R/'audit/condition_preservation.json').write_text(json.dumps(conditions,indent=2))
summary['A_asset_checks_path']='dancingbox/paired_assets_verification.csv'
summary['B_skin_check_path']='box2unimate_a/<case>/skin_verification.json'
summary['pose_initialization_invariant_met']=False
summary['video_checks_path']='audit/video_readback.json'
(R/'audit/evaluation_summary.json').write_text(json.dumps(summary,indent=2))
paths=[]
for f in sorted(R.rglob('*')):
 if not f.is_file() or f==R/'manifest.json' or 'mesh_cache' in f.parts or '__pycache__' in f.parts or f.suffix=='.so':continue
 paths.append({'path':str(f.relative_to(R)),'bytes':f.stat().st_size,'sha256':hash(f)})
(R/'manifest.json').write_text(json.dumps(dict(run_id=R.name,official_inputs=src,artifacts=paths,exclusions=['reproducible render mesh caches','pycache','compiled shared object'],execution_summary=summary),indent=2))
print('Files hashed:',len(paths),'; A paired:',len(a),'; B:',len(B),'; IK:',len(ik))



