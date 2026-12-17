from pathlib import Path
import json
R=Path(__file__).resolve().parents[1]
m=json.loads((R/'config/mesh_roster_A.json').read_text(encoding='utf-8-sig'))
runs=[]
for x in sorted((R/'dancingbox/paired').glob('rank*/xbot/xbot_canonical.npz')):
 tag=x.parents[1].name
 runs.append({'name':'DBox_'+tag,'route':'A','path':str(x.relative_to(R)),'preview':tag.startswith('rank01')})
for name in ('fixed_ik','linear_fixed_ik','dense_42','dense_43','sparse_42','sparse_43'):
 dr=R/'box2unimate_a'/name
 arr=dr/'readback_glb.npz'
 st=dr/'export_verification.json'
 if not arr.exists() or not st.exists(): continue
 v=json.loads(st.read_text(encoding='utf-8-sig'))
 if not v.get('pass_roundtrip') or v['frames']!=371:continue
 runs.append({'name':name,'route':'IK' if 'ik' in name else 'B','path':str(arr.relative_to(R)),'preview':name in ('linear_fixed_ik','dense_42','sparse_42')})
 if name in ('linear_fixed_ik','dense_42','sparse_42'):m[name]=str((dr/'motion.glb').relative_to(R))
out={'runs':runs}
if any(x['name']=='fixed_ik' for x in runs):
 out.update(proxy='box2unimate_a/fixed_ik/readback_glb.npz',proxy_root_run='fixed_ik',proxy_field='wrist_proxy')
(R/'config/roster.json').write_text(json.dumps(out,indent=2))
(R/'config/mesh_roster.json').write_text(json.dumps(m,indent=2))
print(len(runs),list(m))

