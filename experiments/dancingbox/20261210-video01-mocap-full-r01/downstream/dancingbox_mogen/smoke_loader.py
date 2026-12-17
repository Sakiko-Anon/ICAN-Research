import argparse,ast,hashlib,json
from pathlib import Path
import numpy as np
home=Path(__file__).resolve().parent
root=home.parents[4]
entry=root/'dancingbox/DancingBox/step2_motion/sample/custom_generate_sequence.py'
p=argparse.ArgumentParser()
p.add_argument('bbox',type=Path)
p.add_argument('--historical',action='store_true')
p.add_argument('--report',type=Path)
a=p.parse_args()
src=entry.read_text(encoding='utf8')
assert "hint_raw = np.load(args.hint_path)" in src and "552 - vec_len" in src
assert "max_frames = 196" in src and "else 20" in src
names={'rotate_x','rotate_y','rotate_hint_y','get_obb','get_obb_id','normalize_hint'}
exported=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name in names]
assert len(exported)==len(names)
env={'np':np}
exec(compile(ast.Module(body=exported,type_ignores=[]),str(entry),'exec'),env)
raw=np.load(a.bbox,allow_pickle=False)
assert raw.shape==(186,2,8,3) and np.isfinite(raw).all(), 'Wrong shape or missing values: use separately documented clean input.'
assert not np.any(np.max(np.ptp(raw,axis=2),axis=2)<=1e-8), 'Degenerate/empty box'
physical_argmax=np.argmax(np.ptp(raw[0],axis=1),axis=0).tolist()
norm=env['normalize_hint'](raw,torso_idx=0,target_height=1.3,y_offset=.2,camera_rot_x=0.,align_direction=False)
assert np.isfinite(norm).all() and np.allclose(norm[0,0].mean(axis=0)[[0,2]],0)
assert np.isclose(np.ptp(norm[0,:,:,1]),1.3)
padded=np.pad(norm.reshape(1,186,-1),((0,0),(0,0),(0,552-48))).astype('float32')
assert padded.shape==(1,186,552) and np.isfinite(padded).all() and not padded[:,:,48:].any()
out={'scope':'historical fixture only' if a.historical else 'new candidate: loader only, not model execution','bbox':str(a.bbox),'sha256':hashlib.sha256(a.bbox.read_bytes()).hexdigest(),'entry_sha256':hashlib.sha256(entry.read_bytes()).hexdigest(),'input_shape':list(raw.shape),'torso_idx':0,'assumed_object_order':['torso','left_arm'],'note':'Object identity and provenance must be verified by the MoCap audit, not inferred by this loader.','axis_extent_largest_index_frame0':physical_argmax,'padded_shape':list(padded.shape),'humanml_max_frames':196,'mocap_fps':15,'mogen_native_fps':20,'hint_span_s_source':185/15,'hint_span_s_mogen':185/20,'native_20hz_required_frames_nearest':round(185/15*20)+1,'checkpoint_loaded':False,'sampling_executed':False}
s=json.dumps(out,indent=2); print(s)
if a.report:
    with a.report.open('x',encoding='utf8') as f:f.write(s+'\n')

