import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("box",type=Path);p.add_argument("out",type=Path);p.add_argument("window",type=int,choices=[0,1]);p.add_argument("--samples",type=int,default=10);p.add_argument("--seed",type=int,default=10)
a=p.parse_args()
root=Path(__file__).resolve().parents[4]
db=root/"dancingbox/DancingBox/step2_motion"
sys.path.insert(0,str(db))
import os
os.chdir(db)
from sample import custom_generate_sequence as s
box=np.load(a.box,allow_pickle=False)
assert box.shape==(186,2,8,3) and np.isfinite(box).all()
n=np.arange(248)*.75
i=np.minimum(n.astype(int),185); j=np.minimum(i+1,185)
v=(n-i).clip(0,1)[:,None,None,None]
full=box[i]*(1-v)+box[j]*v
start,end=[(0,196),(166,248)][a.window]
a.out.mkdir(parents=True,exist_ok=False)
hint=a.out/"raw_hint.npy"
np.save(hint,full[start:end])
weights=db/"ckpt/model.pt"
sha=hashlib.sha256(weights.read_bytes()).hexdigest(); assert sha=="a26c94636a11dafe056e20129180bdcb6fcc0b7ea7402e90abd8f741c49d7581",sha
normalized=s.normalize_hint(full,torso_idx=0,target_height=1.3,y_offset=.2,camera_rot_x=-10,align_direction=False)
np.save(a.out/"global_normalized_20hz.npy",normalized)
def norm(h,**kw):
    assert np.array_equal(h,full[start:end]) and kw["torso_idx"]==0 and kw["extra_angle"]==0 and not kw["align_direction"]
    return normalized[start:end].copy()
s.normalize_hint=norm
orig=s.recover_from_ric
def record(data,*args,**kw):
    np.save(a.out/"denormalized_humanml263.npy",data.detach().cpu().numpy())
    return orig(data,*args,**kw)
s.recover_from_ric=record
s.plot_3d_motion=lambda *a,**kw:None
s.plot_3d_motion_extract_data=lambda *a,**kw:None
args=["--model_path",str(weights),"--no_dataset","--text_prompt","a person raises their left arm and then lowers it","--num_samples",str(a.samples),"--num_repetitions","1","--seed",str(a.seed),"--hint_path",str(hint),"--torso_idx","0","--target_height","1.3","--y_offset","0.2","--camera_rot_x","-10","--no_align_direction","--rotation_idx","0","--output_dir",str(a.out/"official")]
(a.out/"settings.json").write_text(json.dumps({"start":start,"stop":end,"weights_hash":sha,"args":args,"export_only_plots_skipped":True,"timing_tail":"Last 20Hz instant at t=12.35 holds source S370 after t=12.333333"},indent=2))
sys.argv=[sys.argv[0],*args]
print("BEGIN_OFFICIAL",sys.argv,flush=True)
s.main()

