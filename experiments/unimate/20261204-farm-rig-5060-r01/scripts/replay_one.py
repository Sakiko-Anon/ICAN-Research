"""Repeat one registered run with the exact sampling arguments; never write to the reference case."""
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone
import numpy as np
run=Path(__file__).resolve().parents[1]
name=sys.argv[1]
assert name==Path(name).name
case=run/'outputs'/name
args=json.loads((case/'samples/performance.json').read_text())['arguments']
assert args['batch_size']==args['num_repetitions']==1
dest=run/'replays'/(name+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
dest.mkdir(parents=True)
wrapper=run.parents[2]/'unimate/work_tmp/alpaca_sample_with_metrics.py'
cmd=[sys.executable,str(wrapper),'--exp_dir',args['exp_dir'],'--model_path',args['model_path'],'--output_dir',str(dest/'samples'),'--seed',str(args['seed']),'--num_repetitions','1','--batch_size','1','--test_cases_json',args['test_cases_json']]
if args['asset']: cmd+=['--asset',*args['asset']]
mode=''
if args['motion_edit']:
    mode='motion_edit';cmd+=['--motion_edit','--keep_joints',args['keep_joints'],'--gt_start_frame',str(args['gt_start_frame'])]
if args['inbetween']:
    mode='inbetween';cmd+=['--inbetween','--keep_frames',args['keep_frames'],'--gt_start_frame',str(args['gt_start_frame'])]
export=['bash','scripts/run_animate_motion.sh',str(dest/'samples'/mode),str(dest/'animated')]
(dest/'commands.json').write_text(json.dumps([cmd,export],indent=2))
for invocation,log in [(cmd,'sample.log'),(export,'export.log')]:
    with (dest/log).open('w') as fout:
        subprocess.run(invocation,stdout=fout,stderr=subprocess.STDOUT,check=True)
reference=next((case/'samples'/mode/'motions').glob('*-rep_0-0.npy'))
candidate=dest/'samples'/mode/'motions'/reference.name
a,b=np.load(reference),np.load(candidate)
report=dict(reference=str(reference),replay=str(candidate),exact=bool(np.array_equal(a,b)),max_abs=float(np.abs(a-b).max()),glb=str(next((dest/'animated').glob('*.glb'))))
(dest/'verify.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))