import json
import shutil
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
metrics = json.loads((RUN / 'metrics.json').read_text())
template = json.loads((RUN / 'outputs/jump_aligned_42/samples/inbetween/manifest.json').read_text())
asset = template['assets']['Sheep']
manifest_root = RUN / 'exports/manifests'
manifest_root.mkdir(parents=True, exist_ok=True)
best = {}
for case in ('jump', 'bow'):
    candidates = []
    for seed in (42, 43):
        tag = f'{case}_aligned_{seed}'
        result = metrics['results'][tag]
        assert result['observation_audit']['status'] == 'completed'
        assert max(result['endpoint']['root_position_l2']) < 1e-4
        candidates.append((result['internal_vs_reference']['joint_position_mean'], seed, tag))
    candidates.sort()
    best[case] = {
        'tag': candidates[0][2],
        'seed': candidates[0][1],
        'selection': 'Among the two aligned seeds, lowest interior mean joint-position error to the declared non-unique reference; endpoint and observation audits must pass.',
        'candidate_interior_mean_joint_position_errors': {tag: value for value, seed, tag in candidates},
    }

jobs = []
for case in ('jump', 'bow'):
    for variant in ('reference', 'linear'):
        tag = f'{case}_{variant}'
        source = RUN / ('references' if variant == 'reference' else 'controls/linear') / f'{case}.npy'
        jobs.append((tag, source, 0, variant))
    for seed in (42, 43):
        tag = f'{case}_aligned_{seed}'
        folder = RUN / f'outputs/{tag}/samples/inbetween/motions'
        source = next(p for p in folder.glob('*-rep_0-0.npy') if '-gt_' not in p.name)
        jobs.append((tag, source, seed, 'aligned'))

for tag, source, seed, variant in jobs:
    case = tag.split('_')[0]
    dest = manifest_root / tag
    (dest / 'motions').mkdir(parents=True, exist_ok=True)
    motion_name = f'Sheep-{tag}-rep_0-0.npy'
    shutil.copy2(source, dest / 'motions' / motion_name)
    prompt = 'A sheep jumps up.' if case == 'jump' else 'A sheep lowers its head to graze.'
    manifest = {
        'format': 'unimate-samples/1',
        'motions_dir': 'motions',
        'runs': [{
            'exp_dir': template['runs'][0]['exp_dir'],
            'checkpoint': template['runs'][0]['checkpoint'] if variant == 'aligned' else None,
            'cfg_scale': 3.0 if variant == 'aligned' else None,
            'seed': seed,
            'mode': 'inbetween_aligned' if variant == 'aligned' else variant,
        }],
        'assets': {'Sheep': asset},
        'samples': {
            motion_name: {
                'asset': 'Sheep',
                'case_id': f'Sheep-{tag}',
                'prompt': prompt,
                'kind': 'sample',
                'run': 0,
                'frame_digest': asset['frame_digest'],
            },
        },
    }
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (dest / 'captions.json').write_text(json.dumps({motion_name: prompt}, indent=2), encoding='utf-8')

(RUN / 'exports/best_cases.json').write_text(json.dumps(best, indent=2), encoding='utf-8')
(RUN / 'exports/jobs.json').write_text(json.dumps([
    {'tag': tag, 'manifest': str(manifest_root / tag), 'output': str(RUN / 'exports/glb' / tag)}
    for tag, source, seed, variant in jobs
], indent=2), encoding='utf-8')
print(json.dumps(best, indent=2))
