import hashlib
import json
import shutil
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
template = json.loads((RUN / 'outputs/a_42/samples/inbetween/manifest.json').read_text())
asset = template['assets']['Sheep']
manifest_root = RUN / 'exports/manifests'
manifest_root.mkdir(parents=True, exist_ok=True)
jobs = [('reference', RUN / 'references/finish42_evaluation_only.npy', None, 'synthetic_reference'),
        ('c_slerp', RUN / 'controls/c_slerp.npy', None, 'deterministic_piecewise_slerp_linear_root'),
        ('c_smooth', RUN / 'controls/c_smooth.npy', None, 'deterministic_piecewise_slerp_smoothstep_root'),
        ('d_slerp', RUN / 'controls/d_slerp.npy', None, 'five_pose_deterministic_piecewise_slerp_linear_root'),
        ('d_smooth', RUN / 'controls/d_smooth.npy', None, 'five_pose_deterministic_piecewise_slerp_smoothstep_root')]
for group in ('a', 'b', 'd'):
    for seed in (42, 43):
        tag = f'{group}_{seed}'
        folder = RUN / f'outputs/{tag}/samples/inbetween/motions'
        if not folder.is_dir():
            continue
        source = next(p for p in folder.glob('*-rep_0-0.npy') if '-gt_' not in p.name)
        jobs.append((tag, source, seed, 'unimate_aligned_sparse'))
records = []
for tag, source, seed, variant in jobs:
    dest = manifest_root / tag
    (dest / 'motions').mkdir(parents=True, exist_ok=True)
    motion_name = f'Sheep-{tag}-rep_0-0.npy'
    shutil.copy2(source, dest / 'motions' / motion_name)
    manifest = {
        'format': 'unimate-samples/1',
        'motions_dir': 'motions',
        'runs': [{
            'exp_dir': template['runs'][0]['exp_dir'],
            'checkpoint': template['runs'][0]['checkpoint'] if seed is not None else None,
            'cfg_scale': 3.0 if seed is not None else None,
            'seed': seed,
            'mode': 'inbetween_aligned' if seed is not None else variant,
        }],
        'assets': {'Sheep': asset},
        'samples': {
            motion_name: {
                'asset': 'Sheep',
                'case_id': f'Sheep-{tag}',
                'prompt': 'A sheep jumps up.',
                'kind': 'sample',
                'run': 0,
                'frame_digest': asset['frame_digest'],
            },
        },
    }
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (dest / 'captions.json').write_text(json.dumps({motion_name: 'A sheep jumps up.'}, indent=2), encoding='utf-8')
    records.append({
        'tag': tag,
        'variant': variant,
        'seed': seed,
        'source_motion': str(source),
        'source_motion_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'manifest': str(dest),
        'output': str(RUN / 'exports/glb' / tag),
    })
(RUN / 'exports/jobs.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
print(json.dumps({'jobs': [r['tag'] for r in records]}, indent=2))
