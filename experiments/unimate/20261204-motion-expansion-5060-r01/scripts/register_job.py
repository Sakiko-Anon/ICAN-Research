import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RUN = Path('/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01')
case, seed_text, overlap_text = sys.argv[1:4]
seed, overlap = int(seed_text), int(overlap_text)
tag = f'{case}_o{overlap}_s{seed}'
mode = RUN / 'outputs' / tag / 'motion_expand'
case_data = json.loads((RUN / 'cases' / f'{case}.json').read_text(encoding='utf-8'))
assert len(case_data) == 1
spec = case_data[0]
manifest = json.loads((mode / 'manifest.json').read_text(encoding='utf-8'))
motions = sorted((mode / 'motions').glob('*-rep_0-0.npy'))
assert len(motions) == 1, motions
motion = motions[0]
array = np.load(motion)
expected = 60 + (60 - overlap) * (len(spec['prompt']) - 1)
assert array.shape[0] == expected and array.shape[2] == 12, (array.shape, expected)
asset_name = manifest['samples'][motion.name]['asset']
asset = manifest['assets'][asset_name]
asset_dir = Path(spec['asset'])
cond_path = asset_dir / 'cond.npy'
glb_path = asset_dir / f'{asset_name}.glb'
assert cond_path.is_file() and glb_path.is_file()
joint_names = [str(x) for x in asset['joint_names']]
assert array.shape[1] == len(joint_names), (array.shape, len(joint_names))
feet = [name for name in joint_names if any(x in name.lower() for x in ('foot', 'toe', 'paw'))]
assert len(feet) == 4, (tag, joint_names, feet)
job = {
    'tag': tag, 'case': case, 'seed': seed, 'overlap': overlap,
    'expected_frames': expected, 'fps': 30,
    'asset_name': asset_name, 'asset_dir': str(asset_dir),
    'cond_path': str(cond_path), 'canonical_glb': str(glb_path),
    'joint_names': joint_names, 'feet': feet,
    'prompts': spec['prompt'],
    'motion': str(motion), 'motion_sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
    'motion_shape': list(array.shape),
    'manifest': str(mode / 'manifest.json'),
    'sample_output_dir': str(mode),
    'export_dir': str(RUN / 'exports' / tag),
    'roundtrip_dir': str(RUN / 'roundtrip' / tag),
    'segment_starts': [0] + [60 + (i - 1) * (60 - overlap) for i in range(1, len(spec['prompt']))],
    'first_new_frames': [60 + (i - 1) * (60 - overlap) for i in range(1, len(spec['prompt']))],
}
path = RUN / 'jobs' / f'{tag}.json'
path.write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps({'job': str(path), 'motion': str(motion), 'shape': list(array.shape), 'feet': feet}, ensure_ascii=False))
