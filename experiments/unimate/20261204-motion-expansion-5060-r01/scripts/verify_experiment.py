import hashlib
import json
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

RUN = Path('/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-motion-expansion-5060-r01')
REPO = Path('/mnt/d/Projects/SSH/ican/unimate/UniMate_Local/UniMate')
EXPECTED_HASHES = {
    REPO / 'outputs/unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt': 'f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6',
    REPO / 'assets/examples/unitree_go2/cond.npy': '46f56a7c5c73119327bc53d16b987307a22a839ad5e96f6a405e5ad0d5b9b4e4',
    REPO / 'assets/examples/unitree_go2/unitree_go2.glb': 'c2247dd7ab047fc052fbef83cf3fb12a681112ce008bb3a7e18ed1582cd5f49d',
    Path('/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/inputs/SheepChain/cond.npy'): '90602f9dc7cfe7e025c5bfd9070f468d31ca926bcf14f9afa4704877ed06d759',
    Path('/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-observed-velocity-ablation-5060-r01/inputs/SheepChain/Sheep.glb'): '86fb8219363f918f09e50ea387189f4a80d5a382b04a86e41b67f1907b89ec2c',
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


input_checks = {}
for path, expected in EXPECTED_HASHES.items():
    actual = sha256(path)
    assert actual == expected, (path, actual, expected)
    input_checks[str(path)] = {'sha256': actual, 'bytes': path.stat().st_size, 'pass': True}

jobs = sorted((RUN / 'jobs').glob('*.json'))
assert jobs, 'no executed jobs'
results = {}
for job_path in jobs:
    job = json.loads(job_path.read_text(encoding='utf-8'))
    tag = job['tag']
    motion = Path(job['motion'])
    array = np.load(motion)
    assert array.shape == tuple(job['motion_shape']) == (job['expected_frames'], len(job['joint_names']), 12)
    assert sha256(motion) == job['motion_sha256']
    manifest = json.loads(Path(job['manifest']).read_text(encoding='utf-8'))
    sample = manifest['samples'][motion.name]
    run = manifest['runs'][sample['run']]
    assert run['checkpoint'] == str(REPO / 'outputs/unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt')
    assert run['cfg_scale'] == 3.0 and run['seed'] == job['seed'] and run['mode'] == 'motion_expand'
    assert sample['prompt'] == ' | '.join(job['prompts'])
    ledger = json.loads((motion.parents[1] / 'motion_expand.json').read_text())
    assert ledger == {'expand_overlap': job['overlap']}
    roundtrip = json.loads((RUN / 'roundtrip' / tag / 'summary.json').read_text(encoding='utf-8'))
    assert roundtrip['technical_roundtrip_pass']
    for kind in ('glb', 'fbx'):
        item = roundtrip['formats'][kind]
        path = Path(item['path'])
        assert path.is_file() and sha256(path) == item['sha256']
        assert item['frames'] == job['expected_frames'] and item['fps'] == 30
        assert item['all_evaluated_vertices_finite'] and item['action_fcurves'] > 0
    analysis = json.loads((RUN / 'analysis' / tag / 'metrics.json').read_text(encoding='utf-8'))
    assert analysis['frames'] == job['expected_frames']
    assert analysis['first_new_frames'] == job['first_new_frames']
    assert len(analysis['seams']) == len(job['prompts']) - 1
    assert analysis['nominal']['nonroot_max_speed']['p95'] > 0
    media_manifest = json.loads((RUN / 'media' / f'{tag}_manifest.json').read_text(encoding='utf-8'))
    video = Path(media_manifest['video'])
    assert sha256(video) == media_manifest['video_sha256']
    assert media_manifest['frames'] == job['expected_frames'] and media_manifest['fps'] == 30
    decoded = subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-i', str(video),
        '-map', '0:v:0', '-vf', 'showinfo', '-f', 'null', '-',
    ], text=True, capture_output=True, check=True)
    decoded_frames = [int(x) for x in re.findall(r'\]\s+n:\s*(\d+)\s+pts:', decoded.stderr)]
    fps_matches = re.findall(r'(\d+(?:\.\d+)?) fps', decoded.stderr)
    assert decoded_frames == list(range(job['expected_frames'])), (tag, len(decoded_frames))
    assert fps_matches and abs(float(fps_matches[0]) - 30.0) < 1e-6, (tag, fps_matches)
    probe = {
        'nb_read_frames': len(decoded_frames), 'avg_frame_rate': '30/1',
        'decoder': 'imageio_ffmpeg full decode with showinfo', 'input_fps': float(fps_matches[0]),
    }
    artifact_paths = [
        motion, Path(job['manifest']), motion.parents[1] / 'captions.json',
        motion.parents[1] / 'motion_expand.json',
        Path(roundtrip['formats']['glb']['path']), Path(roundtrip['formats']['fbx']['path']),
        RUN / 'roundtrip' / tag / 'summary.json', RUN / 'roundtrip' / tag / 'per_frame_skin.csv',
        RUN / 'roundtrip' / tag / 'geometry.npz', RUN / 'roundtrip' / tag / 'fbx_roots.npy',
        RUN / 'analysis' / tag / 'metrics.json', RUN / 'analysis' / tag / 'per_frame.csv',
        RUN / 'analysis' / tag / 'seam_windows.csv', video, Path(media_manifest['keyframes']),
        RUN / 'media' / f'{tag}_manifest.json', job_path,
        RUN / 'logs' / f'{tag}_command.txt', RUN / 'logs' / f'{tag}_sample.log',
        RUN / 'logs' / f'{tag}_export.log', RUN / 'logs' / f'{tag}_roundtrip.log',
        RUN / 'logs' / f'{tag}_analysis.log', RUN / 'logs' / f'{tag}_render.log',
    ]
    artifacts = {}
    for path in artifact_paths:
        assert path.is_file() and path.stat().st_size > 0, path
        artifacts[str(path.relative_to(RUN))] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
    results[tag] = {
        'technical_artifact_pass': True, 'frames': job['expected_frames'], 'fps': 30,
        'seed': job['seed'], 'overlap': job['overlap'], 'prompts': job['prompts'],
        'mp4_probe': probe, 'mp4_full_decode_pass': True, 'artifacts': artifacts,
    }

for required in ('A_o10_s42', 'B_o10_s42', 'C_o10_s42'):
    assert required in results, f'missing required {required}'
executed = {json.loads(p.read_text())['case'] for p in jobs}
d_status = 'executed' if 'D' in executed else 'deferred'
verification = {
    'technical_verification_pass': True,
    'quality_note': 'Artifact and runtime verification does not imply motion quality. See visual_review.json and REPORT_zh.md.',
    'inputs': input_checks, 'cases': results, 'D_status': d_status,
    'seed43_executed': any(item['seed'] == 43 for item in results.values()),
    'o20_executed': any(item['overlap'] == 20 for item in results.values()),
}
(RUN / 'verification.json').write_text(json.dumps(verification, indent=2, ensure_ascii=False), encoding='utf-8')
print('VERIFIED', len(results), 'cases; D', d_status)
