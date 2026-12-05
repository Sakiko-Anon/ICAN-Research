import csv
import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

RUN = Path(__file__).resolve().parents[1]
internal = json.loads((RUN / 'metrics_internal.json').read_text())
skin = json.loads((RUN / 'exports/skin_metrics.json').read_text())
media = json.loads((RUN / 'media/manifest.json').read_text())
best = json.loads((RUN / 'exports/best_case.json').read_text())
review = json.loads((RUN / 'visual_review.json').read_text())
provenance = json.loads((RUN / 'reference_provenance.json').read_text())
runtime = json.loads((RUN / 'logs/runtime.json').read_text())
assert internal['status'] == 'PASS' and len(internal['results']) == 6
for group in ('a', 'b', 'd'):
    cf = internal['counterfactual_hidden_loader_controls'][group]
    assert cf['bitwise_identical_output'] and cf['same_observed_tensor']
    assert cf['hidden_loader_input_max_abs_position_difference'] > 0
    for seed in (42, 43):
        tag = f'{group}_{seed}'
        result = internal['results'][tag]
        audit = result['observation_audit']
        assert audit['status'] == 'completed' and audit['denoise_calls'] == 50
        assert audit['nonkeep_nonzero_count'] == 0
        assert audit['observed_max_abs_physical_velocity'] < 1e-6
        assert audit['final_root_projection_error_world_xz'] < 1e-5
        assert result['observed_pose_error']['root_y_abs_max'] < 1e-4
        assert result['observed_pose_error']['local_rotation_max_deg'] < 1e-3
        assert result['observed_pose_error']['root_position_l2_per_observed_frame'][0] < 1e-4
        assert result['observed_pose_error']['root_position_l2_per_observed_frame'][-1] < 1e-4
for seed in (42, 43):
    a = internal['results'][f'a_{seed}']['observation_audit']
    b = internal['results'][f'b_{seed}']['observation_audit']
    assert a['target_root_delta_world_xz'] == b['target_root_delta_world_xz']
    assert a['num_ode_steps'] == b['num_ode_steps'] == 50
    pa = RUN / f'outputs/a_{seed}/samples/performance.json'
    pb = RUN / f'outputs/b_{seed}/samples/performance.json'
    aa = json.loads(pa.read_text())['arguments']
    bb = json.loads(pb.read_text())['arguments']
    for key in ('exp_dir', 'model_path', 'seed', 'num_repetitions', 'batch_size'):
        assert aa[key] == bb[key]
assert len(skin) == 11
for tag, result in skin.items():
    glb = Path(result['glb'])
    assert glb.is_file() and result['frames'] == 60 and result['vertices_per_frame'] == 1258
    assert hashlib.sha256(glb.read_bytes()).hexdigest() == result['glb_sha256']
    with np.load(RUN / f'exports/geometry/{tag}.npz') as data:
        assert data['vertices'].shape == (60, 1258, 3)
        assert data['roots'].shape == (60, 3)
        assert data['foot_min_z'].shape == (60, 4)
        assert np.isfinite(data['vertices']).all() and np.isfinite(data['roots']).all()
with (RUN / 'per_frame_skin.csv').open(newline='', encoding='utf-8') as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 660
assert best['tag'] == 'd_smooth' and best['unimate_best_natural_sample'] is None
assert review['all_unimate_samples_natural_pass'] is False
assert skin['d_smooth']['criteria']['numeric_identifiable_jump']
assert hashlib.sha256(Path(best['glb']).read_bytes()).hexdigest() == best['glb_sha256']
assert hashlib.sha256(Path(provenance['reference_source_path']).read_bytes()).hexdigest() == provenance['reference_source_sha256']
checkpoint = RUN.parents[2] / runtime['checkpoint']
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == runtime['checkpoint_sha256']
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
mp4_count = 0
for name, record in media['outputs'].items():
    path = Path(record['path'])
    assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
    if path.suffix == '.mp4':
        subprocess.run([ffmpeg, '-hide_banner', '-v', 'error', '-i', str(path), '-f', 'null', '-'], check=True)
        mp4_count += 1
    elif path.suffix == '.jpg':
        with Image.open(path) as image:
            image.verify()
assert mp4_count == 6
for name in ('REPORT_zh.md', 'COMMANDS.md', 'PREREGISTERED_CRITERIA.md', 'reference_provenance.json',
             'metrics_internal.json', 'per_frame_internal.csv', 'per_frame_skin.csv', 'visual_review.json'):
    assert (RUN / name).is_file(), name
required_logs = [
    'prepare_inputs.log', 'run_models_driver.log', 'run_d_driver.log', 'make_stage_controls.log',
    'analyze.log', 'prepare_exports.log', 'export_glbs_driver.log', 'audit_skins.log',
    'render_comparisons.log', 'select_best.log', 'generate_report.log', 'runtime.json',
    'gpu.txt', 'checkpoint.sha256', 'failures/a_42_observation_assert_v1/run.log',
    'failures/a_42_observation_assert_v1/performance.json',
]
for name in required_logs:
    assert (RUN / 'logs' / name).is_file(), name
files = {}
for name in ('REPORT_zh.md', 'COMMANDS.md', 'PREREGISTERED_CRITERIA.md', 'reference_provenance.json',
             'metrics_internal.json', 'per_frame_internal.csv', 'per_frame_skin.csv', 'visual_review.json'):
    path = RUN / name
    files[name] = {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
for folder in ('outputs', 'references', 'controls', 'exports', 'media', 'logs', 'inputs', 'scripts'):
    for path in sorted((RUN / folder).rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts:
            continue
        relative = path.relative_to(RUN)
        if str(relative) == 'logs/verify.log':
            continue
        files[str(relative)] = {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
verification = {
    'status': 'PASS',
    'scope': 'Technical chain, observations, artifacts and hashes only; not a claim that UniMate motion quality passed.',
    'primary_model_motion_runs': 6,
    'counterfactual_runs': 3,
    'exported_and_skinned_glbs': 11,
    'per_frame_skin_rows': 660,
    'comparison_mp4s_fully_decoded': mp4_count,
    'unimate_natural_samples_passed': 0,
    'best_natural_deterministic_baseline': best['tag'],
    'files': files,
}
(RUN / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
print(json.dumps({key: value for key, value in verification.items() if key != 'files'}, indent=2))
