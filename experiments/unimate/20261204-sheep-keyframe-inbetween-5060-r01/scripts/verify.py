import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

RUN = Path(__file__).resolve().parents[1]
metrics = json.loads((RUN / 'metrics.json').read_text())
assert metrics['status'] == 'PASS' and len(metrics['results']) == 11
for case in ('jump', 'bow'):
    control = metrics['counterfactual_hidden_interior_controls'][case]
    assert control['bitwise_identical_output'] and control['same_observed_endpoints']
    assert control['hidden_input_max_abs_position_difference'] > 0
    for seed in (42, 43):
        result = metrics['results'][f'{case}_aligned_{seed}']
        assert max(result['endpoint']['root_position_l2']) < 1e-4
        assert max(result['endpoint']['root_facing_deg']) < 1e-3
        assert result['observation_audit']['denoise_calls'] == 50
        assert result['observation_audit']['nonkeep_nonzero_count'] == 0
        assert result['observation_endpoint_position_rotation_max_abs_error'] < 1e-5
best = json.loads((RUN / 'exports/best_cases.json').read_text())
skin = json.loads((RUN / 'exports/skin_metrics.json').read_text())
assert len(skin) == 8
for tag, result in skin.items():
    glb = Path(result['glb'])
    assert glb.is_file() and result['frames'] == 60 and result['vertices_per_frame'] > 0
    assert hashlib.sha256(glb.read_bytes()).hexdigest() == result['glb_sha256']
    geometry = RUN / f'exports/geometry/{tag}.npz'
    with np.load(geometry) as data:
        assert data['vertices'].shape[0] == 60
        assert np.isfinite(data['vertices']).all()
media = json.loads((RUN / 'media/manifest.json').read_text())
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
for name, record in media['outputs'].items():
    path = Path(record['path'])
    assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
    if path.suffix == '.mp4':
        subprocess.run([
            ffmpeg, '-hide_banner', '-v', 'error', '-i', str(path), '-f', 'null', '-',
        ], check=True)
for case in ('jump', 'bow'):
    tag = best[case]['tag']
    assert any(tag in output['source_tags'] for output in media['outputs'].values())

required_logs = [
    'prepare_inputs.log', 'run_models_driver.log', 'jump_raw_42.log', 'jump_aligned_42.log',
    'jump_raw_43.log', 'jump_aligned_43.log', 'bow_raw_42.log', 'bow_raw_43.log',
    'bow_aligned_42.log', 'bow_aligned_43.log', 'jump_cf_aligned_42.log',
    'bow_cf_aligned_42.log', 'jump_text_42.log', 'analyze.log',
    'export_glbs_driver.log', 'audit_skins.log', 'render_comparisons.log', 'verify.log', 'finalize_driver.log',
]
for name in required_logs:
    assert (RUN / 'logs' / name).is_file(), name
files = {}
for name in ('REPORT_zh.md', 'OFFICIAL_AUDIT.md', 'COMMANDS.md', 'reference_provenance.json', 'metrics.json', 'per_frame_metrics.csv'):
    path = RUN / name
    if path.is_file():
        files[name] = {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
for folder in ('outputs', 'references', 'controls', 'exports', 'media', 'logs', 'inputs', 'scripts'):
    for path in sorted((RUN / folder).rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts:
            files[str(path.relative_to(RUN))] = {
                'bytes': path.stat().st_size,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            }
verification = {
    'status': 'PASS',
    'model_motion_runs': 8,
    'text_control_runs': 1,
    'counterfactual_runs': 2,
    'linear_controls': 2,
    'exported_and_skinned_glbs': 8,
    'comparison_mp4s_fully_decoded': 2,
    'files': files,
}
(RUN / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
print(json.dumps({key: value for key, value in verification.items() if key != 'files'}, indent=2))
