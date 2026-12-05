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
review = json.loads((RUN / 'visual_review.json').read_text())
provenance = json.loads((RUN / 'reference_provenance.json').read_text())
runtime = json.loads((RUN / 'logs/runtime.json').read_text())
assert internal['status'] == 'PASS' and len(internal['results']) == 4
for seed in (42, 43):
    checks = internal['paired_single_variable_invariance'][str(seed)]
    assert all(value is True for key, value in checks.items() if key.endswith(('_identical', '_zero')))
    assert checks['condition_tensor_hashes_identical'] and checks['root_xz_target_identical']
    assert checks['velocity_changed_value_count'] > 0
    previous = internal['previous_d_zero_velocity_consistency'][str(seed)]
    assert previous['bitwise_identical'] and previous['max_abs_difference'] == 0
    assert previous['zero_observed_features_match_previous_d_bitwise']
for group in ('z', 'e'):
    cf = internal['counterfactual_hidden_loader_controls'][group]
    assert cf['bitwise_identical_output'] and cf['same_observed_tensor'] and cf['same_initial_noise']
    assert cf['hidden_loader_input_max_abs_position_difference'] > 0
    for seed in (42, 43):
        tag = f'{group}_{seed}'
        result = internal['results'][tag]
        audit = result['observation_audit']
        assert audit['status'] == 'completed' and audit['denoise_calls'] == 50
        assert audit['nonkeep_nonzero_count'] == 0
        assert audit['final_root_projection_error_world_xz'] < 1e-5
        assert result['observed_pose_error']['root_y_abs_max'] < 1e-4
        assert result['observed_pose_error']['local_rotation_max_deg'] < 1e-3
        assert result['observed_pose_error']['root_position_l2_per_observed_frame'][0] < 1e-4
        assert result['observed_pose_error']['root_position_l2_per_observed_frame'][-1] < 1e-4
        if group == 'z':
            assert audit['observed_max_abs_physical_velocity'] < 1e-6
            assert result['observed_max_abs_root_velocity'] < 1e-6
            assert result['observed_max_abs_nonroot_velocity'] < 1e-6
        else:
            assert result['observed_root_nonzero_velocity_frames'] == [19, 28, 39]
            for frame in ('0', '59'):
                assert result['observed_nonroot_nonzero_joints_by_frame'][frame] == []
            for frame in ('19', '28', '39'):
                assert len(result['observed_nonroot_nonzero_joints_by_frame'][frame]) == 23
with (RUN / 'observed_velocity_audit.csv').open(newline='', encoding='utf-8') as handle:
    velocity_rows = list(csv.DictReader(handle))
assert len(velocity_rows) == 480
assert len(skin) == 5
for tag, result in skin.items():
    glb = Path(result['glb'])
    assert glb.is_file() and result['frames'] == 60 and result['vertices_per_frame'] == 1258
    assert hashlib.sha256(glb.read_bytes()).hexdigest() == result['glb_sha256']
    assert result['focus_27_29']['frames'] == [27, 28, 29]
    assert len(result['focus_27_29']['root_z']) == 3
    assert 'terminal_root_height_change_58_to_59' in result
    with np.load(RUN / f'exports/geometry/{tag}.npz') as data:
        assert data['vertices'].shape == (60, 1258, 3)
        assert data['roots'].shape == (60, 3)
        assert data['foot_min_z'].shape == (60, 4)
        assert np.isfinite(data['vertices']).all() and np.isfinite(data['roots']).all()
with (RUN / 'per_frame_skin.csv').open(newline='', encoding='utf-8') as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 300
for tag in ('z_42', 'z_43', 'e_42', 'e_43'):
    assert tag in review['reviews']
    assert review['reviews'][tag]['visual_naturalness'] in ('pass', 'fail')
    if review['reviews'][tag]['visual_naturalness'] == 'pass':
        assert skin[tag]['criteria']['numeric_identifiable_jump']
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
assert mp4_count == 2
for name in ('REPORT_zh.md', 'COMMANDS.md', 'PREREGISTERED_CRITERIA.md', 'reference_provenance.json',
             'metrics_internal.json', 'per_frame_internal.csv', 'per_frame_skin.csv',
             'observed_velocity_audit.csv', 'visual_review.json'):
    assert (RUN / name).is_file(), name
required_logs = [
    'prepare_inputs.log', 'run_models_driver.log', 'analyze.log', 'prepare_exports.log',
    'export_glbs_driver.log', 'audit_skins.log', 'render_comparisons.log', 'runtime.json',
    'gpu.txt', 'checkpoint.sha256', 'failures/z_42_velocity_blend_assert_v1/run.log',
    'failures/z_42_velocity_blend_assert_v1/performance.json',
    'failures/e_42_observed_frame_index_v1/run.log',
    'failures/e_42_observed_frame_index_v1/performance.json',
]
for name in required_logs:
    assert (RUN / 'logs' / name).is_file(), name
files = {}
for name in ('REPORT_zh.md', 'COMMANDS.md', 'PREREGISTERED_CRITERIA.md', 'reference_provenance.json',
             'metrics_internal.json', 'per_frame_internal.csv', 'per_frame_skin.csv',
             'observed_velocity_audit.csv', 'visual_review.json'):
    path = RUN / name
    files[name] = {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
for folder in ('outputs', 'references', 'exports', 'media', 'logs', 'inputs', 'scripts'):
    for path in sorted((RUN / folder).rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts:
            continue
        relative = path.relative_to(RUN)
        if str(relative) == 'logs/verify.log':
            continue
        files[str(relative)] = {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
verification = {
    'status': 'PASS',
    'scope': 'Technical chain, exact single-variable invariance, observations, artifacts and hashes only; not a claim that motion quality passed.',
    'primary_model_motion_runs': 4,
    'counterfactual_runs': 2,
    'zero_velocity_matches_previous_d_bitwise': True,
    'exported_and_skinned_glbs': 5,
    'per_frame_skin_rows': 300,
    'observed_velocity_rows': 480,
    'comparison_mp4s_fully_decoded': mp4_count,
    'quality_outcomes': {tag: review['reviews'][tag]['visual_naturalness'] for tag in review['reviews']},
    'files': files,
}
(RUN / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
print(json.dumps({key: value for key, value in verification.items() if key != 'files'}, indent=2))
