import json
import hashlib
from pathlib import Path
import numpy as np

run = Path(__file__).resolve().parents[1]
old = run.with_name('20261204-sheep-observed-velocity-ablation-5060-r01')
prov = json.loads((run / 'reference_provenance.json').read_text())
frames = prov['observed_frames']
sparse = np.load(prov['groups']['e']['features'])
free = np.ones(60, bool)
free[frames] = False
def sample(root, tag):
    d = root / 'outputs' / tag / 'samples' / 'inbetween'
    f, = [p for p in (d / 'motions').glob('*-rep_0-0.npy') if '-gt_' not in p.name]
    return d, f, np.load(f)
data = {}
for seed in (42, 43):
    hd, hf, h = sample(run, f'h_{seed}')
    ed, ef, e = sample(old, f'e_{seed}')
    ha = json.loads((hd / 'security_audit.json').read_text())
    ea = json.loads((ed / 'security_audit.json').read_text())
    assert h.shape == e.shape == (60, 24, 12) and np.isfinite(h).all()
    assert ha['denoise_calls'] == ea['denoise_calls'] == 50 and ha['resolved_keep_feature_indices'] == frames
    assert ha['condition_tensor_sha256'] == ea['condition_tensor_sha256']
    assert ha['initial_noise_sha256'] == ea['initial_noise_sha256']
    assert ha['nonkeep_nonzero_count'] == 0 and ha['final_root_projection_error_world_xz'] < 1e-5
    for f in ('keep_mask.npy', 'observed_x1_normalized.npy'):
        assert np.array_equal(np.load(hd / f), np.load(ed / f))
    target = np.load(hd / 'root_y_target.npy')
    err = float(np.max(np.abs(h[:, 0, 1] - target)))
    ank = float(np.max(np.abs(h[frames, :, :9] - sparse[:, :, :9])))
    assert err < 2e-5, (seed,err)
    assert ank < 2e-5, (seed,ank)
    joints_motion = h[free, 1:, 3:9]
    magnitude = float(np.max(np.abs(np.diff(joints_motion, axis=0))))
    model_response = float(np.max(np.abs(joints_motion - e[free, 1:, 3:9])))
    assert magnitude > 1e-4 and model_response > 1e-4
    data[f'h_{seed}'] = dict(checkpoint_and_static_condition_equal=True, initial_noise_equal=True,
        root_height_abs_max_error=err, anchor_position_and_rot6d_feature_abs_max_error=ank,
        hidden_nonroot_rot6d_temporal_max_diff=magnitude, hidden_nonroot_rot6d_delta_from_E=model_response,
        root_height_anchor=target[frames].tolist(),
        generated_sha256=hashlib.sha256(hf.read_bytes()).hexdigest())
cf_dir, cf_file, cf = sample(run, 'h_cf_42')
original_dir, original_file, original = sample(run, 'h_42')
assert np.array_equal(original, cf)
data['counterfactual'] = dict(perturbation='Existing e_cf loader input changes hidden frames; independent five-pose feature inputs unchanged', bitwise_same_output=True)
(run / 'verification.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
print(json.dumps(data, indent=2))
