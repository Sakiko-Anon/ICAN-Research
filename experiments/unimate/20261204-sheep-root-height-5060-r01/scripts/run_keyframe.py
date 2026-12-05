import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import tyro

from unimate.inference import motion_inbetweening
from unimate.inference import sample as sample_module
from unimate.inference.sample import InferenceArgs
from unimate.utils.rotation_conversions import rotation_6d_to_matrix_safe

RUN = Path(__file__).resolve().parents[1]
GROUP = os.environ['KEYFRAME_GROUP']
BASE_GROUP = GROUP.removesuffix('_cf')
assert BASE_GROUP in ('z', 'e')
PROVENANCE = json.loads((RUN / 'reference_provenance.json').read_text())
OBSERVED_FRAMES = PROVENANCE['observed_frames']
SPARSE_FEATURES = Path(PROVENANCE['groups'][BASE_GROUP]['features'])
original_generate = sample_module.generate_samples
original_inbetween = motion_inbetweening.inbetween_sample_ode
audit = {
    'group': GROUP,
    'base_group': BASE_GROUP,
    'observed_frames': OBSERVED_FRAMES,
    'independent_sparse_features': str(SPARSE_FEATURES),
    'independent_sparse_features_sha256': hashlib.sha256(SPARSE_FEATURES.read_bytes()).hexdigest(),
    'official_sampler': 'same local fixed-step Euler sampler and arbitrary-keyframe in-loop root XZ net-displacement projection as previous D',
    'wrapper_changes': [
        'Ignore loader x1/GT; reconstruct x1 solely from the independent sparse observed-feature file.',
        'Zero every nonobserved and padding value before the ODE.',
        'Z keeps every observed physical velocity at zero; E inserts only the declared sparse-PCHIP estimate.',
        'Support arbitrary temporal keep indices and instrument every fixed-step denoise call.',
        'Project only unobserved root XZ velocities so integrated net displacement equals the two endpoint root positions.',
        'Read no intermediate root positions, hidden velocities, ground alignment, or full reference motion.',
    ],
    'denoise_calls': 0,
}


def _mean_std(cond, x):
    mean = cond['mean'].to(device=x.device, dtype=x.dtype)
    std = cond['std'].to(device=x.device, dtype=x.dtype)
    while mean.ndim < x.ndim:
        mean = mean.unsqueeze(-1)
        std = std.unsqueeze(-1)
    return mean, std


def _tensor_sha256(value):
    tensor = value.detach().contiguous().cpu().flatten()
    return hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()


def secure_generate(*args, **kwargs):
    x1 = kwargs.get('x1_known')
    mask = kwargs.get('keep_mask')
    assert x1 is not None and mask is not None
    assert x1.shape[0] == 1
    assert mask.shape == (1, 1, 1, x1.shape[-1]), (mask.shape, x1.shape)
    indices = torch.where(mask[0, 0, 0])[0].tolist()
    assert indices == OBSERVED_FRAMES, (indices, OBSERVED_FRAMES)
    assert int(mask.sum()) == len(OBSERVED_FRAMES)
    assert mask.dtype == torch.bool
    cond = kwargs['cond']
    mean, std = _mean_std(cond, x1)
    sparse_raw = np.load(SPARSE_FEATURES).astype(np.float64)
    sparse = torch.as_tensor(sparse_raw, device=x1.device, dtype=x1.dtype)
    assert sparse.shape[0] == len(OBSERVED_FRAMES)
    njoints = sparse.shape[1]
    observed = torch.zeros_like(x1)
    slot_mean = mean[0, :njoints, :, 0]
    slot_std = std[0, :njoints, :, 0]
    for row, frame in enumerate(OBSERVED_FRAMES):
        observed[0, :njoints, :, frame] = (sparse[row] - slot_mean) / slot_std
    assert torch.count_nonzero(observed * (~mask)) == 0
    physical_velocity = observed[:, :, 9:12, :] * std[:, :, 9:12, :] + mean[:, :, 9:12, :]
    physical_velocity = torch.where(mask, physical_velocity, torch.zeros_like(physical_velocity))
    if BASE_GROUP == 'z':
        assert float(physical_velocity.abs().max()) < 1e-6
    else:
        expected_velocity = torch.as_tensor(
            sparse_raw[:, :, 9:12], device=x1.device, dtype=x1.dtype)
        actual_velocity = physical_velocity[0, :njoints][:, :, OBSERVED_FRAMES].permute(2, 0, 1)
        assert float((actual_velocity - expected_velocity).abs().max()) < 1e-5
    kwargs['x1_known'] = observed
    audit.update({
        'resolved_keep_feature_indices': indices,
        'actual_output_pose_indices': indices,
        'mask_shape': list(mask.shape),
        'x1_shape': list(x1.shape),
        'nonkeep_nonzero_count': int(torch.count_nonzero(observed * (~mask))),
        'observed_max_abs_physical_velocity': float(physical_velocity.abs().max()),
        'observed_nonzero_physical_velocity_count': int(torch.count_nonzero(physical_velocity)),
        'condition_keys': sorted(cond.keys()),
        'condition_tensor_sha256': {
            key: _tensor_sha256(value) for key, value in sorted(cond.items())
            if torch.is_tensor(value)
        },
    })
    assert 'motion' not in cond and 'x1_known' not in cond
    out = Path(sample_args.output_dir) / 'inbetween'
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'observed_x1_normalized.npy', observed.detach().cpu().numpy())
    np.save(out / 'observed_x1_raw.npy', (observed * std + mean).detach().cpu().numpy())
    np.save(out / 'keep_mask.npy', mask.detach().cpu().numpy())
    result = original_generate(*args, **kwargs)
    audit['status'] = 'completed'
    (out / 'security_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return result


def audited_inbetween(sample_model, transport, cond, x1_known, keep_mask, motion_shape,
                      *, num_steps=50, device):
    t0, t1 = transport.check_interval(
        transport.train_eps, transport.sample_eps, sde=False, eval=True,
        reverse=False, last_step_size=0.0)
    eps = torch.randn(motion_shape, device=device)
    x = eps.clone()
    mean, std = _mean_std(cond, x)
    start = np.asarray(PROVENANCE['root_start_xyz'], dtype=np.float64)
    end = np.asarray(PROVENANCE['root_end_xyz'], dtype=np.float64)
    target_delta = torch.tensor((end - start)[[0, 2]], device=device, dtype=x.dtype).unsqueeze(0)
    free_velocity_frames = [i for i in range(motion_shape[-1] - 1) if i not in OBSERVED_FRAMES]
    audit['target_root_delta_world_xz'] = target_delta[0].tolist()
    audit['root_constraint_source'] = 'observed endpoint world root positions only'
    audit['projected_velocity_frames'] = free_velocity_frames
    out = Path(sample_args.output_dir) / 'inbetween'
    np.save(out / 'initial_noise.npy', eps.detach().cpu().numpy())
    audit['initial_noise_sha256'] = hashlib.sha256((out / 'initial_noise.npy').read_bytes()).hexdigest()
    from scipy.interpolate import PchipInterpolator
    known = np.load(SPARSE_FEATURES, allow_pickle=False)
    assert known.shape[0] == len(OBSERVED_FRAMES) and motion_shape[-1] == 60
    curve = PchipInterpolator(OBSERVED_FRAMES, known[:, 0, 1], extrapolate=False)(np.arange(60))
    assert np.isfinite(curve).all()
    normalized_height = (torch.as_tensor(curve, dtype=x.dtype, device=device) - mean[:, 0, 1]) / std[:, 0, 1]
    audit['root_y_channel'] = [0, 1]
    audit['root_y_method'] = 'PCHIP through five observed absolute Y values; on each ODE path projection with unchanged noise endpoint'
    audit['root_y_five_anchors'] = [[f, float(y)] for f,y in zip(OBSERVED_FRAMES, known[:, 0, 1])]
    audit['ode_t0_t1'] = [float(t0), float(t1)]
    np.save(out / 'root_y_target.npy', curve)
    projection_errors = []

    def replace(x_t, t_scalar):
        blend = (1.0 - t_scalar) * eps + t_scalar * x1_known
        result = torch.where(keep_mask, blend, x_t)
        height_path = (1.0 - t_scalar) * eps[:, 0, 1] + t_scalar * normalized_height
        result[:, 0, 1] = torch.where(keep_mask[:, 0, 0], result[:, 0, 1], height_path)
        raw = result * std + mean
        root = raw[:, 0].permute(0, 2, 1)
        rotations = rotation_6d_to_matrix_safe(root[:, :, 3:9])
        local_velocity = torch.zeros_like(root[:, :, :3])
        local_velocity[:, :, 0] = root[:, :, 9]
        local_velocity[:, :, 2] = root[:, :, 11]
        world_steps = torch.einsum(
            'btji,bti->btj', rotations[:, 1:].transpose(-1, -2), local_velocity[:, :-1])
        world_steps = world_steps[:, :, [0, 2]]
        predicted = world_steps.sum(dim=1)
        error = target_delta - predicted
        correction_world = torch.zeros((root.shape[0], 1, 3), device=device, dtype=x.dtype)
        correction_world[:, :, 0] = error[:, None, 0] / len(free_velocity_frames)
        correction_world[:, :, 2] = error[:, None, 1] / len(free_velocity_frames)
        correction_local = torch.einsum(
            'btij,btj->bti', rotations[:, torch.tensor(free_velocity_frames, device=device) + 1], correction_world)
        root[:, free_velocity_frames, 9] += correction_local[:, :, 0]
        root[:, free_velocity_frames, 11] += correction_local[:, :, 2]
        projected = raw.clone()
        projected[:, 0] = root.permute(0, 2, 1)
        result = (projected - mean) / std
        check_local = torch.zeros_like(root[:, :-1, :3])
        check_local[:, :, 0] = root[:, :-1, 9]
        check_local[:, :, 2] = root[:, :-1, 11]
        check_world = torch.einsum(
            'btji,bti->btj', rotations[:, 1:].transpose(-1, -2), check_local)
        projection_errors.append(float((check_world[:, :, [0, 2]].sum(1) - target_delta).abs().max()))
        result = torch.where(keep_mask, blend, result)
        result[:, :, 9:12] = torch.where(
            keep_mask, x1_known[:, :, 9:12], result[:, :, 9:12])
        return result

    x = replace(x, t0)
    ts = torch.linspace(t0, t1, num_steps + 1, device=device)
    for i in range(num_steps):
        t_cur = ts[i]
        t_next = ts[i + 1]
        expected = (1.0 - t_cur) * eps + t_cur * x1_known
        kept_error = float((x[:, :, :9] * keep_mask - expected[:, :, :9] * keep_mask).abs().max())
        assert kept_error < 2e-5, (i, kept_error)
        kept_velocity = (x * std + mean)[:, :, 9:12]
        target_velocity = (x1_known * std + mean)[:, :, 9:12]
        kept_velocity_error = float(torch.where(
            keep_mask, (kept_velocity - target_velocity).abs(),
            torch.zeros_like(kept_velocity)).max())
        assert kept_velocity_error < 2e-5, (i, kept_velocity_error)
        assert torch.count_nonzero(x1_known * (~keep_mask)) == 0
        if i == 0 or i == num_steps - 1 or i % 10 == 0:
            print(
                f'OBSERVATION_AUDIT step={i} frames={OBSERVED_FRAMES} '
                f'nonkeep_x1_nonzero=0 kept_path_error={kept_error:.3g}', flush=True)
        t_batch = torch.full((x.size(0),), t_cur.item(), device=device, dtype=x.dtype)
        velocity = sample_model(x, t_batch, cond=cond)
        audit['denoise_calls'] += 1
        x = x + (t_next - t_cur) * velocity
        x = replace(x, t_next)
    audit['num_ode_steps'] = num_steps
    audit['max_root_projection_error_world_xz'] = max(projection_errors)
    audit['final_root_projection_error_world_xz'] = projection_errors[-1]
    return x


sample_module.generate_samples = secure_generate
motion_inbetweening.inbetween_sample_ode = audited_inbetween
sample_args = tyro.cli(InferenceArgs)
out = Path(sample_args.output_dir)
out.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
performance = {
    'arguments': vars(sample_args),
    'keyframe_group': GROUP,
    'torch_version': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'started_unix': time.time(),
}
try:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sample_module.main(sample_args)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    performance['status'] = 'completed'
except Exception as exc:
    performance['status'] = 'failed'
    performance['error'] = repr(exc)
    performance['traceback'] = traceback.format_exc()
    raise
finally:
    performance['elapsed_seconds'] = time.perf_counter() - started
    if torch.cuda.is_available():
        performance['torch_max_memory_allocated_bytes'] = int(torch.cuda.max_memory_allocated())
        performance['torch_max_memory_reserved_bytes'] = int(torch.cuda.max_memory_reserved())
        performance['torch_max_memory_allocated_mib'] = torch.cuda.max_memory_allocated() / 1024**2
        performance['torch_max_memory_reserved_mib'] = torch.cuda.max_memory_reserved() / 1024**2
    performance['finished_unix'] = time.time()
    (out / 'performance.json').write_text(json.dumps(performance, indent=2, default=str), encoding='utf-8')
    print('PERFORMANCE', json.dumps({k: v for k, v in performance.items() if k != 'arguments'}))
