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
MODE = os.environ.get('KEYFRAME_MODE', 'raw')
CASE = os.environ.get('KEYFRAME_CASE', '')
assert MODE in ('raw', 'aligned', 'text')
original_generate = sample_module.generate_samples
original_inbetween = motion_inbetweening.inbetween_sample_ode
audit = {
    'mode': MODE,
    'case': CASE,
    'official_sampler': 'unimate.inference.motion_inbetweening.inbetween_sample_ode',
    'wrapper_changes': [
        'Ignore loader GT values; build x1 solely from the independent two-endpoint feature file.',
        'Zero every non-keep and padding value before the ODE.',
        'Set both observed endpoint physical velocity channels to zero using cond mean/std.',
        'Assert temporal keep indices are exactly feature slots 0 and 59.',
        'Instrument every fixed-step denoise call and verify the kept replacement path.',
    ],
    'denoise_calls': 0,
}
if MODE == 'aligned':
    audit['wrapper_changes'].append(
        'During every ODE replacement, project only unobserved root XZ velocity slots 1..58 '
        'so their integrated net world displacement equals the two endpoint root positions. '
        'No intermediate root positions or velocities are read. Observed slots 0 and 59 stay zero.'
    )
    audit['official_sampler'] = 'minimal local copy of official fixed-step Euler sampler plus in-loop root net-displacement projection'


def _mean_std(cond, x):
    mean = cond['mean'].to(device=x.device, dtype=x.dtype)
    std = cond['std'].to(device=x.device, dtype=x.dtype)
    while mean.ndim < x.ndim:
        mean = mean.unsqueeze(-1)
        std = std.unsqueeze(-1)
    return mean, std


def secure_generate(*args, **kwargs):
    x1 = kwargs.get('x1_known')
    mask = kwargs.get('keep_mask')
    if x1 is None and mask is None:
        audit['mode'] = 'text'
        return original_generate(*args, **kwargs)
    assert x1 is not None and mask is not None
    assert x1.shape[0] == 1, 'This minimal experiment wrapper is intentionally batch-size one.'
    assert MODE in ('raw', 'aligned')
    assert mask.shape == (x1.shape[0], 1, 1, x1.shape[-1]), (mask.shape, x1.shape)
    indices = torch.where(mask[0, 0, 0])[0].tolist()
    assert indices == [0, x1.shape[-1] - 1], indices
    assert int(mask.sum()) == 2 * x1.shape[0]
    assert mask.dtype == torch.bool
    cond = kwargs['cond']
    mean, std = _mean_std(cond, x1)
    endpoint_case = CASE.removesuffix('_cf')
    endpoint_raw = np.load(RUN / f'references/{endpoint_case}_endpoint_features.npy')
    endpoint_tensor = torch.as_tensor(endpoint_raw, device=x1.device, dtype=x1.dtype)
    njoints = endpoint_tensor.shape[1]
    observed = torch.zeros_like(x1)
    endpoint_mean = mean[0, :njoints, :, 0]
    endpoint_std = std[0, :njoints, :, 0]
    observed[0, :njoints, :, 0] = (endpoint_tensor[0] - endpoint_mean) / endpoint_std
    observed[0, :njoints, :, -1] = (endpoint_tensor[1] - endpoint_mean) / endpoint_std
    zero_velocity = -mean / std
    observed[:, :, 9:12, :] = torch.where(
        mask, zero_velocity[:, :, 9:12, :], observed[:, :, 9:12, :])
    assert torch.count_nonzero(observed * (~mask)) == 0
    physical_zero = observed[:, :, 9:12, :] * std[:, :, 9:12, :] + mean[:, :, 9:12, :]
    physical_zero = torch.where(mask, physical_zero, torch.zeros_like(physical_zero))
    assert float(physical_zero.abs().max()) < 1e-6
    kwargs['x1_known'] = observed
    audit['resolved_keep_feature_indices'] = indices
    audit['actual_output_pose_indices'] = indices
    audit['mask_shape'] = list(mask.shape)
    audit['x1_shape'] = list(x1.shape)
    audit['nonkeep_nonzero_count'] = int(torch.count_nonzero(observed * (~mask)))
    audit['endpoint_max_abs_physical_velocity'] = float(physical_zero.abs().max())
    audit['condition_keys'] = sorted(cond.keys())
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
    if MODE == 'raw':
        # Keep the exact official arithmetic; checks below do not mutate x.
        pass
    t0, t1 = transport.check_interval(
        transport.train_eps, transport.sample_eps, sde=False, eval=True,
        reverse=False, last_step_size=0.0)
    eps = torch.randn(motion_shape, device=device)
    x = eps.clone()
    mean, std = _mean_std(cond, x)
    target_delta = None
    projection_errors = []
    if MODE == 'aligned':
        provenance = json.loads((RUN / 'reference_provenance.json').read_text())
        case = CASE.removesuffix('_cf')
        entry = provenance['cases'][case]
        start = np.asarray(entry['root_start_xyz'], dtype=np.float64)
        end = np.asarray(entry['root_end_xyz'], dtype=np.float64)
        target_delta = torch.tensor(
            (end - start)[[0, 2]], device=device, dtype=x.dtype).unsqueeze(0)
        audit['target_root_delta_world_xz'] = target_delta[0].tolist()
        audit['root_constraint_source'] = 'two endpoint world root positions only'

    def replace(x_t, t_scalar):
        blend = (1.0 - t_scalar) * eps + t_scalar * x1_known
        result = torch.where(keep_mask, blend, x_t)
        if MODE == 'raw':
            return result
        raw = result * std + mean
        root = raw[:, 0].permute(0, 2, 1)
        rotations = rotation_6d_to_matrix_safe(root[:, :, 3:9])
        local_velocity = torch.zeros_like(root[:, :, :3])
        local_velocity[:, :, 0] = root[:, :, 9]
        local_velocity[:, :, 2] = root[:, :, 11]
        world_steps = torch.einsum(
            'btji,bti->btj', rotations[:, 1:].transpose(-1, -2), local_velocity[:, :-1])
        # Root linear velocity at feature t is expressed in destination facing t+1.
        world_steps = world_steps[:, :, [0, 2]]
        predicted = world_steps.sum(dim=1)
        error = target_delta - predicted
        free_count = world_steps.shape[1] - 1
        assert free_count == 58
        correction_world = torch.zeros((root.shape[0], 1, 3), device=device, dtype=x.dtype)
        correction_world[:, :, 0] = error[:, None, 0] / free_count
        correction_world[:, :, 2] = error[:, None, 1] / free_count
        correction_local = torch.einsum(
            'btij,btj->bti', rotations[:, 2:], correction_world)
        root[:, 1:-1, 9] += correction_local[:, :, 0]
        root[:, 1:-1, 11] += correction_local[:, :, 2]
        root[:, 0, 9:12] = 0.0
        root[:, -1, 9:12] = 0.0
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
            keep_mask, -mean[:, :, 9:12] / std[:, :, 9:12], result[:, :, 9:12])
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
        kept_velocity_error = float(torch.where(
            keep_mask, kept_velocity.abs(), torch.zeros_like(kept_velocity)).max())
        if MODE == 'aligned':
            assert kept_velocity_error < 2e-5, (i, kept_velocity_error)
        assert torch.count_nonzero(x1_known * (~keep_mask)) == 0
        if i == 0 or i == num_steps - 1 or i % 10 == 0:
            print(
                f'OBSERVATION_AUDIT step={i} keep_feature_indices=[0,59] '
                f'nonkeep_x1_nonzero=0 kept_path_error={kept_error:.3g}', flush=True)
        t_batch = torch.full((x.size(0),), t_cur.item(), device=device, dtype=x.dtype)
        velocity = sample_model(x, t_batch, cond=cond)
        audit['denoise_calls'] += 1
        x = x + (t_next - t_cur) * velocity
        x = replace(x, t_next)
    audit['num_ode_steps'] = num_steps
    audit['max_root_projection_error_world_xz'] = max(projection_errors, default=0.0)
    audit['final_root_projection_error_world_xz'] = projection_errors[-1] if projection_errors else None
    return x


sample_module.generate_samples = secure_generate
motion_inbetweening.inbetween_sample_ode = audited_inbetween
sample_args = tyro.cli(InferenceArgs)
out = Path(sample_args.output_dir)
out.mkdir(parents=True, exist_ok=True)
started = time.perf_counter()
performance = {
    'arguments': vars(sample_args),
    'keyframe_mode': MODE,
    'keyframe_case': CASE,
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
