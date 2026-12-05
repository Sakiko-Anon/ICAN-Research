"""One external-motion Smoke Test using the official UniMate sampler."""

import hashlib
import inspect
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path("/mnt/d/Projects/SSH/ican/unimate/UniMate_Local")
OFFICIAL = LOCAL / "UniMate"
EXP = OFFICIAL / "outputs/unimate_uniml3d_f60_v3"
OUT = ROOT / "intermediate/smoke"
PROMPT = "An object raises its left arm and lowers it."
SEED = 42
TOL = 1e-5
RIG = "Art_TohsakaRin_00_simplified"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(status):
    sys.path.insert(0, str(OFFICIAL))
    import numpy as np
    import torch
    from accelerate.utils import set_seed
    from unimate.configs.schema import MainConfig
    from unimate.dataset.conditioning import create_sample_condition
    from unimate.dataset.factory import create_skeleton_dataset
    from unimate.inference.generate import generate_samples
    from unimate.inference.motion_inbetweening import inbetween_sample_ode
    from unimate.inference.sample import (
        _build_diffusion, _encode_prompt, _load_checkpoint, _make_text_encoder,
        _release_gpu,
    )
    from unimate.models.factory import create_model

    config = MainConfig.from_json(EXP / "config.json")
    frames = config.dataset.max_motion_length
    steps = inspect.signature(inbetween_sample_ode).parameters["num_steps"].default
    cfg = config.sampling.cfg_scale
    if (frames, steps, cfg, config.training.diff_model) != (60, 50, 3.0, "flow"):
        raise ValueError("The official config or sampler differs from the requested settings")

    source = ROOT / "intermediate/m3/motion_features_normalized.npy"
    features = np.load(source, allow_pickle=False)
    rig_path = LOCAL / "assets/tohsaka_rin/tohsaka_rin/cond.npy"
    rig = np.load(rig_path, allow_pickle=True).item()[RIG]
    names = list(rig["joint_names"])
    if features.shape != (370, len(names), config.dataset.feature_len):
        raise ValueError(f"Unexpected M3 shape {features.shape}")
    with np.load(ROOT / "intermediate/m3/canonical_motion.npz") as canonical:
        if canonical["joint_names"].tolist() != names:
            raise ValueError("M3 and official condition joint order differ")
        fps = float(canonical["fps"])
    if fps != 30:
        raise ValueError(f"Expected 30 FPS, got {fps}")

    start = (len(features) - frames) // 2
    end = start + frames
    window = features[start:end]
    shape = (1, config.dataset.max_joints, config.dataset.feature_len, frames)
    x1 = np.zeros(shape, dtype=np.float32)
    x1[0, :len(names)] = window.transpose(1, 2, 0)
    if not np.isfinite(x1).all():
        raise ValueError("External input contains nonfinite features")

    # Root X/Z positions are structural zeros. Root facing and height are M2
    # torso estimates. The spine's local rotations are T-pose priors.
    constraints = [
        ("Root_M", [1, 3, 4, 5, 6, 7, 8], "torso height and 6D facing estimate"),
        ("Wrist_L", [0, 1, 2], "position from estimated Clean-arm-center proxy"),
    ]
    mask = np.zeros(shape, dtype=bool)
    inventory = []
    for joint, channels, basis in constraints:
        joint_index = names.index(joint)
        mask[0, joint_index, channels, :] = True
        inventory.append(dict(joint=joint, joint_index=joint_index,
                              channels=channels, basis=basis))
    write_json(OUT / "constraint_inventory.json", [
        dict(window_frame=offset, feature_frame=index, kept=inventory,
             kept_channels=int(mask[..., offset].sum()))
        for offset, index in enumerate(range(start, end))
    ])
    np.save(OUT / "x1_known_slice.npy", window, allow_pickle=False)
    np.save(OUT / "x1_known.npy", x1, allow_pickle=False)
    np.save(OUT / "keep_mask.npy", mask, allow_pickle=False)
    hashes = {"m3_normalized_input": sha256(source)}
    for name in ("x1_known_slice", "x1_known", "keep_mask"):
        hashes[name] = sha256(OUT / f"{name}.npy")
    write_json(OUT / "hashes.json", hashes)
    status.update(window_start=start, window_end=end - 1, fps=fps, cfg=cfg,
                  ode="fixed-step Euler", ode_steps=steps,
                  input_shape=list(window.shape), tensor_shape=list(shape),
                  kept_elements=int(mask.sum()), hashes=hashes)
    print(f"Window [{start}, {end}), FPS={fps}, shape={shape}, kept={mask.sum()}")

    checkpoint = EXP / "checkpoints/checkpoint_step_150000.pt"
    stats = EXP / "dataset_stats.npy"
    if not checkpoint.is_file() or not stats.is_file():
        raise FileNotFoundError(f"Required checkpoint or stats absent under {EXP}")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_name(device) != status["gpu_name"]:
        raise RuntimeError("CUDA device differs from the GPU precheck")
    torch.cuda.reset_peak_memory_stats(device)
    status["gpu_work_started"] = True
    set_seed(SEED)
    dataset = create_skeleton_dataset(config.dataset, config.model, str(stats))
    stats_key = dataset.motion_dataset.add_cond_object(RIG, rig, "objaverse")
    if stats_key != "objaverse":
        raise ValueError(f"Unexpected stats key: {stats_key}")
    encoder = _make_text_encoder(config, device)
    caption = _encode_prompt(encoder, PROMPT)
    del encoder
    _release_gpu()
    reference, condition = create_sample_condition(
        config, dataset, test_case_captions=[(RIG, PROMPT, caption)]
    )
    if tuple(reference.shape) != shape or condition["n_joints"].item() != len(names):
        raise ValueError("Official condition and external tensor shapes differ")
    condition = {key: value.to(device) if torch.is_tensor(value) else value
                 for key, value in condition.items()}
    diffusion, sampler = _build_diffusion(config)
    model = create_model(config.dataset, config.model)
    _load_checkpoint(model, str(checkpoint), config)
    model.to(device).eval()

    x1_tensor = torch.from_numpy(x1).to(device)
    mask_tensor = torch.from_numpy(mask).to(device)
    torch.cuda.synchronize(device)
    inference_started = time.perf_counter()
    status["generation_calls"] = 1
    with torch.inference_mode():
        generated = generate_samples(
            model, condition, shape, config.training.diff_model, diffusion,
            gen_diffusion=sampler, device=device, cfg_scale=cfg,
            x1_known=x1_tensor, keep_mask=mask_tensor,
        )
    torch.cuda.synchronize(device)
    status["generation_elapsed_s"] = time.perf_counter() - inference_started
    status["output_device"] = str(generated.device)
    output = generated.cpu().numpy()
    np.save(OUT / "output_features.npy", output, allow_pickle=False)
    hashes["output_features"] = sha256(OUT / "output_features.npy")
    write_json(OUT / "hashes.json", hashes)
    status.update(output_shape=list(output.shape),
                  nan_count=int(np.isnan(output).sum()),
                  inf_count=int(np.isinf(output).sum()))
    status["has_nan_or_inf"] = bool(status["nan_count"] or status["inf_count"])
    if output.shape != shape or not generated.is_cuda:
        raise ValueError("Official output shape or device failed acceptance")
    error = np.max(np.abs(output[mask] - x1[mask]))
    status["official_kept_channel_abs_max"] = float(error) if np.isfinite(error) else None
    if status["has_nan_or_inf"] or not np.isfinite(error) or error >= TOL:
        raise ValueError(f"Output acceptance failed, kept-channel max error={error}")
    status["status"] = "PASS"


def main():
    started = time.perf_counter()
    precheck = json.loads((ROOT / "logs/gpu_precheck.json").read_text())
    status = dict(stage="Smoke Test", status="BLOCKED", invocation=precheck["invocation"],
                  cuda_available=precheck["cuda_available"], gpu_name=precheck["gpu_name"],
                  nvidia_smi_summary=precheck, window_start=None, window_end=None,
                  official_kept_channel_abs_max=None, kept_tol=TOL, has_nan_or_inf=None,
                  seed=SEED, prompt=PROMPT, gpu_work_started=False,
                  full_32_runs_started=False, generation_calls=0, peak_vram=None)
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        if precheck["gate"] != "PROCEED":
            raise RuntimeError("GPU precheck did not authorize sampling")
        run(status)
    except Exception as exc:
        traceback.print_exc()
        status["error"] = f"{type(exc).__name__}: {exc}"
        if status["generation_calls"]:
            status["status"] = "FAIL"
    finally:
        if status["gpu_work_started"]:
            import torch
            status["peak_vram"] = dict(
                source="torch.cuda", allocated_bytes=torch.cuda.max_memory_allocated(0),
                reserved_bytes=torch.cuda.max_memory_reserved(0))
        status["elapsed_s"] = time.perf_counter() - started
        status["time"] = datetime.now().astimezone().isoformat(timespec="seconds")
        write_json(ROOT / "logs/smoke_status.json", status)
        print(json.dumps(status, indent=2))
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[status["status"]]


if __name__ == "__main__":
    sys.exit(main())
