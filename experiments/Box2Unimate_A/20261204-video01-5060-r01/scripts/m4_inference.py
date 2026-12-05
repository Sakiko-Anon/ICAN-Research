"""Formal M4 sampling. Each generation is serialized in one CUDA process."""

import inspect
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from external_inference import EXP, LOCAL, OFFICIAL, PROMPT, RIG, ROOT, TOL, sha256, write_json

OUT = ROOT / "intermediate/m4"
STATUS = ROOT / "logs/m4_status.json"
SEEDS = (42, 43)
MODES = ("dense", "sparse")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="milliseconds")


def peak(torch):
    return dict(allocated_bytes=torch.cuda.max_memory_allocated(0),
                reserved_bytes=torch.cuda.max_memory_reserved(0))


def prepare_windows(features, names, shape, source):
    frames = shape[-1]
    stride = frames - 15
    root = names.index("Root_M")
    wrist = names.index("Wrist_L")
    torso_channels = [1, 3, 4, 5, 6, 7, 8]
    source_hash = sha256(source)
    windows = []
    coverage = set()
    for index, start in enumerate(range(0, len(features), stride)):
        valid = features[start:start + frames]
        end = start + len(valid) - 1
        real_frames = np.arange(start, end + 1)
        keys = np.unique(np.r_[start, real_frames[real_frames % 8 == 0], end])
        x1 = np.zeros(shape, dtype=np.float32)
        padded = np.pad(valid, ((0, frames - len(valid)), (0, 0), (0, 0)), mode="edge")
        x1[0, :len(names)] = padded.transpose(1, 2, 0)
        if not np.isfinite(x1).all():
            raise ValueError("Nonfinite normalized input")
        for mode in MODES:
            folder = OUT / "inputs" / mode / f"window_{index + 1:02d}"
            folder.mkdir(parents=True)
            wrist_frames = real_frames if mode == "dense" else keys
            mask = np.zeros(shape, dtype=bool)
            mask[0, root, torso_channels, :len(valid)] = True
            mask[0, wrist, :3, wrist_frames - start] = True
            np.save(folder / "x1_known.npy", x1, allow_pickle=False)
            np.save(folder / "keep_mask.npy", mask, allow_pickle=False)
            saved_input = np.load(folder / "x1_known.npy", allow_pickle=False)
            saved_mask = np.load(folder / "keep_mask.npy", allow_pickle=False)
            observed = np.flatnonzero(saved_mask[0, root, 1])
            if (not np.array_equal(saved_input, x1)
                    or not np.array_equal(saved_mask, mask)
                    or not np.array_equal(observed, np.arange(len(valid)))
                    or saved_mask[..., len(valid):].any()):
                raise ValueError(f"Invalid saved inputs at {folder}")
            hashes = dict(m3_normalized_input=source_hash,
                          x1_known=sha256(folder / "x1_known.npy"),
                          keep_mask=sha256(folder / "keep_mask.npy"))
            inventory = dict(
                window=index + 1, mode=mode, start=start + int(observed[0]),
                end=start + int(observed[-1]), padding=shape[-1] - len(observed),
                valid_frames=len(observed), shape=list(saved_input.shape),
                constraints=[
                    dict(joint="Root_M", joint_index=root, channels=torso_channels,
                         basis="M2 torso height and 6D facing", feature_frames=real_frames.tolist()),
                    dict(joint="Wrist_L", joint_index=wrist, channels=[0, 1, 2],
                         basis="Estimated Clean-arm-center proxy", feature_frames=wrist_frames.tolist()),
                ],
                kept_elements=int(saved_mask.sum()), hashes=hashes,
                directory=str(folder.relative_to(ROOT)),
                frames=[
                    dict(window_frame=k, feature_frame=start + k if k < len(valid) else None,
                         input_source_frame=min(start + k, end),
                         kept_channels=int(saved_mask[..., k].sum()))
                    for k in range(frames)
                ],
            )
            write_json(folder / "constraint_inventory.json", inventory)
            windows.append(inventory)
        coverage.update(real_frames.tolist())
        if end == len(features) - 1:
            break
    if len(windows) != 16 or coverage != set(range(len(features))):
        raise ValueError("Expected eight windows per mode with complete real-frame coverage")
    for dense, sparse in zip(windows[::2], windows[1::2]):
        if dense["hashes"]["keep_mask"] == sparse["hashes"]["keep_mask"]:
            raise ValueError("Dense and Sparse masks must differ")
    return windows


def run_one(torch, generate_samples, model, condition, diffusion, sampler, config,
            device, window, seed, status):
    folder = OUT / window["mode"] / f"seed_{seed}" / f"window_{window['window']:02d}"
    folder.mkdir(parents=True)
    run = dict(mode=window["mode"], seed=seed, window=window["window"], start=window["start"],
               end=window["end"], padding=window["padding"], prompt=PROMPT,
               sampling=status["sampling"], start_time=now(), status="FAIL",
               directory=str(folder.relative_to(ROOT)), generation_called=False)
    status["runs"].append(run)
    label = f"{run['mode']} seed={seed} window={run['window']:02d}"
    print(f"RUN_START {run['start_time']} {label}")
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        inputs = ROOT / window["directory"]
        x1 = np.load(inputs / "x1_known.npy", allow_pickle=False)
        mask = np.load(inputs / "keep_mask.npy", allow_pickle=False)
        np.save(folder / "x1_known.npy", x1, allow_pickle=False)
        np.save(folder / "keep_mask.npy", mask, allow_pickle=False)
        write_json(folder / "constraint_inventory.json", window)
        hashes = dict(window["hashes"])
        for name in ("x1_known", "keep_mask"):
            if sha256(folder / f"{name}.npy") != hashes[name]:
                raise ValueError(f"Input hash mismatch: {name}")
        run.update(hashes=hashes, tensor_shape=list(x1.shape))
        write_json(folder / "hashes.json", hashes)
        x1_tensor = torch.from_numpy(x1).to(device)
        mask_tensor = torch.from_numpy(mask).to(device)

        from accelerate.utils import set_seed
        set_seed(seed)
        torch.cuda.synchronize(device)
        generation_started = time.perf_counter()
        run["generation_called"] = True
        with torch.inference_mode():
            result = generate_samples(
                model, condition, x1.shape, config.training.diff_model, diffusion,
                gen_diffusion=sampler, device=device, cfg_scale=config.sampling.cfg_scale,
                x1_known=x1_tensor, keep_mask=mask_tensor,
            )
        torch.cuda.synchronize(device)
        run["generation_elapsed_s"] = time.perf_counter() - generation_started
        output = result.cpu().numpy()
        np.save(folder / "output_features.npy", output, allow_pickle=False)
        hashes["output_features"] = sha256(folder / "output_features.npy")
        write_json(folder / "hashes.json", hashes)
        run.update(output_shape=list(output.shape), output_device=str(result.device),
                   nan_count=int(np.isnan(output).sum()), inf_count=int(np.isinf(output).sum()))
        if output.shape != x1.shape or result.device != device:
            raise ValueError("Official output shape or device mismatch")
        error = float(np.max(np.abs(output[mask] - x1[mask])))
        run["kept_abs_max"] = error if np.isfinite(error) else None
        if run["nan_count"] or run["inf_count"] or not np.isfinite(error) or error >= TOL:
            raise ValueError(f"Output verification failed with kept-channel error {error}")
        run["status"] = "PASS"
    except Exception as exc:
        run["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        run.update(end_time=now(), elapsed_s=time.perf_counter() - started, peak_vram=peak(torch))
        write_json(folder / "run.json", run)
        write_json(STATUS, status)
        print(f"RUN_END {run['end_time']} {label} status={run['status']} "
              f"elapsed_s={run['elapsed_s']:.3f} kept_abs_max={run.get('kept_abs_max')}")


def gpu_gate(status, torch):
    precheck = json.loads((ROOT / "logs/gpu_precheck_m4.json").read_text())
    query = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    status["gpu"] = dict(precheck=precheck, gate_time=now(), devices=names,
                         compute_query_exit=query.returncode,
                         compute_processes=query.stdout.strip(), stderr=query.stderr.strip())
    return (precheck["cuda"] and not precheck["compute_query_exit"]
            and not precheck["compute_processes"] and torch.cuda.is_available()
            and names == precheck["devices"] and len(names) == 1 and "RTX 5060" in names[0]
            and not query.returncode and not query.stdout.strip())


def run_experiment(status, torch):
    sys.path.insert(0, str(OFFICIAL))
    from unimate.configs.schema import MainConfig
    from unimate.dataset.conditioning import create_sample_condition
    from unimate.dataset.factory import create_skeleton_dataset
    from unimate.inference.generate import generate_samples
    from unimate.inference.motion_inbetweening import inbetween_sample_ode
    from unimate.inference.sample import (
        _build_diffusion, _encode_prompt, _load_checkpoint, _make_text_encoder, _release_gpu,
    )
    from unimate.models.factory import create_model
    from m4_linear import linear_baseline

    config_path = EXP / "config.json"
    config = MainConfig.from_json(config_path)
    steps = inspect.signature(inbetween_sample_ode).parameters["num_steps"].default
    frames = config.dataset.max_motion_length
    if (frames, steps, config.sampling.cfg_scale, config.training.diff_model) != (60, 50, 3.0, "flow"):
        raise ValueError("Official config or sampler differs from M4 settings")
    source = ROOT / "intermediate/m3/motion_features_normalized.npy"
    features = np.load(source, allow_pickle=False)
    rig_path = LOCAL / "assets/tohsaka_rin/tohsaka_rin/cond.npy"
    rig = np.load(rig_path, allow_pickle=True).item()[RIG]
    names = list(rig["joint_names"])
    with np.load(ROOT / "intermediate/m3/canonical_motion.npz") as motion:
        fps = float(motion["fps"])
        if motion["joint_names"].tolist() != names:
            raise ValueError("Official cond and canonical M3 joint order differ")
    shape = (1, config.dataset.max_joints, config.dataset.feature_len, frames)
    if fps != 30 or shape != (1, 71, 12, 60) or features.shape != (370, 22, 12):
        raise ValueError("Unexpected M3, FPS or official model dimensions")

    checkpoint = EXP / "checkpoints/checkpoint_step_150000.pt"
    stats = EXP / "dataset_stats.npy"
    status["sampling"] = dict(cfg=3.0, ode="fixed-step Euler", steps=steps, batch=1,
                              fps=fps, window=frames, overlap=15, stride=frames - 15,
                              shape=list(shape), config=str(config_path), checkpoint=str(checkpoint),
                              stats_key="objaverse", prompt=PROMPT,
                              seed_policy="Reset the specified seed before each window")
    windows = prepare_windows(features, names, shape, source)
    status["windows"] = windows
    status["linear_baseline"] = linear_baseline(ROOT, OUT, windows, features, names)
    write_json(STATUS, status)

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    dataset = create_skeleton_dataset(config.dataset, config.model, str(stats))
    if dataset.motion_dataset.add_cond_object(RIG, rig, "objaverse") != "objaverse":
        raise ValueError("Unexpected official stats key")
    encoder = _make_text_encoder(config, device)
    caption = _encode_prompt(encoder, PROMPT)
    del encoder
    _release_gpu()
    reference, condition = create_sample_condition(
        config, dataset, test_case_captions=[(RIG, PROMPT, caption)]
    )
    if tuple(reference.shape) != shape or condition["n_joints"].item() != len(names):
        raise ValueError("Official condition shape mismatch")
    condition = {key: val.to(device) if torch.is_tensor(val) else val for key, val in condition.items()}
    diffusion, sampler = _build_diffusion(config)
    model = create_model(config.dataset, config.model)
    _load_checkpoint(model, str(checkpoint), config)
    model.to(device).eval()
    torch.cuda.synchronize(device)
    status["setup_peak_vram"] = peak(torch)

    for mode in MODES:
        for seed in SEEDS:
            for window in windows:
                if window["mode"] == mode:
                    run_one(torch, generate_samples, model, condition, diffusion, sampler,
                            config, device, window, seed, status)


def main():
    import torch

    started = time.perf_counter()
    status = dict(stage="M4", status="RUNNING", start_time=now(), expected_runs=32,
                  runs=[], linear_baseline={"status": "NOT_STARTED"}, m5_plus_started=False,
                  kept_tolerance=TOL)
    try:
        if not gpu_gate(status, torch):
            status.update(status="BLOCKED", error="GPU visibility or competing compute gate failed")
        else:
            write_json(STATUS, status)
            run_experiment(status, torch)
            if len(status["runs"]) != status["expected_runs"]:
                raise ValueError("Official run count differs from the M4 plan")
            status["status"] = "PASS"
    except Exception as exc:
        traceback.print_exc()
        status.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
    finally:
        completed = sum(run["status"] == "PASS" for run in status["runs"])
        attempted_generations = sum(run["generation_called"] for run in status["runs"])
        status.update(end_time=now(), total_elapsed_s=time.perf_counter() - started,
                      completed_runs=completed, generation_calls=attempted_generations,
                      failed_runs=len(status["runs"]) - completed,
                      all_32_completed=completed == 32,
                      process_exit={"PASS": 0, "FAIL": 1, "BLOCKED": 2}[status["status"]])
        write_json(STATUS, status)
    return status["process_exit"]


if __name__ == "__main__":
    sys.exit(main())
