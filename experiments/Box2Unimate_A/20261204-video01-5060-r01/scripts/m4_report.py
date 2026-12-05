"""Verify saved M4 inputs and outputs, then write the formal report."""

import json
import re
import traceback

import numpy as np

from external_inference import ROOT, TOL, sha256, write_json

LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"
MODES = ("dense", "sparse")
SEEDS = (42, 43)
MIB = 1024**2


def load_json(path):
    return json.loads(path.read_text())


def verify(status, raw):
    runs = status["runs"]
    if status["status"] == "BLOCKED":
        assert not runs and "window=" not in raw
        return

    source = ROOT / "intermediate/m3/motion_features_normalized.npy"
    features = np.load(source, allow_pickle=False)
    source_hash = sha256(source)
    with np.load(ROOT / "intermediate/m3/canonical_motion.npz", allow_pickle=False) as motion:
        names = list(motion["joint_names"])
        canonical_positions = motion["global_positions"]
    root, shoulder, elbow, wrist = map(names.index, ("Root_M", "Shoulder_L", "Elbow_L", "Wrist_L"))
    covered = set()
    windows = {(w["mode"], w["window"]): w for w in status.get("windows", [])}
    for (mode, i), entry in windows.items():
        directory = ROOT / entry["directory"]
        x1 = np.load(directory / "x1_known.npy", allow_pickle=False)
        mask = np.load(directory / "keep_mask.npy", allow_pickle=False)
        assert load_json(directory / "constraint_inventory.json") == entry
        assert x1.dtype == np.float32 and mask.dtype == np.bool_
        assert x1.shape == mask.shape == (1, 71, 12, 60)
        start, end = entry["start"], entry["end"]
        frames = np.arange(start, end + 1)
        valid = int(mask[0, root, 1].sum())
        assert start == (i - 1) * 45 and valid == len(frames) and entry["padding"] == 60 - valid
        assert np.array_equal(x1[0, :22, :, :valid], features[frames].astype(np.float32).transpose(1, 2, 0))
        assert not x1[:, 22:].any()
        assert np.array_equal(x1[..., valid:], np.repeat(x1[..., valid - 1:valid], 60 - valid, axis=-1))
        keys = frames if mode == "dense" else np.unique(np.r_[start, frames[frames % 8 == 0], end])
        expected = np.zeros_like(mask)
        expected[0, root, [1, 3, 4, 5, 6, 7, 8], :valid] = True
        expected[0, wrist, :3, keys - start] = True
        assert np.array_equal(expected, mask)
        assert entry["constraints"][1]["feature_frames"] == keys.tolist()
        assert entry["kept_elements"] == int(mask.sum())
        hashes = entry["hashes"]
        assert hashes["m3_normalized_input"] == source_hash
        assert hashes["x1_known"] == sha256(directory / "x1_known.npy")
        assert hashes["keep_mask"] == sha256(directory / "keep_mask.npy")
        other_mode = "sparse" if mode == "dense" else "dense"
        assert hashes["keep_mask"] != windows[other_mode, i]["hashes"]["keep_mask"]
        covered.update(frames.tolist())
    if windows:
        assert len(windows) == 16 and covered == set(range(len(features)))

    baseline = status["linear_baseline"]
    if baseline["status"] == "PASS":
        assert len(baseline["windows"]) == 8
        for entry in baseline["windows"]:
            sparse = windows["sparse", entry["window"]]
            base_file = ROOT / entry["file"]
            assert entry["sparse_mask_hash"] == sparse["hashes"]["keep_mask"]
            assert sha256(base_file) == entry["sha256"]
            with np.load(base_file, allow_pickle=False) as saved:
                pose, keys = saved["global_positions"], saved["keyframes"]
                frames = saved["feature_frames"]
                assert np.isfinite(pose).all()
                assert frames.tolist() == list(range(sparse["start"], sparse["end"] + 1))
                assert keys.tolist() == sparse["constraints"][1]["feature_frames"] == entry["keyframes"]
                key_positions = canonical_positions[keys, wrist]
                assert np.array_equal(saved["observed_wrist_keyframe_positions"], key_positions)
                expected_target = np.stack([np.interp(frames, keys, axis) for axis in key_positions.T], axis=1)
                assert np.array_equal(saved["wrist_linear_target"], expected_target)
                length = np.linalg.norm(pose[:, [elbow, wrist]] - pose[:, [shoulder, elbow]], axis=-1)
                np.testing.assert_allclose(length, np.broadcast_to(
                    [baseline["upper_arm_length"], baseline["forearm_length"]], length.shape),
                    rtol=0, atol=1e-7)

    expected_runs = [(mode, seed, i) for mode in MODES for seed in SEEDS for i in range(1, 9)]
    assert [(r["mode"], r["seed"], r["window"]) for r in runs] == expected_runs[:len(runs)]
    for run in runs:
        label = f"{run['mode']} seed={run['seed']} window={run['window']:02d}"
        assert f"RUN_START {run['start_time']} {label}" in raw
        assert f"RUN_END {run['end_time']} {label} status={run['status']}" in raw
        folder = ROOT / run["directory"]
        assert load_json(folder / "run.json") == run
        if run["status"] != "PASS":
            continue
        hashes = load_json(folder / "hashes.json")
        assert hashes == run["hashes"]
        window = windows[run["mode"], run["window"]]
        assert load_json(folder / "constraint_inventory.json") == window
        for key in ("x1_known", "keep_mask", "output_features"):
            assert hashes[key] == sha256(folder / f"{key}.npy")
            if key in window["hashes"]:
                assert hashes[key] == window["hashes"][key]
        x1, mask, output = [np.load(folder / f"{key}.npy", allow_pickle=False)
                            for key in ("x1_known", "keep_mask", "output_features")]
        assert output.shape == x1.shape == mask.shape == (1, 71, 12, 60)
        assert np.isfinite(output).all() and run["nan_count"] == run["inf_count"] == 0
        error = float(np.max(np.abs(output[mask] - x1[mask])))
        assert error == run["kept_abs_max"] and error < TOL
    if status["status"] == "PASS":
        assert len(runs) == status["completed_runs"] == status["generation_calls"] == 32
        assert status["all_32_completed"] and not status["failed_runs"]


def window_table(windows):
    lines = [
        "| Window | Start | End | Valid | Pad | Dense wrist frames | Sparse wrist frames | Dense kept scalars | Sparse kept scalars |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dense, sparse in zip(windows[::2], windows[1::2]):
        counts = [len(w["constraints"][1]["feature_frames"]) for w in (dense, sparse)]
        fields = [dense[k] for k in ("window", "start", "end", "valid_frames", "padding")]
        fields += counts + [dense["kept_elements"], sparse["kept_elements"]]
        lines.append("| " + " | ".join(map(str, fields)) + " |")
    return "\n".join(lines)


def run_table(runs):
    lines = [
        "| Mode | Seed | Window | Result | Generation s | Window s | VRAM MiB allocated / reserved | NaN / Inf | Kept abs max | Input SHA-256 | Mask SHA-256 | Output SHA-256 |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    by_id = {(r["mode"], r["seed"], r["window"]): r for r in runs}
    for mode in MODES:
        for seed in SEEDS:
            for index in range(1, 9):
                r = by_id.get((mode, seed, index))
                if not r:
                    lines.append(f"| {mode} | {seed} | {index} | Not started | — | — | — | — | — | — | — | — |")
                    continue
                vr = r["peak_vram"]
                hashes = [r.get("hashes", {}).get(key, "—")
                          for key in ("x1_known", "keep_mask", "output_features")]
                error = format(r["kept_abs_max"], ".3g") if r.get("kept_abs_max") is not None else "—"
                timing = f"{r['generation_elapsed_s']:.2f}" if "generation_elapsed_s" in r else "—"
                lines.append(f"| {mode} | {seed} | {index} | {r['status']} | {timing} | {r['elapsed_s']:.2f} | "
                             f"{vr['allocated_bytes']/MIB:.2f} / {vr['reserved_bytes']/MIB:.2f} | "
                             f"{r.get('nan_count', '—')} / {r.get('inf_count', '—')} | {error} | "
                             f"{' | '.join(hashes)} |")
    return "\n".join(lines)


def report(status):
    pre = load_json(LOGS / "gpu_precheck_m4.json")
    baseline = status["linear_baseline"]
    runs = status["runs"]
    errors = [r["kept_abs_max"] for r in runs if r.get("kept_abs_max") is not None]
    lines = [
        "# Box2Unimate_A r01 M4 formal inference", "",
        f"**M4 {status['status']}.** {status['completed_runs']}/32 official generations completed and passed runner checks. "
        f"{status['failed_runs']} failed. All 32 completed = **{status['all_32_completed']}**. "
        f"Linear baseline **{baseline['status']}**. M5–M8 were not started.", "",
        "## GPU and execution", "",
        f"The Beijing precheck at {pre['timestamp']} under danger-full-access reported "
        f"PyTorch {pre['torch_version']}, CUDA available = {pre['cuda']}, and devices {pre['devices']}. "
        f"The compute query exited {pre['compute_query_exit']} with output {pre['compute_processes'] or '(empty)'}. "
        "The raw precheck recorded 2,943/8,151 MiB in use, 6% utilization, and no running processes. "
        "The runner repeated the compute-process query before setup. "
        "[GPU precheck](../logs/gpu_precheck_m4.json) · [nvidia-smi](../logs/nvidia_smi_pre_m4.txt)", "",
        "The official path used create_model, the official EMA checkpoint loader, create_sample_condition, "
        "the sampler factory (create_transport and Sampler), and generate_samples with inbetween_sample_ode. "
        "Batch was 1, stats key objaverse, window 60, CFG 3.0, and FPS 30. The in-betweening path used "
        "50 fixed-step Euler steps. Each serial window reset its assigned seed to 42 or 43 before sampling. "
        'Prompt was “An object raises its left arm and lowers it.”', "",
        f"Runner elapsed {status['total_elapsed_s']:.2f} s including setup and baseline. "
        f"The master log records Python process exit {status['process_exit']}. "
        f"Saved-file verification **{status['artifact_verification']}**. "
        "[Runner log](../logs/m4_runner.log) · [Status](../logs/m4_status.json)", "",
        "## Measured windows and constraints", "",
        "Indices are zero-based and inclusive. Saved inputs use (1, 71, 12, 60) in batch, joint, "
        "channel, time order and cond['joint_names'] for the 22 real joints. Each window slices "
        "the whole-sequence M3 canonical features with stride 45 and overlap 15. Root facing and "
        "translation use the whole-sequence coordinate frame. Input padding repeats the last valid "
        "frame and has zero kept channels and no observation index. The raw official output retains "
        "all 60 slots. The final five slots of window 8 are generated padding.", "",
        "Both modes keep Root_M height (1) and 6D facing (3–8) on valid frames. Dense keeps Wrist_L "
        "position (0–2) on every valid frame. Sparse keeps it at global multiples of eight and "
        "at each window’s first and last valid frame. Extra boundary anchors are local to the "
        "window, including in overlaps. The wrist is an estimated Clean-arm-center proxy. "
        "Elbow, spine, legs, right arm, velocities, and padded slots are free. Condition offsets "
        "already contain the rig scale factor from upstream.", "",
        window_table(status.get("windows", [])), "", "## Linear baseline", "",
    ]
    if baseline["status"] == "PASS":
        w = baseline["windows"]
        lines.extend([
            "Each window linearly interpolates the same Sparse wrist keyframes in canonical "
            "global coordinates. It uses the M3 shoulder trajectory and M2 two-bone IK with "
            "the same reach limits and previous-elbow pole rule. Pole history starts at each window boundary. "
            "Each file contains valid frames only, including both the interpolated wrist target and "
            "the IK-adjusted pose. Other joints carry the M3 positions.", "",
            f"Arm lengths were {baseline['upper_arm_length']:.9f} and {baseline['forearm_length']:.9f}. "
            f"Maximum bone-length error was {max(x['bone_abs_max'] for x in w):.3g}. "
            f"The maximum IK wrist adjustment at Sparse anchors was "
            f"{max(x['keyframe_wrist_distance_max'] for x in w):.3g} in canonical units. "
            f"The maximum adjustment over all valid window slots was "
            f"{max(x['target_projection_distance_max'] for x in w):.3g}. "
            f"The IK reach margin caused {sum(x['clamped_frames'] for x in w)} clamped window slots "
            "including overlap. [Baseline summary](../intermediate/m4/linear_baseline/summary.json)", "",
        ])
    lines.extend(["## Official generations", "",
                  "Generation time is CUDA-synchronized sampler time. Window time includes artifact I/O. "
                  "VRAM is the PyTorch per-window peak. Hashes identify the saved normalized model "
                  "input, Boolean mask and original official output.", "",
                  run_table(runs), ""])
    if errors:
        lines.append(f"Normalized kept-channel error range was **{min(errors):.3g} to {max(errors):.3g}** "
                     f"with the strict threshold < {TOL:g}. Total synchronized generation time was "
                     f"{sum(r.get('generation_elapsed_s', 0) for r in runs):.2f} s.")
    if "setup_peak_vram" in status:
        setup = status["setup_peak_vram"]
        lines.append(f"Setup peak was {setup['allocated_bytes']/MIB:.2f} MiB allocated "
                     f"and {setup['reserved_bytes']/MIB:.2f} MiB reserved.")
    if "peak_vram" in status:
        peak = status["peak_vram"]
        lines.append(f"Overall PyTorch peak was {peak['allocated_bytes']/MIB:.2f} MiB allocated "
                     f"and {peak['reserved_bytes']/MIB:.2f} MiB reserved.")
    for key in ("error", "verification_error"):
        if key in status:
            lines.append(f"Recorded error — {status[key]}")
    lines.extend(["", "## M2 residuals", "",
                  "The wrist is an estimated Clean-arm-center proxy and the elbow is inferred by "
                  "two-bone IK. Scale s=0.496558 is an estimate. In M2, 82 of 371 frames were "
                  "slightly clamped, with a maximum reach error of about 0.0514. Legs and the "
                  "right arm stayed at T-pose. Label 0 is desk, label 1 torso, and label 2 left arm. "
                  "[M2 report](IK_REPORT.md)", ""])
    return "\n".join(lines)


def main():
    path = LOGS / "m4_status.json"
    status = load_json(path)
    if status["status"] == "RUNNING":
        raise RuntimeError("Wait for the runner process to exit before verifying results")
    raw = (LOGS / "m4_runner.log").read_text()
    observed_exit = re.findall(r"^RUN_END (\S+) m4_inference.py exit=(\d+)$", raw, re.M)
    try:
        assert len(observed_exit) == 1 and int(observed_exit[0][1]) == status["process_exit"]
        verify(status, raw)
    except (AssertionError, ValueError, OSError, KeyError) as exc:
        traceback.print_exc()
        status.update(runner_status=status.get("runner_status", status["status"]), status="FAIL",
                      artifact_verification="FAIL", verification_error=str(exc) or "See verifier traceback")
    else:
        status["artifact_verification"] = "PASS"
    peaks = [run["peak_vram"] for run in status["runs"]]
    if "setup_peak_vram" in status:
        peaks.append(status["setup_peak_vram"])
    if peaks:
        status["peak_vram"] = {
            key: max(peak[key] for peak in peaks) for key in ("allocated_bytes", "reserved_bytes")
        }
    errors = [run["kept_abs_max"] for run in status["runs"] if run.get("kept_abs_max") is not None]
    status["kept_abs_max_range"] = [min(errors), max(errors)] if errors else None
    write_json(path, status)
    (REPORTS / "M4_REPORT.md").write_text(report(status))
    print(f"M4 {status['status']}, official {status['completed_runs']}/32, "
          f"verification {status['artifact_verification']}, process exit {status['process_exit']}")
    return int(status["artifact_verification"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
