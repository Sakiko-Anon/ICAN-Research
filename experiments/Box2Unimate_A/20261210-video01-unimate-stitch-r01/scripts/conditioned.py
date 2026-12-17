
"""The same Box2UniMate 52-joint model entry point with explicit history and external masks."""
import argparse
import os
import time
from inspect import signature

import numpy as np
import torch
from accelerate.utils import set_seed

from context import CFG, GROUPS, LAYOUT, RUN, digest, dump, historical, load_window, save_motion
from window_stitch import decode, encode, geo, mix_history
from unimate.configs.schema import MainConfig
from unimate.dataset.conditioning import create_sample_condition
from unimate.dataset.factory import create_skeleton_dataset
from unimate.inference.generate import generate_samples
from unimate.inference.motion_inbetweening import inbetween_sample_ode
from unimate.inference.sample import _build_diffusion, _encode_prompt, _load_checkpoint, _make_text_encoder, _release_gpu
from unimate.models.factory import create_model


def max_abs(x):
    return float(np.max(np.abs(x), initial=0))


def norm(x):
    return np.linalg.norm(x, axis=-1)


class Sampler:
    def __init__(self):
        os.chdir(historical.U)
        self.f, self.mean, self.std, self.rig, _, self.scale = historical.inputs()
        self.parents = self.rig["parents"]
        self.offsets = self.rig["tpos_offsets"]
        self.config = MainConfig.from_json(historical.E / "config.json")
        checkpoint = historical.E / "checkpoints/checkpoint_step_150000.pt"
        assert digest(checkpoint) == CFG["checkpoint_sha256"]
        assert self.config.dataset.max_motion_length == CFG["window"]
        assert self.config.sampling.cfg_scale == CFG["cfg"]
        assert self.config.training.use_ema
        assert signature(inbetween_sample_ode).parameters["num_steps"].default == CFG["steps"]
        self.dev = torch.device("cuda:0")
        ds = create_skeleton_dataset(self.config.dataset, self.config.model, str(historical.E / "dataset_stats.npy"))
        assert ds.motion_dataset.add_cond_object(historical.RIG, self.rig, "mixamo") == "mixamo"
        enc = _make_text_encoder(self.config, self.dev)
        cap = _encode_prompt(enc, CFG["prompt"])
        del enc
        _release_gpu()
        ref, cond = create_sample_condition(self.config, ds, test_case_captions=[(historical.RIG, CFG["prompt"], cap)])
        self.cond = {k: v.to(self.dev) if torch.is_tensor(v) else v for k, v in cond.items()}
        assert self.cond["n_joints"].item() == CFG["joints"]
        self.shape = tuple(ref.shape)
        self.diffusion, self.flow_sampler = _build_diffusion(self.config)
        self.model = create_model(self.config.dataset, self.config.model)
        _load_checkpoint(self.model, str(checkpoint), self.config)
        self.model.to(self.dev).eval()
        print("READY", self.shape, torch.__version__, torch.cuda.get_device_name(), flush=True)

    def sample(self, known, keep):
        assert known.shape == keep.shape == self.shape
        with torch.inference_mode():
            sampled = generate_samples(
                self.model, self.cond, self.shape, self.config.training.diff_model, self.diffusion,
                gen_diffusion=self.flow_sampler, device=self.dev, cfg_scale=CFG["cfg"],
                x1_known=torch.from_numpy(known).to(self.dev), keep_mask=torch.from_numpy(keep).to(self.dev)
            ).cpu().numpy()
        assert np.isfinite(sampled).all()
        return sampled

    def begin(self, tag, out):
        set_seed(int(tag.rsplit("_", 1)[1]))
        frozen, known, mask = load_window(tag, 0)
        replay = self.sample(known, mask)
        feature = self.features(replay, len(frozen))
        data = dict(
            start=0, end=len(frozen), first_window="historical window retained, official model replay advances seed stream",
            replay_max_feature_abs=max_abs(feature - frozen),
            external_normalized_abs=max_abs((replay - known)[mask]),
        )
        np.savez_compressed(out / "first_replay.npz", features=feature, sampled_normalized=replay)
        dump(out / "first_replay.json", data)
        print(tag, data, flush=True)
        assert data["external_normalized_abs"] < CFG["acceptance"]["hard_condition_normalized_abs_lt"]
        return frozen

    def features(self, normalized, count):
        return normalized[0, :CFG["joints"], :, :count].transpose(2, 0, 1) * self.std + self.mean

    def next(self, tag, lo, prior, method, out, *, packed=None, layout=LAYOUT):
        start_time = time.monotonic()
        end = layout.end(lo)
        count = end - lo
        overlap = layout.overlap
        if packed is None:
            original, external_values, external = load_window(tag, lo)
            assert len(original) == count
            np.testing.assert_array_equal(external_values[0, :CFG["joints"], :, :count],
                                          ((self.f[lo:end] - self.mean) / self.std).transpose(1, 2, 0).astype("f4"))
        else:
            external_values, external = packed
        obs = external.copy()
        obs[..., count:] = False
        raw = prior[-overlap:]
        # A destination-facing lock supplies the frame used by the forward-velocity
        # convention. With a free destination facing, use the prior terminal facing
        # for the proposal, then audit against the actual sampled destination.
        if packed is None:
            next_facing = self.f[lo + overlap, 0, 3:9]
        elif obs[0, 0, 3:9, overlap].all():
            next_facing = (external_values[0, 0, 3:9, overlap] * self.std[0, 3:9]
                           + self.mean[0, 3:9])
        else:
            next_facing = raw[-1, 0, 3:9]
        prior_pose = decode(raw, self.parents, self.offsets, terminal_facing=next_facing)
        encoded = encode(prior_pose, self.parents)
        proposed = raw if method == "raw" else encoded

        normalized = ((proposed - self.mean) / self.std).transpose(1, 2, 0).astype("f4")
        combined, history, _ = mix_history(external_values, obs, normalized)
        keep = external | history
        result = self.sample(combined, keep)
        feature = self.features(result, count)
        clipped = feature[:overlap]
        candidate = decode(feature, self.parents, self.offsets)
        # Both window histories use the same XZ origin. The final splice delegates
        # the boundary transition's root integration to the original history row.
        actual = decode(np.concatenate((raw, feature[overlap:])), self.parents, self.offsets)
        position_error = norm(candidate.fk[:overlap] - prior_pose.fk[:overlap]) / self.scale
        rotation_error = geo(candidate.local[:overlap], prior_pose.local[:overlap])
        wrist = self.rig["joint_names"].index("mixamorig:LeftHand")
        intersection = obs & history
        padded_proposal = np.zeros_like(external_values)
        padded_proposal[0, :CFG["joints"], :, :overlap] = normalized
        normal_diff = (padded_proposal - external_values)[intersection]
        phys_proposed = proposed - self.f[lo:lo + overlap]
        subset = intersection[0, :CFG["joints"], :, :overlap].transpose(2, 0, 1)
        different = np.abs(normal_diff) >= CFG["acceptance"]["hard_condition_normalized_abs_lt"]
        displacement = actual.fk[overlap] - actual.fk[overlap - 1]
        velocity_prediction = (-candidate_quat(actual.facing[overlap]) * raw[-1, :, 9:12])
        velocity_candidate = (-candidate_quat(actual.facing[overlap]) * clipped[-1, :, 9:12])
        velocity_actual = norm(displacement - velocity_prediction) / self.scale
        metadata = dict(
            start=lo, end=end, mode=tag, method=method, real_rows=count,
            padding_rows=self.shape[-1] - count,
            external_count=int(obs.sum()), history_count=int(history.sum()),
            intersection_count=int(intersection.sum()), conflict_count=int(different.sum()),
            conflict_normalized_abs=max_abs(normal_diff),
            conflict_physical_abs_by_channel=[
                max_abs(phys_proposed[..., i][subset[..., i]]) for i in range(12)
            ],
            external_normalized_abs=max_abs((result - external_values)[obs]),
            history_exclusive_normalized_abs=max_abs((result - padded_proposal)[history & ~obs]),
            history_including_conflicts_normalized_abs=max_abs((result - padded_proposal)[history]),
            combined_normalized_abs=max_abs((result - combined)[keep]),
            inherited_ric_change_max_BU=float(norm((encoded - raw)[..., :3]).max() / self.scale),
            inherited_velocity_change_max_BU_step=float(norm((encoded - raw)[..., 9:12]).max() / self.scale),
            overlap_fk_max_BU=float(position_error.max()),
            overlap_fk_wrist_rms_BU=float(np.sqrt(np.mean(position_error[:, wrist] ** 2))),
            overlap_local_max_deg=float(rotation_error.max()),
            exit_wrist_step_BU=float(norm(displacement[wrist]) / self.scale),
            exit_root_step_BU=float(norm(displacement[0]) / self.scale),
            exit_wrist_raw_velocity_error_BU_step=float(velocity_actual[wrist]),
            exit_wrist_injected_velocity_error_BU_step=float(norm(displacement[wrist] - velocity_candidate[wrist]) / self.scale),
            exit_root_velocity_error_BU_step=float(velocity_actual[0]),
            elapsed_s=round(time.monotonic() - start_time, 3),
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
        )
        np.savez_compressed(
            out / f"window_{lo:03d}.npz", features=feature, sampled_normalized=result,
            external_values=external_values, external_mask=obs, padding_mask=external & ~obs,
            combined_values=combined, keep_mask=keep, history_mask=history,
            history_raw=raw, history_fk_encoded=encoded, history_proposed=proposed,
            conflict_normalized=normal_diff, conflict_indices=np.argwhere(intersection),
            overlap_fk_BU=position_error, overlap_rotation_deg=rotation_error,
            boundary_actual_velocity=displacement, boundary_raw_velocity_world=velocity_prediction,
            boundary_injected_velocity_world=velocity_candidate,
        )
        dump(out / f"window_{lo:03d}.json", metadata)
        print(tag, method, lo, "keep", metadata["combined_normalized_abs"], "overlap FK max BU",
              metadata["overlap_fk_max_BU"], "exit wrist BU", metadata["exit_wrist_step_BU"], flush=True)
        return feature, metadata


def candidate_quat(q):
    from Quaternions import Quaternions
    return Quaternions(q)


def choose(smokes):
    tol = CFG["acceptance"]["hard_condition_normalized_abs_lt"]
    qualified = {k: v for k, v in smokes.items()
                 if v["combined_normalized_abs"] < tol and v["overlap_fk_max_BU"] < 1e-5
                 and v["overlap_local_max_deg"] < 0.001}
    if not qualified:
        raise ValueError("Neither smoke passed hard constraint and FK replay criteria")
    if len(qualified) == 1:
        return next(iter(qualified))
    for key in ("exit_wrist_step_BU", "overlap_fk_wrist_rms_BU"):
        if abs(qualified["raw"][key] - qualified["fk"][key]) > 1e-5:
            return min(qualified, key=lambda method: qualified[method][key])
    return "raw"


def smoke(sampler, tag, path):
    prior = sampler.begin(tag, path)
    cpu, cuda = torch.random.get_rng_state(), torch.cuda.get_rng_state()
    smokes = {}
    for method in ("raw", "fk"):
        out = path / method
        out.mkdir()
        torch.random.set_rng_state(cpu)
        torch.cuda.set_rng_state(cuda)
        _, smokes[method] = sampler.next(tag, LAYOUT.starts[1], prior, method, out)
    winner = choose(smokes)
    dump(path / "selection.json", {"selected": winner, "methods": smokes})
    print("SELECTED", winner, flush=True)


def formal(sampler, tag, path, method):
    parts = [sampler.begin(tag, path)]
    windows = []
    for lo in LAYOUT.starts[1:]:
        feature, meta = sampler.next(tag, lo, parts[-1], method, path)
        parts.append(feature)
        windows.append(meta)
    features = LAYOUT.splice(parts)
    pose = decode(features, sampler.parents, sampler.offsets)
    save_motion(path, pose, sampler.rig, sampler.scale, model_features=features, ric=pose.ric,
                fk_reencoded_features=encode(pose, sampler.parents))
    peak = max(x["combined_normalized_abs"] for x in windows)
    overlap = max(x["overlap_fk_max_BU"] for x in windows)
    dump(path / "status.json", dict(tag=tag, method=method, windows=windows,
                                   sampler_keep_max=peak, overlap_fk_max_BU=overlap,
                                   torch_version=torch.__version__, cuda=torch.version.cuda,
                                   peak_reserved_bytes=int(torch.cuda.max_memory_reserved())))
    assert peak < CFG["acceptance"]["hard_condition_normalized_abs_lt"]
    print("FORMAL COMPLETE", tag, method, pose.fk.shape, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("smoke", "formal"))
    p.add_argument("groups", choices=GROUPS, nargs="+")
    args = p.parse_args()
    base = RUN / "conditioned_sliding"
    set_seed(int(args.groups[0].rsplit("_", 1)[1]))
    sampler = Sampler()
    for tag in args.groups:
        torch.cuda.reset_peak_memory_stats()
        path = base / (f"smoke_{tag}" if args.stage == "smoke" else tag)
        path.mkdir(exist_ok=False)
        if args.stage == "smoke":
            smoke(sampler, tag, path)
        else:
            import json
            selected = json.loads((base / "smoke_dense_42/selection.json").read_text())["selected"]
            formal(sampler, tag, path, selected)


if __name__ == "__main__":
    main()


