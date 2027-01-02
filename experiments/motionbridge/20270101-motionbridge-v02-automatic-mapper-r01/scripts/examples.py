"""Generate independent digital motions; no mapping labels or target poses consumed."""

import yaml
from freeze import C, E, R, json, np
from scipy.spatial.transform import Rotation

from motionbridge.io.bundle import save_observation_bundle
from motionbridge.io.pose import import_skeleton_from_topx_npz, save_skeleton
from motionbridge.pipeline.run import load_run_config
from motionbridge.schema.observation import MotionObservation
from motionbridge.schema.rig import FrameSpec

D = C / "auto_examples"


def digital(kind, action, reg):
    t = np.arange(60) / 30
    ids = []
    dirs = []
    valid = []
    for i, (key, g) in enumerate(reg["part_geometry"].items()):
        ids.append(key)
        left = g["proximal"][0] > 0
        phase = (i // 2) * 1.32 + 0.21 * (i % 2)
        angle = 0.6 * np.sin(2 * np.pi * t + phase)
        axis = "z" if kind == "avian" else "x"
        if action in ("left", "right") and (action == "left") != left:
            angle[:] = 0
        dirs.append(Rotation.from_euler(axis, angle[:, None]).apply(g["axis"]))
        ok = np.ones(len(t), bool)
        if action == "gap" and i == 1:
            ok[19:36] = False
        valid.append(ok)
    mask = np.stack(valid, axis=1)
    obs = MotionObservation(
        t,
        np.arange(60),
        ids,
        part_directions=np.stack(dirs, axis=1),
        direction_valid=mask,
        provenance_part=np.where(mask, "observed", "occluded_interp"),
        frame_spec=FrameSpec(),
        source_ref={
            "source_fps": 30,
            "source_type": "digital",
            "action": action,
            "total_source_frames": 60,
        },
    )
    folder = D / "observations" / action
    save_observation_bundle(obs, folder)
    return {"path": folder.as_posix(), "source_type": "bundle"}


def make(kind, action):
    base = load_run_config(C / "example_run.yaml")
    cfg = {
        "assets_root": ".",
        "proxy": f"{C.as_posix()}/registrations/{kind}_proxy.json",
        "mapping": {
            "mode": "automatic",
            "registration": f"{C.as_posix()}/registrations/{kind}.json",
            "morphology": kind,
            "use_names": False,
            "fixed_body": True,
        },
        "policy": {
            "mode": "dense",
            "target_fps": 30,
            "root_policy": "reference_pose",
            "unobserved_limb_policy": "unconstrained",
            "assume_neutral_twist_for_lock": True,
            "lock_derived_positions": True,
        },
        "initial_pose": {"method": "pchip"},
        "backends": {"deterministic": {"method": "pchip"}},
    }
    if kind == "humanoid":
        cfg.update(
            {k: base[k] for k in ["target", "input", "policy", "backends", "export"]}
        )
        cfg["input"]["aliases"] = (
            R.relative_to(R.parents[2]) / "inputs/aliases.json"
        ).as_posix()
        cfg["backends"]["topx"].update(
            wsl_distro=None,
            conda_env=None,
            python_executable="D:/Python/envs/transformer-learning/Scripts/python.exe",
        )
    else:
        k = "bird" if kind == "avian" else "sheep"
        cfg["target"] = (D / (k + ".json")).as_posix()
        reg = json.loads((C / "registrations" / (kind + ".json")).read_text())
        cfg["input"] = digital(kind, action, reg)
        if kind == "avian":
            cfg["export"] = {"rig_asset": "provided_models/Bird Rig/bird.glb"}
            if action == "async":
                cfg["policy"]["action_description"] = (
                    "An object flaps its wings in place."
                )
                cfg["backends"]["topx"] = {
                    "conda_env": None,
                    "seed": 42,
                    "steps": 50,
                    "t_start": 0.75,
                    "cfg_text": 2.0,
                    "use_text_prompt": True,
                    "topx_repo": "topx/TopX-OOD-Code",
                    "checkpoint_path": "topx/models/topx.pt",
                    "rig_cache_npz": f"{E.as_posix()}/rigs/bird_rig.npz",
                    "joint_sem_npy": f"{E.as_posix()}/nf4_gpu/rigs/bird_joint_sem.npy",
                    "text_emb_npy": f"{E.as_posix()}/nf4_gpu/captions/bird_flap.npy",
                    "python_executable": "D:/Python/envs/transformer-learning/Scripts/python.exe",
                }
        else:
            cfg["export"] = {
                "rig_asset": "experiments/unimate/20261204-farm-rig-5060-r01/inputs/SheepChain/Sheep.glb"
            }
    name = kind if action in ["async", "stride", "human"] else action
    (D / (name + ".yaml")).write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf8"
    )


if __name__ == "__main__":
    for kind, key in (("avian", "bird"), ("quadruped", "sheep")):
        skeleton = import_skeleton_from_topx_npz(
            E / "rigs" / (key + "_rig.npz"), skeleton_id=key
        )
        skeleton.metadata["morphology"] = kind
        save_skeleton(skeleton, D / (key + ".json"))
    for action in ["left", "right", "async", "gap"]:
        make("avian", action)
    make("quadruped", "stride")
    make("humanoid", "human")
