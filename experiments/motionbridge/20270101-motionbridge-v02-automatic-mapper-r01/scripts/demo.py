"""Standalone two-wing CPU demo. Writes only to a new output directory."""

from pathlib import Path
import runpy
import sys
import numpy as np
from motionbridge.io.bundle import save_observation_bundle
from motionbridge.schema.observation import MotionObservation


def build_demo(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    fixture = runpy.run_path(str(Path(__file__).with_name("freeze.py")))
    p, r, s, _ = fixture["build"]("avian", 1)
    s.metadata["morphology"] = "avian"
    save = fixture["save"]
    for name, data in [
        ("source", p.to_json_dict()),
        ("target", s.to_json_dict()),
        ("registration", r),
    ]:
        save(out / (name + ".json"), data)
    t = np.arange(60) / 30
    geo = r["part_geometry"]
    raw = np.array([g["axis"] for g in geo.values()])
    angle = 0.4 * np.sin(t[:, None] * 4 + np.arange(len(raw)))
    x, y, z = raw.T
    directions = np.stack(
        [
            x * np.cos(angle) - y * np.sin(angle),
            x * np.sin(angle) + y * np.cos(angle),
            np.broadcast_to(z, angle.shape),
        ],
        axis=-1,
    )
    obs = MotionObservation(
        t,
        np.arange(60),
        list(geo),
        part_directions=directions,
        direction_valid=np.ones(angle.shape, bool),
        provenance_part=np.full(angle.shape, "observed", dtype="<U32"),
        frame_spec=p.frame_spec,
        source_ref={"source_fps": 30, "source_type": "digital"},
    )
    save_observation_bundle(obs, out / "observation")
    cfg = {
        "proxy": str(out / "source.json"),
        "target": str(out / "target.json"),
        "input": {"source_type": "bundle", "path": str(out / "observation")},
        "mapping": {
            "mode": "automatic",
            "fixed_body": True,
            "registration": str(out / "registration.json"),
        },
        "policy": {
            "target_fps": 30,
            "assume_neutral_twist_for_lock": True,
            "lock_derived_positions": True,
        },
    }
    save(out / "config.json", cfg)
    return out / "config.json"


if __name__ == "__main__":
    print(build_demo(sys.argv[1]))
