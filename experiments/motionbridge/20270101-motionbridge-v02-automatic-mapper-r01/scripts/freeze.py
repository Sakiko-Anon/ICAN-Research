"""Construct fixtures and answers separately. No dependencies on the automatic mapper."""

import hashlib
import json
from pathlib import Path

import numpy as np

from motionbridge.io.dancingbox import load_dancingbox_observation
from motionbridge.schema.rig import FrameSpec, ProxySpec, SkeletonSpec

R = Path(__file__).resolve().parents[1]
C = Path("configs/motionbridge")
E = Path("experiments/Box2TopX/20261222-topx-semantic-encoding-llama3-r01/embeddings")
H = Path("experiments/mogen_comparison/20261220-simple-motion-comparison-r01/mocap")
B = {
    "up": [0, 1, 0],
    "forward": [0, 0, 1],
    "left": [1, 0, 0],
    "handedness": "right",
    "source": "registered canonical axes",
}
KINDS = ["humanoid", "avian", "quadruped"]


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def checksum(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def registration(proxy, kind, geo, origin, quality):
    return {
        "version": 2,
        "proxy_id": proxy.proxy_id,
        "morphology": kind,
        "body_anchor": proxy.part_ids[0],
        "origin": origin,
        "body_frame": B,
        "length_unit": proxy.frame_spec.length_unit,
        "part_geometry": geo,
        "calibration": {
            "frame": 0,
            "time_s": 0,
            "quality": quality,
            "sha256": checksum(geo),
        },
    }


def build(kind, variant, real=False):
    rng = np.random.default_rng(302 + variant + 100 * KINDS.index(kind))

    def uid():
        return rng.bytes(5).hex()

    ids = [uid()]
    names = ["body"]
    con = []
    geo = {}
    truth = {}
    jids = []
    jnames = []
    xyz = []
    par = []

    def joint(name, parent, point):
        jids.append(uid())
        jnames.append(name)
        xyz.append(np.array(point))
        par.append(parent)
        return len(par) - 1

    root = joint("body", -1, [0.0, 0.0, 0.0])
    upper = root
    for i in range(variant % 3 + 1):
        upper = joint("spine", upper, [0.0, 0.6 * (i + 1) / (variant % 3 + 1), 0.0])
    if variant >= 3:
        joint("head", upper, [0, 0.94, 0.05])
    if variant == 5:
        joint("tail", root, [0, 0, -0.63])
    roles = {
        "humanoid": ["arm", "leg"],
        "avian": ["wing"],
        "quadruped": ["front", "hind"],
    }[kind]
    for role in roles:
        for side, s in [("left", 1), ("right", -1)]:
            label = side + "_" + role
            horizontal = role in ["arm", "wing"]
            z = {"front": 0.45, "hind": -0.45}.get(role, 0.0)
            y = 0.34 if horizontal else (-0.31 if role == "leg" else 0.0)
            a = np.array([0.22 * s, y, z])
            start = np.array([0.16 * s, 0.60 if horizontal else 0.0, z])
            parent = upper if horizontal else root
            if variant in (1, 4, 5):
                parent = joint(label + " base", parent, start * np.array([0.5, 1, 1]))
            j = joint(label, parent, start)
            p = ids[0]
            n = 2 + int(variant in (2, 4) and not real)
            for i in range(n):
                u = uid()
                ids.append(u)
                names.append(label)
                con.append((p, u))
                p = u
                direction = np.array(
                    [s, -0.15, 0.06] if horizontal else [0.04 * s, -1, 0.14 * (-1) ** i]
                )
                direction = direction / np.linalg.norm(direction)
                length = float(rng.uniform(0.29, 0.39))
                b = a + length * direction
                sign = int(rng.choice([-1, 1]))
                geo[u] = {
                    "proximal": a.tolist(),
                    "distal": b.tolist(),
                    "axis": (sign * direction).tolist(),
                    "origin": "digital FK",
                }
                a = b
                v = direction + rng.normal(0, 0.055, 3)
                k = joint(label, j, xyz[j] + v * rng.uniform(0.32, 0.43))
                edge = [jids[j], jids[k]]
                if real:
                    suf = side[0].upper()
                    if kind == "avian":
                        edge = [f"wing_{i + 1}_{suf}", f"wing_{i + 2}_{suf}"]
                    else:
                        stem = "Front" if role == "front" else "Back"
                        edge = [
                            stem + t + "." + suf
                            for t in ["UpLeg", "LowLeg", "Foot"][i : i + 2]
                        ]
                truth[u] = {"edge": edge, "sign": sign, "role": label}
                j = k
            if variant in (3, 4, 5):
                for t in range(1 + (variant == 5) * 2):
                    joint(label + " tip", j, xyz[j] + [0.032 * s, 0, 0.025 * (t + 1)])
    proxy = ProxySpec(uid(), ids, names, con, True, FrameSpec())
    reg = registration(proxy, kind, geo, [0, 0, 0], "digital")
    pos = np.array(xyz)
    off = pos - pos[par]
    off[0] = 0
    sk = SkeletonSpec(
        uid(), jids, jnames, par, off, np.tile([1.0, 0, 0, 0], (len(par), 1)), pos
    )
    return proxy, reg, sk, truth


def historic():
    # Two reference frames, never read motion windows or target pose.
    # Register both arms from tpose and one leg from standing. Only these parts appear in the three clips.
    ids = ["torso"]
    geo = {}
    links = []
    sources = []
    for name in ["tpose-arms", "standing-leg-knee"]:
        obs = load_dancingbox_observation(H / name)
        assert obs.direction_valid[0].all() and obs.center_valid[0].all()
        sources.append(
            {
                "clip": name,
                "frame": int(obs.source_frame_ids[0]),
                "time_s": float(obs.timestamps[0]),
                "hash": hashlib.sha256(
                    (H / name / "bbox_split/segment_axes_clean.npy").read_bytes()
                ).hexdigest(),
            }
        )
        for i in range(1, len(obs.part_ids), 2):
            length = np.linalg.norm(obs.part_centers[0, i + 1] - obs.part_centers[0, i])
            for j in [i, i + 1]:
                ids.append(obs.part_ids[j])
                links.append((ids[0] if i == j else ids[-2], ids[-1]))
                c = obs.part_centers[0, j] - obs.part_centers[0, 0]
                axis = obs.part_directions[0, j]
                geo[ids[-1]] = {
                    "proximal": (c - 0.5 * length * axis).tolist(),
                    "distal": (c + 0.5 * length * axis).tolist(),
                    "axis": axis.tolist(),
                    "origin": "heuristic endpoints; signed proximal-to-distal upstream",
                }
    rng = np.random.default_rng(709)
    aliases = {k: rng.bytes(5).hex() for k in ids}
    p = ProxySpec(
        "registered_mannequin",
        list(aliases.values()),
        [],
        [(aliases[a], aliases[b]) for a, b in links],
        False,
    )
    reg = registration(
        p, "humanoid", {aliases[k]: v for k, v in geo.items()}, [0, 0, 0], "heuristic"
    )
    reg["calibration"]["sources"] = sources
    save(R / "inputs" / "aliases.json", aliases)
    save(C / "registrations" / "humanoid_proxy.json", p.to_json_dict())
    save(C / "registrations" / "humanoid.json", reg)
    # Manual edges read only by evaluation.
    manual = json.loads((C / "simple_test_xbot52_mapping.json").read_text())
    save(
        R / "ground_truth" / "historic.json",
        {
            aliases[e["source_part"]]: {
                "edge": e["target_edge"],
                "sign": e["direction_sign"],
                "role": ch["role"],
            }
            for ch in manual["chains"]
            for e in ch["parts"]
            if e["source_part"] in aliases
        },
    )


if __name__ == "__main__":
    historic()
    for kind in KINDS:
        for v in range(6):
            p, r, s, g = build(kind, v)
            name = f"{kind}_{v}"
            save(
                R / "inputs" / (name + ".json"),
                {
                    "proxy": p.to_json_dict(),
                    "registration": r,
                    "target": s.to_json_dict(),
                },
            )
            save(R / "ground_truth" / (name + ".json"), g)
        if kind != "humanoid":
            p, r, s, g = build(kind, 0, True)
            save(C / "registrations" / (kind + "_proxy.json"), p.to_json_dict())
            save(C / "registrations" / (kind + ".json"), r)
            save(R / "ground_truth" / (kind + ".json"), g)
    save(
        R / "config/freeze.json",
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((R / "ground_truth").glob("*.json"))
        },
    )
