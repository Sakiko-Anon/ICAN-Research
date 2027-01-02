"""Extract a conservative functional view without editing the original rig."""

from dataclasses import asdict, dataclass

import numpy as np

from motionbridge.kinematics.fk import forward_kinematics
from motionbridge.mapping.registration import normalize, require, vector
from motionbridge.schema.validation import validate_skeleton


@dataclass(frozen=True)
class MorphologyProfile:
    roles: tuple
    region_axis: int
    max_depth: int = 12
    max_chains: int = 64


PROFILES = {
    "humanoid": MorphologyProfile(("arm", "leg"), 1),
    "avian": MorphologyProfile(("wing",), 1),
    "quadruped": MorphologyProfile(("front", "hind"), 2),
}


@dataclass
class Chain:
    role: str
    segments: list
    points: list
    signs: list
    names: list

    @property
    def vectors(self):
        return np.diff(self.points, axis=0)

    @property
    def lengths(self):
        return np.linalg.norm(self.vectors, axis=1)


@dataclass
class FunctionalSkeleton:
    root: str
    chains: list[Chain]
    notes: list

    def to_json_dict(self):
        return asdict(self)

    @classmethod
    def from_json_dict(cls, d):
        chains = [Chain(**c) for c in d["chains"]]
        for c in chains:
            n = len(c.segments)
            require(
                n > 0
                and len(c.points) == n + 1
                and len(c.signs) == n
                and len(c.names) == n
                and all(s in (-1, 1) for s in c.signs)
                and np.asarray(c.points).shape == (n + 1, 3)
                and np.all(c.lengths > 0)
                and np.isfinite(c.points).all(),
                "INVALID_CHAIN",
                c.role,
            )
        return cls(d["root"], chains, d["notes"])


def classify(kind, attachment, span):
    x, y, z = attachment
    require(
        abs(x) > 0.025 * span,
        "AMBIGUOUS_SIDE",
        "Attachment too close to sagittal plane",
    )
    profile = PROFILES[kind]
    if len(profile.roles) == 1:
        role = profile.roles[0]
    else:
        value = attachment[profile.region_axis]
        require(
            abs(value) > 0.04 * span,
            "AMBIGUOUS_FRONTBACK" if kind == "quadruped" else "AMBIGUOUS_CHAIN",
            "Undefined attachment region",
        )
        role = profile.roles[int(value < 0)]
    return ("left_" if x > 0 else "right_") + role


def source_graph(proxy, reg, basis, use_names):
    names = dict(zip(proxy.part_ids, proxy.part_names)) if use_names else {}
    chains = []
    origin = vector(reg.origin)
    for path in reg.paths(proxy):
        points = []
        signs = []
        for u in path:
            g = reg.part_geometry[u]
            axis = normalize(g.get("axis"), "SIGN_AMBIGUOUS")
            if "proximal" in g and "distal" in g:
                p, q = vector(g["proximal"]), vector(g["distal"])
            else:
                center = vector(g.get("center"))
                anchor = vector(g.get("joint_anchor"), "SIGN_AMBIGUOUS")
                half = float(g["length"]) * 0.5
                require(
                    half > 0 and abs((center - anchor) @ axis) > 0.5 * half,
                    "SIGN_AMBIGUOUS",
                    u,
                )
                d = np.sign((center - anchor) @ axis) * axis * half
                p, q = center - d, center + d
            dot = axis @ normalize(q - p, "SIGN_AMBIGUOUS")
            require(abs(dot) > 0.85, "SIGN_AMBIGUOUS", u)
            signs.append(int(np.sign(dot)))
            if not points:
                points.append(((p - origin) @ basis).tolist())
            else:
                require(
                    np.linalg.norm((p - origin) @ basis - points[-1])
                    < 0.55 * np.linalg.norm(q - p),
                    "INCOMPLETE_TOPOLOGY",
                    "Disconnected endpoint " + u,
                )
            # Use measured vectors, not the displacement of consecutive BBox centers.
            points.append((points[-1] + (q - p) @ basis).tolist())
        span = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        role = classify(reg.morphology, points[0], span)
        chains.append(
            Chain(role, path, points, signs, [names.get(x, "") for x in path])
        )
    return FunctionalSkeleton(reg.body_anchor, sorted(chains, key=lambda c: c.role), [])


def target_graph(sk, kind, basis, use_names):
    validate_skeleton(sk)
    profile = PROFILES[kind]
    ids = sk.joint_ids
    rest = sk.rest_global_positions
    xyz, _ = forward_kinematics(
        sk.rest_local_rotations[None], rest[None, sk.root_idx], sk
    )
    require(
        np.allclose(xyz[0], rest, atol=1e-5),
        "INVALID_REST",
        "Rest FK inconsistent with joint positions",
    )
    pos = (rest - rest[sk.root_idx]) @ basis
    width = np.max(np.abs(pos[:, 0]))
    require(width > 1e-8, "AMBIGUOUS_SIDE", "No lateral extent")
    # Walk the axial tree until the first lateral attachment on each branch.
    core = {sk.root_idx}
    starts = []
    notes = []
    for j in sk.topological_order()[1:]:
        if sk.parents[j] not in core:
            continue
        if abs(pos[j, 0]) <= 0.05 * width:
            core.add(j)
        else:
            starts.append(j)
    paths = []
    for start in starts:
        if (
            all(abs(pos[c, 0]) < abs(pos[start, 0]) for c in sk.children_of(start))
            and abs(pos[start, 0]) < 0.1 * width
        ):
            notes.append({"reason": "axial_return", "start": ids[start]})
            continue
        path = [start]
        while True:
            children = sk.children_of(path[-1])
            if not children:
                break
            require(len(path) <= profile.max_depth, "AMBIGUOUS_CHAIN", "Depth limit")
            if len(children) > 1:
                # Distal fan or feather branches. Continue only with a unique outward continuation.
                last = path[-1]
                outward = [
                    j
                    for j in children
                    if abs(pos[j, 0]) - abs(pos[last, 0]) > 0.04 * width
                ]
                if len(outward) != 1 or len(children) >= 3:
                    notes.append(
                        {
                            "reason": "terminal_fan",
                            "at": ids[last],
                            "branches": [ids[j] for j in children],
                        }
                    )
                    break
                notes.append(
                    {
                        "reason": "secondary_branch",
                        "at": ids[last],
                        "branches": [ids[j] for j in children if j not in outward],
                    }
                )
                children = outward
            path.append(children[0])
        if len(path) < 2:
            continue
        vec = np.diff(pos[path], axis=0)
        lens = np.linalg.norm(vec, axis=1)
        if np.any(lens < 1e-8):
            notes.append({"reason": "zero_length", "path": [ids[j] for j in path]})
            continue
        if kind == "avian" and abs(vec[:, 0].sum()) < 0.5 * lens.sum():
            notes.append({"reason": "non_lateral", "start": ids[start]})
            continue
        # Short lateral support before the principal limb, or a small turned foot/toe.
        if (
            len(path) >= 4
            and abs(vec[0, 0]) > 0.85 * lens[0]
            and lens[0] < 0.65 * lens[1]
        ):
            notes.append(
                {"reason": "attachment_support", "edge": [ids[path[0]], ids[path[1]]]}
            )
            path = path[1:]
        if (
            len(path) >= 4
            and lens[-1] < 0.45 * lens[-2]
            and (len(sk.children_of(path[-1])) == 0)
        ):
            notes.append(
                {"reason": "terminal_detail", "edge": [ids[path[-2]], ids[path[-1]]]}
            )
            path = path[:-1]
        paths.append(path)
    require(
        0 < len(paths) <= profile.max_chains,
        "NO_CANDIDATE",
        "No usable limb paths or candidate limit exceeded",
    )
    axis = profile.region_axis
    centers = pos[[p[0] for p in paths], axis]
    midpoint = (centers.min() + centers.max()) * 0.5
    chains = []
    for path in paths:
        points = pos[path].copy()
        points[:, axis] -= midpoint
        role = classify(
            kind, points[0], np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        )
        edges = [[ids[a], ids[b]] for a, b in zip(path, path[1:])]
        chains.append(
            Chain(
                role,
                edges,
                points.tolist(),
                [1] * len(edges),
                [sk.joint_names[j] if use_names else "" for j in path[:-1]],
            )
        )
    return FunctionalSkeleton(
        ids[sk.root_idx], sorted(chains, key=lambda c: (c.role, c.segments)), notes
    )
