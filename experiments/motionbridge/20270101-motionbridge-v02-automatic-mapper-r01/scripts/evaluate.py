"""Frozen, single-pass v0.2 evaluator. Run independently of model inference."""

import hashlib
import json
import time
from collections import Counter
from copy import deepcopy

import numpy as np
from freeze import KINDS, C, R, save
from scipy.spatial.transform import Rotation
from smoke import table

from motionbridge.io.pose import load_proxy, load_skeleton
from motionbridge.mapping import AutomaticMapper
from motionbridge.mapping.assignment import check_chains
from motionbridge.mapping.automatic import VERSION
from motionbridge.mapping.report import render_svg
from motionbridge.schema.rig import ProxySpec, SkeletonSpec
from motionbridge.schema.validation import validate_mapping


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def fixture(name):
    d = read(R / "inputs" / (name + ".json"))
    return (
        ProxySpec.from_json_dict(d["proxy"]),
        SkeletonSpec.from_json_dict(d["target"]),
        d["registration"],
    )


def preview(name, a, s):
    (R / "previews" / (name + ".svg")).write_text(render_svg(a, s), encoding="utf8")


def add(s, parent, delta):
    s.joint_ids.append(f"extra_{s.num_joints}")
    s.joint_names.append("detail")
    s.parents = np.append(s.parents, parent)
    s.rest_offsets = np.vstack([s.rest_offsets, delta])
    s.rest_local_rotations = np.vstack([s.rest_local_rotations, [1, 0, 0, 0]])
    s.rest_global_positions = np.vstack(
        [s.rest_global_positions, s.rest_global_positions[parent] + delta]
    )
    return s.num_joints - 1


def mutate(inputs, change):
    p, s, r = deepcopy(inputs)
    inverse = {}
    rng = np.random.default_rng(7654)
    if change == "anonymous":
        conv = {x: rng.bytes(5).hex() for x in p.part_ids + s.joint_ids}
        inverse = {v: k for k, v in conv.items()}
        p.part_ids = [conv[x] for x in p.part_ids]
        p.part_names = [""] * p.num_parts
        p.connections = [(conv[x], conv[y]) for x, y in p.connections]
        r["body_anchor"] = conv[r["body_anchor"]]
        r["part_geometry"] = {conv[k]: g for k, g in r["part_geometry"].items()}
        s.joint_ids = [conv[x] for x in s.joint_ids]
        s.joint_names = [""] * s.num_joints
    if change == "permutation":
        order = rng.permutation(s.num_joints)
        idx = np.argsort(order)
        for key in [
            "joint_ids",
            "joint_names",
            "rest_offsets",
            "rest_local_rotations",
            "rest_global_positions",
        ]:
            v = getattr(s, key)
            setattr(s, key, [v[j] for j in order] if isinstance(v, list) else v[order])
        s.parents = np.array([idx[j] if j >= 0 else -1 for j in s.parents[order]])
        s.root_idx = int(idx[s.root_idx])
        p.part_ids.reverse()
        p.part_names.reverse()
        p.connections.reverse()
    if change in ("rigid", "scale"):
        scale = 4.1 if change == "scale" else 1
        rot = (
            Rotation.from_rotvec([0.42, 0.7, -0.2]).as_matrix()
            if change == "rigid"
            else np.eye(3)
        )
        shift = np.array([2, -1, 4]) if change == "rigid" else np.zeros(3)
        for k in ["up", "left", "forward"]:
            r["body_frame"][k] = (rot @ r["body_frame"][k]).tolist()
        r["origin"] = (rot @ r["origin"] * scale + shift).tolist()
        for g in r["part_geometry"].values():
            for k in ["proximal", "distal"]:
                g[k] = (rot @ g[k] * scale + shift).tolist()
            g["axis"] = (rot @ g["axis"]).tolist()
        s.rest_global_positions = s.rest_global_positions * scale + shift
        s.rest_offsets *= scale
    if change == "pose":
        for g in r["part_geometry"].values():
            # Rotate each whole appendage around its registered base.
            root = g["proximal"]
            for key, value in r["part_geometry"].items():
                if value is g:
                    break
                if np.allclose(value["distal"], root):
                    root = None
                    break
            if root is None:
                continue
            rot = Rotation.from_rotvec([0.23, 0.04, 0.07]).as_matrix()
            old = g
            while old is not None:
                nxt = next(
                    (
                        v
                        for v in r["part_geometry"].values()
                        if np.allclose(v["proximal"], old["distal"])
                    ),
                    None,
                )
                for k in ["proximal", "distal"]:
                    old[k] = (rot @ (np.array(old[k]) - root) + root).tolist()
                old["axis"] = (rot @ old["axis"]).tolist()
                old = nxt
    if change == "auxiliary":
        for j in range(s.num_joints):
            if not s.children_of(j) and abs(s.rest_global_positions[j, 0]) > 0.25:
                add(s, j, [0.005, 0.009, 0.003])
    if change == "rest_rotation":
        # Reparameterize all non-root joint frames without moving the rest points.
        W = Rotation.random(s.num_joints, random_state=rng).as_matrix()
        for j, k in enumerate(s.parents):
            rot = W[k].T if k >= 0 else np.eye(3)
            s.rest_local_rotations[j] = np.roll(
                Rotation.from_matrix(rot @ W[j]).as_quat(), 1
            )
            s.rest_offsets[j] = rot @ s.rest_offsets[j]
    return (p, s, r), inverse


def semantic(a, inv):
    return sorted(
        (
            inv.get(e["source_part"], e["source_part"]),
            tuple(inv.get(j, j) for j in e["target_edge"]),
            e["direction_sign"],
            e["role"],
        )
        for e in a["edges"]
    )


def run(inputs, names=False):
    p, s, r = inputs
    if not names:
        p = deepcopy(p)
        s = deepcopy(s)
        p.part_names = [""] * p.num_parts
        s.joint_names = [""] * s.num_joints
    start = time.perf_counter()
    proposal = AutomaticMapper().propose(p, s, {"registration": r, "use_names": names})
    ms = (time.perf_counter() - start) * 1e3
    if proposal.mapping:
        validate_mapping(proposal.mapping, p, s)
        check_chains(proposal.mapping)
    return proposal.audit, ms


NEG = [
    "missing_frame",
    "mirrored",
    "cycle",
    "branch",
    "orphan",
    "frontback",
    "side",
    "axis",
    "sign",
    "duplicate",
    "category",
    "gapped",
    "low_quality",
    "degenerate_frame",
    "unknown_endpoint",
]


def challenge(name):
    p, s, r = fixture("quadruped_0" if name == "frontback" else "avian_0")
    root, u, v, w, x = p.part_ids[:5]
    g = r["part_geometry"][u]
    if name == "missing_frame":
        r.pop("body_frame")
    if name == "mirrored":
        r["body_frame"]["left"] = [-1, 0, 0]
    if name == "cycle":
        p.connections.append((root, v))
    if name == "branch":
        p.connections.append((u, w))
    if name == "orphan":
        p.connections.pop()
    if name == "frontback":
        r["origin"][2] = g["proximal"][2]
    if name == "side":
        r["origin"][0] = g["proximal"][0]
    if name == "axis":
        g["axis"] = [0, 0, 0]
    if name == "sign":
        g["axis"] = [0, 0, 1]
    if name == "category":
        r["morphology"] = "unknown"
    if name == "low_quality":
        r["calibration"]["quality"] = "low"
    if name == "degenerate_frame":
        r["body_frame"]["up"] = [0, 0, 1]
    if name == "unknown_endpoint":
        g.pop("distal")
        g["center"] = g.pop("proximal")
    if name == "duplicate":
        # Independent, geometrically identical left branch.
        parent = 1
        for j in [2, 3, 4]:
            parent = add(s, parent, s.rest_offsets[j])
    if name == "gapped":
        parent = add(s, 3, [0.004, 0, 0])
        s.parents[4] = parent
        s.rest_offsets[4] = s.rest_global_positions[4] - s.rest_global_positions[parent]
    proposal = AutomaticMapper().propose(
        p, s, {"registration": r, "allow_partial": True}
    )
    a = proposal.audit
    if name in ["duplicate", "gapped"]:
        preview(name, a, s)
    unsafe = [
        k
        for k, *_ in semantic(a, {})
        if k in [u, v] or name not in ["duplicate", "gapped"]
    ]
    return {
        "case": name,
        "morphology": "quadruped" if name == "frontback" else "avian",
        "status": a["status"],
        "unsafe": len(unsafe),
        "safe": not unsafe and bool(a["issues"]),
        "issues": json.dumps(a["issues"]),
    }


def ratio(x, y):
    return x / y if y else None


def stats(rows):
    counts = {
        k: sum(int(r[k]) for r in rows)
        for k in [
            "tp",
            "fp",
            "fn",
            "eligible",
            "accepted",
            "correct_chains",
            "chains",
            "sign_correct",
            "sided_errors",
            "legal",
            "candidates",
        ]
    }
    d = counts
    return dict(
        **counts,
        cases=len(rows),
        precision=ratio(d["tp"], d["accepted"]),
        recall=ratio(d["tp"], d["eligible"]),
        chain_accuracy=ratio(d["correct_chains"], d["chains"]),
        coverage=ratio(d["accepted"], d["eligible"]),
        sign_accuracy=ratio(d["sign_correct"], d["accepted"]),
        legality=ratio(d["legal"], d["accepted"]),
        statuses=Counter(r["status"] for r in rows),
        median_ms=float(np.median([r["ms"] for r in rows])),
        p95_ms=float(np.percentile([r["ms"] for r in rows], 95)),
    )


def main():
    rows = []
    edges = []
    perturb = []
    times = []
    freeze = read(R / "config/freeze.json")
    for k, v in freeze.items():
        assert hashlib.sha256((R / "ground_truth" / k).read_bytes()).hexdigest() == v
    for kind in KINDS:
        for i in range(7):
            real = i == 6
            name = (
                ("historic" if kind == "humanoid" else kind) if real else f"{kind}_{i}"
            )
            group = "real_rig" if real else ("calibration" if i < 2 else "holdout")
            if real:
                folder = C / "registrations"
                inputs = (
                    load_proxy(folder / (kind + "_proxy.json")),
                    load_skeleton(
                        C
                        / (
                            "xbot52_rig.json"
                            if kind == "humanoid"
                            else "auto_examples/"
                            + ("bird" if kind == "avian" else "sheep")
                            + ".json"
                        )
                    ),
                    read(folder / (kind + ".json")),
                )
            else:
                inputs = fixture(name)
            p, s, r = inputs
            for names in [False, True]:
                a, ms = run(inputs, names)
                mode = "named" if names else "anonymous"
                g = read(R / "ground_truth" / (name + ".json"))
                pred = {
                    e["source_part"]: e for e in a["edges"] if a["status"] == "ACCEPTED"
                }
                tp = sign = sides = 0
                chains = {e["role"] for e in g.values()}
                hit = set()
                for u in sorted(set(g) | set(pred)):
                    expected = g.get(u, {})
                    e = pred.get(u, {})
                    good = (
                        e.get("target_edge") == expected.get("edge")
                        and u in pred
                        and u in g
                    )
                    tp += int(good)
                    sign += int(
                        u in pred and e.get("direction_sign") == expected.get("sign")
                    )
                    if u in pred:
                        actual = next(
                            (
                                v["role"]
                                for v in g.values()
                                if v["edge"] == e["target_edge"]
                            ),
                            None,
                        )
                        sides += int(
                            actual is not None and actual != expected.get("role")
                        )
                        if actual == expected.get("role") == e["role"]:
                            hit.add(actual)
                    edges.append(
                        {
                            "case": name,
                            "mode": mode,
                            "source": u,
                            "expected": json.dumps(expected),
                            "accepted": u in pred,
                            "correct": good,
                            "edge": e.get("target_edge"),
                            "sign": e.get("direction_sign"),
                            "components": json.dumps(e.get("cost_components")),
                            "margin": e.get("best_vs_alternative_margin"),
                            "issues": json.dumps(a["issues"]),
                        }
                    )
                rows.append(
                    {
                        "case": name,
                        "group": group,
                        "kind": kind,
                        "mode": mode,
                        "status": a["status"],
                        "ms": ms,
                        "calibration": r["calibration"]["sha256"],
                        "tp": tp,
                        "fp": len(pred) - tp,
                        "fn": len(g) - tp,
                        "eligible": len(g),
                        "accepted": len(pred),
                        "legal": len(pred),
                        "sign_correct": sign,
                        "sided_errors": sides,
                        "chains": len(chains),
                        "correct_chains": len(hit),
                        "recall": ratio(tp, len(g)),
                        "precision": ratio(tp, len(pred)),
                        "coverage": ratio(len(pred), len(g)),
                        "candidates": len(a["candidates"]),
                    }
                )
                if names:
                    continue
                preview(name, a, s)
                if real:
                    for repeat in range(20):
                        b, t = run(inputs)
                        assert b == a
                        times.append(t)
                if group == "holdout":
                    for change in [
                        "anonymous",
                        "permutation",
                        "rigid",
                        "scale",
                        "pose",
                        "auxiliary",
                        "rest_rotation",
                        "repeat",
                    ]:
                        modified, inv = mutate(inputs, change)
                        b, _ = run(modified)
                        same = (
                            semantic(a, {}) == semantic(b, inv)
                            and a["status"] == b["status"]
                        )
                        if change == "repeat":
                            same = same and a == b
                        perturb.append(
                            {
                                "case": name,
                                "change": change,
                                "same": same,
                                "status": b["status"],
                                "issues": json.dumps(b["issues"]),
                            }
                        )
    neg = [challenge(x) for x in NEG]
    for f, records in [
        ("mapping_case_results", rows),
        ("mapping_edges", edges),
        ("invariance_results", perturb),
        ("rejection_cases", neg),
    ]:
        table(f + ".csv", records)
    summary = {
        "version": VERSION,
        "groups": {},
        "independent_synthetic_holdout": 12,
        "negative": len(neg),
        "safe": sum(x["safe"] for x in neg),
        "invariance": {
            k: [
                sum(r["same"] for r in perturb if r["change"] == k),
                sum(r["change"] == k for r in perturb),
            ]
            for k in sorted({r["change"] for r in perturb})
        },
        "real_rig_ms": {
            "n": len(times),
            "median": float(np.median(times)),
            "p95": float(np.percentile(times, 95)),
        },
    }
    for group in ["calibration", "holdout", "real_rig"]:
        for mode in ["anonymous", "named"]:
            part = [r for r in rows if r["group"] == group and r["mode"] == mode]
            summary["groups"][group + "_" + mode] = {
                k: stats([x for x in part if k == "all" or x["kind"] == k])
                for k in KINDS + ["all"]
            }
    save(R / "metrics/mapping_summary.json", summary)
    print(
        summary["groups"]["holdout_anonymous"],
        summary["invariance"],
        summary["safe"],
        summary["real_rig_ms"],
    )


if __name__ == "__main__":
    main()
