"""Safety gates, cache and public v0.2 paths on the shipped digital fixtures."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionbridge.backends.topx import build_topx_ktjd_mask
from motionbridge.cli import main
from motionbridge.io.pose import load_observation, load_proxy, load_skeleton
from motionbridge.mapping import (
    AutomaticMapper,
    ConfiguredMapper,
    FunctionalSkeleton,
    ProxyRegistration,
)
from motionbridge.mapping.assignment import DEFAULTS, align, check_chains, score
from motionbridge.mapping.functional_skeleton import Chain
from motionbridge.mapping.report import resolve_config
from motionbridge.pipeline.build_condition import build_motion_condition
from motionbridge.pipeline.initialize import build_initial_pose
from motionbridge.pipeline.run import load_run_config
from motionbridge.schema.validation import ValidationError

ROOT = Path(__file__).resolve().parents[2]
D = (
    ROOT
    / "experiments/motionbridge/20270101-motionbridge-v02-automatic-mapper-r01/scripts"
)


@pytest.fixture
def bird(tmp_path):
    # Independently generate the calibration fixture without restricted rig assets.
    build_demo = runpy.run_path(str(D / "demo.py"))["build_demo"]
    config = build_demo(tmp_path / "fixture")
    cfg = load_run_config(config)
    proxy = load_proxy(ROOT / cfg["proxy"])
    sk = load_skeleton(ROOT / cfg["target"])
    reg = json.loads((ROOT / cfg["mapping"]["registration"]).read_text())
    obs = load_observation(ROOT / cfg["input"]["path"], source_type="bundle")
    return cfg, proxy, sk, reg, obs


def test_contract(bird):
    cfg, p, s, r, o = bird
    reg = ProxyRegistration.from_json_dict(r)
    again = ProxyRegistration.from_json_dict(json.loads(json.dumps(reg.to_json_dict())))
    a = AutomaticMapper().propose(p, s, {"registration": again})
    assert len(a.accepted().chains) == 2 and a.audit["status"] == "ACCEPTED"
    for key in ["source_graph", "target_graph"]:
        g = a.audit[key]
        assert FunctionalSkeleton.from_json_dict(g).to_json_dict() == g
        g["chains"][0]["points"].pop()
        with pytest.raises(ValidationError):
            FunctionalSkeleton.from_json_dict(g)
    assert a.audit["target_graph"]["notes"]
    assert all(s.has_edge(*e["target_edge"]) for e in a.audit["edges"])


@pytest.mark.parametrize(
    "error",
    [
        "missing",
        "mirror",
        "units",
        "zero",
        "axis",
        "unknown",
        "branch",
        "loop",
        "orphan",
        "wrong",
        "quality",
    ],
)
def test_reject(bird, error):
    cfg, p, s, r, o = bird
    u, v, w, x = p.part_ids[1:]
    if error == "missing":
        del r["body_frame"]
    if error == "mirror":
        r["body_frame"]["left"] = [-1, 0, 0]
    if error == "units":
        r["length_unit"] = "m"
    if error == "zero":
        r["body_frame"]["forward"] = [0, 1, 0]
    if error == "axis":
        r["part_geometry"][v]["axis"] = [0, 0, 0]
    if error == "unknown":
        r["morphology"] = "other"
    if error == "branch":
        p.connections.append((u, w))
    if error == "loop":
        p.connections.append((v, p.part_ids[0]))
    if error == "orphan":
        p.connections.pop()
    if error == "wrong":
        r["morphology"] = "humanoid"
    if error == "quality":
        r["calibration"]["quality"] = "low"
    with pytest.raises(ValidationError):
        AutomaticMapper().resolve(p, s, {"registration": r})


def test_forest_and_order(bird):
    _, p, s, r, _ = bird
    m = AutomaticMapper()
    get = lambda: [
        e["target_edge"] for e in m.propose(p, s, {"registration": r}).audit["edges"]
    ]
    expected = get()
    p.topology_complete = False
    r["attachments"] = [p.connections.pop(0)[1]]
    p.connections = [(y, x) for x, y in p.connections[::-1]]
    p.part_ids.reverse()
    p.part_names.reverse()
    assert expected and get() == expected


def test_partial_and_conflicts(bird):
    _, p, s, r, _ = bird
    p.part_names[1] = "right wing"
    m = AutomaticMapper()
    cfg = {"registration": r, "use_names": True}
    a = m.propose(p, s, cfg)
    assert a.mapping is None and a.audit["status"] == "PARTIAL"
    spec = m.resolve(p, s, dict(cfg, allow_partial=True))
    assert len(spec.chains) == 1
    spec.chains.append(deepcopy(spec.chains[0]))
    with pytest.raises(ValidationError, match="EDGE_CONFLICT"):
        check_chains(spec)
    spec.chains.pop()
    spec.chains[0].parts[1].target_parent = spec.chains[0].anchor_joint
    with pytest.raises(ValidationError, match="GAPPED"):
        check_chains(spec)


def test_alignment():
    for n, m in [(2, 2), (3, 2), (2, 3)]:
        value, pairs = align(1 - np.eye(n, m), 0.3)
        assert pairs == [(0, 0), (1, 1)] and value == pytest.approx(0.3 * abs(n - m))
    assert not align(np.ones((2, 2)), 0.1)[1]

    def chain(lengths):
        return Chain(
            "left_wing",
            list(range(len(lengths))),
            [[x, 0, 0] for x in np.cumsum([0] + lengths)],
            [1] * len(lengths),
            [""] * len(lengths),
        )

    a, b = chain([1, 1]), chain([1, 1, 1])
    assert score(a, b, DEFAULTS)["skipped_target"] == [2]
    assert score(b, a, DEFAULTS)["skipped_source"] == [2]
    assert (
        score(a, chain([1, 0.01, 1]), DEFAULTS)["reason"] == "UNSUPPORTED_GAPPED_CHAIN"
    )


def test_combined_rotation_and_visibility(bird):
    cfg, p, s, r, o = bird
    Q = Rotation.from_rotvec([0.1, 0.7, -0.3]).as_matrix()
    for k in ["left", "up", "forward"]:
        r["body_frame"][k] = (Q @ r["body_frame"][k]).tolist()
    for g in r["part_geometry"].values():
        for k in ["proximal", "distal", "axis"]:
            g[k] = (Q @ g[k]).tolist()
    p.frame_spec.up = o.frame_spec.up = "+Z"
    p.frame_spec.forward = o.frame_spec.forward = "-Y"
    spec = AutomaticMapper().resolve(p, s, {"registration": r})
    obs0 = o.part_directions.copy()
    o.part_directions = obs0 @ Q.T
    o.provenance_part[7, 0] = "occluded_interp"
    c = build_motion_condition(o, p, s, spec, {"lock_derived_positions": True})
    for e, (_, part) in enumerate(spec.all_part_mappings()):
        np.testing.assert_allclose(
            c.bone_directions[0, e],
            obs0[0, o.part_index(part.source_part)] * part.direction_sign,
            atol=1e-8,
        )
    assert (
        not c.pos_mask.any() and not c.rot_mask.any() and not c.twist_observable.any()
    )
    assert not c.dir_mask[7, 0]
    assert not build_topx_ktjd_mask(c)["ktjd_mask"][:, :, 9:13].any()
    with pytest.raises(ValidationError, match="UNOBSERVED_ROOT"):
        build_motion_condition(o, p, s, spec, {"root_policy": "reference_pose"})


def test_no_hidden_leakage(bird):
    cfg, p, s, r, o = bird
    spec = resolve_config(cfg, ROOT, p, s)

    def run():
        c = build_motion_condition(
            o,
            p,
            s,
            spec,
            dict(cfg["policy"], mode="sparse", keyframes={"indices": [0, 15, 59]}),
        )
        return c, build_initial_pose(c)

    a, x = run()
    hidden = ~np.isin(np.arange(60), a.keyframe_ids)
    o.part_directions[hidden] *= -1
    b, y = run()
    for k in ["positions", "bone_directions", "local_rotations"]:
        np.testing.assert_allclose(getattr(a, k), getattr(b, k), equal_nan=True)
    np.testing.assert_allclose(x.local_rotations, y.local_rotations)
    assert a.mapping_ref == b.mapping_ref
    o.direction_valid[8:20, 0] = False
    d = build_motion_condition(o, p, s, spec, cfg["policy"])
    assert not d.dir_mask[8:20, 0].any()
    assert not d.pos_mask[8:20, d.edge_children[1]].any()
    assert not d.rot_mask[8:20, d.edge_parents[1]].any()


def test_cli_cache_and_rejection(tmp_path, bird):
    cfg, p, s, r, o = bird
    assert (
        main(
            [
                "map",
                "--config",
                str(tmp_path / "fixture/config.json"),
                "--assets-root",
                str(ROOT),
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )
    cache = tmp_path / "mapping.json"
    old = ConfiguredMapper().resolve(p, s, cache)
    cfg["mapping"]["cache"] = str(cache)
    assert resolve_config(cfg, ROOT, p, s).mapping_id == old.mapping_id
    cfg["mapping"]["registration"] = r
    for key, value in [
        ("calibration", dict(r["calibration"], frame=2)),
        ("origin", [0, 0.01, 0]),
    ]:
        prev = r[key]
        r[key] = value
        with pytest.raises(ValidationError, match="STALE_CACHE"):
            resolve_config(cfg, ROOT, p, s)
        r[key] = prev
    cfg["mapping"].pop("cache")
    del r["body_frame"]
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(cfg))
    for cmd in ["map", "prepare"]:
        assert (
            main(
                [
                    cmd,
                    "--config",
                    str(f),
                    "--assets-root",
                    str(ROOT),
                    "--out",
                    str(tmp_path),
                ]
            )
            == 2
        )
        assert not cache.exists()
        assert (
            json.loads((tmp_path / "mapping_audit.json").read_text())["status"]
            == "REJECTED"
        )
