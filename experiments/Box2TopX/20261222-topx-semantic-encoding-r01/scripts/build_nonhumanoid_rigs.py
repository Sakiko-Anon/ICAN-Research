"""Build canonical TopX skeleton .npz + official describe_joints descriptions for Sheep and Bird,
and dump X-Bot 52 official describe_joints descriptions for semantic audit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPX_REPO = ROOT / "topx/TopX-OOD-Code"
EXP = ROOT / "experiments/Box2TopX/20261222-topx-semantic-encoding-r01"
sys.path.insert(0, str(TOPX_REPO))

from scripts.generate import (  # noqa: E402
    DEFAULT_LEXICON,
    _finish_rig,
    continuation_frames,
    describe_joints,
    load_lexicon,
    side_check,
)


def build_rig_from_raw(raw_json: Path, out_npz: Path, out_desc: Path, body_plan: str, label: str):
    d = json.loads(raw_json.read_text())
    names = d["joint_names"]
    parents = np.asarray(d["parents"], dtype=np.int32)
    P_raw = np.asarray(d["P_gltf_raw"], dtype=np.float64)
    # Canonical shift: root XZ = 0, min Y = 0
    shift = np.array([P_raw[0, 0], P_raw[:, 1].min(), P_raw[0, 2]], dtype=np.float64)
    P = P_raw - shift
    R_cont = continuation_frames(parents, P)
    kinds = ["animated_dof"] * len(names)
    rig = _finish_rig(names, parents, P, R_cont, kinds, f"{label}:{d['source_glb']}")
    agree, n_sided, fwd = side_check(rig)
    lex = load_lexicon(DEFAULT_LEXICON)
    descs, dsrc = describe_joints(rig, lex, body_plan=body_plan)
    src_counts = {s: dsrc.count(s) for s in sorted(set(dsrc))}
    print(f"\n=== {label} (J={len(names)}, s_rig={rig['s_rig']:.4f}, body_plan={body_plan}) ===")
    print(f"  side_check: {agree}/{n_sided}, implied_fwd={np.round(fwd, 4) if fwd is not None else None}")
    print(f"  description sources: {src_counts}")
    for i, (nm, desc, s) in enumerate(zip(names, descs, dsrc)):
        print(f"    {i:2d} {nm:26s} [{s:9s}] {desc}")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        joint_names=np.array(rig["joint_names"]),
        parents=rig["parents"].astype(np.int32),
        P_rest_global=rig["P_rest_global"].astype(np.float64),
        R_rest_global=rig["R_rest_global"].astype(np.float64),
        R_rest_local=rig["R_rest_local"].astype(np.float64),
        offset_parent_local=rig["offset_parent_local"].astype(np.float64),
        rotation_source_kind=rig["rotation_source_kind"],
        s_rig=np.array(rig["s_rig"], dtype=np.float64),
        joint_descriptions=np.array(descs),
        source_glb=np.array(d["source_glb"]),
        ground_shift=shift,
        body_plan=np.array(body_plan),
    )
    out_desc.write_text(json.dumps({
        "label": label,
        "body_plan": body_plan,
        "J": len(names),
        "s_rig": float(rig["s_rig"]),
        "side_check": {"agree": int(agree), "n_sided": int(n_sided), "implied_fwd": fwd.tolist() if fwd is not None else None},
        "source_counts": src_counts,
        "joints": [{"idx": i, "name": nm, "parent": int(parents[i]), "desc": desc, "src": s, "P_rest": np.round(P[i], 4).tolist()}
                   for i, (nm, desc, s) in enumerate(zip(names, descs, dsrc))],
    }, indent=2, ensure_ascii=False))


def main():
    rdir = EXP / "embeddings/rigs"
    build_rig_from_raw(rdir / "sheep_raw.json", rdir / "sheep_rig.npz", rdir / "sheep_descriptions.json", "quadrupedal", "sheep")
    build_rig_from_raw(rdir / "bird_raw.json", rdir / "bird_rig.npz", rdir / "bird_descriptions.json", "avian", "bird")

    # Dump X-Bot 52 official describe_joints audit
    xz = np.load(ROOT / "topx/cache/xbot52/xbot52_rig.npz", allow_pickle=False)
    xrig = {
        "joint_names": [str(x) for x in xz["joint_names"]],
        "parents": xz["parents"].astype(np.int32),
        "P_rest_global": xz["P_rest_global"].astype(np.float64),
        "s_rig": float(xz["s_rig"]),
    }
    lex = load_lexicon(DEFAULT_LEXICON)
    xdescs, xdsrc = describe_joints(xrig, lex, body_plan="bipedal")
    old_descs = [str(x) for x in xz["joint_descriptions"]]
    diffs = [(i, xrig["joint_names"][i], old_descs[i], xdescs[i]) for i in range(len(xdescs)) if old_descs[i] != xdescs[i]]
    (rdir / "xbot52_descriptions.json").write_text(json.dumps({
        "label": "xbot52",
        "body_plan": "bipedal",
        "J": len(xdescs),
        "diff_vs_prev_cached_count": len(diffs),
        "diffs": diffs,
        "joints": [{"idx": i, "name": xrig["joint_names"][i], "parent": int(xrig["parents"][i]), "desc": xdescs[i], "src": xdsrc[i], "prev_desc": old_descs[i]}
                   for i in range(len(xdescs))],
    }, indent=2, ensure_ascii=False))
    print(f"\n=== xbot52 (J=52): diffs vs prev cached desc strings = {len(diffs)} ===")
    for item in diffs[:10]:
        print("  DIFF:", item)


if __name__ == "__main__":
    main()
