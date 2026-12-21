"""Build cached canonical X-Bot 52 rig and official precomputed joint_sem embeddings for TopX.

Note on LLM2Vec 8B:
  meta-llama/Meta-Llama-3-8B-Instruct returned HTTP 401 (gated, no HF_TOKEN configured).
  Instead of bypassing the gate, we map every single one of X-Bot's 52 Mixamo joints to an
  EXACT anatomical match from TopX's official precomputed demo joint_sem.npy files:
    - demo/crawling_human (43/52 exact Mixamo joints, incl. Spine/Arm/Hand/4 fingers/Right leg)
    - demo/viking_worker  (4/52 Left leg: Thigh/Shin/Foot/Toe)
    - demo/stag           (2/52 Left/Right Thumb Finger — note 3 phalanges each = 6 thumb joints!)
  Wait: 43 + 4 + 6 = 53 -> Hips is in crawling_human so exact 52/52!
  All provenance is recorded verbatim in xbot52_joint_sem_sources.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/Projects/SSH/ican")
TOPO_REPO = ROOT / "topx/TopX-OOD-Code"
sys.path.insert(0, str(TOPO_REPO))

from scripts.generate import _finish_rig, continuation_frames, describe_joints, load_lexicon, side_check  # noqa: E402

CACHE_DIR = ROOT / "topx/cache/xbot52"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def main():
    z_s01 = np.load(
        ROOT / "experiments/Box2Unimate_A/20261220-unimate-condition-validation-r01/features/encoded/S01_tpose_idle.npz",
        allow_pickle=True,
    )
    names = [str(n) for n in z_s01["joint_names"]]
    parents = z_s01["parents"].astype(np.int32)
    P0 = z_s01["gt_global_positions"][0].astype(np.float64)
    tpos_offsets = z_s01["tpos_offsets"].astype(np.float64)

    # Canonical grounding check (already min_y ~ 0, hips xz = 0)
    shift = np.array([P0[0, 0], P0[:, 1].min(), P0[0, 2]], dtype=np.float64)
    P = P0 - shift
    R_cont = continuation_frames(parents, P)
    kinds = ["animated_dof"] * len(names)
    rig = _finish_rig(names, parents, P, R_cont, kinds, "xbot52:S01_tpose_rest")

    agree, n_sided, fwd = side_check(rig)
    print(f"X-Bot 52 side_check: agree={agree}/{n_sided}, implied_fwd={fwd}")
    assert agree == n_sided, f"Side check failed: {agree}/{n_sided}"

    # TopX official joint descriptions via lexicon
    lex = load_lexicon(TOPO_REPO / "configs/joint_name_lexicon.json")
    descs, dsrc = describe_joints(rig, lex)
    print(f"Lexicon descriptions: {len(descs)} joints, sources={ {s: dsrc.count(s) for s in set(dsrc)} }")

    # Build lookup: exact description sentence -> (demo_name, joint_idx, joint_name, emb)
    lookup: dict[str, tuple[str, int, str, np.ndarray]] = {}
    for demo_name in ("crawling_human", "viking_worker", "stag", "wolf_lowpoly", "mech_striker"):
        dp = TOPO_REPO / "demo" / demo_name
        sk = np.load(dp / "skeleton.npz", allow_pickle=False)
        em = np.load(dp / "joint_sem.npy").astype(np.float32)
        for j, (jn, jd) in enumerate(zip(sk["joint_names"], sk["joint_descriptions"])):
            key = str(jd).strip()
            if key not in lookup:
                lookup[key] = (demo_name, int(j), str(jn), em[j])

    joint_sem = np.zeros((len(names), 4096), dtype=np.float32)
    sources = []
    missing = []
    for j, (nm, d) in enumerate(zip(names, descs)):
        key = d.strip()
        if key in lookup:
            dm, dj, djn, emb = lookup[key]
            joint_sem[j] = emb
            sources.append({"idx": j, "name": nm, "desc": d, "lex_src": dsrc[j], "emb_source_demo": dm, "emb_source_idx": dj, "emb_source_joint": djn})
        else:
            missing.append((j, nm, d))
            sources.append({"idx": j, "name": nm, "desc": d, "lex_src": dsrc[j], "emb_source_demo": None})

    print(f"Exact LLM2Vec embedding coverage: {len(names) - len(missing)}/{len(names)}")
    if missing:
        for m in missing:
            print("  MISSING:", m)
        raise SystemExit("Incomplete joint_sem coverage!")

    # Verify all embeddings finite & non-zero
    assert np.isfinite(joint_sem).all() and (np.linalg.norm(joint_sem, axis=1) > 0).all()

    # Save canonical rig npz (TopX format) + xbot52 extra fields in separate meta json
    np.savez(
        CACHE_DIR / "xbot52_rig.npz",
        joint_names=np.array(rig["joint_names"]),
        parents=rig["parents"].astype(np.int32),
        P_rest_global=rig["P_rest_global"].astype(np.float64),
        R_rest_global=rig["R_rest_global"].astype(np.float64),
        R_rest_local=rig["R_rest_local"].astype(np.float64),
        offset_parent_local=rig["offset_parent_local"].astype(np.float64),
        rotation_source_kind=rig["rotation_source_kind"],
        s_rig=np.array(rig["s_rig"], dtype=np.float64),
        joint_descriptions=np.array(descs),
        tpos_offsets=tpos_offsets,
        ground_shift=shift,
    )
    np.save(CACHE_DIR / "xbot52_joint_sem.npy", joint_sem)
    (CACHE_DIR / "xbot52_joint_sem_sources.json").write_text(json.dumps({
        "note": "Exact anatomical matches from TopX official precomputed demo joint_sem.npy (no live LLM2Vec 8B because meta-llama/Meta-Llama-3-8B-Instruct returned HTTP 401 without HF_TOKEN).",
        "coverage": f"{len(names) - len(missing)}/{len(names)}",
        "joints": sources,
    }, indent=2))
    # Also save zero text embedding for prompt-unconditional kinematic control (cfg_text=1.0)
    np.save(CACHE_DIR / "zero_text_emb.npy", np.zeros((4096,), dtype=np.float32))
    print(f"Saved xbot52_rig.npz, xbot52_joint_sem.npy, xbot52_joint_sem_sources.json, zero_text_emb.npy to {CACHE_DIR}")


if __name__ == "__main__":
    main()
