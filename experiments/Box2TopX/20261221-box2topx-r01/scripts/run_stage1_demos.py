"""Stage 1: Run official TopX demos and record runtime, VRAM, |direct-fk| gap, and BVH error."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

ROOT = Path("/mnt/d/Projects/SSH/ican")
REPO = ROOT / "topx/TopX-OOD-Code"
CKPT = ROOT / "topx/models/topx.pt"
OUT = ROOT / "experiments/Box2TopX/20261221-box2topx-r01/runs/official_demos"
PY = "/home/felix/miniconda3/envs/topx/bin/python"

DEMOS = [
    ("bat", "text_emb_1.npy", 60, 7, "ref_1"),
    ("bear", "text_emb_1.npy", 200, 17, "ref_1"),
    ("crawling_human", "text_emb_1.npy", 149, 17, "ref_1"),
    ("mech_striker", "text_emb_1.npy", 31, 17, "ref_1"),
    ("mech_striker", "text_emb_2.npy", 26, 17, "ref_2"),
    ("spider", "text_emb_1.npy", 31, 17, "ref_1"),
    ("stag", "text_emb_1.npy", 92, 7, "ref_1"),
    ("triceratops", "text_emb_1.npy", 61, 7, "ref_1"),
    ("triceratops", "text_emb_2.npy", 130, 7, "ref_2"),
    ("viking_worker", "text_emb_1.npy", 68, 17, "ref_1"),
    ("viking_worker", "text_emb_2.npy", 34, 17, "ref_2"),
    ("wolf_lowpoly", "text_emb_1.npy", 113, 7, "ref_1"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sk, emb, frames, seed, name in DEMOS:
        d = REPO / "demo" / sk
        out_dir = OUT / sk
        cmd = [
            PY, str(REPO / "scripts/generate.py"),
            "--ckpt", str(CKPT),
            "--skeleton", str(d / "skeleton.npz"),
            "--keep_rest_rotations",
            "--text_emb", str(d / emb),
            "--joint_sem", str(d / "joint_sem.npy"),
            "--frames", str(frames),
            "--seed", str(seed),
            "--out", str(out_dir),
            "--name", name,
            "--force",
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
        dt = time.perf_counter() - t0
        log_path = OUT / f"{sk}_{name}.log"
        log_path.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
        ok = proc.returncode == 0
        gap = None
        bvh_err = None
        for line in proc.stdout.splitlines():
            if "|direct - fk| max" in line:
                try:
                    gap = float(line.split("|direct - fk| max")[1].strip().split()[0])
                except Exception:
                    pass
            if "BVH read-back FK error" in line:
                try:
                    bvh_err = float(line.split("BVH read-back FK error")[1].strip().split()[0])
                except Exception:
                    pass
        row = {
            "demo": sk, "name": name, "frames": frames, "seed": seed,
            "ok": ok, "returncode": proc.returncode, "elapsed_s": round(dt, 2),
            "direct_minus_fk_max_over_srig": gap, "bvh_fk_err_over_srig": bvh_err,
        }
        rows.append(row)
        print(f"  {sk:16s} {name} f={frames:3d} ok={ok} t={dt:5.2f}s |dir-fk|/s={gap} bvh_err={bvh_err}")
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"Done: {sum(r['ok'] for r in rows)}/{len(rows)} demos passed -> {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
