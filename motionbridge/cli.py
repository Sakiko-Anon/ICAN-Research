"""Configuration-driven CLI for MotionBridge.

Usage examples:
  python -m motionbridge.cli inspect --config configs/motionbridge/example_run.yaml
  python -m motionbridge.cli prepare --config configs/motionbridge/example_run.yaml --out runs/prepare
  python -m motionbridge.cli generate --condition runs/prepare/condition --backend deterministic --out runs/ik
  python -m motionbridge.cli generate --condition runs/prepare/condition --backend unimate --config configs/motionbridge/example_run.yaml --out runs/unimate
  python -m motionbridge.cli generate --condition runs/prepare/condition --backend topx --config configs/motionbridge/example_run.yaml --out runs/topx
  python -m motionbridge.cli export --run runs/topx --config configs/motionbridge/example_run.yaml --out runs/topx/blender
  python -m motionbridge.cli verify --run runs/topx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from motionbridge.backends import BACKENDS, get_backend
from motionbridge.backends._subprocess_bridge import resolve_asset_path
from motionbridge.export.blender import export_blender_animation
from motionbridge.io.bundle import load_result_bundle
from motionbridge.io.pose import load_observation, load_proxy, load_skeleton
from motionbridge.mapping.report import resolve_config
from motionbridge.schema.validation import ValidationError
from motionbridge.pipeline.run import (
    generate_from_bundles,
    load_run_config,
    prepare_from_config,
    verify_run_dir,
)


def _cmd_map(args: argparse.Namespace) -> int:
    cfg = load_run_config(args.config)
    root = Path(args.assets_root or cfg.get("assets_root") or Path.cwd()).resolve()
    proxy = load_proxy(root / cfg["proxy"])
    target = load_skeleton(root / cfg["target"])
    mapping = resolve_config(cfg, root, proxy, target, args.out)
    print(json.dumps(mapping.to_json_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    cfg = load_run_config(args.config)
    root = Path(args.assets_root or cfg.get("assets_root") or Path.cwd()).resolve()
    inp = cfg["input"]
    obs = load_observation(
        resolve_asset_path(inp["path"], root),
        source_type=inp.get("source_type", "dancingbox"),
        config=inp,
    )
    proxy = load_proxy(resolve_asset_path(cfg["proxy"], root))
    target = load_skeleton(resolve_asset_path(cfg["target"], root))
    mapping = resolve_config(cfg, root, proxy, target)
    if inp.get("aliases"):
        aliases = load_run_config(root / inp["aliases"])
        obs.part_ids = [aliases[k] for k in obs.part_ids]
    assets = {}
    for name, required in {
        "unimate": ["unimate_repo", "checkpoint_dir", "rig_cond_npy"],
        "topx": ["topx_repo", "checkpoint_path", "rig_cache_npz", "joint_sem_npy"],
    }.items():
        opts = cfg.get("backends", {}).get(name)
        if not opts:
            assets[name] = {"status": "NOT_CONFIGURED"}
            continue
        if name == "topx" and opts.get("use_text_prompt", bool(cfg.get("policy", {}).get("action_description"))):
            required.append("text_emb_npy")
        missing = [k for k in required if not opts.get(k) or not (root / opts[k]).exists()]
        assets[name] = {"status": "BLOCKED" if missing else "FILES_PRESENT", "missing": missing}

    out = {
        "config": str(Path(args.config).resolve()),
        "assets_root": str(root),
        "proxy": {"proxy_id": proxy.proxy_id, "num_parts": proxy.num_parts, "part_ids": proxy.part_ids},
        "target_skeleton": {
            "skeleton_id": target.skeleton_id,
            "num_joints": target.num_joints,
            "root_joint": target.joint_ids[target.root_idx],
            "is_bfs_ordered": target.is_bfs_ordered(),
            "frame_spec": target.frame_spec.to_dict(),
        },
        "mapping": {
            "mode": mapping.metadata.get("mode", "manual"),
            "status": mapping.metadata.get("status", "validated"),
            "mapping_id": mapping.mapping_id,
            "num_chains": len(mapping.chains),
            "roles": [c.role for c in mapping.chains],
        },
        "observation_summary": obs.summary(),
        "backend_assets": assets,
        "backends": {k: get_backend(k).capabilities().to_dict() for k in sorted(BACKENDS.keys())},
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    cfg = load_run_config(args.config)
    audit = prepare_from_config(cfg, args.out, assets_root=args.assets_root)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    backend_opts = {}
    assets_root = args.assets_root
    if args.config:
        cfg = load_run_config(args.config)
        assets_root = assets_root or cfg.get("assets_root")
        backend_opts = dict((cfg.get("backends") or {}).get(args.backend, {}))
    if args.seed is not None:
        backend_opts["seed"] = int(args.seed)
    if args.method is not None:
        backend_opts["method"] = args.method
    if args.t_start is not None:
        backend_opts["t_start"] = float(args.t_start)

    rec = generate_from_bundles(
        args.condition,
        args.backend,
        args.out,
        initial_pose_dir=args.initial_pose,
        backend_options=backend_opts,
        assets_root=assets_root,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(rec, indent=2, ensure_ascii=False))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    rdir = Path(args.run).resolve()
    res_dir = rdir / "result" if (rdir / "result" / "metadata.json").is_file() else rdir
    res = load_result_bundle(res_dir)

    exp_cfg = {}
    assets_root = args.assets_root
    if args.config:
        cfg = load_run_config(args.config)
        assets_root = assets_root or cfg.get("assets_root")
        exp_cfg = dict(cfg.get("export") or {})

    rig_asset = args.rig_asset or exp_cfg.get("rig_asset")
    if not rig_asset:
        raise ValueError("Specify --rig-asset or provide export.rig_asset in --config")
    rig_path = resolve_asset_path(rig_asset, assets_root)
    out_dir = Path(args.out or (rdir / "blender")).resolve()

    audit = export_blender_animation(
        res,
        rig_path,
        out_dir,
        blender_executable=args.blender or str(exp_cfg.get("blender_executable", "auto")),
        save_blend=bool(exp_cfg.get("save_blend", True)),
        save_glb=bool(exp_cfg.get("save_glb", True)),
        save_fbx=bool(exp_cfg.get("save_fbx", True)),
        render_preview=bool(args.render_preview or exp_cfg.get("render_preview", False)),
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0 if audit.get("pass") else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    report = verify_run_dir(args.run)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("pass") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="motionbridge", description="MotionBridge v0.2 CLI")
    sub = p.add_subparsers(dest="command", required=True)
    p_map = sub.add_parser("map", help="Resolve a registration without reading action frames")
    p_map.add_argument("--config", required=True)
    p_map.add_argument("--assets-root")
    p_map.add_argument("--out", required=True)
    p_map.set_defaults(func=_cmd_map)

    p_ins = sub.add_parser("inspect", help="Inspect config, observation, skeleton, mapping, and backend capabilities")
    p_ins.add_argument("--config", required=True)
    p_ins.add_argument("--assets-root", default=None)
    p_ins.set_defaults(func=_cmd_inspect)

    p_prep = sub.add_parser("prepare", help="Build observation, condition, and initial_pose bundles")
    p_prep.add_argument("--config", required=True)
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--assets-root", default=None)
    p_prep.set_defaults(func=_cmd_prepare)

    p_gen = sub.add_parser("generate", help="Run a motion backend on a prepared MotionCondition bundle")
    p_gen.add_argument("--condition", required=True)
    p_gen.add_argument("--backend", required=True, choices=sorted(BACKENDS.keys()))
    p_gen.add_argument("--out", required=True)
    p_gen.add_argument("--initial-pose", default=None)
    p_gen.add_argument("--config", default=None)
    p_gen.add_argument("--assets-root", default=None)
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.add_argument("--method", default=None)
    p_gen.add_argument("--t-start", type=float, default=None)
    p_gen.add_argument("--dry-run", action="store_true", help="CPU-only adapter audit without GPU sampling")
    p_gen.set_defaults(func=_cmd_generate)

    p_exp = sub.add_parser("export", help="Export a run's MotionResult to editable Blender (.blend/.glb/.fbx)")
    p_exp.add_argument("--run", required=True)
    p_exp.add_argument("--out", default=None)
    p_exp.add_argument("--config", default=None)
    p_exp.add_argument("--rig-asset", default=None)
    p_exp.add_argument("--assets-root", default=None)
    p_exp.add_argument("--blender", default=None)
    p_exp.add_argument("--render-preview", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    p_ver = sub.add_parser("verify", help="Verify a MotionBridge run directory")
    p_ver.add_argument("--run", required=True)
    p_ver.set_defaults(func=_cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValidationError, ValueError, OSError, KeyError) as exc:
        print(json.dumps({"code": getattr(exc, "code", "INVALID_INPUT"), "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
