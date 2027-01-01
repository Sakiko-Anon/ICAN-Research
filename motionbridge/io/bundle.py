"""Directory-bundle persistence (metadata.json + arrays.npz, strictly allow_pickle=False)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from motionbridge.schema.condition import MotionCondition
from motionbridge.schema.observation import MotionObservation
from motionbridge.schema.result import MotionInitialPose, MotionResult
from motionbridge.schema.rig import SCHEMA_VERSION, FrameSpec, SkeletonSpec
from motionbridge.schema.validation import (
    validate_condition,
    validate_initial_pose,
    validate_observation,
    validate_result,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_bundle_sha256(bundle_dir: Path | str) -> str:
    """Compute a deterministic combined SHA256 over metadata.json and arrays.npz."""
    d = Path(bundle_dir)
    h = hashlib.sha256()
    for fname in ("metadata.json", "arrays.npz"):
        p = d / fname
        if p.exists():
            h.update(fname.encode("utf-8"))
            h.update(_sha256_file(p).encode("utf-8"))
    return h.hexdigest()


def _write_bundle(out_dir: Path | str, metadata: dict[str, Any], arrays: dict[str, np.ndarray]) -> Path:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    clean_arrays: dict[str, np.ndarray] = {}
    array_manifest: dict[str, dict[str, Any]] = {}
    for key, val in arrays.items():
        if val is None:
            continue
        arr = np.asarray(val)
        if arr.dtype == object:
            raise TypeError(f"Refusing to serialize object-dtype array '{key}' (pickle prohibited)")
        clean_arrays[key] = arr
        array_manifest[key] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    meta_out = dict(metadata)
    meta_out["arrays"] = array_manifest
    np.savez_compressed(d / "arrays.npz", **clean_arrays)
    meta_out["arrays_sha256"] = _sha256_file(d / "arrays.npz")
    (d / "metadata.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return d


def _read_bundle(bundle_dir: Path | str, expected_kind: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    d = Path(bundle_dir)
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    kind = meta.get("kind")
    if kind != expected_kind:
        raise ValueError(f"Expected bundle kind '{expected_kind}', got '{kind}' in {d}")
    with np.load(d / "arrays.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def _skeleton_arrays(skel: SkeletonSpec, prefix: str = "skel_") -> dict[str, np.ndarray]:
    return {
        f"{prefix}parents": skel.parents.astype(np.int32),
        f"{prefix}rest_offsets": skel.rest_offsets.astype(np.float64),
        f"{prefix}rest_local_rotations": skel.rest_local_rotations.astype(np.float64),
        f"{prefix}rest_global_positions": skel.rest_global_positions.astype(np.float64),
    }


def _skeleton_from_bundle(meta: dict[str, Any], arrays: dict[str, np.ndarray], prefix: str = "skel_") -> SkeletonSpec:
    sm = meta["skeleton"]
    return SkeletonSpec(
        skeleton_id=str(sm["skeleton_id"]),
        joint_ids=[str(x) for x in sm["joint_ids"]],
        joint_names=[str(x) for x in sm["joint_names"]],
        parents=arrays[f"{prefix}parents"],
        rest_offsets=arrays[f"{prefix}rest_offsets"],
        rest_local_rotations=arrays[f"{prefix}rest_local_rotations"],
        rest_global_positions=arrays[f"{prefix}rest_global_positions"],
        root_idx=int(sm["root_idx"]),
        frame_spec=FrameSpec.from_dict(sm["frame_spec"]),
        asset_ref=dict(sm.get("asset_ref", {})),
        metadata=dict(sm.get("metadata", {})),
        schema_version=str(sm.get("schema_version", SCHEMA_VERSION)),
    )


def save_observation_bundle(obs: MotionObservation, out_dir: Path | str) -> Path:
    validate_observation(obs)
    meta = {
        "schema_version": obs.schema_version,
        "kind": "MotionObservation",
        "part_ids": list(obs.part_ids),
        "joint_ids": list(obs.joint_ids),
        "confidence_kind": obs.confidence_kind,
        "heuristic_quality_algorithm": obs.heuristic_quality_algorithm,
        "frame_spec": obs.frame_spec.to_dict(),
        "source_ref": dict(obs.source_ref),
        "metadata": dict(obs.metadata),
        "summary": obs.summary(),
    }
    arrays = {
        "timestamps": obs.timestamps,
        "source_frame_ids": obs.source_frame_ids,
        "bbox_corners": obs.bbox_corners,
        "part_centers": obs.part_centers,
        "part_directions": obs.part_directions,
        "part_rotations": obs.part_rotations,
        "joint_positions": obs.joint_positions,
        "joint_rotations": obs.joint_rotations,
        "root_positions": obs.root_positions,
        "root_rotations": obs.root_rotations,
        "center_valid": obs.center_valid,
        "direction_valid": obs.direction_valid,
        "rotation_valid": obs.rotation_valid,
        "joint_pos_valid": obs.joint_pos_valid,
        "joint_rot_valid": obs.joint_rot_valid,
        "root_pos_valid": obs.root_pos_valid,
        "root_rot_valid": obs.root_rot_valid,
        "provenance_part": obs.provenance_part,
        "provenance_joint": obs.provenance_joint,
        "provenance_root": obs.provenance_root,
        "confidence_part": obs.confidence_part,
        "confidence_joint": obs.confidence_joint,
        "heuristic_quality_part": obs.heuristic_quality_part,
    }
    return _write_bundle(out_dir, meta, arrays)


def load_observation_bundle(bundle_dir: Path | str) -> MotionObservation:
    meta, arr = _read_bundle(bundle_dir, "MotionObservation")
    obs = MotionObservation(
        timestamps=arr["timestamps"],
        source_frame_ids=arr["source_frame_ids"],
        part_ids=list(meta.get("part_ids", [])),
        bbox_corners=arr.get("bbox_corners"),
        part_centers=arr.get("part_centers"),
        part_directions=arr.get("part_directions"),
        part_rotations=arr.get("part_rotations"),
        joint_ids=list(meta.get("joint_ids", [])),
        joint_positions=arr.get("joint_positions"),
        joint_rotations=arr.get("joint_rotations"),
        root_positions=arr.get("root_positions"),
        root_rotations=arr.get("root_rotations"),
        center_valid=arr.get("center_valid"),
        direction_valid=arr.get("direction_valid"),
        rotation_valid=arr.get("rotation_valid"),
        joint_pos_valid=arr.get("joint_pos_valid"),
        joint_rot_valid=arr.get("joint_rot_valid"),
        root_pos_valid=arr.get("root_pos_valid"),
        root_rot_valid=arr.get("root_rot_valid"),
        provenance_part=arr.get("provenance_part"),
        provenance_joint=arr.get("provenance_joint"),
        provenance_root=arr.get("provenance_root"),
        confidence_kind=str(meta.get("confidence_kind", "unknown")),
        confidence_part=arr.get("confidence_part"),
        confidence_joint=arr.get("confidence_joint"),
        heuristic_quality_part=arr.get("heuristic_quality_part"),
        heuristic_quality_algorithm=str(meta.get("heuristic_quality_algorithm", "")),
        frame_spec=FrameSpec.from_dict(meta.get("frame_spec", {})),
        source_ref=dict(meta.get("source_ref", {})),
        metadata=dict(meta.get("metadata", {})),
        schema_version=str(meta.get("schema_version", SCHEMA_VERSION)),
    )
    validate_observation(obs)
    return obs


def save_condition_bundle(cond: MotionCondition, out_dir: Path | str) -> Path:
    validate_condition(cond)
    meta = {
        "schema_version": cond.schema_version,
        "kind": "MotionCondition",
        "fps": cond.fps,
        "edge_ids": list(cond.edge_ids),
        "skeleton": cond.skeleton.to_metadata_dict(),
        "confidence_kind": cond.confidence_kind,
        "action_description": cond.action_description,
        "mapping_ref": dict(cond.mapping_ref),
        "policy": dict(cond.policy),
        "source_observation_ref": dict(cond.source_observation_ref),
        "metadata": dict(cond.metadata),
        "mask_summary": cond.mask_summary(),
    }
    arrays = {
        **_skeleton_arrays(cond.skeleton),
        "timestamps": cond.timestamps,
        "source_frame_ids": cond.source_frame_ids,
        "positions": cond.positions,
        "local_rotations": cond.local_rotations,
        "edge_parents": cond.edge_parents,
        "edge_children": cond.edge_children,
        "bone_directions": cond.bone_directions,
        "root_positions": cond.root_positions,
        "root_rotations": cond.root_rotations,
        "pos_mask": cond.pos_mask,
        "rot_mask": cond.rot_mask,
        "dir_mask": cond.dir_mask,
        "root_pos_mask": cond.root_pos_mask,
        "root_rot_mask": cond.root_rot_mask,
        "pos_provenance": cond.pos_provenance,
        "rot_provenance": cond.rot_provenance,
        "dir_provenance": cond.dir_provenance,
        "root_pos_provenance": cond.root_pos_provenance,
        "root_rot_provenance": cond.root_rot_provenance,
        "twist_observable": cond.twist_observable,
        "keyframe_ids": cond.keyframe_ids,
        "confidence_pos": cond.confidence_pos,
        "confidence_rot": cond.confidence_rot,
        "confidence_dir": cond.confidence_dir,
    }
    return _write_bundle(out_dir, meta, arrays)


def load_condition_bundle(bundle_dir: Path | str) -> MotionCondition:
    meta, arr = _read_bundle(bundle_dir, "MotionCondition")
    skel = _skeleton_from_bundle(meta, arr)
    cond = MotionCondition(
        timestamps=arr["timestamps"],
        fps=float(meta["fps"]),
        source_frame_ids=arr["source_frame_ids"],
        skeleton=skel,
        positions=arr["positions"],
        local_rotations=arr["local_rotations"],
        edge_ids=list(meta.get("edge_ids", [])),
        edge_parents=arr["edge_parents"],
        edge_children=arr["edge_children"],
        bone_directions=arr["bone_directions"],
        root_positions=arr["root_positions"],
        root_rotations=arr["root_rotations"],
        pos_mask=arr["pos_mask"],
        rot_mask=arr["rot_mask"],
        dir_mask=arr["dir_mask"],
        root_pos_mask=arr["root_pos_mask"],
        root_rot_mask=arr["root_rot_mask"],
        pos_provenance=arr["pos_provenance"],
        rot_provenance=arr["rot_provenance"],
        dir_provenance=arr["dir_provenance"],
        root_pos_provenance=arr["root_pos_provenance"],
        root_rot_provenance=arr["root_rot_provenance"],
        twist_observable=arr["twist_observable"],
        keyframe_ids=arr["keyframe_ids"],
        confidence_kind=str(meta.get("confidence_kind", "unknown")),
        confidence_pos=arr.get("confidence_pos"),
        confidence_rot=arr.get("confidence_rot"),
        confidence_dir=arr.get("confidence_dir"),
        action_description=meta.get("action_description"),
        mapping_ref=dict(meta.get("mapping_ref", {})),
        policy=dict(meta.get("policy", {})),
        source_observation_ref=dict(meta.get("source_observation_ref", {})),
        metadata=dict(meta.get("metadata", {})),
        schema_version=str(meta.get("schema_version", SCHEMA_VERSION)),
    )
    validate_condition(cond)
    return cond


def save_initial_pose_bundle(init: MotionInitialPose, out_dir: Path | str) -> Path:
    validate_initial_pose(init)
    meta = {
        "schema_version": init.schema_version,
        "kind": "MotionInitialPose",
        "fps": init.fps,
        "method": init.method,
        "skeleton": init.skeleton.to_metadata_dict(),
        "condition_ref": dict(init.condition_ref),
        "metadata": dict(init.metadata),
    }
    arrays = {
        **_skeleton_arrays(init.skeleton),
        "timestamps": init.timestamps,
        "source_frame_ids": init.source_frame_ids,
        "local_rotations": init.local_rotations,
        "root_positions": init.root_positions,
        "global_positions_fk": init.global_positions_fk,
        "observed_joint_mask": init.observed_joint_mask,
        "observed_root_mask": init.observed_root_mask,
    }
    return _write_bundle(out_dir, meta, arrays)


def load_initial_pose_bundle(bundle_dir: Path | str) -> MotionInitialPose:
    meta, arr = _read_bundle(bundle_dir, "MotionInitialPose")
    skel = _skeleton_from_bundle(meta, arr)
    init = MotionInitialPose(
        timestamps=arr["timestamps"],
        fps=float(meta["fps"]),
        source_frame_ids=arr["source_frame_ids"],
        skeleton=skel,
        local_rotations=arr["local_rotations"],
        root_positions=arr["root_positions"],
        global_positions_fk=arr["global_positions_fk"],
        method=str(meta["method"]),
        observed_joint_mask=arr["observed_joint_mask"],
        observed_root_mask=arr["observed_root_mask"],
        condition_ref=dict(meta.get("condition_ref", {})),
        metadata=dict(meta.get("metadata", {})),
        schema_version=str(meta.get("schema_version", SCHEMA_VERSION)),
    )
    validate_initial_pose(init)
    return init


def save_result_bundle(res: MotionResult, out_dir: Path | str) -> Path:
    validate_result(res)
    meta = {
        "schema_version": res.schema_version,
        "kind": "MotionResult",
        "fps": res.fps,
        "backend_name": res.backend_name,
        "skeleton": res.skeleton.to_metadata_dict(),
        "condition_ref": dict(res.condition_ref),
        "initial_pose_ref": dict(res.initial_pose_ref),
        "backend_mask_stats": dict(res.backend_mask_stats),
        "action_description": res.action_description,
        "seed": res.seed,
        "backend_config": dict(res.backend_config),
        "elapsed_s": float(res.elapsed_s),
        "warnings": list(res.warnings),
        "limitations": list(res.limitations),
        "export_audit": dict(res.export_audit),
        "metadata": dict(res.metadata),
    }
    arrays = {
        **_skeleton_arrays(res.skeleton),
        "timestamps": res.timestamps,
        "source_frame_ids": res.source_frame_ids,
        "local_rotations": res.local_rotations,
        "root_positions": res.root_positions,
        "global_positions_fk": res.global_positions_fk,
        "global_positions_direct": res.global_positions_direct,
    }
    return _write_bundle(out_dir, meta, arrays)


def load_result_bundle(bundle_dir: Path | str) -> MotionResult:
    meta, arr = _read_bundle(bundle_dir, "MotionResult")
    skel = _skeleton_from_bundle(meta, arr)
    res = MotionResult(
        timestamps=arr["timestamps"],
        fps=float(meta["fps"]),
        source_frame_ids=arr["source_frame_ids"],
        skeleton=skel,
        local_rotations=arr["local_rotations"],
        root_positions=arr["root_positions"],
        global_positions_fk=arr["global_positions_fk"],
        backend_name=str(meta["backend_name"]),
        global_positions_direct=arr.get("global_positions_direct"),
        condition_ref=dict(meta.get("condition_ref", {})),
        initial_pose_ref=dict(meta.get("initial_pose_ref", {})),
        backend_mask_stats=dict(meta.get("backend_mask_stats", {})),
        action_description=meta.get("action_description"),
        seed=meta.get("seed"),
        backend_config=dict(meta.get("backend_config", {})),
        elapsed_s=float(meta.get("elapsed_s", 0.0)),
        warnings=list(meta.get("warnings", [])),
        limitations=list(meta.get("limitations", [])),
        export_audit=dict(meta.get("export_audit", {})),
        metadata=dict(meta.get("metadata", {})),
        schema_version=str(meta.get("schema_version", SCHEMA_VERSION)),
    )
    validate_result(res)
    return res
