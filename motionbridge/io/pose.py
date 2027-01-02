"""Readers/writers for SkeletonSpec, ProxySpec, MappingSpec, and sparse/dense pose observations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from motionbridge.io.bundle import load_observation_bundle
from motionbridge.io.dancingbox import load_dancingbox_observation
from motionbridge.schema.mapping import MappingSpec
from motionbridge.schema.observation import ConfidenceKind, MotionObservation, Provenance
from motionbridge.schema.rig import FrameSpec, ProxySpec, SkeletonSpec
from motionbridge.schema.validation import (
    validate_observation,
    validate_proxy,
    validate_skeleton,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_structured_file(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        return dict(yaml.safe_load(text))
    return dict(json.loads(text))


def load_skeleton(path: Path | str) -> SkeletonSpec:
    p = Path(path)
    if p.suffix.lower() == ".npz":
        return import_skeleton_from_topx_npz(p)
    data = _load_structured_file(p)
    skel = SkeletonSpec.from_json_dict(data)
    validate_skeleton(skel)
    return skel


def save_skeleton(skel: SkeletonSpec, path: Path | str) -> Path:
    validate_skeleton(skel)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        p.write_text(yaml.safe_dump(skel.to_json_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
    else:
        p.write_text(json.dumps(skel.to_json_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_proxy(path: Path | str) -> ProxySpec:
    data = _load_structured_file(path)
    proxy = ProxySpec.from_json_dict(data)
    validate_proxy(proxy)
    return proxy


def save_proxy(proxy: ProxySpec, path: Path | str) -> Path:
    validate_proxy(proxy)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        p.write_text(yaml.safe_dump(proxy.to_json_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
    else:
        p.write_text(json.dumps(proxy.to_json_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_mapping(path: Path | str) -> MappingSpec:
    data = _load_structured_file(path)
    return MappingSpec.from_json_dict(data)


def save_mapping(mapping: MappingSpec, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        p.write_text(yaml.safe_dump(mapping.to_json_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
    else:
        p.write_text(json.dumps(mapping.to_json_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def import_skeleton_from_topx_npz(
    npz_path: Path | str,
    *,
    skeleton_id: str = "xbot52",
    asset_file: Optional[str] = None,
) -> SkeletonSpec:
    """Import a SkeletonSpec from a TopX cached rig NPZ (allow_pickle=False)."""
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as z:
        joint_names = [str(x) for x in z["joint_names"].tolist()]
        parents = z["parents"].astype(np.int32)
        P_rest = z["P_rest_global"].astype(np.float64)
        # Continuation-frame rigs can omit the canonical world-aligned offsets.
        if "tpos_offsets" in z:
            tpos_offsets = z["tpos_offsets"].astype(np.float64)
        else:
            tpos_offsets = P_rest - P_rest[parents]
            tpos_offsets[parents < 0] = 0
        J = len(joint_names)
        rest_local_rot = np.zeros((J, 4), dtype=np.float64)
        rest_local_rot[:, 0] = 1.0  # identity in canonical world-aligned tpos_offsets frame
        root_idx = int(np.where(parents == -1)[0][0])
        meta: dict[str, Any] = {
            "joint_descriptions": [str(x) for x in z["joint_descriptions"].tolist()]
            if "joint_descriptions" in z
            else list(joint_names),
            "topx_s_rig": float(z["s_rig"]) if "s_rig" in z else 1.0,
            "topx_rotation_source_kind": [str(x) for x in z["rotation_source_kind"].tolist()]
            if "rotation_source_kind" in z
            else [],
            "topx_R_rest_global": z["R_rest_global"].astype(np.float64).tolist() if "R_rest_global" in z else None,
            "topx_R_rest_local": z["R_rest_local"].astype(np.float64).tolist() if "R_rest_local" in z else None,
            "topx_offset_parent_local": z["offset_parent_local"].astype(np.float64).tolist()
            if "offset_parent_local" in z
            else None,
            "topx_ground_shift": z["ground_shift"].astype(np.float64).tolist() if "ground_shift" in z else [0.0, 0.0, 0.0],
        }
        # Record facing hip joints by ID if Mixamo-style names are present
        if "mixamorig:RightUpLeg" in joint_names and "mixamorig:LeftUpLeg" in joint_names:
            meta["face_joint_ids"] = ["mixamorig:RightUpLeg", "mixamorig:LeftUpLeg"]

    skel = SkeletonSpec(
        skeleton_id=skeleton_id,
        joint_ids=list(joint_names),
        joint_names=list(joint_names),
        parents=parents,
        rest_offsets=tpos_offsets,
        rest_local_rotations=rest_local_rot,
        rest_global_positions=P_rest,
        root_idx=root_idx,
        frame_spec=FrameSpec(
            handedness="right",
            up="+Y",
            forward="+Z",
            length_unit="BU",
            scale=1.0,
            quat_order="wxyz",
            rest_convention="identity_world_aligned",
            notes="Canonical world-aligned T-pose offsets; TopX continuation-frame rest rotations stored in metadata.",
        ),
        asset_ref={
            "rig_cache_file": p.name,
            "rig_cache_sha256": _sha256_file(p),
            "source_asset": asset_file or "",
            "extraction_method": "import_skeleton_from_topx_npz",
        },
        metadata=meta,
    )
    validate_skeleton(skel)
    return skel


def import_skeleton_from_unimate_cond_npy(
    cond_npy_path: Path | str,
    *,
    rig_key: str = "XBot52",
    skeleton_id: Optional[str] = None,
) -> SkeletonSpec:
    """Trusted local legacy importer for UniMate cond.npy (requires allow_pickle=True)."""
    p = Path(cond_npy_path)
    data = np.load(p, allow_pickle=True).item()
    rig = data[rig_key]
    joint_names = [str(x) for x in rig["joint_names"]]
    parents = np.asarray(rig["parents"], dtype=np.int32)
    tpos_offsets = np.asarray(rig["tpos_offsets"], dtype=np.float64)
    P_rest = np.asarray(rig["tpos_first_frame"], dtype=np.float64)
    J = len(joint_names)
    rest_local_rot = np.zeros((J, 4), dtype=np.float64)
    rest_local_rot[:, 0] = 1.0
    root_idx = int(np.where(parents == -1)[0][0])
    face_idxs = [int(i) for i in np.asarray(rig.get("face_joint_idxs", [])).tolist()]
    face_ids = [joint_names[i] for i in face_idxs if 0 <= i < J]
    skel = SkeletonSpec(
        skeleton_id=skeleton_id or rig_key.lower(),
        joint_ids=list(joint_names),
        joint_names=list(joint_names),
        parents=parents,
        rest_offsets=tpos_offsets,
        rest_local_rotations=rest_local_rot,
        rest_global_positions=P_rest,
        root_idx=root_idx,
        frame_spec=FrameSpec(
            handedness="right",
            up="+Y",
            forward="+Z",
            length_unit="BU",
            scale=1.0,
            quat_order="wxyz",
            rest_convention="identity_world_aligned",
            notes="Imported from trusted legacy UniMate cond.npy (tpos_offsets frame).",
        ),
        asset_ref={
            "rig_cache_file": p.name,
            "rig_cache_sha256": _sha256_file(p),
            "rig_key": rig_key,
            "extraction_method": "import_skeleton_from_unimate_cond_npy",
        },
        metadata={
            "face_joint_ids": face_ids,
            "object_type": str(rig.get("object_type", "mixamo")),
            "fbx_bind_tpos_local_rotations": np.asarray(rig["tpos_local_rotations"], dtype=np.float64).tolist(),
        },
    )
    validate_skeleton(skel)
    return skel


def load_pose_observation(
    input_path: Path | str,
    *,
    fps: Optional[float] = None,
    length_unit: str = "BU",
    source_type: str = "pose_sequence",
) -> MotionObservation:
    """Load an explicit sparse/dense joint pose package (NPZ or JSON), including MoCapAnything V2 motion.npz."""
    p = Path(input_path)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            joint_ids = [str(x) for x in z["joint_names"].tolist()]
            gpos = z["global_positions"].astype(np.float64) if "global_positions" in z else None
            lrot = z["local_rotations"].astype(np.float64) if "local_rotations" in z else None
            T = int(gpos.shape[0] if gpos is not None else lrot.shape[0])
            N = len(joint_ids)
            fps_val = float(fps if fps is not None else (float(z["fps"]) if "fps" in z else 30.0))
            if "timestamps" in z:
                timestamps = z["timestamps"].astype(np.float64)
            else:
                timestamps = np.arange(T, dtype=np.float64) / fps_val
            if "source_indices" in z:
                src_ids = z["source_indices"].astype(np.int64)
            else:
                src_ids = np.arange(T, dtype=np.int64)

            if "joint_pos_valid" in z:
                jpos_valid = z["joint_pos_valid"].astype(bool)
            elif gpos is not None:
                jpos_valid = np.all(np.isfinite(gpos), axis=-1)
            else:
                jpos_valid = None

            if "joint_rot_valid" in z:
                jrot_valid = z["joint_rot_valid"].astype(bool)
            elif lrot is not None:
                jrot_valid = np.all(np.isfinite(lrot), axis=-1)
            else:
                jrot_valid = None

            if "root_positions" in z:
                root_pos = z["root_positions"].astype(np.float64)
            elif gpos is not None:
                root_pos = gpos[:, 0].copy()
            else:
                root_pos = None

            root_pos_valid = (
                z["root_pos_valid"].astype(bool)
                if "root_pos_valid" in z
                else (np.all(np.isfinite(root_pos), axis=-1) if root_pos is not None else None)
            )
            root_rot = lrot[:, 0].copy() if lrot is not None else None
            root_rot_valid = (
                z["root_rot_valid"].astype(bool)
                if "root_rot_valid" in z
                else (jrot_valid[:, 0].copy() if jrot_valid is not None else None)
            )

            prov_j = np.full((T, N), Provenance.UNKNOWN, dtype="<U32")
            any_v = np.zeros((T, N), dtype=bool)
            if jpos_valid is not None:
                any_v |= jpos_valid
            if jrot_valid is not None:
                any_v |= jrot_valid
            prov_j[any_v] = Provenance.OBSERVED

            prov_r = np.full((T,), Provenance.UNKNOWN, dtype="<U32")
            if root_pos_valid is not None:
                prov_r[root_pos_valid] = Provenance.OBSERVED
            elif root_rot_valid is not None:
                prov_r[root_rot_valid] = Provenance.OBSERVED

            obs = MotionObservation(
                timestamps=timestamps,
                source_frame_ids=src_ids,
                joint_ids=joint_ids,
                joint_positions=gpos,
                joint_rotations=lrot,
                root_positions=root_pos,
                root_rotations=root_rot,
                joint_pos_valid=jpos_valid,
                joint_rot_valid=jrot_valid,
                root_pos_valid=root_pos_valid,
                root_rot_valid=root_rot_valid,
                provenance_joint=prov_j,
                provenance_root=prov_r,
                confidence_kind=ConfidenceKind.UNKNOWN,
                frame_spec=FrameSpec(
                    handedness="right",
                    up="+Y",
                    forward="+Z",
                    length_unit=length_unit,
                    quat_order="wxyz",
                ),
                source_ref={
                    "source_type": source_type,
                    "source_path": str(p),
                    "source_sha256": _sha256_file(p),
                    "source_fps": fps_val,
                    "total_source_frames": T,
                    "root_translation_observed": bool(root_pos_valid is not None and np.any(root_pos_valid)),
                },
            )
            validate_observation(obs)
            return obs

    # JSON / YAML explicit sparse keyframe pose package
    data = _load_structured_file(p)
    joint_ids = [str(x) for x in data["joint_ids"]]
    timestamps = np.asarray(data["timestamps"], dtype=np.float64)
    T = len(timestamps)
    N = len(joint_ids)
    src_ids = np.asarray(data.get("source_frame_ids", list(range(T))), dtype=np.int64)
    gpos = np.asarray(data["joint_positions"], dtype=np.float64) if "joint_positions" in data else None
    lrot = np.asarray(data["joint_rotations"], dtype=np.float64) if "joint_rotations" in data else None
    jpos_v = (
        np.asarray(data["joint_pos_valid"], dtype=bool)
        if "joint_pos_valid" in data
        else (np.all(np.isfinite(gpos), axis=-1) if gpos is not None else None)
    )
    jrot_v = (
        np.asarray(data["joint_rot_valid"], dtype=bool)
        if "joint_rot_valid" in data
        else (np.all(np.isfinite(lrot), axis=-1) if lrot is not None else None)
    )
    rpos = np.asarray(data["root_positions"], dtype=np.float64) if "root_positions" in data else None
    rpos_v = (
        np.asarray(data["root_pos_valid"], dtype=bool)
        if "root_pos_valid" in data
        else (np.all(np.isfinite(rpos), axis=-1) if rpos is not None else None)
    )
    rrot = np.asarray(data["root_rotations"], dtype=np.float64) if "root_rotations" in data else None
    rrot_v = (
        np.asarray(data["root_rot_valid"], dtype=bool)
        if "root_rot_valid" in data
        else (np.all(np.isfinite(rrot), axis=-1) if rrot is not None else None)
    )
    prov_j = np.full((T, N), Provenance.UNKNOWN, dtype="<U32")
    any_v = np.zeros((T, N), dtype=bool)
    if jpos_v is not None:
        any_v |= jpos_v
    if jrot_v is not None:
        any_v |= jrot_v
    prov_j[any_v] = Provenance.OBSERVED
    obs = MotionObservation(
        timestamps=timestamps,
        source_frame_ids=src_ids,
        joint_ids=joint_ids,
        joint_positions=gpos,
        joint_rotations=lrot,
        root_positions=rpos,
        root_rotations=rrot,
        joint_pos_valid=jpos_v,
        joint_rot_valid=jrot_v,
        root_pos_valid=rpos_v,
        root_rot_valid=rrot_v,
        provenance_joint=prov_j,
        confidence_kind=str(data.get("confidence_kind", ConfidenceKind.UNKNOWN)),
        frame_spec=FrameSpec.from_dict(data.get("frame_spec", {"length_unit": length_unit})),
        source_ref={
            "source_type": source_type,
            "source_path": str(p),
            "source_sha256": _sha256_file(p),
            "source_fps": float(data.get("fps", fps or 30.0)),
            "total_source_frames": int(data.get("total_source_frames", T)),
            "root_translation_observed": bool(rpos_v is not None and np.any(rpos_v)),
        },
    )
    validate_observation(obs)
    return obs


def load_observation(
    input_path: Path | str,
    *,
    source_type: str = "dancingbox",
    config: Optional[dict[str, Any]] = None,
) -> MotionObservation:
    """Unified observation entry point supporting dancingbox, pose_npz, pose_json, and bundle."""
    cfg = config or {}
    st = source_type.lower()
    if st in ("dancingbox", "dancingbox_split_bbox"):
        return load_dancingbox_observation(
            input_path,
            frame_mapping_path=cfg.get("frame_mapping_path"),
            source_fps=cfg.get("source_fps"),
            use_raw_arrays=bool(cfg.get("use_raw_arrays", False)),
        )
    if st in ("pose", "pose_npz", "pose_json", "mav2", "mocapanything_v2"):
        return load_pose_observation(
            input_path,
            fps=cfg.get("source_fps"),
            length_unit=str(cfg.get("length_unit", "BU")),
            source_type=st,
        )
    if st == "bundle":
        return load_observation_bundle(input_path)
    raise ValueError(f"Unsupported observation source_type: {source_type!r}")
