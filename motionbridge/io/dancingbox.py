"""DancingBox split-BBox observation reader -> standardized MotionObservation."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from motionbridge.schema.observation import ConfidenceKind, MotionObservation, Provenance
from motionbridge.schema.rig import FrameSpec
from motionbridge.schema.validation import ValidationError, validate_observation


def _sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_dancingbox_paths(
    input_path: Path | str,
    frame_mapping_path: Optional[Path | str] = None,
) -> tuple[Path, Optional[Path]]:
    p = Path(input_path)
    if (p / "bbox_split").is_dir():
        bbox_dir = p / "bbox_split"
        fm = Path(frame_mapping_path) if frame_mapping_path else (p / "pi3_work" / "frame_mapping.json")
    else:
        bbox_dir = p
        if frame_mapping_path:
            fm = Path(frame_mapping_path)
        elif (p / "frame_mapping.json").is_file():
            fm = p / "frame_mapping.json"
        elif (p.parent / "pi3_work" / "frame_mapping.json").is_file():
            fm = p.parent / "pi3_work" / "frame_mapping.json"
        else:
            fm = None
    if fm is not None and not fm.is_file():
        fm = None
    return bbox_dir, fm


def load_dancingbox_observation(
    input_path: Path | str,
    *,
    frame_mapping_path: Optional[Path | str] = None,
    source_fps: Optional[float] = None,
    use_raw_arrays: bool = False,
) -> MotionObservation:
    """Read a DancingBox split-BBox package into a target-agnostic MotionObservation.

    Key semantic guarantees:
      - Reads `valid_mask.npy` to separate true OBSERVED entries from OCCLUDED_INTERP entries.
        Even if `*_clean.npy` contains finite interpolated values, invalid entries keep
        `direction_valid=False`, `center_valid=False`, and `provenance_part=OCCLUDED_INTERP`.
      - Preserves exact original video `source_frame_ids` (S) and `timestamps_s` from
        `frame_mapping.json` without confusing downsampled MoCap indices with 30 FPS frames.
      - Labels `frame_spec.length_unit = "uncalibrated_pi3"` (never pretends meters).
      - Does NOT mark global root translation as observed.
      - Reads `validity.csv` `conf_median` as uncalibrated heuristic quality (never probability).
    """
    bbox_dir, fm_path = _resolve_dancingbox_paths(input_path, frame_mapping_path)
    if not bbox_dir.is_dir():
        raise FileNotFoundError(f"DancingBox bbox directory not found: {bbox_dir}")

    summary_path = bbox_dir / "mocap_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing mocap_summary.json in {bbox_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    part_ids = [str(x) for x in summary["labels"]]
    n_expected = int(summary["n_mocap_frames"])
    K = len(part_ids)

    axes_file = bbox_dir / ("segment_axes_raw.npy" if use_raw_arrays else "segment_axes_clean.npy")
    centers_file = bbox_dir / ("segment_centers_raw.npy" if use_raw_arrays else "segment_centers_clean.npy")
    bbox_file = bbox_dir / ("bboxs_raw.npy" if use_raw_arrays else "bboxs_clean.npy")
    valid_file = bbox_dir / "valid_mask.npy"

    for req in (axes_file, centers_file, valid_file):
        if not req.is_file():
            raise FileNotFoundError(f"Required DancingBox file missing: {req}")

    axes = np.load(axes_file, allow_pickle=False).astype(np.float64)
    centers = np.load(centers_file, allow_pickle=False).astype(np.float64)
    valid = np.load(valid_file, allow_pickle=False).astype(bool)
    bboxes = np.load(bbox_file, allow_pickle=False).astype(np.float64) if bbox_file.is_file() else None

    if axes.shape != (n_expected, K, 3):
        raise ValidationError(f"axes shape {axes.shape} != ({n_expected}, {K}, 3)", code="SHAPE_MISMATCH")
    if centers.shape != (n_expected, K, 3):
        raise ValidationError(f"centers shape {centers.shape} != ({n_expected}, {K}, 3)", code="SHAPE_MISMATCH")
    if valid.shape != (n_expected, K):
        raise ValidationError(f"valid_mask shape {valid.shape} != ({n_expected}, {K})", code="SHAPE_MISMATCH")
    if bboxes is not None and bboxes.shape != (n_expected, K, 8, 3):
        raise ValidationError(f"bboxs shape {bboxes.shape} != ({n_expected}, {K}, 8, 3)", code="SHAPE_MISMATCH")

    # Normalize valid axes defensively and verify finiteness on valid entries
    dir_valid = valid & np.all(np.isfinite(axes), axis=-1) & (np.linalg.norm(axes, axis=-1) > 1e-8)
    center_valid = valid & np.all(np.isfinite(centers), axis=-1)
    axes_unit = axes.copy()
    finite_nz = np.all(np.isfinite(axes_unit), axis=-1) & (np.linalg.norm(axes_unit, axis=-1) > 1e-8)
    axes_unit[finite_nz] = axes_unit[finite_nz] / np.linalg.norm(axes_unit[finite_nz], axis=-1, keepdims=True)

    # Provenance: OBSERVED where valid_mask is True & finite; OCCLUDED_INTERP where clean array filled a gap; UNKNOWN if NaN
    prov = np.full((n_expected, K), Provenance.UNKNOWN, dtype="<U32")
    for t in range(n_expected):
        for k in range(K):
            if dir_valid[t, k]:
                prov[t, k] = Provenance.OBSERVED
            elif finite_nz[t, k]:
                prov[t, k] = Provenance.OCCLUDED_INTERP
            else:
                prov[t, k] = Provenance.UNKNOWN

    # Timeline & source frame indices
    fm_meta: dict[str, Any] = {}
    if fm_path is not None:
        fm = json.loads(fm_path.read_text(encoding="utf-8"))
        fm_meta = dict(fm)
        src_ids = np.asarray(fm["source_indices"], dtype=np.int64)
        ts_raw = fm.get("timestamps_s")
        if ts_raw is not None and len(ts_raw) == n_expected:
            timestamps = np.asarray(ts_raw, dtype=np.float64)
        else:
            fps_val = float(source_fps or fm.get("fps", 30.0))
            timestamps = src_ids.astype(np.float64) / fps_val
        inferred_fps = float(source_fps or fm.get("fps", 30.0))
        total_source_frames = int(fm.get("total_source_frames", int(src_ids[-1]) + 1))
    else:
        inferred_fps = float(source_fps or 30.0)
        src_ids = np.full(n_expected, -1, dtype=np.int64)
        timestamps = np.arange(n_expected, dtype=np.float64) / inferred_fps
        total_source_frames = n_expected

    if len(src_ids) != n_expected or len(timestamps) != n_expected:
        raise ValidationError(
            f"frame_mapping length mismatch: expected {n_expected}, got src={len(src_ids)}, ts={len(timestamps)}",
            code="TIMELINE_MISMATCH",
        )

    # Parse optional heuristic quality from validity.csv (explicitly NOT calibrated confidence!)
    heur_qual: Optional[np.ndarray] = None
    heur_algo = ""
    validity_csv = bbox_dir / "validity.csv"
    if validity_csv.is_file():
        heur_qual = np.full((n_expected, K), np.nan, dtype=np.float64)
        heur_algo = "pi3_world_points_conf_median_uncalibrated"
        part_to_idx = {pid: idx for idx, pid in enumerate(part_ids)}
        with validity_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                m_idx = int(row["M"])
                pname = row.get("part", "")
                if pname in part_to_idx and 0 <= m_idx < n_expected:
                    val_str = str(row.get("conf_median", "")).strip()
                    if val_str:
                        heur_qual[m_idx, part_to_idx[pname]] = float(val_str)

    # Optional world_to_yup transform record
    world_align_meta: dict[str, Any] = {}
    w2y_path = bbox_dir / "world_to_yup.json"
    if w2y_path.is_file():
        world_align_meta = json.loads(w2y_path.read_text(encoding="utf-8"))

    frame_spec = FrameSpec(
        handedness="right",
        up="+Y",
        forward="+Z",
        length_unit="uncalibrated_pi3",
        scale=1.0,
        quat_order="wxyz",
        rest_convention="world_canonical_yup",
        notes=(
            "DancingBox Pi3 coordinates aligned via world_to_yup.json (+Y up, +X proxy-left, +Z front). "
            "Length unit is uncalibrated Pi3 scale (NOT metric meters)."
        ),
    )

    source_ref = {
        "source_type": "dancingbox_split_bbox",
        "bbox_dir": str(bbox_dir),
        "frame_mapping_path": str(fm_path) if fm_path else None,
        "axes_file": axes_file.name,
        "axes_sha256": _sha256_short(axes_file),
        "valid_mask_sha256": _sha256_short(valid_file),
        "mocap_summary_sha256": _sha256_short(summary_path),
        "source_fps": inferred_fps,
        "total_source_frames": total_source_frames,
        "n_mocap_frames": n_expected,
        "raw_all_parts_coverage_pct": summary.get("all_parts_coverage_pct"),
        "raw_per_part_summary": summary.get("per_part", {}),
        "root_translation_observed": False,
        "algorithm_version": "dancingbox_split_pca_obb_v1",
        "frame_mapping": {
            k: v for k, v in fm_meta.items() if k not in ("source_indices", "timestamps_s")
        },
        "world_to_yup": world_align_meta,
    }

    obs = MotionObservation(
        timestamps=timestamps,
        source_frame_ids=src_ids,
        part_ids=part_ids,
        bbox_corners=bboxes,
        part_centers=centers,
        part_directions=axes_unit,
        part_rotations=None,  # PCA BBox axes do NOT provide true rigid axial roll!
        center_valid=center_valid,
        direction_valid=dir_valid,
        rotation_valid=None,
        provenance_part=prov,
        confidence_kind=ConfidenceKind.UNCALIBRATED_HEURISTIC if heur_qual is not None else ConfidenceKind.UNKNOWN,
        confidence_part=None,
        heuristic_quality_part=heur_qual,
        heuristic_quality_algorithm=heur_algo,
        frame_spec=frame_spec,
        source_ref=source_ref,
    )
    validate_observation(obs)
    return obs
