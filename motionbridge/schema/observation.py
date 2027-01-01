"""Source proxy MotionObservation data contract (independent of target skeleton and generative models)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from motionbridge.schema.rig import SCHEMA_VERSION, FrameSpec


class Provenance:
    """Explicit origin classification for every observation and condition entry."""

    OBSERVED = "observed"
    RESAMPLED = "resampled"
    OCCLUDED_INTERP = "occluded_interp"
    GEOMETRIC_DERIVED = "geometric_derived"
    ASSUMED = "assumed"
    UNKNOWN = "unknown"

    ALL = frozenset({
        OBSERVED,
        RESAMPLED,
        OCCLUDED_INTERP,
        GEOMETRIC_DERIVED,
        ASSUMED,
        UNKNOWN,
    })


class ConfidenceKind:
    """Explicitly separates calibrated probability confidence from heuristic scores or unknowns."""

    CALIBRATED_PROB = "calibrated_prob"
    UNCALIBRATED_HEURISTIC = "uncalibrated_heuristic"
    UNKNOWN = "unknown"

    ALL = frozenset({CALIBRATED_PROB, UNCALIBRATED_HEURISTIC, UNKNOWN})


@dataclass
class MotionObservation:
    """Standardized source proxy observation package.

    Contains ZERO target-skeleton indices, HML-12 channels, or KTJD-17 channels.
    Strictly distinguishes part geometric centers from joint locations, and
    real observations from interpolated / cleaned values.
    """

    timestamps: np.ndarray  # float64 [T], strictly increasing (seconds)
    source_frame_ids: np.ndarray  # int64 [T], -1 when unavailable
    part_ids: list[str] = field(default_factory=list)  # [K]
    bbox_corners: Optional[np.ndarray] = None  # float64 [T, K, 8, 3]
    part_centers: Optional[np.ndarray] = None  # float64 [T, K, 3] (part center, NOT joint!)
    part_directions: Optional[np.ndarray] = None  # float64 [T, K, 3] (prox->dist unit vectors)
    part_rotations: Optional[np.ndarray] = None  # float64 [T, K, 4] (wxyz, only if true rigid pose observed)

    joint_ids: list[str] = field(default_factory=list)  # [N], for direct source joint pose inputs
    joint_positions: Optional[np.ndarray] = None  # float64 [T, N, 3]
    joint_rotations: Optional[np.ndarray] = None  # float64 [T, N, 4] (wxyz)

    root_positions: Optional[np.ndarray] = None  # float64 [T, 3]
    root_rotations: Optional[np.ndarray] = None  # float64 [T, 4] (wxyz)

    center_valid: Optional[np.ndarray] = None  # bool [T, K]
    direction_valid: Optional[np.ndarray] = None  # bool [T, K]
    rotation_valid: Optional[np.ndarray] = None  # bool [T, K]
    joint_pos_valid: Optional[np.ndarray] = None  # bool [T, N]
    joint_rot_valid: Optional[np.ndarray] = None  # bool [T, N]
    root_pos_valid: Optional[np.ndarray] = None  # bool [T]
    root_rot_valid: Optional[np.ndarray] = None  # bool [T]

    provenance_part: Optional[np.ndarray] = None  # <U32 [T, K]
    provenance_joint: Optional[np.ndarray] = None  # <U32 [T, N]
    provenance_root: Optional[np.ndarray] = None  # <U32 [T]

    # Calibrated confidence (only populated when calibrated; otherwise None)
    confidence_kind: str = ConfidenceKind.UNKNOWN
    confidence_part: Optional[np.ndarray] = None  # float64 [T, K]
    confidence_joint: Optional[np.ndarray] = None  # float64 [T, N]

    # Uncalibrated heuristic quality (e.g. Pi3 conf_median); explicitly separate from confidence!
    heuristic_quality_part: Optional[np.ndarray] = None  # float64 [T, K]
    heuristic_quality_algorithm: str = ""

    frame_spec: FrameSpec = field(
        default_factory=lambda: FrameSpec(length_unit="uncalibrated_pi3")
    )
    source_ref: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        self.source_frame_ids = np.asarray(self.source_frame_ids, dtype=np.int64)
        self.part_ids = [str(x) for x in self.part_ids]
        self.joint_ids = [str(x) for x in self.joint_ids]
        for attr in (
            "bbox_corners",
            "part_centers",
            "part_directions",
            "part_rotations",
            "joint_positions",
            "joint_rotations",
            "root_positions",
            "root_rotations",
            "confidence_part",
            "confidence_joint",
            "heuristic_quality_part",
        ):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, np.asarray(val, dtype=np.float64))
        for attr in (
            "center_valid",
            "direction_valid",
            "rotation_valid",
            "joint_pos_valid",
            "joint_rot_valid",
            "root_pos_valid",
            "root_rot_valid",
        ):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, np.asarray(val, dtype=bool))
        for attr in ("provenance_part", "provenance_joint", "provenance_root"):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, np.asarray(val, dtype="<U32"))

    @property
    def num_frames(self) -> int:
        return int(self.timestamps.shape[0])

    @property
    def num_parts(self) -> int:
        return len(self.part_ids)

    @property
    def num_joints(self) -> int:
        return len(self.joint_ids)

    def part_index(self, part_id: str) -> int:
        return self.part_ids.index(part_id)

    def joint_index(self, joint_id: str) -> int:
        return self.joint_ids.index(joint_id)

    def summary(self) -> dict[str, Any]:
        part_cov = {}
        if self.direction_valid is not None:
            for k, pid in enumerate(self.part_ids):
                obs_n = int(self.direction_valid[:, k].sum())
                part_cov[pid] = {
                    "direction_valid_frames": obs_n,
                    "direction_coverage_pct": round(100.0 * obs_n / max(self.num_frames, 1), 2),
                }
        joint_cov = {}
        if self.joint_pos_valid is not None or self.joint_rot_valid is not None:
            for j, jid in enumerate(self.joint_ids):
                joint_cov[jid] = {
                    "pos_valid_frames": int(self.joint_pos_valid[:, j].sum()) if self.joint_pos_valid is not None else 0,
                    "rot_valid_frames": int(self.joint_rot_valid[:, j].sum()) if self.joint_rot_valid is not None else 0,
                }
        return {
            "num_frames": self.num_frames,
            "duration_s": round(float(self.timestamps[-1] - self.timestamps[0]), 6) if self.num_frames >= 2 else 0.0,
            "num_parts": self.num_parts,
            "num_joints": self.num_joints,
            "part_coverage": part_cov,
            "joint_coverage_count": len(joint_cov),
            "confidence_kind": self.confidence_kind,
            "length_unit": self.frame_spec.length_unit,
            "root_translation_observed": bool(self.root_pos_valid is not None and np.any(self.root_pos_valid)),
        }
