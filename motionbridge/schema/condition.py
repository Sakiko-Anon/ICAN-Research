"""Target-skeleton structured MotionCondition data contract (model-agnostic core deliverable)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from motionbridge.schema.observation import ConfidenceKind
from motionbridge.schema.rig import SCHEMA_VERSION, SkeletonSpec


@dataclass
class MotionCondition:
    """Model-agnostic structured motion condition on a target SkeletonSpec.

    Strictly separates:
      1. Real source observations
      2. Geometric derivations (e.g. target bone-length endpoints or minimal-arc Swing rotations)
      3. Reference/assumed poses (e.g. standing arms-down baseline for unobserved limbs)
      4. Hard constraint masks requested by the user/policy
      5. Unknown / unobservable DOFs (e.g. axial twist when only bone direction is observed)
    """

    timestamps: np.ndarray  # float64 [T], strictly increasing (seconds)
    fps: float
    source_frame_ids: np.ndarray  # int64 [T]
    skeleton: SkeletonSpec

    # Candidate / constraint arrays on target skeleton
    positions: np.ndarray  # float64 [T, J, 3]
    local_rotations: np.ndarray  # float64 [T, J, 4] (wxyz)
    edge_ids: list[str]  # [E]
    edge_parents: np.ndarray  # int32 [E]
    edge_children: np.ndarray  # int32 [E]
    bone_directions: np.ndarray  # float64 [T, E, 3] (unit vectors)
    root_positions: np.ndarray  # float64 [T, 3]
    root_rotations: np.ndarray  # float64 [T, 4] (wxyz)

    # Hard constraint request masks
    pos_mask: np.ndarray  # bool [T, J]
    rot_mask: np.ndarray  # bool [T, J]
    dir_mask: np.ndarray  # bool [T, E]
    root_pos_mask: np.ndarray  # bool [T]
    root_rot_mask: np.ndarray  # bool [T]

    # Per-entry provenance (values from Provenance)
    pos_provenance: np.ndarray  # <U32 [T, J]
    rot_provenance: np.ndarray  # <U32 [T, J]
    dir_provenance: np.ndarray  # <U32 [T, E]
    root_pos_provenance: np.ndarray  # <U32 [T]
    root_rot_provenance: np.ndarray  # <U32 [T]

    # Observability of axial twist around bone axis
    twist_observable: np.ndarray  # bool [T, J]

    # Explicit keyframe selection (does NOT replace per-joint masks!)
    keyframe_ids: np.ndarray  # int32 [Q]

    # Optional calibrated confidence (None when unknown)
    confidence_kind: str = ConfidenceKind.UNKNOWN
    confidence_pos: Optional[np.ndarray] = None  # float64 [T, J]
    confidence_rot: Optional[np.ndarray] = None  # float64 [T, J]
    confidence_dir: Optional[np.ndarray] = None  # float64 [T, E]

    # Optional user/experiment-supplied text description (NEVER inferred from BBox)
    action_description: Optional[str] = None

    # Traceability & policy metadata
    mapping_ref: dict[str, Any] = field(default_factory=dict)
    policy: dict[str, Any] = field(default_factory=dict)
    source_observation_ref: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        self.fps = float(self.fps)
        self.source_frame_ids = np.asarray(self.source_frame_ids, dtype=np.int64)
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.local_rotations = np.asarray(self.local_rotations, dtype=np.float64)
        self.edge_ids = [str(x) for x in self.edge_ids]
        self.edge_parents = np.asarray(self.edge_parents, dtype=np.int32)
        self.edge_children = np.asarray(self.edge_children, dtype=np.int32)
        self.bone_directions = np.asarray(self.bone_directions, dtype=np.float64)
        self.root_positions = np.asarray(self.root_positions, dtype=np.float64)
        self.root_rotations = np.asarray(self.root_rotations, dtype=np.float64)
        self.pos_mask = np.asarray(self.pos_mask, dtype=bool)
        self.rot_mask = np.asarray(self.rot_mask, dtype=bool)
        self.dir_mask = np.asarray(self.dir_mask, dtype=bool)
        self.root_pos_mask = np.asarray(self.root_pos_mask, dtype=bool)
        self.root_rot_mask = np.asarray(self.root_rot_mask, dtype=bool)
        self.pos_provenance = np.asarray(self.pos_provenance, dtype="<U32")
        self.rot_provenance = np.asarray(self.rot_provenance, dtype="<U32")
        self.dir_provenance = np.asarray(self.dir_provenance, dtype="<U32")
        self.root_pos_provenance = np.asarray(self.root_pos_provenance, dtype="<U32")
        self.root_rot_provenance = np.asarray(self.root_rot_provenance, dtype="<U32")
        self.twist_observable = np.asarray(self.twist_observable, dtype=bool)
        self.keyframe_ids = np.asarray(self.keyframe_ids, dtype=np.int32)
        for attr in ("confidence_pos", "confidence_rot", "confidence_dir"):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, np.asarray(val, dtype=np.float64))

    @property
    def num_frames(self) -> int:
        return int(self.timestamps.shape[0])

    @property
    def num_joints(self) -> int:
        return self.skeleton.num_joints

    @property
    def num_edges(self) -> int:
        return len(self.edge_ids)

    def mask_summary(self) -> dict[str, Any]:
        return {
            "num_frames": self.num_frames,
            "num_joints": self.num_joints,
            "num_edges": self.num_edges,
            "fps": self.fps,
            "pos_mask_fraction": round(float(self.pos_mask.mean()), 6) if self.pos_mask.size else 0.0,
            "rot_mask_fraction": round(float(self.rot_mask.mean()), 6) if self.rot_mask.size else 0.0,
            "dir_mask_fraction": round(float(self.dir_mask.mean()), 6) if self.dir_mask.size else 0.0,
            "root_pos_mask_fraction": round(float(self.root_pos_mask.mean()), 6) if self.root_pos_mask.size else 0.0,
            "root_rot_mask_fraction": round(float(self.root_rot_mask.mean()), 6) if self.root_rot_mask.size else 0.0,
            "twist_observable_fraction": round(float(self.twist_observable.mean()), 6) if self.twist_observable.size else 0.0,
            "num_keyframes": int(len(self.keyframe_ids)),
            "has_action_description": bool(self.action_description),
        }
