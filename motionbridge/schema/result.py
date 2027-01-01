"""MotionInitialPose and MotionResult data contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from motionbridge.schema.rig import SCHEMA_VERSION, SkeletonSpec


@dataclass
class MotionInitialPose:
    """Complete kinematic initial pose sequence built strictly from allowed observations.

    Stored independently of MotionObservation and MotionCondition so filled unknown DOFs
    NEVER enter hard constraint masks or rewrite observation provenance.
    """

    timestamps: np.ndarray  # float64 [T]
    fps: float
    source_frame_ids: np.ndarray  # int64 [T]
    skeleton: SkeletonSpec
    local_rotations: np.ndarray  # float64 [T, J, 4] (wxyz)
    root_positions: np.ndarray  # float64 [T, 3]
    global_positions_fk: np.ndarray  # float64 [T, J, 3]
    method: str  # direct_ik | slerp | pchip
    observed_joint_mask: np.ndarray  # bool [T, J], joints directly backed by condition at (t, j)
    observed_root_mask: np.ndarray  # bool [T]
    condition_ref: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        self.fps = float(self.fps)
        self.source_frame_ids = np.asarray(self.source_frame_ids, dtype=np.int64)
        self.local_rotations = np.asarray(self.local_rotations, dtype=np.float64)
        self.root_positions = np.asarray(self.root_positions, dtype=np.float64)
        self.global_positions_fk = np.asarray(self.global_positions_fk, dtype=np.float64)
        self.observed_joint_mask = np.asarray(self.observed_joint_mask, dtype=bool)
        self.observed_root_mask = np.asarray(self.observed_root_mask, dtype=bool)

    @property
    def num_frames(self) -> int:
        return int(self.timestamps.shape[0])


@dataclass
class MotionResult:
    """Unified animation output package with true FK pose, optional direct positions, and audit metadata."""

    timestamps: np.ndarray  # float64 [T]
    fps: float
    source_frame_ids: np.ndarray  # int64 [T]
    skeleton: SkeletonSpec
    local_rotations: np.ndarray  # float64 [T, J, 4] (wxyz)
    root_positions: np.ndarray  # float64 [T, 3]
    global_positions_fk: np.ndarray  # float64 [T, J, 3] (actual mesh-driving FK output!)
    backend_name: str
    global_positions_direct: Optional[np.ndarray] = None  # float64 [T, J, 3] if backend outputs direct positions
    condition_ref: dict[str, Any] = field(default_factory=dict)
    initial_pose_ref: dict[str, Any] = field(default_factory=dict)
    backend_mask_stats: dict[str, Any] = field(default_factory=dict)
    action_description: Optional[str] = None
    seed: Optional[int] = None
    backend_config: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    warnings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    export_audit: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        self.fps = float(self.fps)
        self.source_frame_ids = np.asarray(self.source_frame_ids, dtype=np.int64)
        self.local_rotations = np.asarray(self.local_rotations, dtype=np.float64)
        self.root_positions = np.asarray(self.root_positions, dtype=np.float64)
        self.global_positions_fk = np.asarray(self.global_positions_fk, dtype=np.float64)
        if self.global_positions_direct is not None:
            self.global_positions_direct = np.asarray(self.global_positions_direct, dtype=np.float64)

    @property
    def num_frames(self) -> int:
        return int(self.timestamps.shape[0])

    @property
    def num_joints(self) -> int:
        return self.skeleton.num_joints
