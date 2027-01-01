"""Schema package for MotionBridge v0.1 data contracts."""

from motionbridge.schema.condition import MotionCondition
from motionbridge.schema.mapping import (
    ChainMapping,
    JointDirectMapping,
    MappingSpec,
    PartEdgeMapping,
)
from motionbridge.schema.observation import ConfidenceKind, MotionObservation, Provenance
from motionbridge.schema.result import MotionInitialPose, MotionResult
from motionbridge.schema.rig import FrameSpec, ProxySpec, SkeletonSpec
from motionbridge.schema.validation import (
    ValidationError,
    validate_condition,
    validate_initial_pose,
    validate_mapping,
    validate_observation,
    validate_proxy,
    validate_result,
    validate_skeleton,
)

__all__ = [
    "FrameSpec",
    "SkeletonSpec",
    "ProxySpec",
    "Provenance",
    "ConfidenceKind",
    "MotionObservation",
    "PartEdgeMapping",
    "ChainMapping",
    "JointDirectMapping",
    "MappingSpec",
    "MotionCondition",
    "MotionInitialPose",
    "MotionResult",
    "ValidationError",
    "validate_skeleton",
    "validate_proxy",
    "validate_observation",
    "validate_mapping",
    "validate_condition",
    "validate_initial_pose",
    "validate_result",
]
