"""MotionBridge v0.1 — Common motion intermediate layer for proxy-driven 3D skeletal animation."""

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
from motionbridge.schema.validation import ValidationError

__version__ = "0.1.0"

__all__ = [
    "__version__",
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
]
