"""Abstract MotionBackend interface and capability descriptor."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from motionbridge.schema.condition import MotionCondition
from motionbridge.schema.result import MotionInitialPose, MotionResult


@dataclass
class BackendCapabilities:
    """Explicit declaration of what a backend can and cannot enforce natively."""

    backend_name: str
    requires_gpu: bool
    supports_positions: bool
    supports_rotations: bool
    supports_directions_native: bool
    supports_root_translation: bool
    supports_text_prompt: bool
    supports_initial_pose_refinement: bool
    max_frames: Optional[int]  # None means unbounded
    fixed_window_frames: Optional[int] = None
    feature_representation: str = "kinematic_only"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend_name": self.backend_name,
            "requires_gpu": self.requires_gpu,
            "supports_positions": self.supports_positions,
            "supports_rotations": self.supports_rotations,
            "supports_directions_native": self.supports_directions_native,
            "supports_root_translation": self.supports_root_translation,
            "supports_text_prompt": self.supports_text_prompt,
            "supports_initial_pose_refinement": self.supports_initial_pose_refinement,
            "max_frames": self.max_frames,
            "fixed_window_frames": self.fixed_window_frames,
            "feature_representation": self.feature_representation,
            "notes": list(self.notes),
        }


class MotionBackend(ABC):
    """Common interface for deterministic and generative motion backends."""

    name: str = "base"

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Declare exact control capabilities and limits."""

    @abstractmethod
    def prepare_inputs(
        self,
        condition: MotionCondition,
        initial_pose: Optional[MotionInitialPose] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Pure-CPU dry-run: build backend-specific masks, window metadata, and capability warnings."""

    @abstractmethod
    def generate(
        self,
        condition: MotionCondition,
        initial_pose: Optional[MotionInitialPose] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> MotionResult:
        """Execute backend and return validated MotionResult with true FK positions."""
