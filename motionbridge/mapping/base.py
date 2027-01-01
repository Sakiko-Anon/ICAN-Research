"""Abstract Mapper interface reserved for Automatic Mapper v0.2."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from motionbridge.schema.mapping import MappingSpec
from motionbridge.schema.rig import ProxySpec, SkeletonSpec


class Mapper(ABC):
    """Resolves a ProxySpec and target SkeletonSpec into a validated MappingSpec.

    v0.1 provides `ConfiguredMapper` (explicit YAML/JSON configuration).
    v0.2 will plug in graph/geometry/semantic automatic mappers implementing this same interface.
    """

    @abstractmethod
    def resolve(
        self,
        proxy: ProxySpec,
        target: SkeletonSpec,
        config: Optional[dict[str, Any]] = None,
    ) -> MappingSpec:
        """Return a validated MappingSpec or raise ValidationError."""
