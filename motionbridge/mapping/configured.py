"""Configuration-driven Mapper implementation for MotionBridge v0.1."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from motionbridge.io.pose import load_mapping
from motionbridge.mapping.base import Mapper
from motionbridge.schema.mapping import MappingSpec
from motionbridge.schema.rig import ProxySpec, SkeletonSpec
from motionbridge.schema.validation import ValidationError, validate_mapping


class ConfiguredMapper(Mapper):
    """Explicit configuration-driven mapper with strict structural validation.

    Validates all source parts and target edges by stable IDs (never hardcoded numeric indices),
    and raises structured ValidationError on missing joints, reversed edges, conflicts, or
    unsupported multi-hop chains rather than silently guessing nearest names.
    """

    def resolve(
        self,
        proxy: ProxySpec,
        target: SkeletonSpec,
        config: Optional[Union[MappingSpec, Path, str, dict[str, Any]]] = None,
    ) -> MappingSpec:
        if config is None:
            raise ValidationError("ConfiguredMapper requires an explicit MappingSpec or config path", code="MISSING_MAPPING_CONFIG")
        if isinstance(config, MappingSpec):
            mapping = config
        elif isinstance(config, (str, Path)):
            mapping = load_mapping(config)
        elif isinstance(config, dict):
            mapping = MappingSpec.from_json_dict(config)
        else:
            raise ValidationError(f"Unsupported mapping config type: {type(config).__name__}", code="INVALID_MAPPING_CONFIG")

        validate_mapping(mapping, proxy, target)
        return mapping
