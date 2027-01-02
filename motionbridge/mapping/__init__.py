"""Configured and automatic mappings share the v0.1 MappingSpec contract."""

from motionbridge.mapping.automatic import AutomaticMapper, MappingResolution
from motionbridge.mapping.base import Mapper
from motionbridge.mapping.configured import ConfiguredMapper
from motionbridge.mapping.functional_skeleton import (
    FunctionalSkeleton,
    MorphologyProfile,
)
from motionbridge.mapping.registration import ProxyRegistration

__all__ = [
    "Mapper",
    "ConfiguredMapper",
    "AutomaticMapper",
    "MappingResolution",
    "ProxyRegistration",
    "FunctionalSkeleton",
    "MorphologyProfile",
]
