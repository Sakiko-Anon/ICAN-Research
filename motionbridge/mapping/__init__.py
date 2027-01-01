"""Mapping package: abstract Mapper interface (v0.2 extension point) and ConfiguredMapper (v0.1)."""

from motionbridge.mapping.base import Mapper
from motionbridge.mapping.configured import ConfiguredMapper

__all__ = ["Mapper", "ConfiguredMapper"]
