"""Explicit source-proxy -> target-skeleton MappingSpec data contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from motionbridge.schema.rig import SCHEMA_VERSION


@dataclass
class PartEdgeMapping:
    """Maps one physical proxy part onto one directed target skeleton edge (parent -> child)."""

    source_part: str
    target_parent: str
    target_child: str
    direction_sign: float = 1.0
    calibration_rotation_wxyz: Optional[list[float]] = None
    map_direction: bool = True
    map_position: bool = False
    map_rotation: bool = False
    missing_policy: str = "unconstrained"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_part": self.source_part,
            "target_edge": [self.target_parent, self.target_child],
            "direction_sign": float(self.direction_sign),
            "calibration_rotation_wxyz": list(self.calibration_rotation_wxyz)
            if self.calibration_rotation_wxyz is not None
            else None,
            "map_direction": bool(self.map_direction),
            "map_position": bool(self.map_position),
            "map_rotation": bool(self.map_rotation),
            "missing_policy": self.missing_policy,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PartEdgeMapping":
        edge = data.get("target_edge")
        if edge is not None:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise ValueError(f"target_edge must be a 2-element list [parent, child], got {edge!r}")
            t_parent, t_child = str(edge[0]), str(edge[1])
        else:
            t_parent = str(data["target_parent"])
            t_child = str(data["target_child"])
        cal = data.get("calibration_rotation_wxyz")
        return cls(
            source_part=str(data.get("source_part", data.get("source", ""))),
            target_parent=t_parent,
            target_child=t_child,
            direction_sign=float(data.get("direction_sign", 1.0)),
            calibration_rotation_wxyz=[float(x) for x in cal] if cal is not None else None,
            map_direction=bool(data.get("map_direction", True)),
            map_position=bool(data.get("map_position", False)),
            map_rotation=bool(data.get("map_rotation", False)),
            missing_policy=str(data.get("missing_policy", "unconstrained")),
        )


@dataclass
class ChainMapping:
    """Ordered kinematic chain mapping for a limb/appendage role."""

    role: str
    parts: list[PartEdgeMapping]
    anchor_type: str = "reference_pose"  # observed | rest_anchor | reference_pose
    anchor_joint: Optional[str] = None
    direction_sign: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "parts": [p.to_dict() for p in self.parts],
            "anchor": {
                "type": self.anchor_type,
                "joint": self.anchor_joint,
            },
            "direction_sign": float(self.direction_sign),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChainMapping":
        anchor = data.get("anchor") or {}
        chain_sign = float(data.get("direction_sign", 1.0))
        parts = []
        for raw_p in data.get("parts", []):
            p_dict = dict(raw_p)
            if "direction_sign" not in p_dict:
                p_dict["direction_sign"] = chain_sign
            parts.append(PartEdgeMapping.from_dict(p_dict))
        return cls(
            role=str(data["role"]),
            parts=parts,
            anchor_type=str(anchor.get("type", data.get("anchor_type", "reference_pose"))),
            anchor_joint=anchor.get("joint", data.get("anchor_joint")),
            direction_sign=chain_sign,
        )


@dataclass
class JointDirectMapping:
    """Direct source joint -> target joint mapping for joint-pose observation inputs (e.g. MAV2 / sparse pose)."""

    source_joint: str
    target_joint: str
    map_position: bool = True
    map_rotation: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_joint": self.source_joint,
            "target_joint": self.target_joint,
            "map_position": bool(self.map_position),
            "map_rotation": bool(self.map_rotation),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JointDirectMapping":
        return cls(
            source_joint=str(data["source_joint"]),
            target_joint=str(data["target_joint"]),
            map_position=bool(data.get("map_position", True)),
            map_rotation=bool(data.get("map_rotation", True)),
        )


@dataclass
class MappingSpec:
    """Explicit, configurable mapping between a ProxySpec and a target SkeletonSpec."""

    mapping_id: str
    source_proxy: str
    target_skeleton: str
    chains: list[ChainMapping] = field(default_factory=list)
    joint_mappings: list[JointDirectMapping] = field(default_factory=list)
    root_policy: str = "reference_pose"  # observed | reference_pose | hold | unconstrained
    unobserved_limb_policy: str = "reference_pose"  # reference_pose | hold | unconstrained
    reference_pose_config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def all_part_mappings(self) -> list[tuple[ChainMapping, PartEdgeMapping]]:
        out: list[tuple[ChainMapping, PartEdgeMapping]] = []
        for ch in self.chains:
            for pm in ch.parts:
                out.append((ch, pm))
        return out

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": "MappingSpec",
            "mapping_id": self.mapping_id,
            "source_proxy": self.source_proxy,
            "target_skeleton": self.target_skeleton,
            "chains": [c.to_dict() for c in self.chains],
            "joint_mappings": [jm.to_dict() for jm in self.joint_mappings],
            "root_policy": self.root_policy,
            "unobserved_limb_policy": self.unobserved_limb_policy,
            "reference_pose_config": dict(self.reference_pose_config),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "MappingSpec":
        return cls(
            mapping_id=str(data["mapping_id"]),
            source_proxy=str(data["source_proxy"]),
            target_skeleton=str(data["target_skeleton"]),
            chains=[ChainMapping.from_dict(c) for c in data.get("chains", [])],
            joint_mappings=[JointDirectMapping.from_dict(j) for j in data.get("joint_mappings", [])],
            root_policy=str(data.get("root_policy", "reference_pose")),
            unobserved_limb_policy=str(data.get("unobserved_limb_policy", "reference_pose")),
            reference_pose_config=dict(data.get("reference_pose_config", {})),
            metadata=dict(data.get("metadata", {})),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
        )
