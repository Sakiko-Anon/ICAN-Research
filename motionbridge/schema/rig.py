"""Target SkeletonSpec and source ProxySpec data contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

SCHEMA_VERSION = "0.1.0"


@dataclass
class FrameSpec:
    """Coordinate frame, unit, scale, and rotation convention descriptor."""

    handedness: str = "right"
    up: str = "+Y"
    forward: str = "+Z"
    length_unit: str = "BU"
    scale: float = 1.0
    quat_order: str = "wxyz"
    rest_convention: str = "identity_world_aligned"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "handedness": self.handedness,
            "up": self.up,
            "forward": self.forward,
            "length_unit": self.length_unit,
            "scale": float(self.scale),
            "quat_order": self.quat_order,
            "rest_convention": self.rest_convention,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FrameSpec":
        return cls(
            handedness=str(data.get("handedness", "right")),
            up=str(data.get("up", "+Y")),
            forward=str(data.get("forward", "+Z")),
            length_unit=str(data.get("length_unit", "BU")),
            scale=float(data.get("scale", 1.0)),
            quat_order=str(data.get("quat_order", "wxyz")),
            rest_convention=str(data.get("rest_convention", "identity_world_aligned")),
            notes=str(data.get("notes", "")),
        )


@dataclass
class SkeletonSpec:
    """Target rig specification (independent of any physical proxy or generative model)."""

    skeleton_id: str
    joint_ids: list[str]
    joint_names: list[str]
    parents: np.ndarray  # int32 [J], root = -1
    rest_offsets: np.ndarray  # float64 [J, 3], defined in parent local frame
    rest_local_rotations: np.ndarray  # float64 [J, 4], wxyz in rest_convention
    rest_global_positions: np.ndarray  # float64 [J, 3]
    root_idx: int = 0
    frame_spec: FrameSpec = field(default_factory=FrameSpec)
    asset_ref: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.joint_ids = [str(x) for x in self.joint_ids]
        self.joint_names = [str(x) for x in self.joint_names]
        self.parents = np.asarray(self.parents, dtype=np.int32)
        self.rest_offsets = np.asarray(self.rest_offsets, dtype=np.float64)
        self.rest_local_rotations = np.asarray(self.rest_local_rotations, dtype=np.float64)
        self.rest_global_positions = np.asarray(self.rest_global_positions, dtype=np.float64)
        self.root_idx = int(self.root_idx)

    @property
    def num_joints(self) -> int:
        return len(self.joint_ids)

    def joint_index(self, joint_id: str) -> int:
        try:
            return self.joint_ids.index(joint_id)
        except ValueError as exc:
            raise KeyError(f"Joint ID '{joint_id}' not found in skeleton '{self.skeleton_id}'") from exc

    def has_joint(self, joint_id: str) -> bool:
        return joint_id in self.joint_ids

    def children_of(self, joint_idx: int) -> list[int]:
        return [int(j) for j in range(self.num_joints) if int(self.parents[j]) == int(joint_idx)]

    def has_edge(self, parent_id: str, child_id: str) -> bool:
        if not (self.has_joint(parent_id) and self.has_joint(child_id)):
            return False
        p_idx = self.joint_index(parent_id)
        c_idx = self.joint_index(child_id)
        return int(self.parents[c_idx]) == p_idx

    def topological_order(self) -> list[int]:
        """Return a deterministic topological traversal order (parent always before child)."""
        n = self.num_joints
        roots = [j for j in range(n) if int(self.parents[j]) == -1]
        if len(roots) != 1:
            raise ValueError(f"Skeleton '{self.skeleton_id}' must have exactly 1 root, found {roots}")
        children: dict[int, list[int]] = {j: [] for j in range(n)}
        for j in range(n):
            p = int(self.parents[j])
            if p >= 0:
                if p >= n or p == j:
                    raise ValueError(f"Invalid parent index {p} for joint {j}")
                children[p].append(j)
        order: list[int] = []
        queue: list[int] = [roots[0]]
        visited: set[int] = set()
        while queue:
            cur = queue.pop(0)
            if cur in visited:
                raise ValueError(f"Cycle detected in skeleton '{self.skeleton_id}' at joint {cur}")
            visited.add(cur)
            order.append(cur)
            queue.extend(children[cur])
        if len(order) != n:
            missing = sorted(set(range(n)) - visited)
            raise ValueError(f"Disconnected or cyclic joints in skeleton '{self.skeleton_id}': {missing}")
        return order

    def is_bfs_ordered(self) -> bool:
        """Check whether parent index < child index for every non-root joint."""
        return all(int(self.parents[j]) < j for j in range(self.num_joints) if int(self.parents[j]) >= 0)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": "SkeletonSpec",
            "skeleton_id": self.skeleton_id,
            "num_joints": self.num_joints,
            "joint_ids": list(self.joint_ids),
            "joint_names": list(self.joint_names),
            "root_idx": self.root_idx,
            "frame_spec": self.frame_spec.to_dict(),
            "asset_ref": dict(self.asset_ref),
            "metadata": dict(self.metadata),
        }

    def to_json_dict(self) -> dict[str, Any]:
        """Full JSON-serializable representation (convenient for config files)."""
        d = self.to_metadata_dict()
        d["parents"] = self.parents.tolist()
        d["rest_offsets"] = self.rest_offsets.tolist()
        d["rest_local_rotations"] = self.rest_local_rotations.tolist()
        d["rest_global_positions"] = self.rest_global_positions.tolist()
        return d

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "SkeletonSpec":
        return cls(
            skeleton_id=str(data["skeleton_id"]),
            joint_ids=[str(x) for x in data["joint_ids"]],
            joint_names=[str(x) for x in data.get("joint_names", data["joint_ids"])],
            parents=np.asarray(data["parents"], dtype=np.int32),
            rest_offsets=np.asarray(data["rest_offsets"], dtype=np.float64),
            rest_local_rotations=np.asarray(data["rest_local_rotations"], dtype=np.float64),
            rest_global_positions=np.asarray(data["rest_global_positions"], dtype=np.float64),
            root_idx=int(data.get("root_idx", 0)),
            frame_spec=FrameSpec.from_dict(data.get("frame_spec", {})),
            asset_ref=dict(data.get("asset_ref", {})),
            metadata=dict(data.get("metadata", {})),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
        )


@dataclass
class ProxySpec:
    """Physical proxy specification (explicitly distinct from target skeleton)."""

    proxy_id: str
    part_ids: list[str]
    part_names: list[str] = field(default_factory=list)
    connections: list[tuple[str, str]] = field(default_factory=list)
    topology_complete: bool = False
    frame_spec: FrameSpec = field(
        default_factory=lambda: FrameSpec(length_unit="uncalibrated_pi3")
    )
    calibration_pose: str = "standing"
    anchors: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.part_ids = [str(x) for x in self.part_ids]
        if not self.part_names:
            self.part_names = list(self.part_ids)
        else:
            self.part_names = [str(x) for x in self.part_names]
        self.connections = [(str(a), str(b)) for a, b in self.connections]

    @property
    def num_parts(self) -> int:
        return len(self.part_ids)

    def has_part(self, part_id: str) -> bool:
        return part_id in self.part_ids

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": "ProxySpec",
            "proxy_id": self.proxy_id,
            "part_ids": list(self.part_ids),
            "part_names": list(self.part_names),
            "connections": [[a, b] for a, b in self.connections],
            "topology_complete": bool(self.topology_complete),
            "frame_spec": self.frame_spec.to_dict(),
            "calibration_pose": self.calibration_pose,
            "anchors": dict(self.anchors),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "ProxySpec":
        return cls(
            proxy_id=str(data["proxy_id"]),
            part_ids=[str(x) for x in data["part_ids"]],
            part_names=[str(x) for x in data.get("part_names", data["part_ids"])],
            connections=[(str(c[0]), str(c[1])) for c in data.get("connections", [])],
            topology_complete=bool(data.get("topology_complete", False)),
            frame_spec=FrameSpec.from_dict(data.get("frame_spec", {"length_unit": "uncalibrated_pi3"})),
            calibration_pose=str(data.get("calibration_pose", "standing")),
            anchors=dict(data.get("anchors", {})),
            metadata=dict(data.get("metadata", {})),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
        )
