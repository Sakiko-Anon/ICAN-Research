"""Offline automatic resolution, deterministic evidence and fail-closed proposals."""

from dataclasses import asdict, dataclass

import numpy as np

from motionbridge.geometry.coordinates import CANONICAL_FRAME, frame_basis_transform
from motionbridge.geometry.rotations import mat_to_quat
from motionbridge.mapping.assignment import DEFAULTS, assign, check_chains
from motionbridge.mapping.base import Mapper
from motionbridge.mapping.functional_skeleton import (
    PROFILES,
    source_graph,
    target_graph,
)
from motionbridge.mapping.registration import (
    ProxyRegistration,
    body_basis,
    digest,
    require,
)
from motionbridge.schema.mapping import ChainMapping, MappingSpec, PartEdgeMapping
from motionbridge.schema.validation import ValidationError, validate_mapping

VERSION = "0.2.0"


@dataclass
class MappingResolution:
    mapping: MappingSpec | None
    audit: dict

    def accepted(self):
        if self.mapping is None:
            issue = self.audit["issues"][0]
            raise ValidationError(str(self.audit["issues"]), code=issue["code"])
        return self.mapping


def context(proxy, target, cfg):
    require(
        set(cfg)
        <= {
            "mode",
            "registration",
            "morphology",
            "use_names",
            "allow_partial",
            "target_frame",
            "fixed_body",
            "cache",
            "scoring",
        }
        and cfg.get("mode", "automatic") == "automatic",
        "INVALID_CONFIG",
        "Unexpected mapping option",
    )
    reg = cfg["registration"]
    if not isinstance(reg, ProxyRegistration):
        reg = ProxyRegistration.from_json_dict(reg)
    kind = reg.morphology
    require(
        kind in PROFILES
        and cfg.get("morphology", kind) == kind
        and target.metadata.get("morphology", kind) == kind,
        "UNSUPPORTED_MORPHOLOGY",
        "Expected same registered morphology",
    )
    for frame in (proxy.frame_spec, target.frame_spec):
        require(
            frame.handedness == "right"
            and frame.quat_order == "wxyz"
            and np.isfinite(frame.scale)
            and frame.scale > 0,
            "INVALID_FRAME",
            "Expected positive scale and right-handed wxyz frame",
        )
    policy = {**DEFAULTS, **cfg.get("scoring", {})}
    require(
        policy.keys() == DEFAULTS.keys()
        and all(type(x) in (float, int) and 0 < x <= 1 for x in policy.values()),
        "INVALID_SCORING",
        "Unknown or unsafe scoring parameter",
    )
    options = {k: v for k, v in cfg.items() if k not in ("registration", "cache")}
    hashes = {
        "registration": digest(reg.to_json_dict()),
        "calibration": digest(reg.calibration),
        "proxy": digest(proxy.to_json_dict()),
        "target": digest(target.to_json_dict()),
        "profile": digest(asdict(PROFILES[kind])),
        "scoring": digest(policy),
        "options": digest(options),
        "algorithm": VERSION,
    }
    return reg, policy, hashes


class AutomaticMapper(Mapper):
    def resolve(self, proxy, target, config=None):
        return self.propose(proxy, target, config).accepted()

    def propose(self, proxy, target, config=None):
        cfg = config or {}
        audit = {
            "version": VERSION,
            "status": "REJECTED",
            "confidence_kind": "uncalibrated_mapping_score",
            "issues": [],
            "candidates": [],
            "edges": [],
        }
        try:
            reg, policy, hashes = context(proxy, target, cfg)
            use_names = cfg.get("use_names", False)
            require(
                isinstance(use_names, bool)
                and isinstance(cfg.get("allow_partial", False), bool),
                "INVALID_CONFIG",
                "Use booleans",
            )
            mode = "assisted" if "target_frame" in cfg else "automatic"
            key = digest(hashes)
            audit.update(
                cache_key=key,
                hashes=hashes,
                mode=mode,
                use_names=use_names,
                scoring=policy,
            )
            A = body_basis(reg.body_frame)
            B = (
                body_basis(cfg["target_frame"])
                if "target_frame" in cfg
                else frame_basis_transform(CANONICAL_FRAME, target.frame_spec)
            )
            conversion = frame_basis_transform(proxy.frame_spec, target.frame_spec)
            # build_motion_condition applies conversion AFTER calibration, so factor it out.
            q = mat_to_quat(conversion.T @ B @ A.T).tolist()
            src = source_graph(proxy, reg, A, use_names)
            audit["source_graph"] = src.to_json_dict()
            dst = target_graph(target, reg.morphology, B, use_names)
            audit["target_graph"] = dst.to_json_dict()
            winners = assign(src.chains, dst.chains, policy, audit)
            chains = []
            standing = []
            for s, t, row in winners:
                parts = []
                for i, j in row["pairs"]:
                    p = PartEdgeMapping(s.segments[i], *t.segments[j], s.signs[i], q)
                    parts.append(p)
                    audit["edges"].append(
                        dict(
                            **p.to_dict(),
                            role=s.role,
                            status="ACCEPTED",
                            cost_total=row["cost_total"],
                            best_vs_alternative_margin=row[
                                "best_vs_alternative_margin"
                            ],
                            cost_components=row["cost_components"],
                            sign_evidence=reg.part_geometry[p.source_part].get(
                                "origin", "registered joint anchor"
                            ),
                        )
                    )
                    if reg.morphology == "humanoid" and s.role.endswith("_arm"):
                        direction = B @ np.array(
                            [0.10 if s.role.startswith("left") else -0.10, -0.99, 0.02]
                        )
                        standing.append(
                            {
                                "parent": p.target_parent,
                                "child": p.target_child,
                                "direction": direction.tolist(),
                            }
                        )
                chains.append(
                    ChainMapping(s.role, parts, anchor_joint=parts[0].target_parent)
                )
            if not chains:
                return MappingResolution(None, audit)
            status = "PARTIAL" if audit["issues"] else "ACCEPTED"
            fixed = cfg.get("fixed_body", False)
            require(
                isinstance(fixed, bool), "INVALID_CONFIG", "fixed_body must be boolean"
            )
            spec = MappingSpec(
                "auto-" + key[:16],
                proxy.proxy_id,
                target.skeleton_id,
                chains,
                root_policy="reference_pose" if fixed else "unconstrained",
                unobserved_limb_policy="unconstrained",
                reference_pose_config={
                    "default": "rest",
                    "presets": {
                        "standing": {"edge_directions": standing},
                        "rest": {},
                        "tpose": {},
                    },
                },
                metadata={
                    "mode": mode,
                    "status": status,
                    "cache_key": key,
                    "hashes": hashes,
                    "audit": "mapping_audit.json",
                    "fixed_body": fixed,
                    "calibration": "signed axis; source-frame correction before frame transform",
                },
            )
            validate_mapping(spec, proxy, target)
            check_chains(spec)
            audit["status"] = status
            audit["unconstrained_target_edges"] = [
                [target.joint_ids[p], target.joint_ids[j]]
                for j, p in enumerate(target.parents)
                if p >= 0
                and [target.joint_ids[p], target.joint_ids[j]]
                not in [e["target_edge"] for e in audit["edges"]]
            ]
            if status == "PARTIAL" and not cfg.get("allow_partial"):
                return MappingResolution(None, audit)
            return MappingResolution(spec, audit)
        except (KeyError, ValueError, TypeError, IndexError, AttributeError) as exc:
            audit["issues"].insert(
                0,
                {
                    "code": getattr(exc, "code", "INVALID_REGISTRATION"),
                    "detail": str(exc),
                },
            )
            audit.update(status="REJECTED", edges=[])
            return MappingResolution(None, audit)
