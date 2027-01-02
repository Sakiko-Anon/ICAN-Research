"""Versioned physical registration. No animation or target pairing data."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from motionbridge.schema.validation import ValidationError, validate_proxy


def digest(data):
    return sha256(
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def require(ok, code, message):
    if not ok:
        raise ValidationError(message, code=code)


def vector(v, code="INVALID_GEOMETRY"):
    x = np.asarray(v, float)
    require(x.shape == (3,) and np.isfinite(x).all(), code, "Expected finite xyz")
    return x


def normalize(v, code):
    x = vector(v, code)
    n = np.linalg.norm(x)
    require(n > 1e-9, code, "Degenerate vector")
    return x / n


def body_basis(frame):
    """Columns point towards anatomical left, up and forward in native coordinates."""
    require(
        frame and frame.get("handedness") == "right",
        "MISSING_BODY_FRAME",
        "Register right-handed up and forward",
    )
    up = normalize(frame.get("up"), "MISSING_BODY_FRAME")
    f = normalize(frame.get("forward"), "MISSING_BODY_FRAME")
    require(
        abs(up @ f) < 0.1,
        "DEGENERATE_BODY_FRAME",
        "Up/forward must be nearly orthogonal",
    )
    left = normalize(np.cross(up, f), "DEGENERATE_BODY_FRAME")
    if "left" in frame:
        require(
            left @ normalize(frame["left"], "AMBIGUOUS_SIDE") > 0.95,
            "AMBIGUOUS_SIDE",
            "Conflicting laterality anchor",
        )
    return np.column_stack([left, up, np.cross(left, up)])


@dataclass
class ProxyRegistration:
    version: int
    proxy_id: str
    morphology: str
    body_anchor: str
    origin: list
    body_frame: dict
    length_unit: str
    part_geometry: dict
    calibration: dict
    # First attached parts in a registered forest, connected virtually to the body.
    attachments: tuple = ()

    def to_json_dict(self):
        return asdict(self)

    @classmethod
    def from_json_dict(cls, d):
        require(
            isinstance(d, dict) and d.get("version") == 2,
            "INVALID_REGISTRATION",
            "Expected registration version 2",
        )
        require(d.get("body_frame"), "MISSING_BODY_FRAME", "No camera-left fallback")
        try:
            return cls(**d)
        except TypeError as e:
            raise ValidationError(str(e), code="INVALID_REGISTRATION") from e

    def paths(self, proxy):
        validate_proxy(proxy)
        root = self.body_anchor
        require(
            proxy.proxy_id == self.proxy_id and root in proxy.part_ids,
            "INVALID_REGISTRATION",
            "Proxy or body anchor mismatch",
        )
        require(
            self.length_unit and self.length_unit == proxy.frame_spec.length_unit,
            "UNIT_MISMATCH",
            "Register native units",
        )
        c = self.calibration
        require(
            c.get("quality") in ("digital", "heuristic", "observed", "verified")
            and len(c.get("sha256", "")) == 64
            and all(x in "0123456789abcdef" for x in c["sha256"])
            and c.get("frame", -1) >= 0
            and np.isfinite(c.get("time_s", np.nan)),
            "INSUFFICIENT_EVIDENCE",
            "Calibration provenance required",
        )
        graph = {u: set() for u in proxy.part_ids}
        require(
            not self.attachments or not proxy.topology_complete,
            "INCOMPLETE_TOPOLOGY",
            "Unexpected extra attachment",
        )
        for a, b in [*proxy.connections, *[(root, x) for x in self.attachments]]:
            require(
                b in graph and a != b and b not in graph[a],
                "INCOMPLETE_TOPOLOGY",
                "Invalid/duplicate connection",
            )
            graph[a].add(b)
            graph[b].add(a)
        seen = {root}
        paths = []
        for start in sorted(graph[root]):
            parent, u = root, start
            path = []
            while True:
                require(u not in seen, "CYCLIC_TOPOLOGY", "Cycle at " + u)
                seen.add(u)
                path.append(u)
                children = graph[u] - {parent}
                require(
                    len(children) <= 1,
                    "AMBIGUOUS_CHAIN",
                    f"Branch at {u}: {sorted(children)}",
                )
                if not children:
                    break
                parent, u = u, next(iter(children))
            paths.append(path)
        require(
            paths
            and len(seen) == len(graph)
            and set(self.part_geometry) == seen - {root},
            "INCOMPLETE_TOPOLOGY",
            "Disconnected or missing registered parts",
        )
        return paths
