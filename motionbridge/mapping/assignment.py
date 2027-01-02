"""Monotone segment alignment followed by global assignment with private dummies."""

import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from motionbridge.mapping.registration import require

DEFAULTS = {
    "skip": 0.36,
    "unmatched": 0.54,
    "max_cost": 0.44,
    "margin": 0.055,
    "edge_margin": 0.05,
}


def align(cost, skip, exclude=None):
    """Global alignment. Skipping costs one penalty per unobserved segment."""
    m, n = cost.shape
    dp = np.full((m + 1, n + 1), np.inf)
    prev = np.zeros(dp.shape, int)
    dp[:, 0] = np.arange(m + 1) * skip
    dp[0, :] = np.arange(n + 1) * skip
    for i in range(m):
        for j in range(n):
            choices = [
                np.inf if exclude == (i, j) else dp[i, j] + cost[i, j],
                dp[i, j + 1] + skip,
                dp[i + 1, j] + skip,
            ]
            op = int(np.argmin(choices))
            prev[i + 1, j + 1] = op
            dp[i + 1, j + 1] = choices[op]
    pairs = []
    while m and n:
        op = prev[m, n]
        if op != 2:
            m -= 1
        if op != 1:
            n -= 1
        if op == 0:
            pairs.append((m, n))
    return float(dp[-1, -1]), pairs[::-1]


def tokens(names):
    words = set(
        re.findall(
            "[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", " ".join(names)).lower()
        )
    )
    aliases = {"l": "left", "r": "right", "back": "hind", "fore": "front"}
    return {aliases.get(x, x) for x in words} & {
        "left",
        "right",
        "arm",
        "leg",
        "wing",
        "front",
        "hind",
    }


def score(s, t, policy):
    row = {
        "role": s.role,
        "source": s.segments,
        "target": t.segments,
        "target_role": t.role,
        "status": "REJECTED",
    }
    if s.role != t.role:
        return dict(row, reason="ROLE_OR_SIDE_CONFLICT")
    a, b = s.lengths, t.lengths
    m, n = len(a), len(b)
    if n > m and any(b[k] < 0.25 * min(b[k - 1], b[k + 1]) for k in range(1, m)):
        return dict(row, reason="UNSUPPORTED_GAPPED_CHAIN")
    shape = (
        1 - np.clip((s.vectors / a[:, None]) @ (t.vectors / b[:, None]).T, -1, 1)
    ) / 2
    length = np.minimum(
        1, np.abs(a[:, None] / np.median(a) - b[None, :] / np.median(b))
    )
    # Proximal attachment is registered. Prefer a common prefix over inventing a gap.
    order = np.minimum(1, np.abs(np.arange(m)[:, None] - np.arange(n)))
    cost = 0.46 * order + 0.30 * length + 0.24 * shape
    value, pairs = align(cost, policy["skip"])
    if not pairs:
        return dict(row, reason="NO_CANDIDATE")
    margin = min(align(cost, policy["skip"], pair)[0] - value for pair in pairs)
    i, j = zip(*pairs)
    components = {
        "topology": 1 - len(pairs) / max(m, n),
        "attachment": min(
            1.0,
            float(
                np.linalg.norm(
                    np.array(s.points[0]) / a.sum() - np.array(t.points[0]) / b.sum()
                )
            ),
        ),
        "geometry": float(np.mean(shape[i, j])),
        "length": float(np.mean(length[i, j])),
        "role": 0.0,
    }
    weights = {
        "topology": 2,
        "attachment": 1,
        "geometry": 2,
        "length": 2,
        "role": 1,
        "name": 0.5,
    }
    x, y = tokens(s.names), tokens(t.names)
    if x and y:
        components["name"] = 1 - len(x & y) / len(x | y)
        for group in [{"left", "right"}, {"front", "hind"}]:
            if any(
                (z & group) - (set(s.role.split("_")) & group)
                for z in (x, y)
                if group & set(s.role.split("_"))
            ):
                return dict(row, reason="NAME_CONFLICT")
    total = sum(v * weights[k] for k, v in components.items()) / sum(
        weights[k] for k in components
    )
    row.update(
        cost_total=total,
        cost_components=components,
        used_evidence=list(components),
        missing_evidence=sorted(weights.keys() - components.keys()),
        hard_checks=["side", "role", "directed_path", "nonzero"],
        pairs=pairs,
        edge_costs=cost.tolist(),
        edge_margin=margin,
        skipped_source=[x for k, x in enumerate(s.segments) if k not in i],
        skipped_target=[x for k, x in enumerate(t.segments) if k not in j],
    )
    if list(i) != list(range(len(i))) or list(j) != list(range(len(j))):
        return dict(row, reason="UNSUPPORTED_GAPPED_CHAIN")
    if margin < policy["edge_margin"]:
        return dict(row, reason="AMBIGUOUS_CHAIN")
    if total > policy["max_cost"] or max(cost[i, j]) > 0.46:
        return dict(row, reason="INSUFFICIENT_EVIDENCE")
    return dict(row, status="CANDIDATE")


def assign(src, dst, policy, audit):
    m, n = len(src), len(dst)
    matrix = np.full((m, n + m), np.inf)
    records = {}
    for i, s in enumerate(src):
        matrix[i, n + i] = policy["unmatched"]
        for j, t in enumerate(dst):
            row = score(s, t, policy)
            audit["candidates"].append(row)
            records[i, j] = row
            if row["status"] == "CANDIDATE":
                matrix[i, j] = row["cost_total"]

    def solve(x):
        r, c = linear_sum_assignment(x)
        return float(x[r, c].sum()), c

    best, columns = solve(matrix)
    audit.update(
        global_cost=best, assignment=[int(c) if c < n else None for c in columns]
    )
    winners = []
    for i, j in enumerate(columns):
        if j >= n:
            reasons = [
                v["reason"]
                for (k, _), v in records.items()
                if k == i and v.get("reason") and v["target_role"] == src[i].role
            ]
            audit["issues"].append(
                {"source": src[i].segments, "code": next(iter(reasons), "NO_CANDIDATE")}
            )
            continue
        alt = matrix.copy()
        alt[i, j] = np.inf
        delta = solve(alt)[0] - best
        row = records[i, j]
        row.update(best_vs_alternative_margin=delta)
        if delta < policy["margin"]:
            row.update(status="AMBIGUOUS", reason="AMBIGUOUS_CHAIN")
            audit["issues"].append(
                {"source": src[i].segments, "code": "AMBIGUOUS_CHAIN"}
            )
            continue
        row.update(status="ACCEPTED")
        winners.append((src[i], dst[j], row))
        if row["skipped_source"]:
            audit["issues"].append(
                {"source": row["skipped_source"], "code": "UNMATCHED"}
            )
    return winners


def check_chains(mapping):
    parents = set()
    for c in mapping.chains:
        prev = c.anchor_joint
        for p in c.parts:
            require(p.target_parent == prev, "UNSUPPORTED_GAPPED_CHAIN", c.role)
            require(
                prev not in parents,
                "EDGE_CONFLICT",
                "A parent cannot independently drive multiple children",
            )
            parents.add(prev)
            prev = p.target_child
