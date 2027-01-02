"""Portable mapping reports. Draw in anatomical X/Y with oblique depth."""

import json
from html import escape
from pathlib import Path

import numpy as np

from motionbridge.mapping.assignment import check_chains
from motionbridge.mapping.automatic import AutomaticMapper, context
from motionbridge.mapping.configured import ConfiguredMapper
from motionbridge.mapping.registration import digest, require
from motionbridge.schema.validation import ValidationError


def render_svg(audit, target):
    colors = ["#00776b", "#dc7318", "#345bcc", "#a53576"]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="442" viewBox="0 0 940 442">',
        '<rect width="100%" height="100%" fill="#fbfaf6"/>',
    ]

    def label(x, y, text, color="#203044"):
        lines.append(
            f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="15" fill="{color}">{escape(str(text))}</text>'
        )

    label(24, 30, "Registered segments · L / U / F")
    label(494, 30, "Target rig · grey = free")
    edges = {tuple(e["target_edge"]): e["role"] for e in audit["edges"]}
    roles = sorted(set(edges.values()))

    def color(role):
        return colors[roles.index(role) % 4] if role in roles else "#aeb9bf"

    for i, role in enumerate(roles):
        label(26 + i * 155, 398, role, color(role))
    label(
        26,
        425,
        audit["status"]
        + "   "
        + "  ".join(sorted({x["code"] for x in audit["issues"]})),
    )

    def draw(segments, x):
        if not segments:
            return
        pts = np.array([s[:2] for s in segments]) @ np.array(
            [[1, 0], [0, -1], [0.42, 0.35]]
        )
        pts -= pts.min(axis=(0, 1))
        pts *= min(np.array([388, 272]) / np.maximum(pts.max(axis=(0, 1)), 1e-8))
        pts += [x, 62] + (np.array([388, 272]) - pts.max(axis=(0, 1))) / 2
        for ((a, b), (c, d)), (_, _, role) in zip(pts, segments):
            lines.append(
                f'<path d="M{a:.2f},{b:.2f} L{c:.2f},{d:.2f}" stroke="{color(role)}" stroke-width="{5 if role in roles else 2}" stroke-linecap="round"/><circle cx="{a:.2f}" cy="{b:.2f}" r="3" fill="#253442"/>'
            )

    src = audit.get("source_graph", {}).get("chains", [])
    assigned = {item["source_part"]: item["role"] for item in audit["edges"]}
    draw(
        [
            (a, b, assigned.get(u))
            for c in src
            for u, a, b in zip(c["segments"], c["points"], c["points"][1:])
        ],
        36,
    )
    p = target.rest_global_positions
    draw(
        [
            (p[i], p[j], edges.get((target.joint_ids[i], target.joint_ids[j])))
            for j, i in enumerate(target.parents)
            if i >= 0
        ],
        508,
    )
    lines.append(
        '<path d="M42 350h28 M42 350v-27 M42 350l17 15" stroke="#253442" fill="none"/>'
    )
    label(74, 354, "L")
    label(37, 317, "U")
    label(62, 376, "F")
    return "\n".join(lines + ["</svg>"])


def save_report(out, audit, target, spec):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, data):
        (out / name).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf8",
        )

    write("candidates.json", audit["candidates"])
    write("mapping_audit.json", {k: v for k, v in audit.items() if k != "candidates"})
    (out / "mapping.svg").write_text(render_svg(audit, target), encoding="utf8")
    if spec:
        write("mapping.json", spec.to_json_dict())
    elif (out / "mapping.json").exists():
        # Preserve older proposals without leaving them at the success path.
        old = out / "mapping.json"
        from hashlib import sha256

        backup = out / ("previous-" + sha256(old.read_bytes()).hexdigest() + ".json")
        old.replace(backup)


def resolve_config(cfg, root, proxy, target, out=None):
    option = cfg["mapping"]
    if isinstance(option, str):
        spec = ConfiguredMapper().resolve(proxy, target, root / option)
        require(
            "cache_key" not in spec.metadata,
            "REGISTRATION_REQUIRED",
            "Reuse automatic output via mapping.cache with registration",
        )
        return spec
    require(
        option.get("mode") == "automatic",
        "INVALID_CONFIG",
        "Expected automatic mapping or manual path",
    )
    options = dict(option)
    try:
        for k in ("registration", "scoring"):
            if isinstance(options.get(k), str):
                options[k] = json.loads((root / options[k]).read_text(encoding="utf8"))
        if options.get("cache"):
            cache = root / options["cache"]
            _, _, hashes = context(proxy, target, options)
            cached = json.loads(cache.read_text(encoding="utf8"))
            audit = json.loads(
                cache.with_name("mapping_audit.json").read_text(encoding="utf8")
            )
            audit["candidates"] = json.loads(
                cache.with_name("candidates.json").read_text(encoding="utf8")
            )
            require(
                cached["metadata"]["cache_key"] == audit["cache_key"] == digest(hashes)
                and digest(cached) == audit["mapping_sha256"]
                and audit["status"] == cached["metadata"]["status"]
                and (
                    audit["status"] == "ACCEPTED"
                    or (
                        audit["status"] == "PARTIAL"
                        and options.get("allow_partial") is True
                    )
                ),
                "STALE_CACHE",
                "Re-run map without cache",
            )
            spec = ConfiguredMapper().resolve(proxy, target, cached)
            check_chains(spec)
            if out:
                save_report(out, audit, target, spec)
            return spec
        proposal = AutomaticMapper().propose(proxy, target, options)
        audit = proposal.audit
        if proposal.mapping:
            audit["mapping_sha256"] = digest(proposal.mapping.to_json_dict())
    except (ValueError, KeyError, OSError, TypeError) as exc:
        code = getattr(exc, "code", "INVALID_MAPPING_INPUT")
        audit = {
            "status": "REJECTED",
            "issues": [{"code": code, "detail": str(exc)}],
            "edges": [],
            "candidates": [],
        }
        if out:
            save_report(out, audit, target, None)
        raise ValidationError(str(exc), code=code) from exc
    if out:
        save_report(out, audit, target, proposal.mapping)
    return proposal.accepted()
