"""Extra real Sheep test: attach one physical segment to the first leg."""

import json

import numpy as np
import yaml
from examples import D, digital
from freeze import C, R, checksum, save

from motionbridge.io.pose import load_proxy, load_skeleton
from motionbridge.mapping import AutomaticMapper
from motionbridge.pipeline.run import (
    generate_from_bundles,
    load_run_config,
    prepare_from_config,
)

cfg = load_run_config(D / "quadruped.yaml")
reg = json.loads((C / "registrations/quadruped.json").read_text())
p = load_proxy(cfg["proxy"])
s = load_skeleton(cfg["target"])
tip = "6781c0ae23"
parent = p.part_ids[2]
p.part_ids.append(tip)
p.part_names.append("")
p.connections.append((parent, tip))
g = reg["part_geometry"][parent]
reg["part_geometry"][tip] = {
    "proximal": g["distal"],
    "distal": (np.array(g["distal"]) + [0, -0.29, 0]).tolist(),
    "axis": [0, -1, 0],
    "origin": "digital FK",
}
reg["calibration"]["sha256"] = checksum(reg["part_geometry"])
a = AutomaticMapper().propose(p, s, {"registration": reg})
assert a.mapping is None and a.audit["status"] == "PARTIAL"
save(C / "registrations/extra_proxy.json", p.to_json_dict())
save(C / "registrations/extra.json", reg)
cfg["proxy"] = (C / "registrations/extra_proxy.json").as_posix()
cfg["mapping"].update(
    registration=(C / "registrations/extra.json").as_posix(), allow_partial=True
)
cfg["input"] = digital("quadruped", "extra", reg)
(D / "extra.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
folder = R / "runs/extra"
prepare_from_config(cfg, folder / "prep")
m = json.loads((folder / "prep/mapping.json").read_text())
assert tip not in [part["source_part"] for c in m["chains"] for part in c["parts"]]
rec = generate_from_bundles(
    folder / "prep/condition", "deterministic", folder / "deterministic"
)
assert rec["metrics"]["finite_ok"] and rec["metrics"]["bone_length_max_err"] <= 1e-6
print(a.audit["issues"], rec["metrics"])
