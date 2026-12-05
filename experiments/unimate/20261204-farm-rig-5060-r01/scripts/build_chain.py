"""Build the Cow condition and edit only hierarchy and corresponding local frames in GLB."""
import sys
import hashlib
import json
import struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from data_process.utils.asset_files import cond_digest, cond_frame_digest
from data_process.utils.motion_features import build_topology_cond

run = Path(__file__).resolve().parents[1]
animal = sys.argv[1] if len(sys.argv)>1 else "Cow"
assert animal in ("Cow","Sheep")
old = run.parents[2] / "unimate/UniMate_Local/artifacts/farm_animals" / animal / "canonical"
dest = run / "inputs" / ("SheepChain" if animal=="Sheep" else "Cow")
dest.mkdir(exist_ok=False)
a = np.load(old/"cond.npy", allow_pickle=True).item()[animal]
names = list(a["joint_names"])
foot = [i for i,n in enumerate(names) if "Foot." in n]
assert len(foot) == 4
parent = list(a["parents"])
offset = a["offsets"].copy()
local = a["tpos_local_rotations"].copy()
pos = a["tpos_first_frame"]
rot = Rotation.from_quat(np.roll(a["tpos_global_rotations"],-1, axis=-1))
for i in foot:
    j = names.index(names[i].replace("Foot", "LowLeg"))
    assert parent[i] == 0 and j not in a["parents"]
    parent[i] = j
    offset[i] = rot[j].inv().apply(pos[i]-pos[j])
    local[i] = np.roll((rot[j].inv()*rot[i]).as_quat(),1)
# Retain original order except for moving feet after their new parents.
order = [i for i in range(len(names)) if i not in foot] + foot
pp = np.array([order.index(parent[i]) if parent[i]>=0 else -1 for i in order])
assert np.all(pp < np.arange(len(names)))
f = a["face_joint_idxs"]
b = build_topology_cond(animal, pp, offset[order], [names[i] for i in order],
    [a["clean_joint_names"][i] for i in order],pos[order],local[order],
    a["tpos_global_rotations"][order],face_joint_idxs=[order.index(f[k]) for k in ("r_hip","l_hip")],
    body_axis=f["body_axis"],scale_factor=a["scale_factor"],ground_height=a["ground_height"])
np.save(dest/"cond.npy",{animal:b})
raw = (old/(animal+".glb")).read_bytes()
size = struct.unpack_from("<I", raw, 12)[0]
g = json.loads(raw[20:20+size])
binary = raw[20+size:]
nodes = g["nodes"]
ids = {n["name"]:k for k,n in enumerate(nodes)}
def world_matrices():
    result = {}
    def visit(i,p):
        n = nodes[i]
        m = np.eye(4)
        assert "matrix" not in n
        m[:3,:3] = Rotation.from_quat(n.get("rotation",[0,0,0,1])).as_matrix() @ np.diag(n.get("scale",[1,1,1]))
        m[:3,3] = n.get("translation",[0,0,0])
        result[i] = p @ m
        for j in n.get("children",[]): visit(j,result[i])
    for i in g["scenes"][g["scene"]]["nodes"]: visit(i,np.eye(4))
    return result
before = world_matrices()
for i in foot:
    j,k = ids[names[parent[i]]],ids[names[i]]
    nodes[ids["root"]]["children"].remove(k)
    nodes[j].setdefault("children",[]).append(k)
    mat = np.linalg.solve(before[j],before[k])
    assert np.allclose(mat[:3,:3].T @ mat[:3,:3],np.eye(3),atol=1e-5)
    nodes[k].update(translation=mat[:3,3].tolist(),rotation=Rotation.from_matrix(mat[:3,:3]).as_quat().tolist())
after = world_matrices()
err = max(abs(before[k]-after[k]).max() for k in before)
assert err < 1e-6
ex = next(n["extras"] for n in nodes if "canonical_joint_order" in n.get("extras",{}))
ex.update(canonical_joint_order=json.dumps(b["joint_names"]),canonical_cond_digest=cond_digest(b),canonical_frame_digest=cond_frame_digest(b))
chunk = json.dumps(g,separators=(",",":")).encode()
chunk += b" "*(-len(chunk)%4)
(dest/(animal+".glb")).write_bytes(struct.pack("<4sIII4s",b"glTF",2,20+len(chunk)+len(binary),len(chunk),b"JSON")+chunk+binary)
summary=json.loads((old/"summary.json").read_text())
summary.update(cond=str(dest/"cond.npy"),canonical_glb=str(dest/(animal+".glb")),notes=["Derived from old canonical; four foot edges changed; see invariants.json"])
(dest/"summary.json").write_text(json.dumps(summary,indent=2))
audit=dict(changed_edges={names[i]:["root",names[parent[i]]] for i in foot},new_to_old=order,global_rest_matrix_error=err,identical_glb_binary_sha256=hashlib.sha256(binary).hexdigest(),scale=b["scale_factor"],same_global_cond_rest=bool(np.array_equal(b["tpos_first_frame"],pos[order])),same_global_rotations=bool(np.array_equal(b["tpos_global_rotations"],a["tpos_global_rotations"][order])))
(dest/"invariants.json").write_text(json.dumps(audit,indent=2))
print(audit)