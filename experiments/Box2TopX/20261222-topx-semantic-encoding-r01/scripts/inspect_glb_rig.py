"""Inspect and export GLB skeleton hierarchy (names, parents, rest world pos/rot, offsets) to JSON for TopX."""
import json
import sys
from pathlib import Path
import numpy as np
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
glb_path = Path(argv[0])
out_json = Path(argv[1])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(glb_path))
arm = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
bpy.context.view_layer.update()

# Collect bones in parent-before-child topological order
bones = list(arm.data.bones)
name_set = {b.name for b in bones}
ordered = []
added = set()
while len(ordered) < len(bones):
    progressed = False
    for b in bones:
        if b.name in added:
            continue
        if b.parent is None or b.parent.name in added:
            ordered.append(b)
            added.add(b.name)
            progressed = True
    if not progressed:
        raise RuntimeError("Cycle in armature hierarchy!")

idx_of = {b.name: i for i, b in enumerate(ordered)}
names = [b.name for b in ordered]
parents = [-1 if b.parent is None else idx_of[b.parent.name] for b in ordered]
# Blender world coordinates (Z up, -Y forward? Wait - convert to Y-up via standard glTF matrix: R_x(-90))
# Let's dump raw Blender world coords AND detect bounding box / facing carefully in Python!
P_bl = np.array([(arm.matrix_world @ b.head_local)[:] for b in ordered], dtype=np.float64)
R_bl = np.array([np.array((arm.matrix_world @ b.matrix_local).to_3x3().normalized()) for b in ordered], dtype=np.float64)
# Blender (X right, Y forward/back, Z up) -> standard Y-up right-handed (X, Z, -Y)
# Note: glTF importer already transforms glTF +Y up into Blender +Z up via Rx(+90): (x, y, z)_gltf -> (x, -z, y)_bl
# So inverse Rx(-90): (x, y, z)_bl -> (x, z, -y)_gltf
C_bl_to_gltf = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
P_gltf = P_bl @ C_bl_to_gltf.T
R_gltf = np.einsum("ab,jbc->jac", C_bl_to_gltf, R_bl)

# Also check if multiple roots exist
roots = [i for i, p in enumerate(parents) if p == -1]
meshes = [o.name for o in bpy.context.scene.objects if o.type == "MESH"]

out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps({
    "source_glb": str(glb_path),
    "armature_name": arm.name,
    "meshes": meshes,
    "n_bones": len(names),
    "roots": roots,
    "joint_names": names,
    "parents": parents,
    "P_gltf_raw": P_gltf.tolist(),
    "R_gltf_raw": R_gltf.tolist(),
    "P_bl_raw": P_bl.tolist(),
}, indent=2))
print(f"[Inspect] {glb_path.name}: J={len(names)}, roots={roots}, meshes={meshes}")
print(f"  P_gltf min={np.round(P_gltf.min(0), 4)} max={np.round(P_gltf.max(0), 4)}")
for i, n in enumerate(names[:15]):
    print(f"  {i:2d}: {n:28s} p={parents[i]:2d} P={np.round(P_gltf[i], 3)}")
if len(names) > 15:
    print(f"  ... ({len(names) - 15} more)")
