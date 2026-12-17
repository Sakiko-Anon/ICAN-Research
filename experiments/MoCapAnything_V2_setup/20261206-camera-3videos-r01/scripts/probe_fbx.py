import os
roots = [
    "/mnt/d/Projects/SSH/ican/dancingbox/provided_models",
    "/mnt/d/Projects/SSH/ican/unimate",
    "/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A",
]
for p in roots:
    if not os.path.isdir(p):
        print("MISSING", p)
        continue
    for root, dirs, files in os.walk(p):
        for f in files:
            fl = f.lower()
            if fl.endswith((".fbx", ".glb")):
                print(os.path.join(root, f))
