import shutil
from pathlib import Path
exp = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/rig/original")
exp.mkdir(parents=True, exist_ok=True)
src = Path("/mnt/d/Projects/SSH/ican/dancingbox/provided_models/Universal Base Characters[Standard]/Base Characters/Unity/Superhero_Male_FullBody.fbx")
shutil.copy2(src, exp / "Superhero_Male_FullBody.fbx")
mot = Path("/mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261204-video01-5060-r01/outputs/animated/Box2Unimate_A_dense_seed42.fbx")
shutil.copy2(mot, exp / "Box2Unimate_A_dense_seed42.fbx")
print("ok", sorted(p.name for p in exp.iterdir()))
