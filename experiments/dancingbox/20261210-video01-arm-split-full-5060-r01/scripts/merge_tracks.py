from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]
a=np.load(P/"variants/B1_initial_tracking/cotracker_online.npz")
b=np.load(P/"tracks/M67_cotracker_online.npz")
assert (b["anchor"]==67).all() and (b["obj"]==2).all()
assert (a["anchor"]!=67).all()
out={k:np.concatenate((a[k],b[k]),axis=1 if k in ("tracks_xy","model_visible") else 0) for k in a.files}
assert all(np.array_equal(out[k][:,:len(a["anchor"])],a[k],equal_nan=True) for k in ("tracks_xy","model_visible"))
np.savez_compressed(P/"tracks/cotracker_online.npz",**out)
print("old_queries",len(a["anchor"]),"added_M67",len(b["anchor"]),"combined",len(out["anchor"]))
