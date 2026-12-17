from pathlib import Path
import csv,json,numpy as np
root=Path(__file__).resolve().parent
rows=[]
for p in root.glob("*/readback_glb.npz"):
    z=np.load(p); x=z["global_positions"]; n=z["joint_names"].tolist(); v=z["valid_wrist"].astype(bool)
    if len(x)!=371:continue
    w=n.index("mixamorig:LeftHand")
    err=np.linalg.norm(x[:,w]-z["wrist_proxy"],axis=-1)
    steps=np.linalg.norm(np.diff(x[:,w],axis=0),axis=-1)
    seams=[60,105,150,195,240,285,330]
    a=np.array(seams)
    rows.append(dict(run=p.parent.name,frames=len(x),valid_wrist=int(v.sum()),rms_proxy=float(np.sqrt(np.mean(err[v]**2))),p95_proxy=float(np.percentile(err[v],95)),max_proxy=float(err[v].max()),wrist_axis_peak_to_peak=np.ptp(x[:,w],axis=0).tolist(),wrist_step_p95=float(np.percentile(steps,95)),wrist_seam_step_max=float(steps[a-1].max()),format="GLB Blender world head Z-up",units="Blender units; proxy not GT"))
(root/"quality_metrics.json").write_text(json.dumps(rows,indent=2));print(rows)
