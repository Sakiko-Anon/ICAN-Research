from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
cases=("fixed_ik","linear_fixed_ik","dense_42","dense_43","sparse_42","sparse_43")
fig,axs=plt.subplots(3,1,figsize=(12,8),sharex=True)
B=None
for i,name in enumerate(cases):
    p=D/name/"readback_glb.npz"
    if not p.exists():continue
    z=np.load(p);i0=z["joint_names"].tolist().index("mixamorig:LeftHand")
    a=z["global_positions"][:,i0];n=len(a)
    ref=z["wrist_proxy"];v=z["valid_wrist"]
    if B is None:
        B=ref.copy();B[~v]=np.nan;axs[0].plot(B[:,2],":",label="reviewed wrist proxy (valid only)",color="black",lw=2)
    axs[0].plot(a[:,2],label=name,lw=1.15)
    e=np.linalg.norm(a-ref,axis=-1);e[~v]=np.nan;axs[1].plot(e,label=name,lw=1.15)
    d=np.linalg.norm(np.diff(a,axis=0),axis=-1)
    axs[2].plot(np.arange(1,n),d,label=name,lw=1.15)
for ax in axs:
    for j in (60,105,150,195,240,285,330):ax.axvline(j,color="grey",alpha=.18)
    for j in (294,334):ax.axvline(j,color="red",alpha=.15)
    ax.grid(alpha=.18)
axs[0].legend(ncol=3,fontsize=8);axs[0].set_ylabel("wrist Z (BU)")
axs[1].set_ylabel("wrist proxy residual (BU)")
axs[2].set_ylabel("wrist step (BU)")
axs[2].set_xlabel("source frame at 30 FPS")
fig.suptitle("Route B: Blender readback diagnostics (proxy is not ground truth)")
fig.tight_layout();fig.savefig(D/"wrist_diagnostics.png",dpi=145)
