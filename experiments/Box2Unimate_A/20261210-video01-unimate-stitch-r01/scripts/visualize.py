
"""Render synchronized, fixed-camera X-Bot mesh videos and numeric timelines."""
import argparse
import csv
import ctypes as ct

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from context import CFG, GROUPS, LAYOUT, RUN, VIDEO

FPS = CFG["fps"]
WIDTH, HEIGHT = 320, 360
COLORS = {"baseline": "#a13c32", "overlap_blend": "#256c92", "conditioned_sliding": "#28734a"}
LABELS = {"baseline": "Hard cut", "overlap_blend": "Overlap blend", "conditioned_sliding": "Conditioned"}
KEYS = (0, 44, 45, 59, 60, 104, 105, 149, 150, 195, 240, 284, 285, 329, 330, 370)


def load_mesh(group):
    raster = ct.CDLL(str(RUN / "cache/raster.so")).raster
    raster.restype = None
    raster.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p, ct.c_int, ct.c_int]
    roster = {}
    for name in ("hard", "blend", "sliding"):
        with np.load(RUN / f"cache/{group}_{name}_mesh.npz") as z:
            roster[name] = dict(z)
    return raster, roster


def put(img, label, xy, scale=.5):
    cv2.putText(img, label, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (37, 42, 46), 1, cv2.LINE_AA)


def panel(raster, mesh, camera, name, frame):
    origin, right, depth, scale = camera
    p = mesh["verts"][frame] - origin
    verts = np.ascontiguousarray(np.column_stack(
        (p @ right*scale+WIDTH/2, -p[:, 2]*scale+215, p @ depth*scale)), dtype=np.float32)
    img = np.full((HEIGHT, WIDTH, 3), 246, np.uint8)
    cv2.line(img, (0, HEIGHT-23), (WIDTH, HEIGHT-23), (215, 218, 221), 1)
    faces, color = mesh["faces"], mesh["colors"]
    raster(verts.ctypes.data, faces.ctypes.data, color.ctypes.data, len(faces),
           img.ctypes.data, WIDTH, HEIGHT)
    put(img, name, (12, 24))
    put(img, f"S{frame:03}  {frame/FPS:05.2f} s", (12, HEIGHT-8), .42)
    return img


def source_panel(source, frame):
    img = np.full((HEIGHT, WIDTH, 3), 246, np.uint8)
    ph, pw = source.shape[:2]
    h = HEIGHT - 46
    w = min(WIDTH, round(h * pw/ph))
    h = round(w * ph/pw)
    left = (WIDTH-w)//2
    img[27:27+h,left:left+w] = cv2.resize(source,(w,h),interpolation=cv2.INTER_AREA)
    put(img,"Source video",(12,24))
    put(img,f"S{frame:03}  {frame/FPS:05.2f} s",(12,HEIGHT-8),.42)
    return img


def video(group):
    raster, mesh = load_mesh(group)
    base = mesh["hard"]
    a = base["lateral_rest"]
    b = np.array([-a[1], a[0], 0])
    theta = np.deg2rad(12)
    camera = (base["initial_hips"], a*np.cos(theta)+b*np.sin(theta),
              a*np.sin(theta)-b*np.cos(theta), 187/float(base["height"]))
    for m in mesh.values():
        assert len(m["verts"]) == CFG["poses"] and abs(float(m["height"])-float(base["height"])) < 1e-4
    video_dir = RUN / "cache"
    children = dict(hard_vs_blend=(2,FPS), hard_vs_conditioned=(2,FPS),
                    four_way=(4,FPS), seven_seams_slow=(4,10))
    writers = {}
    for label, (columns, fps) in children.items():
        file = video_dir / f"{group}_{label}_mp4v.mp4"
        assert not file.exists()
        writers[label] = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH*columns,HEIGHT))
        assert writers[label].isOpened(), file
    footage = cv2.VideoCapture(str(VIDEO))
    assert abs(footage.get(cv2.CAP_PROP_FPS)-FPS) < .01
    slow = {t: lo for lo in LAYOUT.starts[1:] for t in range(lo-5,lo+LAYOUT.overlap+6)}
    try:
        for t in range(CFG["poses"]):
            valid, original = footage.read()
            assert valid, t
            images = [panel(raster, mesh[k], camera, label, t)
                      for k,label in (("hard","Hard cut"),("blend","Cosine / SLERP"),("sliding","Conditioned"))]
            source = source_panel(original,t)
            all_panels = np.hstack([source,*images])
            writers["hard_vs_blend"].write(np.hstack(images[:2]))
            writers["hard_vs_conditioned"].write(np.hstack([images[0],images[2]]))
            writers["four_way"].write(all_panels)
            if t in slow:
                mark = slow[t]
                clipped = all_panels.copy()
                put(clipped,f"Overlap S{mark:03}–S{mark+LAYOUT.overlap-1:03}    1/3 speed".replace("–","-"),(170,HEIGHT-8),.42)
                writers["seven_seams_slow"].write(clipped)
            if t in KEYS:
                assert cv2.imwrite(str(RUN / f"comparison/keyframes/{group}_S{t:03}.jpg"),all_panels)
        assert not footage.read()[0]
    finally:
        footage.release()
        for out in writers.values():
            out.release()
    print(group,"videos",CFG["poses"],"slow frames",len(slow),flush=True)


def windows(axis):
    for start in LAYOUT.starts[1:]:
        axis.axvspan(start/FPS,(start+LAYOUT.overlap-1)/FPS,color="#8695a0",alpha=.12)
        axis.axvline((start+LAYOUT.overlap)/FPS,color="#929fa5",linewidth=.4)


def plots():
    path = RUN / "comparison/trajectories"
    for group in GROUPS:
        result = {}
        for method in COLORS:
            with np.load(path / f"{group}_{method}.npz") as z:
                result[method] = dict(z)
        base = result["baseline"]
        j = base["joint_names"].tolist().index("mixamorig:LeftHand")
        time = base["S"] / FPS
        fig = plt.figure(figsize=(12,8),layout="constrained")
        axes = [fig.add_subplot(2,2,1,projection="3d"), fig.add_subplot(2,2,2),
                fig.add_subplot(2,2,3), fig.add_subplot(2,2,4)]
        p = base["wrist_proxy_BU"]
        axes[0].plot(p[:,0],p[:,2],p[:,1],color="#71777b",lw=1,ls="--",label="Wrist proxy")
        for method,data in result.items():
            q = data["fk_BU"][:,j]
            color = COLORS[method]
            label = LABELS[method]
            axes[0].plot(q[:,0],q[:,2],q[:,1],color=color,lw=1,label=label)
            axes[1].plot(time,data["left_wrist_speed_BU_s"],color=color,lw=1,label=label)
            angles = data["local_geodesic_deg"]
            amount = np.r_[np.nan,np.max(angles[1:],axis=1)]
            axes[2].plot(time,amount,color=color,lw=1,label=label)
            axes[3].plot(time,data["upper_elevation_deg"],color=color,lw=1,label=label)
        axes[0].set(xlabel="X (BU)",ylabel="Z (BU)",zlabel="Y (BU)",title="Left wrist world trajectory")
        axes[1].set(ylabel="BU/s",title="Left wrist speed")
        axes[2].set(ylabel="deg/frame",title="Largest local rotation step across 52 joints")
        axes[3].set(ylabel="deg",title="Left upper-arm elevation from down")
        axes[0].legend(fontsize=8)
        for axis in axes[1:]:
            windows(axis)
            axis.set_xlabel("Seconds")
            axis.grid(alpha=.2)
        fig.suptitle(group)
        fig.savefig(path / f"{group}_trajectory_and_motion.png",dpi=150)
        plt.close(fig)

        fig, axs = plt.subplots(3, 1, figsize=(12,8), sharex=True, layout="constrained")
        for axis, (method, data) in zip(axs, result.items()):
            angles = data["local_geodesic_deg"].T
            plot = axis.imshow(angles, aspect="auto", origin="lower", interpolation="none",
                               extent=(0,len(time)/FPS,0,len(angles)),vmin=0,vmax=40,cmap="magma")
            axis.set_ylabel(f"{LABELS[method]}\nBFS joint")
            windows(axis)
        axs[-1].set_xlabel("Seconds")
        fig.colorbar(plot,ax=axs,label="Local geodesic step (deg/frame; color clipped at 40°)")
        fig.savefig(path / f"{group}_all_joint_rotation.png",dpi=145)
        plt.close(fig)
    with (RUN / "audit/seam_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axs = plt.subplots(2,2,figsize=(13,8),layout="constrained",sharex=True)
    for group,axis in zip(GROUPS,axs.flat):
        for method in COLORS:
            r = [x for x in rows if x["group"]==group and x["method"]==method]
            axis.plot([int(x["to_S"])/FPS for x in r],[float(x["LeftHand_step_BU"]) for x in r],
                      color=COLORS[method],lw=1,label=LABELS[method])
        windows(axis)
        axis.set(title=group,ylabel="Wrist step (BU)",xlabel="Seconds")
        axis.grid(alpha=.2)
    axs[0,0].legend()
    fig.savefig(path / "seam_error_comparison.png",dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("video","plots"))
    p.add_argument("groups",nargs="*")
    args = p.parse_args()
    if args.mode == "plots":
        plots()
    else:
        for group in args.groups or GROUPS:
            video(group)


if __name__ == "__main__":
    main()

