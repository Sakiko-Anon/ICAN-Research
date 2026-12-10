"""Render synchronized source, frozen MoCap, and X-Bot joint videos."""
import argparse
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import (ARM, BOX, GROUPS, MOCAP, MOGEN, RUN, VIDEO, angle, idx,
                    nload, norm, read_json, save_json)
from source_audit import project, resample

BG = (15, 24, 34)
GRID = (47, 62, 77)
INK = (232, 240, 249)
MUTED = (155, 177, 194)
LEFT = (255, 171, 93)
RIGHT = (99, 198, 238)
OTHER = (191, 202, 211)
PROXY = (234, 108, 215)
CLEAN = (244, 187, 82)
RAW = (105, 230, 225)
ROOT = (141, 212, 123)
EDGES = [(a,b) for a in range(8) for b in range(a+1,8) if a^b in (1,2,4)]
COLORS = [(76, 204, 103), (255, 91, 86)]
WIDTH, HEIGHT = 180, 320
LABELS = {"fixed_ik": "Full-frame IK", "linear_fixed_ik": "Sparse Linear + IK"}
for group in GROUPS:
    name = group.replace("_", " ").title()
    LABELS[group] = "Hard cut " + name
    LABELS[f"overlap_blend_{group}"] = "Cosine/SLERP " + name
    LABELS[f"conditioned_sliding_{group}"] = "Sliding " + name


@lru_cache(maxsize=None)
def load_font(size, bold=False):
    fname = "segoeuib.ttf" if bold else "segoeui.ttf"
    p = Path("C:/Windows/Fonts") / fname
    return ImageFont.truetype(str(p) if p.exists() else "DejaVuSans.ttf", size)


class Video:
    def __init__(self, path, width, height, crf=19):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", "30", "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.p.stdin.close()
        status = self.p.wait()
        if status and error[0] is None:
            raise RuntimeError(f"ffmpeg encoder failed with exit code {status}")

    def __call__(self, im):
        self.p.stdin.write(im.tobytes())


def source_frames(limit):
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(VIDEO), "-vf", f"scale={WIDTH}:{HEIGHT}",
                             "-frames:v", str(limit), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
                            stdout=subprocess.PIPE)
    try:
        for i in range(limit):
            raw = proc.stdout.read(WIDTH*HEIGHT*3)
            if len(raw) != WIDTH*HEIGHT*3:
                raise EOFError(f"source stopped at S{i}")
            yield Image.frombytes("RGB", (WIDTH, HEIGHT), raw)
    finally:
        proc.stdout.close()
        if proc.wait():
            raise RuntimeError("source decode failed")


def point(draw, p, color, radius=3, outline=BG):
    x, y = p
    draw.ellipse((x-radius,y-radius,x+radius,y+radius), fill=color, outline=outline)


def box(draw, coords, color, width=1):
    for a,b in EDGES:
        draw.line((tuple(coords[a]),tuple(coords[b])), fill=color,width=width)


def title(draw, text, w, sub=None):
    draw.text((8,5), text, fill=INK, font=load_font(15,True))
    draw.line((0,25,w,25), fill=GRID)
    if sub:
        draw.text((8,29), sub, fill=MUTED, font=load_font(11))


def source_tile(source, s, size, status, masks=None, points=None, heading=None):
    w,h = size
    tile = Image.new("RGB",size,BG)
    im = source.copy()
    if masks is not None and s % 2 == 0:
        arr = np.asarray(im).copy()
        for j, mask in enumerate(masks[s//2]):
            blob = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((WIDTH,HEIGHT), Image.Resampling.NEAREST)) != 0
            arr[blob] = (arr[blob]*.65 + np.asarray(COLORS[j])*.35).astype(np.uint8)
        im = Image.fromarray(arr)
    height = h-49
    width = round(height*WIDTH/HEIGHT)
    origin = ((w-width)//2,44)
    tile.paste(im.resize((width,height),Image.Resampling.LANCZOS),origin)
    draw = ImageDraw.Draw(tile)
    sub = f"S{s:03d} / M{s//2:03d}" if s % 2 == 0 else f"S{s:03d} / M{s//2:03d} to M{(s+1)//2:03d}"
    title(draw,heading or ("Frozen MoCap mask" if masks is not None else "Source video"),w,sub)
    if masks is not None and points is None:
        note = status if s % 2 == 0 else "Odd S: no mask observation"
        draw.text((7,h-17),note,font=load_font(10),fill=INK,stroke_width=2,stroke_fill=BG)
    if points:
        def pp(px):
            return (px[0]/1080*width+origin[0], px[1]/1920*height+origin[1])
        box(draw,[pp(x) for x in points["bbox_corners"]],CLEAN)
        if "raw_bbox" in points and points["raw_bbox"] is not None:
            box(draw,[pp(x) for x in points["raw_bbox"]],RAW)
        draw.line([pp(x) for x in points["projected_ik"]],fill=RIGHT,width=2)
        for x in points["projected_ik"]:
            point(draw,pp(x),RIGHT)
        point(draw,pp(points["projected_bbox_center"]),CLEAN,4)
        point(draw,pp(points["projected_target"]),PROXY,4)
        for x in points.get("source_pixels", []):
            if x:
                point(draw,pp(x),(255,255,255),3)
        draw.text((7,h-17),status,font=load_font(10),fill=INK,stroke_width=2,stroke_fill=BG)
    return tile


class PosePanel:
    def __init__(self, data):
        self.parents = data["parents"]
        self.names = data["names"]
        wanted = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
                  *ARM, "LeftShoulder", "RightShoulder", "RightArm", "RightForeArm", "RightHand",
                  "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase")
        self.drawn = [idx(self.names,x) for x in wanted]
        self.links = [(int(self.parents[j]),j) for j in self.drawn if self.parents[j] in self.drawn]
        self.left = [idx(self.names,x) for x in ARM]
        self.right = [idx(self.names,x.replace("Left","Right")) for x in ARM]
        self.proxy = data["proxy"]
        all_xyz = np.concatenate([data[tag][:,self.drawn] for tag in LABELS],axis=0)
        lo,hi = np.percentile(all_xyz[:,:,[0,1]],[0,100],axis=(0,1))
        lo = np.minimum(lo,[-1.0,-.10])
        hi = np.maximum(hi,[1.0,1.85])
        self.center = (lo+hi)/2
        self.extent = hi-lo

    def __call__(self, name, frame, tag, size):
        w,h = size
        im = Image.new("RGB",size,BG)
        draw = ImageDraw.Draw(im)
        title(draw,LABELS[name],w,f"S{frame:03d} / {frame/30:05.2f} s")
        scale = min((w-18)/self.extent[0],(h-65)/self.extent[1])
        origin = np.array([w/2, (h+41)/2])
        def pp(xyz):
            return ((xyz[..., :2]-self.center) * np.array([scale,-scale])+origin)
        mapped = pp(tag)
        ground = pp(np.array([0.,0.,0.]))
        draw.line((8,ground[1],w-8,ground[1]),fill=GRID,width=1)
        draw.line((ground[0],48,ground[0],h-9),fill=GRID,width=1)
        for a,b in self.links:
            color = LEFT if b in self.left else RIGHT if b in self.right else OTHER
            draw.line((tuple(mapped[a]),tuple(mapped[b])),fill=color,width=3 if b in self.left+self.right else 2)
            point(draw,mapped[b],color,3 if b in self.left+self.right else 2)
        point(draw,pp(self.proxy[frame]),PROXY,4)
        return im


def grid(panels, columns, size, title_text, subtitle):
    w,h = size
    rows = (len(panels)+columns-1)//columns
    im = Image.new("RGB",(columns*w,rows*h+56),BG)
    draw = ImageDraw.Draw(im)
    draw.text((12,5),title_text,fill=INK,font=load_font(19,True))
    draw.text((12,31),subtitle,fill=MUTED,font=load_font(12))
    for index, panel in enumerate(panels):
        x,y = index % columns*w,index//columns*h+56
        im.paste(panel,(x,y))
        draw.rectangle((x,y,x+w-1,y+h-1),outline=GRID,width=1)
    return im


def plots(data, pose):
    import os
    os.environ.setdefault("MPLCONFIGDIR",str(RUN/"intermediate/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import csv_read
    time = np.arange(371)/30
    sh,el,wr = pose.left
    source = csv_read(RUN/"comparison/source_action_keyframes.csv")
    selected = ("fixed_ik","linear_fixed_ik","dense_42","dense_43","sparse_42","sparse_43",
                "overlap_blend_dense_42","conditioned_sliding_dense_42")
    fig,axes = plt.subplots(3,1,figsize=(13,9),sharex=True,layout="constrained")
    styles = ["#1b4332","#4766a5","#d54b30","#9950a0","#9a6b17","#536371","#ab716d","#159392"]
    for tag,color in zip(selected,styles):
        xyz = data[tag]
        u,v = xyz[:,el]-xyz[:,sh],xyz[:,wr]-xyz[:,el]
        for ax,y in zip(axes,(angle(u,[0,-1,0]),angle(u,v),norm(xyz[:,wr]-data["proxy"]))):
            ax.plot(time,y,label=LABELS[tag],color=color,lw=1.35,alpha=.9)
    for ax,key in zip(axes[:2], ("upper_elevation_image_deg","elbow_flexion_image_deg")):
        rows = [r for r in source if r[key]]
        ax.scatter([int(r["S"])/30 for r in rows], [float(r[key]) for r in rows], c="black",s=24,
                   marker="x", label="Source visible 2D estimates", zorder=4)
    for ax,label in zip(axes,("Upper-arm elevation (deg)","Elbow flexion (deg)","Wrist to proxy (BU)")):
        ax.grid(alpha=.2)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Source time (s), S = 30 脳 time")
    axes[0].legend(ncols=3,loc="upper right",fontsize=8)
    fig.savefig(RUN/"comparison/joint_angle_curves.png",dpi=150)
    plt.close(fig)


def main(smoke):
    data = nload(RUN/"intermediate/audited_positions.npz")
    masks = nload(MOCAP/"masks/corrected.npz")["masks"]
    source_evidence = read_json(RUN/"intermediate/source_figure_points.json")
    transform = read_json(RUN/"source_audit/transform_matrices.json")
    raw, clean = [resample(np.load(MOCAP/f"bbox/bboxs_{key}.npy")) for key in ("raw","clean")]
    mapping = [c["bbox_basis_to_source_pixels"] for c in transform["camera_fits"]]
    canonical_to_bbox = np.linalg.inv(np.array(transform["adapter_world_to_native_canonical"])
                                      @ np.array(transform["bbox_to_adapter_display_registration_only"]))
    from common import csv_read
    status = [r["bbox_time_status_left_arm"] for r in csv_read(MOGEN / "inputs/frame_mapping.csv")]
    pose = PosePanel(data)
    limit = 8 if smoke else 371
    overview_size, detail_size = (206,304), (264,376)
    keys = (0,60,105,135,195,225,294,315,334,369,370)
    overview_keys = (0,105,195,225,294,370)
    overlay_images, compare_images = [], []
    root = RUN/"intermediate/smoke" if smoke else RUN
    with ExitStack() as stack:
        ov = stack.enter_context(Video(root/"comparison/fidelity_overview.mp4",8*overview_size[0],2*overview_size[1]+56))
        kv = stack.enter_context(Video(root/"source_audit/keyframe_comparison.mp4",4*detail_size[0],detail_size[1]+56))
        chain = stack.enter_context(Video(root/"input_quality/arm_chain_visualization.mp4",3*detail_size[0],detail_size[1]+56))
        ik_vid = stack.enter_context(Video(root/"artifacts/IK/motion.mp4",480,540))
        lin_vid = stack.enter_context(Video(root/"artifacts/Linear/motion.mp4",480,540))
        for s, rgb in enumerate(source_frames(limit)):
            i,j = s//2,(s+1)//2
            P = (np.array(mapping[i])+np.array(mapping[j]))/2
            current = dict(source_evidence.get(str(s),{}))
            current.update({"bbox_corners": project(P,clean[s,1]), "raw_bbox": project(P,raw[s,1]) if np.isfinite(raw[s,1]).all() else None,
                            "projected_bbox_center": project(P,clean[s,1].mean(axis=0)),
                            "projected_ik": project(P@canonical_to_bbox,data["fixed_ik"][s,pose.left]),
                            "projected_target": project(P@canonical_to_bbox,data["proxy"][s])})
            source = source_tile(rgb,s,overview_size,status[s])
            mask = source_tile(rgb,s,overview_size,status[s],masks=masks)
            names = ("fixed_ik","linear_fixed_ik",*GROUPS,*(f"overlap_blend_{k}" for k in GROUPS),
                     *(f"conditioned_sliding_{k}" for k in GROUPS))
            subtitle = "One X-Bot view and scale  |  orange: left arm  |  blue: right arm  |  magenta: frozen wrist proxy"
            panels = [source,mask,*[pose(tag,s,data[tag][s],overview_size) for tag in names]]
            ov(grid(panels,8,overview_size,"video_01 | Frozen action comparison",subtitle))
            direct = source_tile(rgb,s,detail_size,status[s])
            audit = source_tile(rgb,s,detail_size,status[s],points=current,heading="Source-space diagnostics")
            mocap = source_tile(rgb,s,detail_size,status[s],masks=masks)
            full = pose("fixed_ik",s,data["fixed_ik"][s],detail_size)
            caption = "Cyan: raw box  |  gold: clean box/center  |  blue: registered IK  |  magenta: adapter wrist  |  white: reviewed pixels"
            kv(grid([direct,mocap,audit,full],4,detail_size,"video_01 | Anatomical left and coordinate audit",caption))
            chain(grid([direct,audit,full],3,detail_size,"video_01 | Box, wrist proxy and two-bone IK",caption))
            ik_vid(pose("fixed_ik",s,data["fixed_ik"][s],(480,540)))
            lin_vid(pose("linear_fixed_ik",s,data["linear_fixed_ik"][s],(480,540)))
            if s in keys:
                overlay_images.append((direct,mocap,audit,full))
            if s in overview_keys:
                shortlist = [source,mask,*[pose(tag,s,data[tag][s],overview_size) for tag in
                            ("fixed_ik","linear_fixed_ik","dense_42","sparse_42","overlap_blend_dense_42","conditioned_sliding_dense_42")]]
                compare_images.append(tuple(shortlist))
    grid([x for row in overlay_images for x in row],4,detail_size,"Reviewed frames | Source and coordinate audit",caption).save(
        root/"source_audit/keyframe_overlay.png",optimize=True)
    grid([x for row in compare_images for x in row],8,overview_size,"Reviewed frames | Motion comparison",subtitle).save(
        root/"comparison/keyframe_comparison.png",optimize=True)
    if smoke:
        print("render smoke",limit)
        return
    plots(data,pose)
    copied = []
    for name, section in (("fixed_ik","IK"),("linear_fixed_ik","Linear")):
        destination = RUN/"artifacts"/section
        for fmt in ("glb","fbx"):
            original = BOX/name/f"motion.{fmt}"
            shutil.copy2(original,destination/original.name)
            copied.append(str((destination/original.name).relative_to(RUN)))
    save_json("comparison/render_protocol.json",{"source_frames":limit,"fps":30,"cam":"orthographic canonical front, +X viewer right",
              "shared_XBot_view_center_BU":pose.center.tolist(),"shared_XBot_view_extent_BU":pose.extent.tolist(),
              "unmodified_baseline_asset_copies":copied, "keyframe_source_indices":list(keys),
              "overview_source_indices":list(overview_keys),"source_preserved_no_crop":True})
    print("rendered",limit,"frames in 5 videos")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke",action="store_true")
    main(cli.parse_args().smoke)
