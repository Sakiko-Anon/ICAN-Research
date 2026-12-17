"""Render source, split reference and generated X-Bot paths on the same time axis."""
from contextlib import ExitStack
from functools import lru_cache
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from measure import CFG, EXP, GROUPS, METHODS, RUN, SEAMS, direction_error, distance, historical_path, positions

VIDEO = RUN.parents[2] / "dancingbox/results_5090/camera_tests/video_01/input/processed_h264.mp4"
WIDTH, HEIGHT = 190, 340
W, H, PANELS = 220, 388, 8
BG, GRID, INK, MUTED = "#142032","#3a4a5e","#f2f5fa","#b1bdd0"
LEFT, RIGHT, PROXY = "#ffb361","#73c9ed","#f889d6"


@lru_cache
def font(size, bold=False):
    return ImageFont.truetype(f"C:/Windows/Fonts/{'segoeuib' if bold else 'segoeui'}.ttf",size)


class Writer:
    def __init__(self,path):
        self.path=path
        self.proc=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24",
                                    "-video_size",f"{W*PANELS}x{H+50}","-framerate","30","-i","-","-an",
                                    "-c:v","libx264","-threads","3","-preset","fast","-crf","20",
                                    "-pix_fmt","yuv420p","-movflags","+faststart",str(path)],stdin=subprocess.PIPE)

    def __enter__(self):
        return self

    def __exit__(self,kind,*_):
        self.proc.stdin.close()
        if self.proc.wait() and kind is None:
            raise RuntimeError(f"Encode failed for {self.path}")

    def __call__(self,im):
        self.proc.stdin.write(im.tobytes())


def source():
    d=subprocess.Popen(["ffmpeg","-v","error","-i",str(VIDEO),"-vf",f"scale={WIDTH}:{HEIGHT}","-f",
                        "rawvideo","-pix_fmt","rgb24","pipe:1"],stdout=subprocess.PIPE)
    try:
        for s in range(371):
            b=d.stdout.read(WIDTH*HEIGHT*3)
            assert len(b)==WIDTH*HEIGHT*3,s
            yield Image.frombytes("RGB",(WIDTH,HEIGHT),b)
        assert not d.stdout.read(1)
    finally:
        d.stdout.close()
        assert d.wait()==0


def dot(draw, xy, fill, size):
    x,y=xy
    draw.ellipse((x-size,y-size,x+size,y+size),fill=fill)


def header(canvas, idx, name):
    d=ImageDraw.Draw(canvas)
    d.text((idx*W+9,55),name,font=font(14,True),fill=INK)
    d.line((idx*W,79,(idx+1)*W,79),fill=GRID)
    d.line((idx*W,50,idx*W,canvas.height),fill=GRID)


def make_plot(sets, ref, valid, sh,el,wr):
    import os
    os.environ["MPLCONFIGDIR"]=str(RUN/"cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c={"hard_cut":"#a33e34","overlap_blend":"#446bb6","conditioned_sliding":"#217859",
       "whole_arm_sliding":"#744ea2"}
    labels={"hard_cut":"Split hard cut","overlap_blend":"Split cosine/SLERP","conditioned_sliding":"Split sliding",
            "whole_arm_sliding":"Whole-arm sliding"}
    fig, axes=plt.subplots(2,2,figsize=(13,7),sharex=True,sharey=True,layout="constrained")
    time=np.arange(len(valid))/30
    for ax,(group,tracks) in zip(axes.ravel(),sets.items()):
        for method in c:
            xyz=tracks[method]
            a=direction_error(xyz[:,el]-xyz[:,sh], np.array([0,-1.,0]))
            ax.plot(time,a,color=c[method],lw=1,label=labels[method])
        a=direction_error(ref[:,el]-ref[:,sh],np.array([0,-1.,0]))
        ax.scatter(time[valid],a[valid],s=6,color="#222222",label="Split box axis (supported)")
        for cut in SEAMS:
            ax.axvline(cut/30,color="#c8cdd6",lw=.6,zorder=0)
        ax.set_title(group.replace("_"," ").title(),loc="left",fontweight="bold")
        ax.set_xlabel("Source time (s)")
        ax.set_ylabel("Left upper arm from vertical down (deg)")
        ax.set_xlim(0,370/30)
        ax.set_ylim(0,180)
        ax.grid(alpha=.13)
    axes.ravel()[0].legend(loc="upper right",fontsize=7,frameon=False)
    fig.savefig(RUN/"outputs/split_angle_comparison.png",dpi=145)
    plt.close(fig)


def main():
    data=np.load(RUN/"inputs/conditions.npz")
    names=data["joint_names"].tolist()
    valid=data["valid"]
    names_short=["Hips","Spine","Spine1","Spine2","Neck","Head","LeftShoulder","LeftArm","LeftForeArm","LeftHand",
                 "RightShoulder","RightArm","RightForeArm","RightHand","LeftUpLeg","LeftLeg","LeftFoot","LeftToeBase",
                 "RightUpLeg","RightLeg","RightFoot","RightToeBase"]
    joints=[names.index("mixamorig:"+j) for j in names_short]
    left=joints[7:10]
    right=joints[11:14]
    sh,el,wr=left
    parents=np.load(RUN/"inputs/motion.npz")["parents"]
    ref=positions(RUN/"inputs")
    sets={}
    for g in GROUPS:
        sets[g]={m:positions(RUN/m/g) for m in METHODS}
        for name,method in zip(("whole_arm_hard","whole_arm_blend","whole_arm_sliding"),METHODS):
            sets[g][name]=positions(historical_path(method,g))
    all_xyz=np.concatenate([p[:,joints,:2] for tracks in sets.values() for p in tracks.values()],axis=0)
    low=np.minimum(np.min(all_xyz,axis=(0,1)),[-1,-.10])
    high=np.maximum(np.max(all_xyz,axis=(0,1)),[1,1.85])
    scale=min((W-25)/(high[0]-low[0]),(H-100)/(high[1]-low[1]))
    center=(low+high)/2

    def panel(canvas,index,xyz,target):
        d=ImageDraw.Draw(canvas)
        pt=(xyz[:,:2]-center)*[scale,-scale]+[index*W+W/2,258]
        baseline=(np.array([0.,0.])-center)*[scale,-scale]+[index*W+W/2,258]
        d.line((index*W+6,baseline[1],(index+1)*W-6,baseline[1]),fill=GRID)
        for j in joints:
            p=parents[j]
            if p not in joints or not np.isfinite(pt[[j,p]]).all():
                continue
            color=LEFT if j in left else RIGHT if j in right else "#c8d3df"
            d.line((tuple(pt[p]),tuple(pt[j])),fill=color,width=3 if j in left+right else 2)
            dot(d,pt[j],color,3)
        if target is not None:
            xy=(target[:2]-center)*[scale,-scale]+[index*W+W/2,258]
            dot(d,xy,PROXY,4)

    masks=np.load(EXP/"dancingbox"/CFG["input_run"]/"masks/B1.npz")
    channels=[masks["ids"].tolist().index(i) for i in (2,3)]
    arm_masks=masks["masks"][:,channels]
    tracks_titles=("Split hard cut","Split cosine/SLERP","Split sliding", "Old hard cut","Old cosine/SLERP","Old sliding")
    with ExitStack() as stack:
        writers={k:stack.enter_context(Writer(RUN/"outputs"/f"{k}_comparison.mp4")) for k in GROUPS}
        for s,im in enumerate(source()):
            if valid[s] and s%2==0:
                array=np.asarray(im).copy()
                for color,mask in zip(((255,159,78),(239,99,201)),arm_masks[s//2]):
                    visible=np.asarray(Image.fromarray(mask).resize((WIDTH,HEIGHT),Image.Resampling.NEAREST))
                    array[visible]=(array[visible]*.64+np.array(color)*.36).astype(np.uint8)
                im=Image.fromarray(array)
            evidence=("Observed pair" if s%2==0 else "Bracketed pair") if valid[s] else "No paired arm observation"
            current=ref[s].copy()
            if not valid[s]:
                current[left]=np.nan
            for g,tracks in sets.items():
                canvas=Image.new("RGB",(W*PANELS,H+50),BG)
                draw=ImageDraw.Draw(canvas)
                draw.text((10,6),f"{g.replace('_',' ').title()}  |  S{s:03d}  /  {s/30:05.2f} s  |  {evidence}",font=font(19,True),fill=INK)
                draw.text((10,29),"Orange: anatomical left   |   blue: right   |   magenta: split wrist proxy when supported",
                          font=font(12),fill=MUTED)
                titles=("Source / split masks","Split reference",*tracks_titles)
                for idx,title in enumerate(titles):
                    header(canvas,idx,title)
                canvas.paste(im,((W-WIDTH)//2,88))
                target=ref[s,wr] if valid[s] else None
                panel(canvas,1,current,target)
                for i,sequence in enumerate(tracks.values(),2):
                    panel(canvas,i,sequence[s],target)
                writers[g](canvas)
    make_plot(sets,ref,valid,sh,el,wr)
    checked={}
    for g in GROUPS:
        path=RUN/"outputs"/f"{g}_comparison.mp4"
        result=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                          "-show_entries","stream=codec_name,width,height,avg_frame_rate,nb_read_frames","-of","json",str(path)]))
        result=result["streams"][0]
        assert result["nb_read_frames"]=="371" and result["avg_frame_rate"]=="30/1"
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(path),"-f","null","-"],check=True)
        checked[path.name]=result
    (RUN/"outputs/video_readback.json").write_text(json.dumps(checked,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
