"""Read nine frames from the original MP4 and validate the magenta marker pixels."""
import csv
import subprocess

import numpy as np

from audit import BASE, RUN, dump

FRAMES = (33, 34, 35, 79, 80, 105, 195, 230, 231)
WIDTH, HEIGHT, PANEL = 1760, 438, 220


def main():
    selection = "+".join(f"eq(n,{n})" for n in FRAMES)
    buffer = subprocess.check_output([
        "ffmpeg","-hide_banner","-v","error","-i",str(BASE/"outputs/dense_42_comparison.mp4"),
        "-vf",f"select='{selection}'","-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","-"
    ])
    frames=np.frombuffer(buffer,np.uint8).reshape(len(FRAMES),HEIGHT,WIDTH,3).astype(np.int16)
    with (RUN/"outputs/keyframes.csv").open(encoding="utf8",newline="") as stream:
        records={int(r["S"]):r for r in csv.DictReader(stream) if r["method"]=="hard_cut"}
    checked=[]
    for s,image in zip(FRAMES,frames):
        a=image[85:,PANEL:,:]  # Omit source image, headings and legend.
        magenta=(a[...,0]>175)&(a[...,2]>140)&(a[...,0]-a[...,1]>38)&(a[...,2]-a[...,1]>32)
        observed=[]
        for panel in range(7):
            y,x=np.where(magenta[:,panel*PANEL:(panel+1)*PANEL])
            observed.append(None if not len(x) else [float(np.median(x)),float(np.median(y))+85])
        row=records[s]
        expected=[float(row["proxy_screen_x_in_panel_px"]),float(row["proxy_screen_y_in_panel_px"])] if row["has_proxy"]=="1" else None
        if expected is None:
            assert all(p is None for p in observed),(s,observed)
        else:
            assert all(p is not None and np.linalg.norm(np.subtract(p,expected))<3 for p in observed),(s,observed,expected)
        checked.append(dict(S=s,predicted_panel_pixels=expected,marker_pixels_in_all_seven_panels=observed))
    dump(RUN/"outputs/video_marker_readback.json",checked)
    print("Video marker coordinate and absence checks passed on",len(checked),"frames.")


if __name__=="__main__":
    main()
