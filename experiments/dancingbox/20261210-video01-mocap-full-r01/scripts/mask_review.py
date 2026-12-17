import csv,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parents[1]
S=P/"inputs/working_pi3/images_processed"
tags=sys.argv[1:]; assert tags
for tag in tags:
    with np.load(P/f"masks/{tag}.npz") as d:a=d["masks"]
    n=np.sum(a,axis=(2,3))
    z=(a[:,0]&a[:,1]).sum(axis=(1,2))
    out=[]
    for i in range(len(a)):
        centers=[]
        for j in range(2):
            yy,xx=np.where(a[i,j])
            centers.extend([float(xx.mean()),float(yy.mean())] if len(yy) else [None,None])
        out.append(dict(M=i,S=2*i,torso_area=n[i,0],arm_area=n[i,1],overlap=z[i],overlap_fraction_min=float(z[i]/max(1,n[i].min())),torso_x=centers[0],torso_y=centers[1],arm_x=centers[2],arm_y=centers[3]))
    with (P/f"audit/mask_metrics_{tag}.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,list(out[0]));wr.writeheader();wr.writerows(out)
    print(tag,n.min(0),n.max(0),"overlap",z.max(),"worst",np.argmax(z),flush=True)
    keys=[0,19,29,39,46,47,70,84,104,124,146,147,148,166,167,168,175,185]
    sh=Image.new("RGB",(930,((len(keys)+2)//3)*198))
    for ii,m in enumerate(keys):
        im=Image.open(S/f"{m:05d}.jpg").convert("RGB")
        x=np.asarray(im,dtype=float).copy()
        for j,c in enumerate(([50,240,90],[240,70,50])):
            x[a[m,j]]=.55*x[a[m,j]]+.45*np.asarray(c)
        tile=Image.fromarray(x.astype("uint8")).crop((185,55,500,266)).resize((310,178))
        X=ii%3*310;Y=ii//3*198;sh.paste(tile,(X,Y))
        ImageDraw.Draw(sh).text((X+3,Y+180),f"{tag} M{m} S{2*m} arm={n[m,1]} overlap={z[m]}",fill="white")
    sh.save(P/f"overlays/segmentation/{tag}/critical.jpg",quality=94)
