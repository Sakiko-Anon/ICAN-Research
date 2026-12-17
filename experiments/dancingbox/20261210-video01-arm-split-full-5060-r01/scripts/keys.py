import csv,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parents[1]
S=P.parent/"20261210-video01-mocap-full-r01/inputs/working_pi3/images_processed"
def main():
    seg=np.load(P/"masks/B1.npz")["masks"] if (P/"masks/B1.npz").exists() else None
    for tag,keys in [("raw_early",[0,19,36,39,40,46,47,53,67]),("raw_mid",[70,76,84,94,104,109,119,124,130]),("raw_late",[137,146,147,152,159,166,168,175,185])]:
        sh=Image.new("RGB",(3*420,3*304))
        for j,m in enumerate(keys):
            im=Image.open(S/f"{m:05d}.jpg").convert("RGB")
            if seg is not None:
                q=np.asarray(im,dtype=float).copy()
                for k,c in [(2,[242,85,54]),(3,[60,168,250])]:
                    a=seg[m,k];q[a]=.57*q[a]+.43*np.asarray(c)
                im=Image.fromarray(q.astype("uint8"))
            im=im.crop((200,45,500,251)).resize((420,288))
            x=j%3*420;y=j//3*304;sh.paste(im,(x,y))
            dr=ImageDraw.Draw(sh)
            dr.text((x+2,y+288),f"M{m} S{2*m} | x=200 y=45 1.4x",fill="white")
            for t in range(225,500,25):dr.text((x+round((t-200)*1.4),y+3),str(t),fill="yellow")
            for t in range(70,250,25):dr.text((x+2,y+round((t-45)*1.4)),str(t),fill="yellow")
        sh.save(P/f"overlays/{tag}{'_B1' if seg is not None else ''}.jpg",quality=94)
if __name__=="__main__":main()
