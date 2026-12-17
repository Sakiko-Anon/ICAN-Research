from PIL import Image,ImageDraw
from pathlib import Path
import sys
P=Path(__file__).resolve().parents[1]
S=P/"inputs/working_pi3/images_processed"
tag=sys.argv[1]; i=[int(x) for x in sys.argv[2:]]
W=420;H=290
sh=Image.new("RGB",(W*3,H*((len(i)+2)//3)))
for j,m in enumerate(i):
    p=Image.open(S/f"{m:05d}.jpg").crop((185,55,500,257)).resize((420,269))
    x=j%3*W; y=j//3*H; sh.paste(p,(x,y));dr=ImageDraw.Draw(sh)
    dr.text((x+4,y+271),f"M{m} S{2*m}  crop x=185 y=55 scale 4/3",fill="white")
    for t in range(200,500,25):
        X=x+round((t-185)*4/3);dr.text((X,y+4),str(t),fill="yellow")
    for t in range(75,250,25):
        Y=y+round((t-55)*4/3);dr.text((x+1,Y),str(t),fill="yellow")
sh.save(P/f"overlays/{tag}.jpg",quality=94)
