import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parents[1];R03=P.parent/"20261209-video01-arm-split-5060-r03"
F=P.parent/"20261210-video01-mocap-full-r01"
S=F/"inputs/working_pi3/images_processed"
pc=json.loads((P/"config/late_holdout_probes.json").read_text())
poly=json.loads((R03.parent/"20261209-video01-arm-split-5060-r02/config/reference_polygons.json").read_text())
keys=sorted(map(int,pc)); mapping=[]
tags=[x for x in ("B1","rescue") if (P/f"masks/{x}.npz").exists()]
sh=Image.new("RGB",(420*len(tags),230*len(keys)))
for j,tag in enumerate(tags):
    ms=np.load(P/f"masks/{tag}.npz")["masks"]
    for mm in (53,67):
        o=Image.new("1",(504,504));ImageDraw.Draw(o).polygon([tuple(x) for x in poly[str(mm)]["palm_core"]],fill=1)
        xx=np.asarray(o)
        mapping.append(dict(variant=tag,M=mm,S=2*mm,target="palm_r03_polygon",probe_px=int(xx.sum()),upper_px=int((ms[mm,2]&xx).sum()),forearm_px=int((ms[mm,3]&xx).sum()),note="compatible r03 conservative reference; not full cortex"))
    for i,m in enumerate(keys):
        im=Image.open(S/f"{m:05d}.jpg").convert("RGB")
        x=np.array(im,dtype=float)
        for k,c in [(2,[250,83,55]),(3,[64,165,250])]:
            a=ms[m,k];x[a]=.52*x[a]+.48*np.asarray(c)
        v=Image.fromarray(x.astype("uint8"));di=ImageDraw.Draw(v)
        for label,(u,t) in pc[str(m)].items():
            q=np.s_[t-1:t+2,u-1:u+2]
            mapping.append(dict(variant=tag,M=m,S=2*m,target=label,probe_px=9,upper_px=int(ms[m,2][q].sum()),forearm_px=int(ms[m,3][q].sum()),note="manual small review probe not used for late SAM prompt"))
            di.rectangle((u-2,t-2,u+2,t+2),outline="white")
        tile=v.crop((210,45,500,253)).resize((420,209))
        x=j*420;y=i*230;sh.paste(tile,(x,y));ImageDraw.Draw(sh).text((x+3,y+212),f"{tag} M{m} S{2*m} / red upper, blue forearm",fill="white")
sh.save(P/"overlays/late_holdouts_comparison.jpg",quality=94)
with (P/"audit/palm_and_core_probes.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,list(mapping[0]));writer.writeheader();writer.writerows(mapping)

