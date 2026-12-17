from PIL import Image, ImageDraw
from pathlib import Path
root=Path("experiments/dancingbox")
src=root/"20261209-video01-arm-split-5090-r01/intermediate/pi3_shared/images_processed"
out=root/"20261209-video01-arm-split-5060-r03/overlays/keyframes"
frames=[38,39,40,41,42,44,45,46,47,48,49,50,53,67]
for i in range(0,len(frames),4):
    fs=frames[i:i+4]
    sheet=Image.new("RGB",(1040,480))
    for j,m in enumerate(fs):
        x,y=(j%2)*520,(j//2)*240
        im=Image.open(src/f"{m:05d}.jpg").crop((265,45,504,150+15)).resize((478,240))
        sheet.paste(im,(x,y))
        draw=ImageDraw.Draw(sheet)
        draw.text((x+3,y+3),f"M{m} S{2*m}",fill="white")
        for xx in range(280,504,20): 
            X=x+(xx-265)*2
            draw.line((X,y+225,X,y+235),fill="white")
            draw.text((X-8,y+209),str(xx),fill="white")
        for yy in range(60,165,20):
            Y=y+(yy-45)*2
            draw.line((x+475,Y,x+484,Y),fill="white")
            draw.text((x+486,Y-7),str(yy),fill="white")
    sheet.save(out/f"raw_{fs[0]}_{fs[-1]}.png")
