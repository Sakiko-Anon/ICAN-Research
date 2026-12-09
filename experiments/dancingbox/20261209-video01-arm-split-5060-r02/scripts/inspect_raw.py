from PIL import Image, ImageDraw
from pathlib import Path
import sys
src, dst = map(Path,sys.argv[1:])
def crop(f,grid):
    img=Image.open(src/f"{f:05d}.jpg").crop((250,40,500,265))
    if grid:
        img=img.resize((750,675))
        d=ImageDraw.Draw(img)
        for x in range(260,500,10):
            xx=(x-250)*3
            d.line((xx,15,xx,675),fill=(150,150,150),width=1)
            d.text((xx+1,0),str(x),fill='yellow',stroke_width=1,stroke_fill='black')
        for y in range(50,265,10):
            yy=(y-40)*3
            d.line((22,yy,750,yy),fill=(150,150,150),width=1)
            d.text((0,yy),str(y),fill='yellow',stroke_width=1,stroke_fill='black')
    d=ImageDraw.Draw(img)
    d.text((18,22),f'M{f} / S{2*f}',fill='white',stroke_width=1,stroke_fill='black')
    return img
for name, frames in [('raw_00_19',range(0,20)),('visibility_20_29',range(20,30)),('visibility_30_40',range(30,41)),('key_raw',[0,19,36,40,44,48,53,58,62,67]),('raw_41_54',range(41,55)),('raw_55_67',range(55,68))]:
    sheet=Image.new('RGB',(1250,225*((len(frames)+4)//5)))
    for i,f in enumerate(frames):
        sheet.paste(crop(f,False),(250*(i%5),225*(i//5)))
    sheet.save(dst/f'{name}.png')
for f in [0,18,19,20,21,22,23,34,35,36,37,38,39,40,41,42,43,44,45,46,47,50,53,58,62,67]:
    crop(f,True).save(dst/f'grid_{f:02}.png')
