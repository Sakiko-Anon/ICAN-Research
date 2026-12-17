from pathlib import Path
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parents[1]
def sheet(tags,frames,path):
    full=Image.new("RGB",(252*len(tags),160*len(frames)))
    for i,tag in enumerate(tags):
        for j,m in enumerate(frames):
            folder=p/"overlays"/("baseline" if tag=="Baseline" else f"comparisons/{tag}")
            im=Image.open(folder/f"M{m:02d}.png").crop((270,47,504,172)).resize((252,137))
            full.paste(im,(252*i,160*j))
            ImageDraw.Draw(full).text((252*i+4,160*j+141),f"{tag} M{m} S{2*m}",fill="white")
    full.save(path)
sheet(["Baseline","B1","B2"],[46,47,48,53,67],p/"overlays/comparisons/anchor_and_holdout.png")
sheet(["Baseline","B1"],[38,39,40,41,42],p/"overlays/comparisons/seam_M38_M42.png")
sheet(["Baseline","A1","A2"],[40,47,53,67],p/"overlays/comparisons/palm_ablation.png")
