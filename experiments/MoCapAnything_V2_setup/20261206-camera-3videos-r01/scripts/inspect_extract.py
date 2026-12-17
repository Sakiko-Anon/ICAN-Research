from pathlib import Path
text = Path("/mnt/d/Projects/SSH/ican/MoCapAnything_V2/preprocess/extract_bvh_pose.py").read_text(encoding="utf-8")
print(text[:3500])
print("====")
# find file discovery
import re
for m in re.finditer(r"glob|rglob|bvh|listdir|walk", text):
    start=max(0,m.start()-80); end=min(len(text), m.end()+120)
    print(text[start:end].replace("\n"," | "))
    print("---")
