from pathlib import Path
exp = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01")
base = exp / "config" / "inference.yaml"
text = base.read_text(encoding="utf-8")
text = text.replace('exp: "20261206-camera-3videos-r01"', 'exp: ""')
base.write_text(text, encoding="utf-8")
smoke = exp / "config" / "inference_smoke.yaml"
st = text
st = st.replace(
    "/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/preprocessing/work/videos",
    "/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/preprocessing/work/videos_smoke",
)
st = st.replace(
    "/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/outputs/mav2_raw",
    "/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/outputs/mav2_raw_smoke",
)
smoke.write_text(st, encoding="utf-8")
print("base exp line:", [ln for ln in text.splitlines() if ln.strip().startswith("exp:")] )
print("smoke save/video lines:")
for ln in st.splitlines():
    if "save_dir" in ln or "videos" in ln or ln.strip().startswith("exp:"):
        print(ln)
