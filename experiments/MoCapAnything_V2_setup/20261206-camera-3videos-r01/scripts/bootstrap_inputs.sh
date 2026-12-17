#!/usr/bin/env bash
set -eo pipefail
EXP=/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01
CAM=/mnt/d/Projects/SSH/ican/dancingbox/Assets/Camera
mkdir -p "$EXP/inputs/normalized" "$EXP/inputs/frame_mapping" "$EXP/inputs/contact_sheets" "$EXP/logs/environment" "$EXP/rig/original"
# TASK.md
{
  echo "# TASK.md — 20261206-MAV2-Camera-3Videos-R01"
  echo
  echo "负责人：双叶 · Engineer（唯一）。审核人：芙莉莲（由小此指派；勿自行联系）。"
  echo "下达：2026-12-06 22:56 Asia/Shanghai。状态：in_progress。"
  echo
  echo "## Master 全文任务书"
  echo
  cat "$EXP/TASK_MASTER_BRIEF.md"
  echo
  echo "## 调度约束补充"
  echo
  cat "$EXP/TASK_DISPATCH.md"
} > "$EXP/TASK.md"
# env snapshot
{
  date
  nvidia-smi
  echo "---"
  source /home/felix/miniconda3/etc/profile.d/conda.sh
  conda activate mocapanything_v2
  python -c "import torch,sys; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
  echo "---"
  cd /mnt/d/Projects/SSH/ican/MoCapAnything_V2
  git rev-parse HEAD
  git status -sb
  sha256sum checkpoints/video2pos2rot_epoch60.pt
  "/mnt/c/Program Files/Blender Foundation/Blender 4.5/blender.exe" --version | head -5 || true
  ffmpeg -version | head -1 || true
} > "$EXP/logs/environment/env_snapshot.txt" 2>&1
# input hashes + normalize with ffmpeg transpose for -90 display
python3 - <<'PY'
import csv, hashlib, json, subprocess, os
from pathlib import Path
exp = Path("/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01")
cam = Path("/mnt/d/Projects/SSH/ican/dancingbox/Assets/Camera")
rows=[]
videos=[
 ("01","VID_20261203_183137.mp4",371,"left arm up/down"),
 ("02","VID_20261203_183244.mp4",411,"left leg lift/bend"),
 ("03","VID_20261203_183359.mp4",362,"both arms then legs"),
]
for vid,name,frames,action in videos:
    src=cam/name
    h=hashlib.sha256(src.read_bytes()).hexdigest()
    # probe
    probe=subprocess.check_output([
      "ffprobe","-v","quiet","-print_format","json","-show_streams","-show_format",str(src)
    ], text=True)
    meta=json.loads(probe)
    # normalize: apply display rotation without scale/fps/trim
    # For rotate=-90 metadata, use transpose=2 (90° counterclockwise) or rotate filter; keep 1080x1920 display
    out=exp/"inputs"/"normalized"/f"{vid}_{name}"
    # Use metadata-based autorotate via display matrix
    cmd=["ffmpeg","-y","-noautorotate","-i",str(src),
         "-vf","transpose=2","-c:v","libx264","-crf","18","-preset","medium","-an",
         "-vsync","0","-r","30",str(out)]
    # Prefer -fps_mode if available
    try:
      subprocess.run(["ffmpeg","-hide_banner","-h","full"],capture_output=True,text=True,check=False)
      cmd=["ffmpeg","-y","-noautorotate","-i",str(src),"-vf","transpose=2","-c:v","libx264","-crf","18","-preset","medium","-an","-fps_mode","passthrough",str(out)]
    except Exception:
      pass
    print("RUN", " ".join(cmd))
    r=subprocess.run(cmd,capture_output=True,text=True)
    (exp/"logs"/"environment"/f"normalize_{vid}.log").write_text(r.stdout+"\n"+r.stderr, encoding="utf-8")
    if r.returncode!=0:
        print("FAIL", vid, r.returncode)
        # try without fps_mode
        cmd=["ffmpeg","-y","-noautorotate","-i",str(src),"-vf","transpose=2","-c:v","libx264","-crf","18","-preset","medium","-an",str(out)]
        r=subprocess.run(cmd,capture_output=True,text=True)
        (exp/"logs"/"environment"/f"normalize_{vid}.log").write_text(r.stdout+"\n"+r.stderr, encoding="utf-8")
        print("retry", r.returncode)
    oh=hashlib.sha256(out.read_bytes()).hexdigest() if out.exists() else ""
    # count frames
    fc=-1
    if out.exists():
        try:
            fc=int(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0","-show_entries","stream=nb_read_frames","-of","csv=p=0",str(out)], text=True).strip() or "-1")
        except Exception as e:
            print("framecount err", e)
    rows.append({
      "id":vid,"src":str(src),"src_sha256":h,"expected_frames":frames,"action":action,
      "normalized":str(out),"norm_sha256":oh,"norm_frames":fc,"probe":meta
    })
    # contact sheet first frame
    if out.exists():
        subprocess.run(["ffmpeg","-y","-i",str(out),"-vf","select=eq(n\\,0)","-vframes","1",str(exp/"inputs"/"contact_sheets"/f"{vid}_frame0.png")],capture_output=True)
    # frame mapping note
    (exp/"inputs"/"frame_mapping"/f"{vid}_mapping.json").write_text(json.dumps({
      "src":str(src),"normalized":str(out),"mapping":"1:1 after transpose=2 (source rotate metadata -90); no trim/scale/fps change intended","expected_frames":frames,"norm_frames":fc
    },indent=2), encoding="utf-8")

# csv manifest
with open(exp/"inputs"/"input_manifest.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["id","src","src_sha256","expected_frames","action","normalized","norm_sha256","norm_frames"])
    w.writeheader()
    for r in rows:
        w.writerow({k:r[k] for k in w.fieldnames})
(exp/"inputs"/"input_manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
print("DONE", len(rows))
PY
# copy candidate rigs read-only into experiment
SRC_FBX='/mnt/d/Projects/SSH/ican/dancingbox/provided_models/Universal Base Characters[Standard]/Base Characters/Unity/Superhero_Male_FullBody.fbx'
cp -n "$SRC_FBX" "$EXP/rig/original/Superhero_Male_FullBody.fbx" || cp "$SRC_FBX" "$EXP/rig/original/Superhero_Male_FullBody.fbx"
cp -n /mnt/d/Projects/SSH/ican/experiments/Box2Unimate_A/20261204-video01-5060-r01/outputs/animated/Box2Unimate_A_dense_seed42.fbx "$EXP/rig/original/" || true
sha256sum "$EXP/rig/original/"* | tee "$EXP/logs/environment/rig_original_sha256.txt"
echo BOOTSTRAP_DONE
