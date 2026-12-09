#!/bin/bash
set -euo pipefail
EXP=/mnt/d/Projects/SSH/ican/experiments/dancingbox/20261209-video01-arm-split-5090-r01
IN=/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/video_01
DATE_LABEL=$(date '+%Y-%m-%d %H:%M:%S %Z')

mkdir -p "$EXP"/{inputs,intermediate/pi3_shared/images_processed,intermediate/pi3_shared/point_maps,intermediate/work_A,intermediate/work_B,outputs/overlays/{A,B,first_frame},logs,scripts,config}

CLICKS_SHA=$(sha256sum "$IN/input/clicks.json" | awk '{print $1}')
BASE_SHA=$(sha256sum "$IN/input/annotation_base.png" | awk '{print $1}')
PROC_SHA=$(sha256sum "$IN/input/processed_h264.mp4" | awk '{print $1}')
TAR_SHA=$(sha256sum "$IN/mocap/working_dir.tar.gz" | awk '{print $1}')

cat > "$EXP/inputs/hashes.txt" << EOF
# hashes recorded $DATE_LABEL (Asia/Shanghai)
processed_h264.mp4 sha256=$PROC_SHA expected=d7b88a64c07897921aabf212275d05bae4dec943e23531712b52ddbd6c5050ef match=$([[ "$PROC_SHA" == d7b88a64c07897921aabf212275d05bae4dec943e23531712b52ddbd6c5050ef ]] && echo YES || echo NO)
clicks.json sha256=$CLICKS_SHA (before any experiment writes; original input path)
annotation_base.png sha256=$BASE_SHA
working_dir.tar.gz local_sha256=$TAR_SHA
working_dir.tar.gz.sha256 file content listed remote path /root/autodl-tmp/... digest=f01a393ae01ba86ca14b95c9b488412712da656e39fe74a2272105d72747e3b1
working_dir.tar.gz local_recompute_match=$([[ "$TAR_SHA" == f01a393ae01ba86ca14b95c9b488412712da656e39fe74a2272105d72747e3b1 ]] && echo YES || echo NO)
EOF

cp -f "$IN/input/clicks.json" "$EXP/inputs/clicks_original.json"
cp -f "$IN/input/clicks.json" "$EXP/inputs/clicks_A.json"
cp -f "$IN/input/annotation_base.png" "$EXP/inputs/annotation_base.png"
cp -f "$IN/input/annotation_points.png" "$EXP/inputs/annotation_points.png"
cp -f "$IN/mocap/mocap_frame_mapping.csv" "$EXP/inputs/mocap_frame_mapping.csv"

python3 - <<'PY'
import json, pathlib
src = json.loads(pathlib.Path("/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/video_01/input/clicks.json").read_text())
b = {
  "0": src["0"],
  "1": src["1"],
  "2": [[289,160,1],[298,172,1],[307,186,1],[321,211,0],[328,223,0],[230,190,0],[400,430,0]],
  "3": [[321,211,1],[328,223,1],[334,233,1],[289,160,0],[307,186,0],[345,258,0],[230,190,0],[400,430,0]],
}
out = pathlib.Path("/mnt/d/Projects/SSH/ican/experiments/dancingbox/20261209-video01-arm-split-5090-r01/inputs/clicks_B.json")
out.write_text(json.dumps(b, indent=2) + "\n")
print("clicks_B ok")
PY

AFTER=$(sha256sum "$IN/input/clicks.json" | awk '{print $1}')
echo "clicks_original_sha_after_setup=$AFTER" >> "$EXP/inputs/hashes.txt"
if [[ "$AFTER" != "$CLICKS_SHA" ]]; then echo "FAIL clicks mutated"; exit 1; fi
echo "SETUP_INPUTS_OK"
cat "$EXP/inputs/hashes.txt"
ls -la "$EXP/inputs/"
