#!/bin/bash
set -euo pipefail
EXP=/mnt/d/Projects/SSH/ican/experiments/dancingbox/20261209-video01-arm-split-5090-r01
TAR=/mnt/d/Projects/SSH/ican/dancingbox/results_5090/camera_tests/video_01/mocap/working_dir.tar.gz
TMP=$EXP/intermediate/_tar_extract
rm -rf "$TMP"
mkdir -p "$TMP" "$EXP/intermediate/pi3_shared/images_processed" "$EXP/intermediate/pi3_shared/point_maps"

# Extract ONLY successful working_dir_camera_video_01 images_processed + point_maps (not failed_i1)
# First list members for mocap 0..67
LIST=$EXP/logs/pi3_extract_members.txt
: > "$LIST"
for i in $(seq -w 0 67); do
  # seq -w 0 67 -> 00..67 on some systems; force 5-digit
  :
done
for i in $(seq 0 67); do
  f=$(printf '%05d' "$i")
  echo "working_dir_camera_video_01/images_processed/${f}.jpg" >> "$LIST"
  echo "working_dir_camera_video_01/point_maps/${f}.npy" >> "$LIST"
done

echo "Extracting $(wc -l < "$LIST") members from tar..."
tar -xzf "$TAR" -C "$TMP" -T "$LIST"
# Verify no failed_i1 leaked
if find "$TMP" -path '*failed*' | grep -q .; then echo "FAIL failed_i1 present"; exit 1; fi

cp -f "$TMP"/working_dir_camera_video_01/images_processed/*.jpg "$EXP/intermediate/pi3_shared/images_processed/"
cp -f "$TMP"/working_dir_camera_video_01/point_maps/*.npy "$EXP/intermediate/pi3_shared/point_maps/"
IMG_N=$(ls "$EXP/intermediate/pi3_shared/images_processed"/*.jpg | wc -l)
PM_N=$(ls "$EXP/intermediate/pi3_shared/point_maps"/*.npy | wc -l)
echo "images=$IMG_N point_maps=$PM_N"
test "$IMG_N" -eq 68
test "$PM_N" -eq 68

# Stage A/B work dirs with independent copies of Pi3 subset + clicks
for G in A B; do
  WD=$EXP/intermediate/work_$G
  rm -rf "$WD"
  mkdir -p "$WD/images_processed" "$WD/point_maps" "$WD/tmp" "$WD/images_segmented" "$WD/point_maps_segmented"
  cp -f "$EXP/intermediate/pi3_shared/images_processed/"*.jpg "$WD/images_processed/"
  cp -f "$EXP/intermediate/pi3_shared/point_maps/"*.npy "$WD/point_maps/"
  cp -f "$EXP/inputs/clicks_${G}.json" "$WD/clicks.json"
  echo "work_$G ready $(ls "$WD/images_processed" | wc -l) frames"
done

# cleanup extract staging to save disk
rm -rf "$TMP"
echo "EXTRACT_PI3_OK"
