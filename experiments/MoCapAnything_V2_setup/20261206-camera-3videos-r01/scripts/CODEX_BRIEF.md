# Codex task: 20261206-MAV2-Camera-3Videos-R01

You are the main implementer for experiment 20261206-MAV2-Camera-3Videos-R01 on this WSL machine.
Work ONLY under:
- `/mnt/d/Projects/SSH/ican/experiments/MoCapAnything_V2_setup/20261206-camera-3videos-r01/` (authoritative)
- necessary script COPIES under that experiment (never edit upstream MoCapAnything_V2 in place without backup+copy)
- update `/mnt/d/Projects/SSH/ican/experiments/README.md` index
Do NOT modify: original Camera videos, original FBX sources in place, dancingbox/, unimate/, Box2Unimate_A/, or other experiment dirs (especially r05).
Do NOT schedule Kimi. Do NOT print credentials.

## Sources of truth
- Master brief already on disk at box copy; follow directory layout section 7.
- Pipeline: video → inference.video2pose2rot + Setting A weight video2pos2rot_epoch60.pt → pose → rot → BVH → Blender character animation.
- Ban: V1 video2mesh+mesh2pose as main; Dance Anything/SAM2; UniMate integration; training; architecture changes.

## Already verified (facts)
- Repo: `/mnt/d/Projects/SSH/ican/MoCapAnything_V2` HEAD c99fb22…; env mocapanything_v2; torch 2.9.0+cu128; RTX 5060 Laptop 8GB.
- Weight SHA256 f201f553225e937c743486db05c1edf10af37dce096d0c0e8722dda90de0b28f at checkpoints/video2pos2rot_epoch60.pt
- RMBG-1.4 cache complete under env `.mocap-hf`. dinov2-large has model.safetensors; pytorch_model.bin may still be incomplete — prefer safetensors; finish download via proxy 127.0.0.1:7890 only if needed. Prior r03 zoo/obj/wild already succeeded on this machine.
- Blender: `/mnt/c/Program Files/Blender Foundation/Blender 4.5/blender.exe` via wrapper pattern in `20261205-zoo-smoke-5060-r01/scripts/blender_windows.sh`
- Inputs (READ ONLY): `/mnt/d/Projects/SSH/ican/dancingbox/Assets/Camera/VID_20261203_183137.mp4` (371), `…183244.mp4` (411), `…183359.mp4` (362); 30fps; stored 1920x1080 with -90° rotation → display 1080x1920.
- Box2Unimate 22 joints: Root_M Spine1_M Hip_L Hip_R Spine2_M Knee_L Knee_R Chest_M Ankle_L Ankle_R Scapula_R Scapula_L Neck_M Toes_L Toes_R Shoulder_R Shoulder_L Head_M Elbow_R Elbow_L Wrist_R Wrist_L
- CRITICAL BUG in upstream `inference/video2pose2rot.py`:
  1) `check_and_clean_output_dir(save_dir, expected_frames)` deletes ENTIRE save_dir if any mp4 frame count != expected.
  2) Hardcoded `MAX_SEQ_LEN = 301` truncates embeddings/pose/rot — ALL three videos exceed 301 (371/411/362). Silent truncation is FORBIDDEN.
  3) Optional `data.eval_seq_len` also truncates — do NOT set it for full runs.
  Fix only in experiment-local COPY of the inference script (backup + Diff under patches/). Prefer raising MAX_SEQ_LEN to at least 411 OR implement documented sliding-window+stitch that covers every frame. Record window/overlap/stitch if used. Disable or neutralize destructive clean so it cannot wipe other videos/experiments; keep save_dir unique per video.

## Required stages (mark PASS/PARTIAL/FAIL/NOT RUN with evidence)
0. Write TASK.md (merge master brief + dispatch constraints), README.md skeleton, SETUP_REPORT.md start.
1. Environment snapshot → logs/environment/
2. Normalize inputs → inputs/normalized/ as correctly oriented H.264; no scale/fps drop/trim; SHA256 + rotation metadata + frame mapping + contact sheets.
3. Rig: prefer Box2Unimate_A/UniMate 22-joint humanoid. Locate suitable base FBX (mesh+skel) + motion FBX same skeleton. If using Universal Base Characters or Box2Unimate animated FBX as motion, document. Meaningful zero-weight leaves must skip Stage 2 deletion. Synthetic reference motion must be labeled synthetic. Produce RIG_AUDIT.md.
4. Custom Rig preprocess via examples/custom_rig/run.sh pattern into experiment preprocessing/artifacts (or zoo under experiment). Do not overwrite r05/demo zoo.
5. Short smoke (few seconds / few frames) with patched inference.
6. Full serial inference for video01, video02, video03 (NO concurrent). Confirm 371/411/362 all processed. Log time + peak VRAM each. On OOM: record peak+error; do not truncate to fake success; inspect image/cache/inference memory; only then fall back to existing RTX 5090 (ssh alias autodl5090) with identical model/weights/config. Never claim CPU success as GPU.
7. Export pose npy, rot6d npy, BVH, skeleton preview, logs per video under outputs/video0X/...
8. Blender character animation as complete as possible (.blend/.bvh/.mp4; glb if supported). If mesh render fails keep BVH+skeleton preview and mark incomplete.
9. Comparisons vs DancingBox baseline at `/mnt/d/Projects/SSH/ican/dancingbox/results_5090` (do not rerun DancingBox). Metrics tables + comparison videos.
10. REPORT_zh.md (11 sections, from real logs, Chinese), COMMANDS.md, manifest.json + SHA256, update experiments/README.md.
11. Sync reports/configs/commands/metrics/hashes/key logs/path lists to `/workspace/research-team/experiments/20261206-mav2-camera-3videos-r01/` if that path is mounted/reachable; else write SYNC_NOTE with what to copy. Large videos/weights: path+SHA256 only.
12. Fill ONLY「结果摘要」in `/workspace/research-team/tasks/20261206-mav2-camera-3videos-r01.md` if writable; leave「审核结论」untouched.

## HF / proxy
If download needed: `export http_proxy=https_proxy=HTTP_PROXY=HTTPS_PROXY=http://127.0.0.1:7890` and `HF_HOME=/home/felix/miniconda3/envs/mocapanything_v2/.mocap-hf`. Official HF only. No mirrors.

## Coding agent policy
You ARE Codex. Use full access already granted. Write COMMANDS.md with exact reproducible commands. Prefer absolute paths. Activate: `source /home/felix/miniconda3/etc/profile.d/conda.sh && conda activate mocapanything_v2` and `export PYTHONPATH=/mnt/d/Projects/SSH/ican/MoCapAnything_V2`.

## Acceptance honesty
Wild mode has no 3D GT — never treat zero error vs self-made reference as MoCap accuracy. Keep failure cases. NPY-only or BVH-only ≠ full character animation success. Do not invent numbers. Do not self-declare acceptance.

Start now: create TASK.md, finish env/input/rig audit, patch MAX_SEQ_LEN/clean logic in experiment copy, smoke, then three full videos serially, then Blender+compare+docs.
