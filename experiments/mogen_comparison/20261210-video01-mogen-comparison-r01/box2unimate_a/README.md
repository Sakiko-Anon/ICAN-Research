# Box2UniMate_A / X-Bot 52
Prompt: a person raises their left arm and then lowers it. This exact lower-case input is shared with A. T5 Flan-base is local, without network. No motion capture is rerun. The route uses only the frozen reviewed Clean-linked motion and validity; raw wrist proxy is an estimate before IK reach-clipping, never independent ground truth. Root = mixamorig:Hips; Wrist_L = mixamorig:LeftHand. Unobserved left-forearm/elbow is IK or model inferred. Positive-weight skeleton has 52 joints, not the official DancingBox output's 22.

The original static FBX official preprocess kept all 65 bones; the isolated copy XBot52.fbx removes exactly the 13 unweighted leaves, changes no source and keeps skin. The official rig preprocessor then exports its canonical mesh and real graph condition. Bone lengths match the frozen 52 joints after name reindex into official BFS order and a common scale of about 0.83934167. Motion features use the same frozen reviewed normalized statistics profile as native Mixamo preprocessing; positions and velocities are re-expressed in the canonical rig scale before renormalization. No checkpoint edits.

Smoke: 60 feature frames, seed 42, actual create_model / EMA state / create_sample_condition / sampler factory / generate_samples, official fixed Euler default 50 steps, CFG 3, batch 1. Formal planned starts [0,45,90,135,180,225,270,315]; last window has 55 real features plus 5 packed tail pads. Dense conditions every eligible wrist source sample; sparse uses union of valid global stride-8 and first/last valid of each window. Mask indices and exact anchor list are saved by window. Fixed IK and sparse-linear fixed IK both reuse reviewed conditions; the latter interpolates the same sparse proxy anchors before IK. Keeping the first full window and appending each later window after its first 15 predictions yields 370 features; one terminal feature-state hold with official root-velocity integration emits 371 poses at 30 FPS. No hidden temporal smoothing. See quality_metrics.json for raw seam diagnostics.

Files:
- official_rig/: original 65-joint prep evidence, not used for inference.
- rig52/cond.npy and XBot52.glb: official 52-joint preprocessed skeleton and bound mesh.
- {smoke_42,dense_42,dense_43,sparse_42,sparse_43,fixed_ik,linear_fixed_ik}/motion.npz: generation/IK pose arrays.
- Each available readback_glb.npz / readback_fbx.npz: actual Blender world joint heads in Z-up and same-frame unclipped wrist proxy, names, parents, validity and scale. local_rotations are producer quaternions, not readback bone orientations.
- Each export_verification.json measures Euclidean error for each frame/joint against pre-export Blender world heads. FBX readback uses anim_offset=0; the default +1-frame shift was caught and initial failure retained.

Commands (execute from ICAN workspace):
    $d = 'experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/box2unimate_a'
    wsl -d Ubuntu-22.04 -- env PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/felix/miniconda3/envs/unimate/bin/python -Bu "$d/sample_52.py" smoke 42
    # Repeat sample command with dense 42, dense 43, sparse 42, sparse 43 after smoke export gate passed.
    wsl -d Ubuntu-22.04 -- /home/felix/miniconda3/envs/s1bbox/bin/python -B "$d/baselines.py"
    & 'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe' -b --factory-startup --python-exit-code 2 --python "$d/export.py" -- smoke_42 fixed_ik linear_fixed_ik dense_42 dense_43 sparse_42 sparse_43
    wsl -d Ubuntu-22.04 -- /home/felix/miniconda3/envs/s1bbox/bin/python -B "$d/quality.py"

Native-scale delivery: official model-space scale is reversed at export via a global similarity fitted from corresponding rest heads. The floor origin and comparison proxy receive the same transform. Expected restored forearm length is 0.283288 Blender units. The frozen IK baseline starts with the left arm near horizontal although the source arm starts lowered; its fixed rest-derived anchor is a protocol limitation. These runs do not estimate or backfill a real first-frame wrist pose, nor normalize away the discrepancy.

