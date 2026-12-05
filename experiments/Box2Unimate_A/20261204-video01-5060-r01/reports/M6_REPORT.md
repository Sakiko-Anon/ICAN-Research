# Box2Unimate_A r01 M6 — PASS

M6 exported four animated GLBs and two animated FBXs and re-imported every file. The four-panel comparison decoded all 371 frames. The run used CPU-only Blender operations and software H.264 encoding. M7 and M8 were not started.

## Environment and export path

The standalone Blender executable at `/home/felix/bin/blender` reported 4.0.2 and exposed the GLB/FBX import and export operators. Its bundled Python lacked Loguru. The existing UniMate conda environment provided Loguru, bpy 4.0.0 and all four Blender operators. Export and re-import ran in that environment. Imageio-ffmpeg supplied the installed FFmpeg 7.0.2 binary and libx264 encoder.

The canonical 22-joint Tohsaka Rin GLB and its condition file came from the existing UniMate assets. The adapter used 370 M5 feature rows and the same M3 terminal feature construction as M5, then applied the official `build_anim_from_npy` FK recovery and restored M5's world-root shift. Official `positions_global` reproduced M5's `global_positions` with maximum coordinate difference 0 in all four clips. Official `drive_and_export` bound the recovered `local_rotations` and fixed `tpos_offsets` to the canonical rig and exported through Blender's built-in operators. Blender's FBX path also wrote texture sidecars. GLB export logged texture-node warnings, and material appearance was outside the re-import checks.

## Re-import from disk

All six files had one armature with 22 joints, the exact M5 parent hierarchy, a bound animation action, five deforming meshes, and finite FCurve keys, bone matrices and evaluated vertex positions. All 371 integer frames advanced the action and moved skin vertices. The GLB action was `Reconstructed_Action_Armature` and the FBX action was `Armature|Armature|Reconstructed_Action`. Every clip played at 30 FPS. GLB stores time in seconds, with serialized bounds of 0 to 12.333333 seconds. Re-import at 30 FPS maps them to frames 0–370. FBX set the re-import scene to 30 FPS and mapped the corresponding action to frames 1–371.

| File suffix under `outputs/animated/Box2Unimate_A_` | FCurves | Frames | Skinned vertices | Max displacement from first frame | Max consecutive vertex step | Max animated bounds diagonal | Max edge length increase |
|---|---:|---|---:|---:|---:|---:|---:|
| dense_seed42.glb | 154 | 0–370 | 33807 | 0.78251 | 0.10087 | 1.83731 | 0.01612 |
| dense_seed43.glb | 154 | 0–370 | 33807 | 0.63652 | 0.12246 | 1.88988 | 0.01992 |
| sparse_seed42.glb | 154 | 0–370 | 33807 | 0.77346 | 0.10059 | 1.83731 | 0.01612 |
| sparse_seed43.glb | 154 | 0–370 | 33807 | 0.62214 | 0.12118 | 1.88213 | 0.02036 |
| dense_seed42.fbx | 229 | 1–371 | 33689 | 0.78251 | 0.10079 | 1.83731 | 0.01612 |
| sparse_seed42.fbx | 229 | 1–371 | 33689 | 0.77346 | 0.10048 | 1.83731 | 0.01612 |

No gross mesh explosion was detected in the all-frame geometry checks. Rest bounds diagonals were approximately 1.91962. The check flags an animated diagonal above twice the rest diagonal or any edge growing by more than one quarter of the rest diagonal. These are gross-deformation checks in canonical units. Full parent maps, NaN checks and measurements are in `intermediate/m6/Box2Unimate_A_*.json`.

## Comparison video

`outputs/animated/Box2Unimate_A_comparison.mp4` is H.264, 1280×960, 30 FPS, with 371 decoded frames. The four panels show the original puppet footage in display orientation, Clean BBoxes with the M2 IK skeleton and wrist proxy, M5 Linear baseline fixed-bone FK, and M5 UniMate dense seed 42 fixed-bone FK. The three skeleton views share a projection in M3 canonical space. Each panel uses frame index i at i/30 seconds. The UniMate panel displays the skeleton corresponding to the exported motion. The visual spot check is `intermediate/m6/comparison_frame_180.png`.

## Carried residuals

- M5 `weighted_global_positions` held the wrist proxy within 8.94e-12 but had bone-length deviations up to 0.24615. M6 used fixed-bone FK because geometric consistency is required for this rig's skinning. FK bone-length error was near 1e-16 and wrist-proxy error reached 0.57240 on sparse seed 43.
- Linear overlap rotation steps reached 29.79°, junction rotation steps reached 12.64°, and weighted-position junction steps reached 0.05471. Linear's 37 clamped window slots include overlap and are estimates rather than additional MoCap samples.
- M2 used the Clean arm-center wrist proxy and two-bone elbow IK. Scale s=0.496558 is estimated. M2 slightly clamped 82 of 371 wrist targets, with maximum reach error about 0.0514. Its legs and right arm were T-pose priors.

The pre-M6 inventory check matched all 335 listed protected files by SHA-256.
