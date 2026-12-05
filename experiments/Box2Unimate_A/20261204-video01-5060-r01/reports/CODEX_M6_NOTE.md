# Codex M6 run notes

Commands ran from the r01 experiment root. The runner set Beijing time, disabled CUDA, limited numerical-library threads, disabled Python bytecode writes and used an experiment-local temporary directory. `logs/m6_runner.log` records process exits. Per-command output and per-file import measurements are under `intermediate/m6/`.

| Command | Exit | Result |
|---|---:|---|
| `command -v blender` | 0 | `/home/felix/bin/blender` |
| `command -v ffmpeg` | 1 | Bundled imageio-ffmpeg binary used |
| `bash scripts/run_m6.sh environment` | 0 | Blender CLI operator probe 0, CLI bundled-Python `import loguru` probe 1, UniMate conda bpy/Loguru/operator probe 0 |
| `/home/felix/miniconda3/envs/unimate/bin/python -B scripts/m6_animation.py export dense_seed_42 Box2Unimate_A_dense_seed42` | 0 | Dense 42 GLB and FBX (initial pilot) |
| `bash scripts/run_m6.sh export dense_seed_43 Box2Unimate_A_dense_seed43` | 0 | Dense 43 GLB |
| `bash scripts/run_m6.sh export sparse_seed_42 Box2Unimate_A_sparse_seed42` | 0 | Sparse 42 GLB and FBX |
| `bash scripts/run_m6.sh export sparse_seed_43 Box2Unimate_A_sparse_seed43` | 0 | Sparse 43 GLB |
| `bash scripts/run_m6.sh verify dense_seed_42 Box2Unimate_A_dense_seed42.glb` | 0 | GLB re-import |
| `bash scripts/run_m6.sh verify dense_seed_42 Box2Unimate_A_dense_seed42.fbx` | 0 | FBX re-import |
| `bash scripts/run_m6.sh verify dense_seed_43 Box2Unimate_A_dense_seed43.glb` | 0 | GLB re-import |
| `bash scripts/run_m6.sh verify sparse_seed_42 Box2Unimate_A_sparse_seed42.glb` | 0 | GLB re-import |
| `bash scripts/run_m6.sh verify sparse_seed_42 Box2Unimate_A_sparse_seed42.fbx` | 0 | FBX re-import |
| `bash scripts/run_m6.sh verify sparse_seed_43 Box2Unimate_A_sparse_seed43.glb` | 0 | GLB re-import |
| `bash scripts/run_m6.sh comparison` | 0 | Encoded and decoded all 371 frames. Ran twice to bring the BBox/IK panel into M3 canonical coordinates |
| Bundled FFmpeg `-hide_banner -loglevel error -ss 6 -i outputs/animated/Box2Unimate_A_comparison.mp4 -frames:v 1 -y intermediate/m6/comparison_frame_180.png` | 0 | Inspected the four-panel frame at 6 s |
| `python3 -B -` snapshot comparison | 0 | Matched protected inputs against the pre-M6 inventory |

The initial parallel batch interleaved some runner log entries. The runner now locks each append and all six re-imports were repeated to capture individual start times and exits. The Blender library printed memory-at-exit diagnostics and material-node warnings during export. The export processes returned 0 and the serialized assets were independently re-imported.

M7 and M8 were not started.
