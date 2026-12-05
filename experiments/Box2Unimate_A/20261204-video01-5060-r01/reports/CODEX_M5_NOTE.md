# Codex M5 execution note

Ran `bash scripts/run_m5.sh` from the experiment root. The runner invoked `/home/felix/miniconda3/envs/unimate/bin/python -B scripts/m5_stitch.py` with Asia/Shanghai time, offline Hugging Face and Transformers, Python bytecode disabled, and CUDA devices hidden. All processing used CPU. ImageIO used the installed FFmpeg binary and verified each preview's encoded frame count.

| Beijing RUN_END | Process exit |
|---|---:|
| 2026-12-04T23:22:31+08:00 | 1 |
| 2026-12-04T23:22:51+08:00 | 0 |
| 2026-12-04T23:23:21+08:00 | 0 |
| 2026-12-04T23:23:53+08:00 | 0 |
| 2026-12-04T23:24:13+08:00 | 0 |

The first attempt failed because the official condition fields are nested under the rig key. The following executions refined the wrist and terminal transitions and measured the Linear arm rotation recovery. The last execution wrote the delivered results. Shell and Python syntax checks and an independent SHA-256 comparison of the 32 M4 outputs, inputs, and masks against their run ledgers exited 0.

## Files written

- `scripts/m5_stitch.py` and `scripts/run_m5.sh`
- `intermediate/m5/validation.json` and the five sequence directories. Each directory contains `stitched_motion.npz`, `stitched_preview.mp4`, and `window_seam_metrics.csv`.
- `logs/m5_runner.log` and `logs/m5_status.json`
- `reports/M5_REPORT.md` and `reports/CODEX_M5_NOTE.md`

M6 and later stages were not started.
