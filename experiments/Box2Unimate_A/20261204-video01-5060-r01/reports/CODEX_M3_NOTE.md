# M3 implementation note

M3 **PASS**. UniMate's unmodified `_validate_motion` returned `(True, "")`
at `1e-4` over 370 feature frames and all 22 joints. The maximum absolute
coordinate errors were `ric_max=2.7755575615628914e-17` and
`fk_max=2.1468009786529407e-08`. FK through the recovered Animation matched
the official position FK exactly. This result covers the M3 gate only.

`scripts/m3_features.py` now derives FK offsets from the official
`tpos_first_frame`, as the training loader does. The derived offsets match
the condition's `tpos_offsets` exactly. The raw BVH offsets still construct
the canonical input poses. Passing those raw offsets to FK with the same
features reproduced the original failure (maximum coordinate error
1.195001197711627). The script also checks the M2 topology and T-pose
reference against the condition, records both offset sets and reads the M2
residuals from disk.

The wrist remains an estimated Clean-arm-center proxy. The elbow remains
a two-bone IK estimate. The scale estimate is 0.496558285189238 and the
unused height-based estimate is 2.214014530470262. The M2 input retains
all 371 poses, including 82 reach-clamped poses (maximum reach error
approximately 0.0514). Skinned preview remains M6 work.

## Commands and exit codes

Run from the experiment root with Beijing time (Asia/Shanghai, UTC+8).

```bash
export TZ=Asia/Shanghai HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/felix/hf-cache PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/logs/codex_m3/runtime"
mkdir -p "$MPLCONFIGDIR"
/home/felix/miniconda3/envs/unimate/bin/python -B scripts/m3_features.py --exp "$PWD"
```

- Original scheduler run, 2026-12-04 22:38:43–22:38:54, exit **1**. Original evidence in `logs/m3_features_runner.log`.
- Corrected run, 2026-12-04 22:43:18–22:43:28, exit **0**.
- Reload verification, 2026-12-04 22:43:48–22:43:53, exit **0**. Used the same Python with `-B -` and an inline verifier. Reloaded both feature arrays, canonical poses, FK offsets, normalization arrays and status. Re-ran the official gate on the saved features and on the inverse-normalized features, checked both FK APIs, and matched the raw maxima against the status file.
- Both Codex run records and their process exit codes are in `logs/m3_features_codex_runner.log`.

## Files updated

- `scripts/m3_features.py`
- `reports/M3_REPORT.md` and `reports/CODEX_M3_NOTE.md`
- `intermediate/m3/motion_features.npy`, `motion_features_normalized.npy`, `feature_statistics.json`, `canonical_motion.npz` and `normalization_arrays.npz`
- `logs/m3_features.log`, `logs/m3_features_codex_runner.log` and `logs/m3_status.json`
- `visualizations/m3_roundtrip_error.png`, `m3_roundtrip_per_joint.png` and `m3_roundtrip_trajectories.png`

GPU inference, nvidia-smi, the Smoke Test and the 32 runs were never started.
The experiment's earlier milestones and official source trees were accessed read-only.
