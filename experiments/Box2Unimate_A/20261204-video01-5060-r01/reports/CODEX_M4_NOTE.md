# Codex M4 execution note

## Commands and records

| Command or check | Exit | Record |
|---|---:|---|
| nvidia-smi | 0 | [Beijing precheck](../logs/nvidia_smi_pre_m4.txt) |
| nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | 0 | [GPU precheck JSON](../logs/gpu_precheck_m4.json) |
| /home/felix/miniconda3/envs/unimate/bin/python -B with torch.cuda.is_available(), get_device_name() and mem_get_info() | 0 | [GPU precheck JSON](../logs/gpu_precheck_m4.json) |
| bash -n scripts/run_m4.sh and Python ast.parse for the M4 modules | 0 | Shell and Python syntax checks |
| Python snapshot comparison with SHA-256 and stat -c | 0 | [Preservation check](../logs/m4_preservation_check.log) |

## Implementation and files

- [run_m4.sh](../scripts/run_m4.sh) sets the Beijing timezone, disables Python bytecode and the CUDA disk cache, places scratch and general cache paths under intermediate/m4, and launches the unimate Python process. Hugging Face and Transformers use offline mode with HF_HOME=/home/felix/hf-cache.
- [m4_inference.py](../scripts/m4_inference.py) reads the official UniMate config, checkpoint, stats and rig data. It loads the model once and uses official conditioning and the official sampler for every window in Dense/42, Dense/43, Sparse/42, Sparse/43 order.
- [m4_linear.py](../scripts/m4_linear.py) reuses M2 two-bone IK and saves each Linear window under intermediate/m4/linear_baseline. The environment already supplies the legacy Animation and Quaternions imports that M2 needs. A redundant fallback import path was removed from the source while the already-loaded runner continued.
- [m4_report.py](../scripts/m4_report.py) independently verifies the saved window slices, masks, hashes, output tensors, baseline interpolation and arm lengths, and master log markers. It updates [m4_status.json](../logs/m4_status.json) and writes [M4_REPORT.md](M4_REPORT.md).
- The runner wrote intermediate/m4/inputs/{dense,sparse}/window_01–08 and intermediate/m4/{dense,sparse}/seed_{42,43}/window_01–08. Each run directory has the normalized model input, Boolean mask, inventory, SHA-256 ledger, raw output and run JSON. Linear files have their own position arrays and inventories.
- The new M4 logs are nvidia_smi_pre_m4.txt, gpu_precheck_m4.json, m4_status.json, m4_runner.log, m4_preservation_check.log and m4_verification.log. The new reports are M4_REPORT.md and this note.
- The snapshot comparison matched 165 existing experiment file hashes, five external hashes and six external metadata records. It covered the M0–M3 files, Smoke files and named archives listed in the snapshot. The checkpoint was checked by size, mtime and inode.

## Final process exits

| Command | Exit | Record |
|---|---:|---|
| bash scripts/run_m4.sh → /home/felix/miniconda3/envs/unimate/bin/python -u scripts/m4_inference.py | 0 | [Master runner log](../logs/m4_runner.log) |
| TZ=Asia/Shanghai /home/felix/miniconda3/envs/unimate/bin/python -B scripts/m4_report.py | 0 | [Verification log](../logs/m4_verification.log) |

The one serial runner process started at 2026-12-04T23:09:23+08:00 and ended at 2026-12-04T23:15:42+08:00 Beijing time.
The per-window RUN_START and RUN_END records carry their individual outcomes.
M4 is PASS. The runner completed 32/32 official generations with 0 failures.
M5–M8 were not started.
