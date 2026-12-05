# Codex Smoke Test implementation note

The danger-full-access GPU precheck allowed one local RTX 5060 Laptop GPU Smoke generation. The Smoke Test passed, and the full 32 inference runs were not started.

| Command | Exit |
|---|---:|
| `nvidia-smi` | 0 |
| `/home/felix/miniconda3/envs/unimate/bin/python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"` | 0 |
| `bash scripts/run_smoke.sh` | 0 |
| `/home/felix/miniconda3/envs/unimate/bin/python -u scripts/external_inference.py` (by wrapper) | 0 |

The precheck and wrapper used Beijing timestamps, the `unimate` Python, disabled bytecode output, and offline HF/Transformers settings with `HF_HOME=/home/felix/hf-cache`. The wrapper directed temporary and XDG cache files into `intermediate/smoke/`. The official Flan-T5 loader used local weights. The independent runner used the centered M3 window, built a channel-level mask, invoked the official flow sampler once, and checked the raw GPU output against the saved input.

## Files written

- `scripts/external_inference.py`, `scripts/run_smoke.sh`
- `logs/nvidia_smi_pre_smoke.txt`, `logs/gpu_precheck.json`, `logs/smoke_runner.log`, `logs/smoke_status.json`
- `reports/SMOKE_REPORT.md`, `reports/CODEX_SMOKE_NOTE.md`
- `intermediate/smoke/x1_known_slice.npy`, `intermediate/smoke/x1_known.npy`, `intermediate/smoke/keep_mask.npy`, `intermediate/smoke/output_features.npy`, `intermediate/smoke/constraint_inventory.json`, `intermediate/smoke/hashes.json`
- Runtime cache at `intermediate/smoke/cache/matplotlib/fontlist-v390.json`

The prior sandbox-blocked attempt remains archived at `logs/codex_smoke/pre_fullaccess_blocked_20261204-224912/`.
