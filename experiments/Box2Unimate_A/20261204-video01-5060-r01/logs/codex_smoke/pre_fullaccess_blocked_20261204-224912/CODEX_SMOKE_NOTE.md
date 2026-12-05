# Codex Smoke Note

Beijing time 2026-12-04T22:49:55. GPU precheck gate **BLOCKED**. Smoke implementation and execution were conditional on passing the gate. No inference entry, model load, or Smoke artifacts were produced.

```bash
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/home/felix/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi
/home/felix/miniconda3/envs/unimate/bin/python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Process exits were 255 for `nvidia-smi` and 1 for the CUDA probe. The inference runner was skipped and has no process exit code. No full inference runs were started.

## Files written

- `logs/nvidia_smi_pre_smoke.txt`
- `logs/gpu_precheck.json`
- `logs/smoke_status.json`
- `logs/smoke_runner.log` (skip record)
- `reports/SMOKE_REPORT.md`
- `reports/CODEX_SMOKE_NOTE.md`
