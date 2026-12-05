# Reproduce the Sheep root-height ablation (WSL Ubuntu-22.04)
From WSL, execute this single command (the absolute D: project paths are required by the pre-existing UniMate environment):
```bash
R=/mnt/d/Projects/SSH/ican/experiments/unimate/20261204-sheep-root-height-5060-r01; (bash "$R/scripts/run_all.sh" > "$R/logs/driver.log" 2>&1) && bash "$R/scripts/verify_all.sh"
```
The entry point resumes completed samples and existing GLB files; it regenerates derived metrics/previews inside this run. It reads baseline E42/E43 and the existing loader counterfactual from the velocity ablation without rerunning those samples. The inherited provenance JSON identifies the actual SheepChain, five observed feature inputs and evaluation-only reference. H runs reuse the E configs and checkpoint. Details: `PREREGISTERED_CRITERIA.md`, `logs`, the three `security_audit.json` files, and `exports/jobs.json`.
