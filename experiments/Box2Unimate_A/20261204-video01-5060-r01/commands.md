# r01 reproduction

Run from the experiment root in WSL.

```bash
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 HF_HOME=/home/felix/hf-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=/home/felix/miniconda3/envs/unimate/bin/python
bash scripts/run_all.sh
```

PowerShell entry is `./run_box2unimate_a.ps1` with optional `-Distribution`.
The one-click command records historical stage status, computes missing M7 deliverables, and verifies the preserved run. It returns nonzero for a failed or missing prerequisite or audit. The initial inventory was created with `bash scripts/run_all.sh --initialize-checksums`.

Historical producer commands are recorded below for lineage. Run only in a separately authorized fresh experiment with the same inputs and scripts, since they write M0–M6 results. The r01 replay uses the saved results.

```bash
"$py" -B scripts/m0_audit.py --exp "$PWD"
"$py" -B scripts/fix_m0_overlays.py
"$py" -B scripts/m1_geometry.py --exp "$PWD"
"$py" -B scripts/m2_ik.py --exp "$PWD"
"$py" -B scripts/m3_features.py --exp "$PWD"
bash scripts/run_smoke.sh
bash scripts/run_m4.sh
bash scripts/run_m5.sh
for variant in dense sparse; do
  for seed in 42 43; do
    sequence="${variant}_seed_${seed}"
    asset="Box2Unimate_A_${variant}_seed${seed}"
    bash scripts/run_m6.sh export "$sequence" "$asset"
    bash scripts/run_m6.sh verify "$sequence" "$asset.glb"
    if [[ $seed == 42 ]]; then
      bash scripts/run_m6.sh verify "$sequence" "$asset.fbx"
    fi
  done
done
bash scripts/run_m6.sh comparison
CUDA_VISIBLE_DEVICES='' "$py" -B scripts/m7_metrics.py
CUDA_VISIBLE_DEVICES='' "$py" -B scripts/verify_all.py
```

Use the original per-stage notes in reports/ and raw runner logs for failed attempts, environment probes and actual exits. Smoke/M4 use the existing GPU preflight in their runners. SHA256SUMS.txt covers stable inputs and results including large files and the checkpoint. Current run logs and mutable status JSONs remain outside the stable checksum ledger. Checkpoint history establishes metadata identity and M8 records a fresh content hash.
