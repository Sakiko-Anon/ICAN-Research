# Box2Unimate_A r01 Smoke Test

## GPU gate

The danger-full-access precheck ran from 22:59:37 to 22:59:42 Beijing time on 2026-12-04. Both commands exited 0. PyTorch returned CUDA available and identified the local NVIDIA GeForce RTX 5060 Laptop GPU. At the check, the display was active, 2,960 of 8,151 MiB were in use, utilization was 5%, and the process table printed “No running processes found.” The GPU gate allowed the Smoke Test. See [raw GPU log](../logs/nvidia_smi_pre_smoke.txt) and [precheck JSON](../logs/gpu_precheck.json).

## Window and constraints

The measured M3 sequence contained 370 feature frames. The config specified a 60-frame window, so the centered zero-based slice was **155–214 inclusive** (Python `[155:215]`). It ran at 30 FPS with batch size 1 and no temporal padding. The normalized M3 slice has shape `(60, 22, 12)` in frame/joint/channel order. The official model tensor and Boolean keep mask have shape `(1, 71, 12, 60)` in batch/joint/channel/frame order. The 22 real joints use the official `cond['joint_names']` order. The model input uses float32 and 49 zero-padded joint slots.

Every frame has ten kept elements for a total of 600. `Root_M` keeps torso height (channel 1) and 6D facing (channels 3–8), both from the M2 torso representation. Root X/Z position slots are structural zeros in the official encoding. The spine's local rotations are T-pose priors. `Wrist_L` keeps position channels 0–2 from the estimated Clean-arm-center proxy. The elbow, spine priors, unobserved joints, padded slots, and all velocity channels are free. Root X/Z travel is represented through velocity in this format and remains free. See the [per-frame constraint inventory](../intermediate/smoke/constraint_inventory.json).

## Official inference path

The independent entry uses official `create_skeleton_dataset` and `create_sample_condition` for rig and caption conditioning, `create_model` and the official checkpoint loader for UniML3D f60 v3 (`checkpoint_step_150000.pt`), and the official sampler factory and `generate_samples` for inference. The checkpoint config selects `create_transport`; `create_diffusion` is the factory branch for DDPM checkpoints. The external tensor comes directly from the normalized M3 slice. The official rest-pose reference supplies conditioning. The official `inbetween_sample_ode` receives the channel mask and uses fixed-step Euler with 50 steps. CFG is 3.0 and the seed is 42. Prompt: “An object raises its left arm and lowers it.”

The official stats key is `objaverse`. The condition offsets already contain the approximately 0.956 scale factor. M3 canonicalization used scale factor 1.0.

## M2 residuals carried forward

- The wrist is an estimated Clean-arm-center proxy. The elbow comes from two-bone IK. Neither is a measured MoCap joint.
- The scale estimate is 0.496558. The height-based estimate of about 2.21 was unused.
- 82 of 371 frames were slightly clamped to the summed upper-arm and forearm length. Maximum reach error was approximately 0.0514.
- Legs and the right arm stayed at T-pose in M2. Skinned preview is deferred to M6.
- Label 0 is desk, label 1 torso, and label 2 character-left arm in the back view. Bbox0 maps to label 1 and bbox1 maps to label 2.

## Result — PASS

One generation ran on `cuda:0` with checkpoint EMA weights and returned shape `(1, 71, 12, 60)`. The raw sampler output contained **0 NaN and 0 Inf**. The maximum absolute error across all 600 kept values was **0.0** in normalized space, below the preregistered threshold of `1e-5`. Saved-array verification reproduced the exact match and confirmed that unconstrained values on real joints changed.

Generation took **10.40 s** with CUDA synchronization. The Python runner measured **32.31 s** overall. The shell logged start at 23:01:16 and end at 23:01:53 Beijing time. PyTorch reported peak allocated VRAM of **433.24 MiB** (454,288,896 bytes) and peak reserved VRAM of **514 MiB** (538,968,064 bytes) for this process.

| File | SHA-256 |
|---|---|
| M3 normalized feature sequence | `83cbd5821b63809cc2964915372e6d4e4d63d981cf0f0701e2b1456804349840` |
| Normalized window slice | `aca75282cbd11acb0f0d81b4a059143304ae4e2f2c61c6b4b14e4520b1650c83` |
| Model input tensor | `bfefcff5f0e51a31de1c8e5e07a47a6d218a39d50c62c516fa7cdd74a286a6de` |
| Keep mask | `4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75` |
| Output tensor | `9ec427aedc9e556dd231270d00d431005eeaef1b29f99087a0a58b620ba34b5a` |

The precheck commands and Smoke runner all exited 0. The full 32 inference runs were **not started**. See the [status JSON](../logs/smoke_status.json), [runner log](../logs/smoke_runner.log), and [hash ledger](../intermediate/smoke/hashes.json).
