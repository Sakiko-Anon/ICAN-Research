# Smoke Test — BLOCKED

Beijing time 2026-12-04T22:49:55.

`nvidia-smi` exited 255 with `Failed to initialize NVML: GPU access blocked by the operating system` and the same operating-system denial during shutdown. PyTorch reported `torch.cuda.is_available() == False` and exited 1 while querying device 0. The traceback ended with:

```text
RuntimeError: Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU and installed a driver from http://www.nvidia.com/Download/index.aspx
```

GPU name and occupancy are unknown. The intended device was the local RTX 5060 Laptop. See [raw GPU precheck](../logs/nvidia_smi_pre_smoke.txt) for the timestamped commands and exit codes.

The gate stopped work before checkpoint load or inference. No window was selected. No mask or per-frame inventory was produced, and no official inference APIs were called. Tensor shapes, NaN/Inf, normalized kept-channel error, inference wall time, peak VRAM, and feature and mask hashes were unmeasured. The planned seed was 42 and the planned normalized kept-channel threshold was strictly below 1e-5. The 32 inference runs were never started.

## Carried-forward M2 residuals

- Wrist position is estimated from the Clean-arm-center proxy. There is no MoCap joint observation for the wrist.
- Elbow position comes from two-bone IK. There is no MoCap joint observation for the elbow.
- The applied scale estimate was s=0.496558. The height-based estimate of about 2.21 was unused.
- 82 of 371 frames were slightly clamped to Lu+Lf. Maximum reach error was about 0.0514.
- The legs and right arm stayed in T-pose. A skinned preview is deferred to M6.
