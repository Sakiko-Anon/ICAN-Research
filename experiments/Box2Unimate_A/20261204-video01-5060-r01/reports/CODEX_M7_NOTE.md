# M7 execution note

Ran the UniMate conda Python with scripts/m7_metrics.py from the experiment root, CPU only, with Beijing time and offline settings. All three executions exited 0. The second added the independently decoded M5 target comparison while retaining the all-pose pre-clamp proxy comparison. The third added per-joint seam rotations and separated the terminal pose from unkept feature positions. See logs/m7_runner.log and logs/m7_status.json.
