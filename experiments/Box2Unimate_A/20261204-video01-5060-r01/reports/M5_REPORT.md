# M5 window stitching — PASS

All five CPU runs cover 370 feature frames and recover 371 poses at 30 fps, including the original M3 terminal pose at frame 370. All five MP4 previews were encoded and frame-count verified. The saved motion arrays are finite. M6 export, M7 metrics pack, and M8 final report were not started.

## Measured windows

Across all 32 M4 tensors, the actual root-height mask and the saved inputs matched the M3 frames at the following zero-based inclusive ranges. Each output was shaped (1, 71, 12, 60). The 22 real joints match the official condition's joint order. The Linear window frame and keyframe arrays matched the Sparse inputs.

| Window | Valid range | Valid frames | Excluded pads |
|---|---:|---:|---:|
| W1 | 0–59 | 60 | 0 |
| W2 | 45–104 | 60 | 0 |
| W3 | 90–149 | 60 | 0 |
| W4 | 135–194 | 60 | 0 |
| W5 | 180–239 | 60 | 0 |
| W6 | 225–284 | 60 | 0 |
| W7 | 270–329 | 60 | 0 |
| W8 | 315–369 | 55 | 5 |

W8's five pads repeat the last valid input frame and have no kept elements. The stitched coverage count is one or two at every real feature frame. All seven overlaps are 15 frames.

## Method and saved arrays

- Denormalize with the M3 Objaverse arrays. Use official RIC and rotation recovery with M3 T-pose offsets, checked against the official condition. Place each window on the M3 whole-sequence root XZ trajectory. This explicitly uses the source root translation instead of integrating the generated XZ velocities. Root facing stays in the M3 canonical frame throughout.
- Use complementary linear position weights over all 15 overlap samples, from outgoing-only to incoming-only. Decode parent-local rotations and use shortest-arc quaternion SLERP with those weights. For Linear, derive arm swings from the saved elbow and wrist positions using the M3 T-pose offsets before SLERP.
- Ease into the original M3 terminal pose over the last 15 transitions, beyond the seventh overlap. For UniMate Sparse wrist positions, fit the blended samples with a second-difference penalty of 16 and equality constraints at every kept key and the terminal pose. The penalty reduces wrist impulses near hard pins while retaining generated samples in the objective. Reapply kept root height, root facing, and wrist proxy channels, then use the official feature function to recompute destination-facing per-frame velocity. The NPZ also stores canonical per-frame position differences for both tracks.
- The NPZ stores the weighted, pinned RIC positions as `weighted_global_positions` and the official fixed-length rotation recovery as `global_positions`. The preview shows both. The two position tracks diverge where the model's positional predictions and rotations disagree. FK wrist residuals and weighted position bone deviations below quantify that difference. FK uses official Animation recovery and T-pose offsets.

## Measured seams and constraints

Each CSV contains seven rows, measured from the window files and checked against the reloaded stitched NPZ. Input disagreement compares the two windows at the same overlap frame. Junction steps compare consecutive frames across overlap entry and exit. Inside steps compare consecutive frames within overlaps. Position distances are in canonical rig units, and rotation distances are joint-local geodesic angles in degrees. All maxima are over joints and the indicated frames.

| Sequence | Input disagreement pos / deg | Junction weighted pos / FK pos / deg | Inside weighted pos / FK pos / deg | Terminal FK pos / deg |
|---|---:|---:|---:|---:|---:|
| dense_seed_42 | 0.0413 / 9.7067 | 0.039512 / 0.0031085 / 0.52388 | 0.048671 / 0.0031305 / 0.71198 | 0.013965 / 3.9823 |
| dense_seed_43 | 0.23144 / 135.72 | 0.039512 / 0.017686 / 3.8516 | 0.048671 / 0.02989 / 10.927 | 0.018785 / 3.6272 |
| sparse_seed_42 | 0.21334 / 7.8195 | 0.043453 / 0.0026428 / 0.49202 | 0.04987 / 0.0028745 / 0.92181 | 0.014247 / 3.9814 |
| sparse_seed_43 | 0.48022 / 131.65 | 0.054714 / 0.016147 / 5.3709 | 0.07502 / 0.031469 / 10.891 | 0.018664 / 3.6306 |
| linear_baseline | 0.051789 / 36.674 | 0.050695 / 0.043175 / 12.641 | 0.055275 / 0.055275 / 29.789 | 0.013986 / 3.5523 |

The largest remaining rotation excursion is 29.79° inside a Linear overlap. Linear also has the largest junction rotation step, 12.64°. The largest weighted-position junction step is 0.05471 in Sparse seed 43, which also has the largest inside-overlap weighted-position step, 0.07502. These are measured frame-to-frame steps and remain visible in the outputs. The M3 terminal FK pose is recovered within 1.19e-08 canonical units.

| Sequence | Kept elements | Normalized keep max error vs x1_known | Weighted wrist max | FK wrist max | Weighted bone max deviation | FK bone max deviation |
|---|---:|---:|---:|---:|---:|---:|
| dense_seed_42 | 3700 | 0 | 8.94e-12 | 0.27845 | 0.13266 | 2.22e-16 |
| dense_seed_43 | 3700 | 0 | 8.94e-12 | 0.55195 | 0.19072 | 1.94e-16 |
| sparse_seed_42 | 2773 | 0 | 8.94e-12 | 0.27918 | 0.13796 | 2.22e-16 |
| sparse_seed_43 | 2773 | 0 | 8.94e-12 | 0.5724 | 0.24614 | 1.94e-16 |
| linear_baseline | 2773 | 0 | 8.94e-12 | 0.083491 | 0.064008 | 1.39e-16 |

Constraint validation applies to the kept normalized channels and the recovered weighted wrist position. The fixed-bone FK proxy does have real wrist errors, up to 0.57240 canonical units. Weighted positions have real bone-length deviations up to 0.24615. Those deviations are retained and reported.

## Upstream residuals

- M2 wrist is an estimated Clean-arm-center proxy, elbow is two-bone IK, and scale s=0.496558 is an estimate. M2 slightly clamped 82 of 371 poses with maximum reach error about 0.0514. M2 legs and right arm stay at T-pose.
- M4 Linear has 37 clamped window slots including overlap and a maximum wrist adjustment at Sparse anchors of 2.06e-05. Those are estimates and solver residuals. The M5 Linear weighted track reapplies the same Sparse proxy pins, while its SLERPed FK track has its own measured residual above.
- These proxy constraints and Linear outputs supply no new MoCap observations.
