# Box2Unimate_A r01 M4 formal inference

**M4 PASS.** 32/32 official generations completed and passed runner checks. 0 failed. All 32 completed = **True**. Linear baseline **PASS**. M5–M8 were not started.

## GPU and execution

The Beijing precheck at 2026-12-04T23:07:17.180532+08:00 under danger-full-access reported PyTorch 2.8.0+cu128, CUDA available = True, and devices ['NVIDIA GeForce RTX 5060 Laptop GPU']. The compute query exited 0 with output (empty). The raw precheck recorded 2,943/8,151 MiB in use, 6% utilization, and no running processes. The runner repeated the compute-process query before setup. [GPU precheck](../logs/gpu_precheck_m4.json) · [nvidia-smi](../logs/nvidia_smi_pre_m4.txt)

The official path used create_model, the official EMA checkpoint loader, create_sample_condition, the sampler factory (create_transport and Sampler), and generate_samples with inbetween_sample_ode. Batch was 1, stats key objaverse, window 60, CFG 3.0, and FPS 30. The in-betweening path used 50 fixed-step Euler steps. Each serial window reset its assigned seed to 42 or 43 before sampling. Prompt was “An object raises its left arm and lowers it.”

Runner elapsed 354.25 s including setup and baseline. The master log records Python process exit 0. Saved-file verification **PASS**. [Runner log](../logs/m4_runner.log) · [Status](../logs/m4_status.json)

## Measured windows and constraints

Indices are zero-based and inclusive. Saved inputs use (1, 71, 12, 60) in batch, joint, channel, time order and cond['joint_names'] for the 22 real joints. Each window slices the whole-sequence M3 canonical features with stride 45 and overlap 15. Root facing and translation use the whole-sequence coordinate frame. Input padding repeats the last valid frame and has zero kept channels and no observation index. The raw official output retains all 60 slots. The final five slots of window 8 are generated padding.

Both modes keep Root_M height (1) and 6D facing (3–8) on valid frames. Dense keeps Wrist_L position (0–2) on every valid frame. Sparse keeps it at global multiples of eight and at each window’s first and last valid frame. Extra boundary anchors are local to the window, including in overlaps. The wrist is an estimated Clean-arm-center proxy. Elbow, spine, legs, right arm, velocities, and padded slots are free. Condition offsets already contain the rig scale factor from upstream.

| Window | Start | End | Valid | Pad | Dense wrist frames | Sparse wrist frames | Dense kept scalars | Sparse kept scalars |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 59 | 60 | 0 | 60 | 9 | 600 | 447 |
| 2 | 45 | 104 | 60 | 0 | 60 | 9 | 600 | 447 |
| 3 | 90 | 149 | 60 | 0 | 60 | 9 | 600 | 447 |
| 4 | 135 | 194 | 60 | 0 | 60 | 10 | 600 | 450 |
| 5 | 180 | 239 | 60 | 0 | 60 | 9 | 600 | 447 |
| 6 | 225 | 284 | 60 | 0 | 60 | 9 | 600 | 447 |
| 7 | 270 | 329 | 60 | 0 | 60 | 10 | 600 | 450 |
| 8 | 315 | 369 | 55 | 5 | 55 | 9 | 550 | 412 |

## Linear baseline

Each window linearly interpolates the same Sparse wrist keyframes in canonical global coordinates. It uses the M3 shoulder trajectory and M2 two-bone IK with the same reach limits and previous-elbow pole rule. Pole history starts at each window boundary. Each file contains valid frames only, including both the interpolated wrist target and the IK-adjusted pose. Other joints carry the M3 positions.

Arm lengths were 0.217779256 and 0.182582507. Maximum bone-length error was 2.5e-16. The maximum IK wrist adjustment at Sparse anchors was 2.06e-05 in canonical units. The maximum adjustment over all valid window slots was 0.000272. The IK reach margin caused 37 clamped window slots including overlap. [Baseline summary](../intermediate/m4/linear_baseline/summary.json)

## Official generations

Generation time is CUDA-synchronized sampler time. Window time includes artifact I/O. VRAM is the PyTorch per-window peak. Hashes identify the saved normalized model input, Boolean mask and original official output.

| Mode | Seed | Window | Result | Generation s | Window s | VRAM MiB allocated / reserved | NaN / Inf | Kept abs max | Input SHA-256 | Mask SHA-256 | Output SHA-256 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| dense | 42 | 1 | PASS | 10.45 | 10.66 | 426.10 / 514.00 | 0 / 0 | 0 | b0a14fc90015673055d57266a82ab779efcfbe7e1432bed5f94860338e98fcf1 | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 1ca96539757bbde1f7c1ac70125d05298fc8816a3b35e5103d0f0775333498c5 |
| dense | 42 | 2 | PASS | 10.29 | 10.35 | 426.10 / 514.00 | 0 / 0 | 0 | 596ad35a393551ce6a26beac3990c7087bb12f5af54e83b5144fe67bf57f1b7b | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 0d5312154de2a1fce049d3a1084305509240c3c8cbb0c13b79622e2381f6db6e |
| dense | 42 | 3 | PASS | 10.23 | 10.32 | 426.10 / 514.00 | 0 / 0 | 0 | 844cac09203d63c6b13e6277a9c0b76b9768f410edaafd1a7d10f8698ee21e5e | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 7813babb2a51cd1bc50e8764eb044db06ecc2fc5dd97bacdd11055f26436df58 |
| dense | 42 | 4 | PASS | 10.26 | 10.39 | 426.10 / 514.00 | 0 / 0 | 0 | 76dbc3a001a78a2917697e249dfc20d167d18d6aa9955efc4736b344bbd6048c | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | c809dedb360b43c477fcfa48cbb715d12fc657a8f39e459bd6b0be2a9f6658f9 |
| dense | 42 | 5 | PASS | 10.34 | 10.43 | 426.10 / 514.00 | 0 / 0 | 0 | 98fe09f0b67168424ee04d89547378a9578542550da1b4d72298a7caad53e2f8 | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | fa00cb4eaf1aad2f2e12f70b42fe7ac51758863fac51841f7ae5f00e9fe8806a |
| dense | 42 | 6 | PASS | 10.36 | 10.41 | 426.10 / 514.00 | 0 / 0 | 0 | ac8f7392bdc76ef32e636e3379d30889b1eef3861e9036c9213e0bc57c239b7e | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | e0a331a07884cb9b5892739fe52dc4d87592a07e52d7f446289aa5bb223a04d8 |
| dense | 42 | 7 | PASS | 10.34 | 10.39 | 426.10 / 514.00 | 0 / 0 | 0 | 2cbcdb4c7720405e101634f7547178bd7f63a38d8cde4d060c5486442900b587 | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 8ef93806050ac8fab6cf0347ae89cca42cbf7b91f75c22bd2e976039e79ed73c |
| dense | 42 | 8 | PASS | 10.40 | 10.45 | 426.10 / 514.00 | 0 / 0 | 0 | 44a3f1cd1cb27ec479b9c216fe145ca7e98cad518049f0d23147d24b1c0b96f2 | 8566f97f77a6e8347fd132407592ff63f3370f21ce1938b4efd9c4f85baef016 | c732bdffb89eb12d2a773246635dc7804b4b82f8a21d548e181f4b25bd941724 |
| dense | 43 | 1 | PASS | 10.17 | 10.25 | 426.10 / 514.00 | 0 / 0 | 0 | b0a14fc90015673055d57266a82ab779efcfbe7e1432bed5f94860338e98fcf1 | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | ccccb3661371bd816787ed92170e0ef4e5b0cb411dc688ba96e27d06d51ba303 |
| dense | 43 | 2 | PASS | 10.09 | 10.16 | 426.10 / 514.00 | 0 / 0 | 0 | 596ad35a393551ce6a26beac3990c7087bb12f5af54e83b5144fe67bf57f1b7b | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 8e907404b9f261898178d1aca73f65b93940da2e630235c9413c0deea10fa7a2 |
| dense | 43 | 3 | PASS | 9.67 | 9.72 | 426.10 / 514.00 | 0 / 0 | 0 | 844cac09203d63c6b13e6277a9c0b76b9768f410edaafd1a7d10f8698ee21e5e | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 1d3f200729cccd1d5250d92d661d740368ab4f9b1908d533b31828c7636792ec |
| dense | 43 | 4 | PASS | 9.85 | 9.91 | 426.10 / 514.00 | 0 / 0 | 0 | 76dbc3a001a78a2917697e249dfc20d167d18d6aa9955efc4736b344bbd6048c | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 93583f9f7d7449a39fc52a6c0e9607cdc5c18c59eab8170b546b0586307ba40a |
| dense | 43 | 5 | PASS | 10.13 | 10.29 | 426.10 / 514.00 | 0 / 0 | 0 | 98fe09f0b67168424ee04d89547378a9578542550da1b4d72298a7caad53e2f8 | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 8573617636a7b689fa67d8f9883d4c6a35a22feeae5e228be3679acd92d26e48 |
| dense | 43 | 6 | PASS | 10.15 | 10.23 | 426.10 / 514.00 | 0 / 0 | 0 | ac8f7392bdc76ef32e636e3379d30889b1eef3861e9036c9213e0bc57c239b7e | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 04f2d5ded44d59a26a62027c432b7a7e2d29d7f1fb0201ff089297bc1e8560e7 |
| dense | 43 | 7 | PASS | 10.00 | 10.06 | 426.10 / 514.00 | 0 / 0 | 0 | 2cbcdb4c7720405e101634f7547178bd7f63a38d8cde4d060c5486442900b587 | 4f3cdeb7749cb0658fbbf3e27ca269a6f7be5fd1a2ffafce31a25247fdd8fd75 | 83bce0aa9d593e61aada72025382661afe924b520af11c18aa060814d5c1c5da |
| dense | 43 | 8 | PASS | 10.21 | 10.31 | 426.10 / 514.00 | 0 / 0 | 0 | 44a3f1cd1cb27ec479b9c216fe145ca7e98cad518049f0d23147d24b1c0b96f2 | 8566f97f77a6e8347fd132407592ff63f3370f21ce1938b4efd9c4f85baef016 | c8a921faec9892c8ef406aa405a92c676a33f2c9dbe0ec6e45760407d2886fd5 |
| sparse | 42 | 1 | PASS | 10.61 | 10.73 | 426.10 / 514.00 | 0 / 0 | 0 | b0a14fc90015673055d57266a82ab779efcfbe7e1432bed5f94860338e98fcf1 | 3837609bc676edf67268e30c76853bf198b185b7a753f471c933df55787fc950 | 5eb8bab29feda6a91b391e827d046b30a2567e6dd00c11d5db5a237cfafb3efa |
| sparse | 42 | 2 | PASS | 10.02 | 10.09 | 426.10 / 514.00 | 0 / 0 | 0 | 596ad35a393551ce6a26beac3990c7087bb12f5af54e83b5144fe67bf57f1b7b | 8b0f953b7fc16a3972c8f9a2a913816fb102eb7ad243a0d945a0c86e838c942d | 2d9b1ae0312c47a3cc0bd2fa790529c2ee61355e6b56e7ffa3aadaf3f0149b7a |
| sparse | 42 | 3 | PASS | 10.19 | 10.24 | 426.10 / 514.00 | 0 / 0 | 0 | 844cac09203d63c6b13e6277a9c0b76b9768f410edaafd1a7d10f8698ee21e5e | 8dee7e584fd74687912678d49ee46a587059e707cecb52bf38b2dcad83e9ca7b | 97d9b5cd17127764e0f7e243d5e997ceeb3c1d4d7c7fe5d59cc8458a92d281fe |
| sparse | 42 | 4 | PASS | 10.75 | 10.80 | 426.10 / 514.00 | 0 / 0 | 0 | 76dbc3a001a78a2917697e249dfc20d167d18d6aa9955efc4736b344bbd6048c | d88973bbfd0193f6b51af3c624fdb562abc8ed7cce5f588ff5a0a6245ba0e310 | 3624f883536a0016345ebaca565548f06ea5fa966aeabcee727c1df69aa511d0 |
| sparse | 42 | 5 | PASS | 10.05 | 10.12 | 426.10 / 514.00 | 0 / 0 | 0 | 98fe09f0b67168424ee04d89547378a9578542550da1b4d72298a7caad53e2f8 | 80c61403c424bb32d48c913c5a1a04371ed09fa1f76f377da694071196541dde | 74ce6b1127abdde767848f2bd4e9eae68c62514bd50ea071213de56d4ab78b4a |
| sparse | 42 | 6 | PASS | 10.04 | 10.10 | 426.10 / 514.00 | 0 / 0 | 0 | ac8f7392bdc76ef32e636e3379d30889b1eef3861e9036c9213e0bc57c239b7e | 5895dbd0c1e90435ba1dc06f8ca47d75347625ee61efa3130efb5b82e8d4d229 | 1ab26fe62edce064743a9f356513d60e2135611d011e5b15300466d5c9efbc5a |
| sparse | 42 | 7 | PASS | 10.63 | 10.69 | 426.10 / 514.00 | 0 / 0 | 0 | 2cbcdb4c7720405e101634f7547178bd7f63a38d8cde4d060c5486442900b587 | 75204d18c3b4eaa6c57ef4d6a5cdf6c61cc2b36457dfebfbc6d931de5718e58f | 69bf0dd1c83616fd97110f0dc85d4646209e0aa58763829d7fa4502660b67151 |
| sparse | 42 | 8 | PASS | 10.72 | 10.80 | 426.10 / 514.00 | 0 / 0 | 0 | 44a3f1cd1cb27ec479b9c216fe145ca7e98cad518049f0d23147d24b1c0b96f2 | 856f47dfcedeea40b485e20f7c420c7e731645e75866275c3964d605f47bf483 | 355166a9668f08e2b96945a5fd029bae6fb3fcf3d76542dbd6fca90e8a1faf06 |
| sparse | 43 | 1 | PASS | 10.47 | 10.58 | 426.10 / 514.00 | 0 / 0 | 0 | b0a14fc90015673055d57266a82ab779efcfbe7e1432bed5f94860338e98fcf1 | 3837609bc676edf67268e30c76853bf198b185b7a753f471c933df55787fc950 | 96281b9a597af4d6273e1b0cb0461f5b0d0b4c18d096a08c29739c031090993a |
| sparse | 43 | 2 | PASS | 10.12 | 10.24 | 426.10 / 514.00 | 0 / 0 | 0 | 596ad35a393551ce6a26beac3990c7087bb12f5af54e83b5144fe67bf57f1b7b | 8b0f953b7fc16a3972c8f9a2a913816fb102eb7ad243a0d945a0c86e838c942d | b11eacb1d766a1869d9c2def3b7aec740a900ea55303e7286bfedca8d0067948 |
| sparse | 43 | 3 | PASS | 10.42 | 10.53 | 426.10 / 514.00 | 0 / 0 | 0 | 844cac09203d63c6b13e6277a9c0b76b9768f410edaafd1a7d10f8698ee21e5e | 8dee7e584fd74687912678d49ee46a587059e707cecb52bf38b2dcad83e9ca7b | b8169ebee74b6cf04336438a4e177840f8d1bb7ee63e4aa27cbbc15601704e4d |
| sparse | 43 | 4 | PASS | 10.62 | 10.67 | 426.10 / 514.00 | 0 / 0 | 0 | 76dbc3a001a78a2917697e249dfc20d167d18d6aa9955efc4736b344bbd6048c | d88973bbfd0193f6b51af3c624fdb562abc8ed7cce5f588ff5a0a6245ba0e310 | 30953020921f048a8f4c50cd242d7571acaeb76584f50a0b3e73b4f7319fbc17 |
| sparse | 43 | 5 | PASS | 10.26 | 10.31 | 426.10 / 514.00 | 0 / 0 | 0 | 98fe09f0b67168424ee04d89547378a9578542550da1b4d72298a7caad53e2f8 | 80c61403c424bb32d48c913c5a1a04371ed09fa1f76f377da694071196541dde | 230533a6c5270bda3cfe41e17ac4f1e2daaf6e3dc57a986160fcbbd0758107c2 |
| sparse | 43 | 6 | PASS | 10.50 | 10.55 | 426.10 / 514.00 | 0 / 0 | 0 | ac8f7392bdc76ef32e636e3379d30889b1eef3861e9036c9213e0bc57c239b7e | 5895dbd0c1e90435ba1dc06f8ca47d75347625ee61efa3130efb5b82e8d4d229 | cc1283e040b9ce1408d90f60d96498ec8b3f496d9f7b8f11420d0b2cebf5f7b7 |
| sparse | 43 | 7 | PASS | 10.72 | 10.79 | 426.10 / 514.00 | 0 / 0 | 0 | 2cbcdb4c7720405e101634f7547178bd7f63a38d8cde4d060c5486442900b587 | 75204d18c3b4eaa6c57ef4d6a5cdf6c61cc2b36457dfebfbc6d931de5718e58f | 1d135b9cacb8a119fd7044c125294750524ac64bde0eb064ad322efcc73301c1 |
| sparse | 43 | 8 | PASS | 11.30 | 11.37 | 426.10 / 514.00 | 0 / 0 | 0 | 44a3f1cd1cb27ec479b9c216fe145ca7e98cad518049f0d23147d24b1c0b96f2 | 856f47dfcedeea40b485e20f7c420c7e731645e75866275c3964d605f47bf483 | c4a0b30d8c563e5091297789f3eeb7a8cef17e755cdc4bbdc031d7ff2f2eec26 |

Normalized kept-channel error range was **0 to 0** with the strict threshold < 1e-05. Total synchronized generation time was 330.38 s.
Setup peak was 433.24 MiB allocated and 464.00 MiB reserved.
Overall PyTorch peak was 433.24 MiB allocated and 514.00 MiB reserved.

## M2 residuals

The wrist is an estimated Clean-arm-center proxy and the elbow is inferred by two-bone IK. Scale s=0.496558 is an estimate. In M2, 82 of 371 frames were slightly clamped, with a maximum reach error of about 0.0514. Legs and the right arm stayed at T-pose. Label 0 is desk, label 1 torso, and label 2 left arm. [M2 report](IK_REPORT.md)
