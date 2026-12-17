# Box2UniMate_A / X-Bot adapter

This is limited to conditions and input validation, without model sampling. Import the exact source FBX with Blender to obtain the positive-weight joint set and hierarchy.

From the workspace root, PowerShell:

    $d = 'experiments/dancingbox/20261210-video01-mocap-full-r01/downstream/box2unimate_a'
    & 'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe' -b --python-exit-code 2 --python "$d/read_xbot.py" -- 'provided_models/X-Bot/X Bot.fbx' "$d/xbot_rest52.json"
    wsl -d Ubuntu-22.04 -- /home/felix/miniconda3/envs/s1bbox/bin/python -B "$d/prepare.py" --smoke --out "$d/smoke"
    wsl -d Ubuntu-22.04 -- /home/felix/miniconda3/envs/unimate/bin/python -B "$d/native_features.py" "$d/smoke" "$d/native_smoke"
    wsl -d Ubuntu-22.04 -- /home/felix/miniconda3/envs/s1bbox/bin/python -B "$d/prepare.py" --out "$d/delivery"
    wsl -d Ubuntu-22.04 -- /home/felix/miniconda3/envs/unimate/bin/python -B "$d/native_features.py" "$d/delivery" "$d/native_delivery"

Per-file lineage in verification.json. The 30 FPS raw stream preserves even samples and propagates NaN to an adjacent odd sample if either bracket lacks data. Clean odd frames are linear corner blends, not measured BBoxes or guaranteed rigid boxes. The source_mapping_30fps.csv preserves both bracketing status and clean-source fields. All motion skeleton joints are estimates or priors, never ground truth. The wrist follows the arm center relative to torso, with a fixed rest anchor and fixed scale; the elbow is inferred by two-bone IK. Torso translation drives root translation; torso orientation and all non-operated joint rotations remain rest priors. The transformation reuses the historical calibration for the same cached Pi3 world basis.

The official UniMate preprocessing code loads the condition and builds 12-channel features with Mixamo stats. This checks the official motion-feature interface, not learned graph/mesh embeddings or checkpoint acceptance. The old r01 m3_features.py is explicitly hardcoded to the historical 22-joint rig; do not pass X-Bot to it directly. The checkpoint's temporal window still applies: 371 poses encode to 370 feature frames and must not be fed as a single generation window.

Historical fixture invocation: add --fixture to prepare.py and keep its output separate. It has no new MoCap lineage.
