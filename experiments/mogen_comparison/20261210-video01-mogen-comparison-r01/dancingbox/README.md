# Route A | DancingBox original MoGen

Both windows used the original 1000-step sampler on the local RTX 5060, unchanged weights SHA256 a26c94636a11dafe056e20129180bdcb6fcc0b7ea7402e90abd8f741c49d7581, seed 10 per window, 10 candidates, one repetition. Only visualization hooks were disabled; raw joints and optional raw HumanML features were archived. R01 MoCap cleaned boxes are the sole guide. Object 0 torso and 1 left arm. No MoCap rerun.

The 20 Hz timeline uses t=i/20 and interpolates source boxes linearly at source index 0.75*i; frame 247 is beyond the last source sample (t=370/30) by 1/60 s and uses endpoint hold. Normalize the entire 248-frame array once with official normalize_hint(torso_idx=0, target_height=1.3, y_offset=.2, camera_rot_x=-10, no source motion-based heading alignment, no extra Y rotation); slice normalized frames [0,196), [166,248). Both normalized-array copies were compared and are byte-equivalent as arrays. Scripts enforce the expected 10x196x22x3 and 10x82x22x3 shapes.

Pairing: score all 100 pairs on 30-frame overlap RMS after body yaw and root shift, plus 0.1*(2-corr0-corr1) from estimated left-arm height relative to torso (guide box centers and wrist minus shoulder). Select 10 disjoint pairs using Hungarian assignment, then lowest score as winner (0-based indices 8/3). The height correlation is a matching heuristic, not validation against physical ground truth. Convert joint positions to a fixed HumanML BVH rig using repository Joint2BVHConvertor, 20 iterations, no implicit foot-lock correction. Use a shared root position/orientation basis, linear root overlap and local shortest-arc quaternion SLERP across the 30 overlaps, then resample all candidates to exactly 371 source frames at 30 FPS. Selected native 20-Hz 248-frame asset also preserved. No hidden scale fit at seams.

X-Bot performs pose-vs-rest world rotation delta transfer, target fixed bone offsets, rest left-right yaw alignment and one root displacement scale calibrated by rig leg lengths. 22 HumanML bones explicitly mapped to Mixamo controls. Remaining positively skin-weighted bones retain rest-local controls; their head trajectories may move through parent motion. Per-candidate arrays: positions [371,52,3] (Blender Z-up world), quaternions [371,52,4] (local WXYZ), names [52], parents [52], source_frame [371], fps scalar. Selected xbot.fbx and xbot_verified.glb reimported 371 frames and agreed with the selected pre-export skeleton (max head drift about 1.90e-6 and 2.27e-5 Blender units respectively). Initial xbot.glb is a failed artifact: exporter included a stale source BVH action; use the *_verified.glb generated in active-action-only mode. The initial path-lookup attempt and batch-stitch pre-resampling retry are kept in logs.

Reproduction from repo root (WSL, replace output dirs to avoid overwrite):
    R=/mnt/d/Projects/SSH/ican
    D=$R/experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/dancingbox
    B=$R/experiments/dancingbox/20261210-video01-mocap-full-r01/bbox/bboxs_clean.npy
    PY=/home/felix/miniconda3/envs/s2motion/bin/python
    PYTHONDONTWRITEBYTECODE=1 "$PY" "$D/sample_route_a.py" "$B" "$D/w0" 0
    PYTHONDONTWRITEBYTECODE=1 "$PY" "$D/sample_route_a.py" "$B" "$D/w1" 1
    PYTHONDONTWRITEBYTECODE=1 "$PY" "$D/stitch.py"
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" "$D/stitch_all.py"

In Windows PowerShell use Blender 4.5 headless: blender -b --threads 1 --python-exit-code 1 --python retarget_verified.py -- "<X Bot.fbx>" "<humanml_canonical30.bvh>" "<new output>". For per-pair data only use retarget_arrays.py and append --arrays-only. Use export_verified.py -- "<stitched/xbot>" to reproduce initial winner GLB repair and FBX/GLB reimport checks.


## All paired exports

Winner rank01 uses stitched/xbot/xbot.fbx and xbot_verified.glb. Median
rank06 uses median_assets/xbot.fbx and xbot.glb. Other pairs use
paired/rank*/assets/xbot.fbx and xbot.glb.

From the repo root in PowerShell:

    $D = 'experiments/mogen_comparison/20261210-video01-mogen-comparison-r01/dancingbox'
    $blender = 'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe'
    Get-ChildItem "$D/paired" -Directory | Sort-Object Name | Where-Object {$_.Name -notmatch '^rank(01|06)_'} | ForEach-Object {
        $p = $_.FullName
        & $blender -b --threads 1 --python-exit-code 1 --python "$D/retarget_verified.py" -- 'provided_models/X-Bot/X Bot.fbx' "$p/humanml_canonical30.bvh" "$p/assets"
        if ($LASTEXITCODE) { throw "Retarget failed: $p" }
    }
    & $blender -b --threads 1 --python-exit-code 1 --python "$D/check_paired_assets.py" -- "$D"

Paired asset QA verifies the same set of 52 positively weighted joints,
371 time samples at the shared 30 FPS, and maximum model-space world
joint-head readback discrepancy under 0.001 Blender units. This is
technical asset verification, not physical action quality.
