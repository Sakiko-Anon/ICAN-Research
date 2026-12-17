# DancingBox MoGen interface

The historical fixture passed CPU replay of the local entry's normalization functions (extracted unchanged from the script), reshape and padding. This test neither creates a model nor samples anything. The new candidate requires a separate loader run.

From the workspace root (WSL):

    run=experiments/dancingbox/20261210-video01-mocap-full-r01
    py=/home/felix/miniconda3/envs/s1bbox/bin/python
    "$py" "$run/downstream/dancingbox_mogen/smoke_loader.py" "$run/bbox/bboxs_clean.npy" --report "$run/downstream/dancingbox_mogen/new_loader.json"

Do not feed bboxs_raw.npy if any frame/object is invalid. Use bboxs_clean.npy only with its bbox validity/fill provenance and quality acceptance. The loader asserts 186x2x8x3, finite/nonempty boxes, normalizes with torso_idx=0, height=1.3, offset=0.2, camera_rot_x=0, no direction alignment, rotation variant 0, and pads 48 values to 552. It does not certify object identity or fill quality. The MoCap caller must establish semantic object order torso, left_arm from masks/tracks, not index alone.

Do not pass the already normalized/padded tensor to the actual entry: it expects the original corners. Following owner acceptance ONLY, the invocation corresponding to the CPU test is:

    run="$(realpath "$run")"
    cd dancingbox/DancingBox/step2_motion
    /home/felix/miniconda3/envs/s2motion/bin/python -m sample.custom_generate_sequence --model_path ./ckpt/model.pt --no_dataset --text_prompt 'raise the left arm' --num_samples 1 --num_repetitions 1 --hint_path "$run/bbox/bboxs_clean.npy" --torso_idx 0 --target_height 1.3 --y_offset 0.2 --camera_rot_x 0 --no_align_direction --rotation_idx 0 --output_dir "$run/downstream/dancingbox_mogen/future_generation"

Time base: the HumanML branch uses 20 FPS and its nominal input length is 196. The 186-frame input passes the size check but its endpoints are 9.25 s apart at 20 FPS instead of 12.333 s at 15 Hz. A same-duration whole clip at native 20 Hz needs ~248 frames, so do not pass that unsplit. For a later fair comparison, prefer timestamped subclips under the cap, or report 15 Hz reinterpretation of the generated output as a separate approximation before converting to the shared 30 Hz reference. A direct native preview is not aligned to the original video.
