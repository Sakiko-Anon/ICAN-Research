"""Encode and decode-check a frame-aligned, CPU-only M6 comparison."""
import json
from itertools import product
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

WORK = Path("intermediate/m6")
OUT = Path("outputs/animated/Box2Unimate_A_comparison.mp4")
W, H = 640, 480
FPS, FRAMES = 30, 371
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TITLE = ImageFont.truetype(FONT, 23)
SMALL = ImageFont.truetype(FONT, 15)
CORNERS = np.array(list(product((-0.5, 0.5), repeat=3)))
BOX_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j) in (1, 2, 4)]


def stitched(label):
    with np.load(f"intermediate/m5/{label}/stitched_motion.npz") as motion:
        assert float(motion["fps"]) == FPS
        return motion["global_positions"], motion["parents"]


def main():
    manifest = json.loads(Path("reports/source_manifest.json").read_text())
    source = Path(manifest["inputs"]["video01"]) / "input/processed_h264.mp4"
    with np.load("intermediate/m2/ik_motion.npz") as ik, np.load(
        "intermediate/m1/bbox_motion_30fps.npz"
    ) as bbox:
        points = ik["global_positions"]
        wrist = ik["wrist_target"]
        valid = bbox["valid"]
        frames, parts = valid.shape
        rotations = Rotation.from_quat(
            np.roll(bbox["quats_wxyz"], -1, axis=-1).reshape(-1, 4)).as_matrix()
        offsets = bbox["extents"][:, :, None, :] * CORNERS
        boxes = (offsets @ rotations.reshape(frames, parts, 3, 3).swapaxes(-1, -2)
                 + bbox["centers"][:, :, None, :]) * float(ik["scale"]) + ik["tvec"]
        assert float(ik["fps"]) == float(bbox["fps"]) == FPS
        np.testing.assert_allclose(bbox["processed_timestamp"], np.arange(FRAMES) / FPS, atol=1e-6)
        with np.load("intermediate/m3/canonical_motion.npz") as canonical:
            reference = canonical["global_positions"]
            raw_root = Rotation.from_quat(np.roll(ik["local_rotations"][0, 0], -1))
            canonical_root = Rotation.from_quat(np.roll(canonical["local_rotations"][0, 0], -1))
            alignment = (canonical_root * raw_root.inv()).as_matrix()
        translation = reference[0, 0] - points[0, 0] @ alignment.T
        points = points @ alignment.T + translation
        np.testing.assert_allclose(points, reference, atol=1e-7, rtol=0)
        wrist = wrist @ alignment.T + translation
        boxes = boxes @ alignment.T + translation
        parents = ik["parents"]
        arm = [list(ik["joint_names"]).index(name) for name in ("Shoulder_L", "Elbow_L", "Wrist_L")]
    linear, linear_parents = stitched("linear_baseline")
    dense, dense_parents = stitched("dense_seed_42")
    np.testing.assert_array_equal(parents, linear_parents)
    np.testing.assert_array_equal(parents, dense_parents)
    assert points.shape == linear.shape == dense.shape == (FRAMES, 22, 3)
    # A fixed oblique orthographic view leaves depth motion visible.
    camera = np.array([[np.cos(0.38), 0, np.sin(0.38)], [0, -1, 0]])
    cloud = np.concatenate([v.reshape(-1, 3) for v in (points, linear, dense, wrist, boxes[valid])])
    projected = cloud @ camera.T
    lower, upper = projected.min(0), projected.max(0)
    center = (lower + upper) / 2
    scale = min(np.array([W-76, H-144]) / (upper-lower))

    def project(values):
        return (values @ camera.T - center) * scale + [W/2, H/2+8]

    def skeleton(canvas, values, origin, accent):
        xy = project(values) + origin
        for child, parent in enumerate(parents):
            if parent >= 0:
                color = accent if child in arm else "#91a7bb"
                canvas.line([tuple(xy[parent]), tuple(xy[child])], fill=color, width=4)
        for x, y in xy:
            canvas.ellipse((x-3, y-3, x+3, y+3), fill="#e4edf5")

    source_frames = ffmpeg.read_frames(str(source), output_params=[
        "-vf", "scale=-2:366", "-threads", "1", "-filter_threads", "1"])
    meta = next(source_frames)
    assert abs(meta["fps"] - FPS) < 1e-6
    partial = WORK / OUT.name
    writer = ffmpeg.write_frames(str(partial), (2*W, 2*H), fps=FPS, codec="libx264",
                                 quality=8, output_params=["-threads", "2", "-movflags", "+faststart"],
                                 pix_fmt_out="yuv420p")
    writer.send(None)
    count = 0
    try:
        for index, raw in enumerate(source_frames):
            assert index < FRAMES
            panel = Image.new("RGB", (2*W, 2*H), "#152130")
            draw = ImageDraw.Draw(panel)
            original = Image.frombytes("RGB", meta["size"], raw)
            panel.paste(original, ((W-original.width)//2, 62))
            for x, y, title, detail in (
                (0, 0, "Original puppet", "Display-oriented camera frames"),
                (W, 0, "BBox + IK skeleton", "Clean boxes and estimated left-arm pose"),
                (0, H, "Linear baseline", "Fixed-bone FK from estimated wrist positions"),
                (W, H, "UniMate dense seed 42", "M5 fixed-bone FK used for skinning"),
            ):
                draw.text((x+22, y+10), title, font=TITLE, fill="#f4f7fa")
                draw.text((x+22, y+39), detail, font=SMALL, fill="#b1c3d4")
            for box in boxes[index, valid[index]]:
                xy = project(box) + [W, 0]
                for a, b in BOX_EDGES:
                    draw.line([tuple(xy[a]), tuple(xy[b])], fill="#6999b2", width=2)
            x, y = project(wrist[index]) + [W, 0]
            draw.ellipse((x-6, y-6, x+6, y+6), outline="#ffcf6e", width=2)
            skeleton(draw, points[index], [W, 0], "#ffcf6e")
            skeleton(draw, linear[index], [0, H], "#72e4bb")
            skeleton(draw, dense[index], [W, H], "#72c6ff")
            draw.line([(W, 0), (W, 2*H)], fill="#41546a", width=2)
            draw.line([(0, H), (2*W, H)], fill="#41546a", width=2)
            draw.text((22, 2*H-28), f"Frame {index:03d} / 370     {index/FPS:05.2f} s",
                      font=SMALL, fill="#b1c3d4")
            writer.send(panel.tobytes())
            count += 1
    finally:
        source_frames.close()
        writer.close()
    decoded = ffmpeg.read_frames(str(partial), output_params=[
        "-vf", "scale=160:120", "-threads", "1", "-filter_threads", "1"])
    try:
        metadata = next(decoded)
        verified_count = sum(1 for _ in decoded)
    finally:
        decoded.close()
    assert count == verified_count == FRAMES and metadata["size"] == (160, 120)
    assert tuple(metadata["source_size"]) == (2*W, 2*H)
    assert abs(metadata["fps"] - FPS) < 1e-6 and metadata["codec"] == "h264", metadata
    partial.replace(OUT)
    result = dict(file=str(OUT), source=str(source), decoded_frames=verified_count,
                  synchronization="source and all skeleton panels use pose index i at i/30",
                  encoder=ffmpeg.get_ffmpeg_exe(), source_metadata=meta, encoded_metadata=metadata,
                  unimate_panel="dense_seed_42 M5 fixed-bone FK skeleton", bytes=OUT.stat().st_size)
    (WORK / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
