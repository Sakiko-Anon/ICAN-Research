"""Independently decode MP4 outputs and audit exported FBX texture payloads."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

BLENDER_FBX = Path("/home/felix/blender-4.0.2-linux-x64/4.0/scripts/addons/io_scene_fbx")
# The binary parser is independent of bpy. Avoid loading the Blender add-on registry.
package = types.ModuleType("io_scene_fbx")
package.__path__ = [str(BLENDER_FBX)]
sys.modules[package.__name__] = package
from io_scene_fbx.parse_fbx import parse

EXP = Path(__file__).resolve().parents[2]
FFPROBE = Path.home() / "miniconda3/envs/s2motion/bin/ffprobe"
FFMPEG = FFPROBE.with_name("ffmpeg")
EXPECTED = {"smoke": 32, "video01": 371, "video02": 411, "video03": 362}


def texture_payloads(path):
    root, _ = parse(str(path))
    objects = next(element for element in root.elems if element.id == b"Objects")
    result = {}
    for video in (element for element in objects.elems if element.id == b"Video"):
        fields = {element.id: element.props for element in video.elems}
        paths = fields.get(b"RelativeFilename") or fields.get(b"Filename")
        data = fields.get(b"Content")
        if paths and data and data[0]:
            name = Path(paths[0].decode().replace("\\", "/")).name
            result[name] = hashlib.sha256(data[0]).hexdigest()
    return result


def audit(vid, expected, source_textures):
    smoke = vid == "smoke"
    folder = EXP / "outputs/blender_smoke_test" if smoke else EXP / "outputs/blender" / vid
    report = json.loads((folder / "report.json").read_text())
    compare = json.loads((EXP / "outputs/compare" / vid / "compare.json").read_text())
    if (
        report["frames"] != expected or report["fps"] != 30 or report["mapped_bone_count"] != 22
        or report["unmapped_bvh_bones"] or report["unmapped_fbx_bones"]
        or report["fbx_roundtrip"]["action_range"] != [1, expected]
        or report["fbx_roundtrip"]["keys_per_curve"] != [expected, expected]
        or report["fbx_roundtrip"]["skinned_meshes"] != 5
        or report["unresolved_texture_files"]
        or not compare["timeline"]["aligned"]
    ):
        raise RuntimeError(f"{vid} animation or comparison did not pass validation")
    fbx = folder / f"{vid}_character.fbx"
    embedded = texture_payloads(fbx)
    if len(source_textures) != 7 or embedded != source_textures:
        raise RuntimeError(f"{vid}: FBX texture payload differs from original source ({len(embedded)} textures)")
    result = {"frames": expected, "original_embedded_textures_verified": len(embedded)}
    if not smoke:
        movie = folder / f"{vid}_character.mp4"
        render = report["render"]
        if (
            render["status"], render["engine"], render["device"], render["resolution"], render["samples"]
        ) != ("encoded", "CYCLES", "CPU", "540x960", 4):
            raise RuntimeError(f"{vid}: unexpected render settings {render}")
        stream, = json.loads(subprocess.check_output([
            str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_read_frames",
            "-of", "json", str(movie),
        ]))["streams"]
        if (
            stream["codec_name"], stream["width"], stream["height"], stream["avg_frame_rate"],
            int(stream["nb_read_frames"]),
        ) != ("h264", 540, 960, "30/1", expected):
            raise RuntimeError(f"{vid}: unexpected decoded stream {stream}")
        digest_output = subprocess.check_output([
            str(FFMPEG), "-v", "error", "-xerror", "-i", str(movie), "-map", "0:v:0",
            "-f", "framemd5", "-",
        ], text=True)
        digests = [row.rsplit(",", 1)[1].strip() for row in digest_output.splitlines() if not row.startswith("#")]
        if len(digests) != expected or len(set(digests)) < 2:
            raise RuntimeError(f"{vid}: decode failed or all frames were identical")
        result["video_stream"] = stream | {"unique_decoded_frames": len(set(digests))}
        result["render"] = report["render"]
        # Contact sheet for manual review of framing and texture visibility.
        subprocess.run([
            str(FFMPEG), "-v", "error", "-xerror", "-y", "-i", str(movie), "-vf",
            f"select=eq(n\\,0)+eq(n\\,{expected // 2})+eq(n\\,{expected - 1}),scale=270:480,tile=3x1",
            "-frames:v", "1", "-update", "1", str(EXP / "logs/codex" / f"upright_{vid}_qa.png"),
        ], check=True)
    return result


if __name__ == "__main__":
    source = texture_payloads(EXP / "rig/original/Box2Unimate_A_dense_seed42.fbx")
    for vid in sys.argv[1:] or EXPECTED:
        print(json.dumps({"video": vid, **audit(vid, EXPECTED[vid], source)}, ensure_ascii=False), flush=True)
