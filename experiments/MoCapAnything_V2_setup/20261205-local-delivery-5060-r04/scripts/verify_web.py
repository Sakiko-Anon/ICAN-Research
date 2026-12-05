"""Exercise the official Gradio events and verify the downloaded animation bundle."""
import argparse
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import uuid
import zipfile

import imageio_ffmpeg
import numpy as np
import requests

HTTP = requests.Session()
HTTP.trust_env = False


def event(url, dependencies, session, name, data, selection=None):
    dependency = dependencies[name]
    event_data = None if selection is None else {"index": selection, "value": None}
    response = HTTP.post(f"{url}/gradio_api/queue/join", json={
        "data": data, "event_data": event_data, "fn_index": dependency["id"],
        "session_hash": session, "trigger_id": dependency["targets"][0][0],
    }, timeout=30)
    response.raise_for_status()
    event_id = response.json()["event_id"]
    with HTTP.get(f"{url}/gradio_api/queue/data", params={"session_hash": session},
                      stream=True, timeout=300) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith(b"data:"):
                continue
            message = json.loads(line[5:])
            if message.get("event_id") != event_id or message["msg"] != "process_completed":
                continue
            if not message["success"]:
                raise RuntimeError(f"{name} failed: {message.get('output')}")
            return message["output"]["data"]
    raise RuntimeError(f"{name} did not complete")


def file_value(value):
    if isinstance(value, dict) and value.get("__type__") == "update":
        value = value["value"]
    return Path(value["path"])


def verify_dance(args, dependencies, session):
    chosen = event(args.url, dependencies, session, "load_example", ["dance", None], 1)
    video = chosen[0]
    if "n2.mp4" not in str(video):
        raise ValueError(f"Unexpected dance sample: {video}")
    result = event(args.url, dependencies, session, "dance_segment", [video, 3])
    layers = result[1]
    if not layers:
        raise RuntimeError(result[2])
    event(args.url, dependencies, session, "dance_pick", [], 0)
    print(f"Rendering official dance sample with {len(layers)} SAM2 layers", flush=True)
    output = event(args.url, dependencies, session, "run_dance", [None, None, "zoo", None])
    video_path = file_value(output[0]["video"])
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
         "-i", str(video_path), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
        check=True,
    )
    args.output.mkdir(parents=True)
    shutil.copy2(video_path, args.output / video_path.name)
    print(json.dumps({"sample": "n2.mp4", "requested_seconds": 3, "sam2_layers": len(layers),
                      "target": "Jaguar", "video_audio_decoded": True, "preview": video_path.name}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--dance", action="store_true")
    args = parser.parse_args()
    home = HTTP.get(args.url, timeout=10)
    home.raise_for_status()
    config = HTTP.get(f"{args.url}/config", timeout=10).json()
    dependencies = {entry["api_name"]: entry for entry in config["dependencies"]}
    session = uuid.uuid4().hex
    gallery = event(args.url, dependencies, session, "load_more", ["zoo"])[0]["value"]
    matches = [i for i, item in enumerate(gallery) if "Jaguar" in str(item)]
    if len(matches) != 1:
        raise ValueError(f"Cannot locate Jaguar in target gallery: {matches}")
    target = event(args.url, dependencies, session, "on_species", ["zoo"], matches[0])
    if "Jaguar" not in str(target):
        raise ValueError(f"Unexpected target: {target}")
    if args.dance:
        verify_dance(args, dependencies, session)
        return
    chosen = event(args.url, dependencies, session, "load_example", ["zoo", None], 1)
    video = chosen[0]
    if "Jaguar" not in str(video):
        raise ValueError(f"Unexpected official sample: {video}")
    print("Running official Gradio Jaguar request", flush=True)
    result = event(args.url, dependencies, session, "run", [video, None, None, "zoo", None])
    skeleton, mesh, archive = map(file_value, result[:3])
    preview = file_value(result[3]["value"]["video"])
    for glb in (skeleton, mesh):
        with glb.open("rb") as handle:
            magic, version, length = struct.unpack("<4sII", handle.read(12))
        assert (magic, version, length) == (b"glTF", 2, glb.stat().st_size), glb
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        names = bundle.namelist()
        assert sorted(Path(name).suffix for name in names) == [".bvh", ".glb", ".glb", ".mp4", ".npy", ".npy"]
        for suffix, dims in (("_pose_pred.npy", 3), ("_rot6d_pred.npy", 6)):
            name = next(name for name in names if name.endswith(suffix))
            data = np.load(io.BytesIO(bundle.read(name)), allow_pickle=False)
            assert data.shape == (34, 150, dims) and np.isfinite(data).all()
    args.output.mkdir(parents=True)
    for path in (skeleton, mesh, archive, preview):
        shutil.copy2(path, args.output / path.name)
    print(json.dumps({"http_status": home.status_code, "sample": "Jaguar run, 34 frames",
                      "target": "Jaguar", "download_contents": names,
                      "preview": preview.name, "gradio": config["version"]}, indent=2))


if __name__ == "__main__":
    main()
