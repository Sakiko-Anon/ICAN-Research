"""Hash source archive members and the complete read-only r01 baseline artifacts."""
import csv
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
R01 = HERE.parent / "20261209-video01-arm-split-5090-r01"
VIDEO = ROOT / "dancingbox/results_5090/camera_tests/video_01"
SHARED = R01 / "intermediate/pi3_shared"
WORK = {
    "A_v01": R01 / "intermediate/work_A",
    "B_v01": R01 / "archive/B_v01/work_B",
    "B_v02a": R01 / "intermediate/work_B_v02a",
    "B_v02b": R01 / "intermediate/work_B_v02b",
}
EXPECTED = {
    "B_v01": "0a3ea53886be89413564cc5dee4fb4dad9264e5595b700bf2f63a8a3fcd5d0c9",
    "B_v02a": "c8441ea0c1c2ee51fe65e2ba15f705cba72d9ffc9437aa5539d0c03d45eca036",
    "B_v02b": "efa76bc45aa60cac0ee2faeeaaf25c1fbf9d40d46f7c7db71f6066c6b8c74406",
}
EXPECTED_ANCHORS = {
    "input/processed_h264.mp4": "d7b88a64c07897921aabf212275d05bae4dec943e23531712b52ddbd6c5050ef",
    "input/clicks.json": "9a084672649adf42ae1b57138887421c3d39e545c143d6e39c16fed8d6894f2e",
    "mocap/working_dir.tar.gz": "f01a393ae01ba86ca14b95c9b488412712da656e39fe74a2272105d72747e3b1",
}
WEIGHT = "dancingbox/DancingBox/step1_bbox/sam2/checkpoints/sam2.1_hiera_large.pt"
WEIGHT_HASH = "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"


def digest_stream(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(2**20), b""):
        h.update(chunk)
    return h.hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return digest_stream(stream)


def mapping():
    p = R01 / "inputs/mocap_frame_mapping.csv"
    assert p.read_bytes() == (VIDEO / "mocap/mocap_frame_mapping.csv").read_bytes()
    with p.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))[:68]
    assert [int(r["mocap_frame"]) for r in rows] == list(range(68))
    assert [int(r["processed_frame"]) for r in rows] == list(range(0, 136, 2))
    assert [int(r["original_frame"]) for r in rows] == list(range(0, 136, 2))
    return rows


def verify_inputs():
    inventory = {}
    known_anchors = {}
    for line in (HERE / "logs/environment/anchor_hashes.txt").read_text(encoding="utf-8-sig").splitlines():
        expected, path = line.split("  ", 1)
        inventory[path] = known_anchors[path] = expected
    for path, expected in EXPECTED_ANCHORS.items():
        assert known_anchors[(VIDEO / path).relative_to(ROOT).as_posix()] == expected
    assert known_anchors[WEIGHT] == WEIGHT_HASH

    def register(path):
        key = path.relative_to(ROOT).as_posix()
        if key not in inventory:
            inventory[key] = digest(path)
        return inventory[key]

    for relative in ("input/metadata.json", "input/frame_mapping.csv", "mocap/working_dir.tar.gz.sha256"):
        register(VIDEO / relative)
    samples = {f"images_processed/{f:05d}.jpg" for f in range(68)} | {
        f"point_maps/{f:05d}.npy" for f in range(68)
    }
    source_members = {}
    with tarfile.open(VIDEO / "mocap/working_dir.tar.gz", "r|gz") as archive:
        for member in archive:
            prefix = "working_dir_camera_video_01/"
            rel = member.name.removeprefix(prefix)
            if member.name.startswith(prefix) and rel in samples:
                assert rel not in source_members
                with archive.extractfile(member) as stream:
                    source_members[rel] = digest_stream(stream)
                assert register(SHARED / rel) == source_members[rel], rel
            if set(source_members) == samples:
                break
    assert set(source_members) == samples
    historical = {}
    for name, work in WORK.items():
        mask_sha = register(work / "video_segments.npy")
        if name in EXPECTED:
            assert mask_sha == EXPECTED[name], name
        clicks = register(work / "clicks.json")
        log = R01 / "logs" / f"sam2_smoke_{name if name.startswith('B_v02') else name[0]}.log"
        if name == "B_v01":
            log = R01 / "archive/B_v01/logs/sam2_smoke_B.log"
        register(log)
        for rel in sorted(samples):
            assert register(work / rel) == source_members[rel], (name, rel)
        ids = [0,1,2] if name == "A_v01" else [0,1,2,3]
        for f in range(68):
            register(work / f"images_segmented/{f:06d}.png")
            register(work / f"point_maps_segmented/{f:06d}.ply")
            for obj in ids:
                register(work / f"point_maps_segmented/{f:06d}_{obj}.npy")
        historical[name] = {"work": work.relative_to(ROOT).as_posix(), "mask_sha256": mask_sha,
                            "clicks_sha256": clicks, "log": log.relative_to(ROOT).as_posix()}
        print(f"{name} mask={mask_sha} clicks={clicks} images=68 maps=68 PNG=68 PLY=68", flush=True)
    live = R01 / "intermediate/work_B"
    assert register(live / "video_segments.npy") == EXPECTED["B_v01"]
    assert register(R01 / "archive/B_v01/inputs/clicks_B_v01.json") == historical["B_v01"]["clicks_sha256"]
    for name in ("B_v02a", "B_v02b"):
        assert register(R01 / f"inputs/candidates/clicks_{name}.json") == historical[name]["clicks_sha256"]
    assert register(WORK["A_v01"] / "clicks.json") == EXPECTED_ANCHORS["input/clicks.json"]
    mapping()
    data = {"sha256": dict(sorted(inventory.items())), "pi3_archive_members_match": 136, "historical": historical}
    (HERE / "audit/source_inventory.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    print(f"Recorded {len(inventory)} hashes", flush=True)


if __name__ == "__main__":
    verify_inputs()