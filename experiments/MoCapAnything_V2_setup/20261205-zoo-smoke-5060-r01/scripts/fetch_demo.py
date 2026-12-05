"""Resume the pinned public demo snapshot and verify published file hashes."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2] / "MoCapAnything_V2"
DATA = REPO / "demo" / "data"
NAME = "kehong/MoCapAnythingV2-data-sample"
REV = "1a0a2db97229c797b0cd5964f4fb1b1436490aae"
HUB = "https://huggingface.co"
LOG_LOCK = Lock()


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    info = item.get("lfs")
    digest = hashlib.sha256() if info else hashlib.sha1()
    if not info:
        digest.update(f'blob {item["size"]}\0'.encode())
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest() == (info["sha256"] if info else item["blobId"])


def install(item):
    relative = PurePosixPath(item["rfilename"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(relative)
    path = DATA.joinpath(*relative.parts)
    if os.name == "nt":
        # DrvFS presents the filename with a colon to WSL and U+F03A to Windows.
        path = DATA.joinpath(*(part.replace(":", "\uf03a") for part in relative.parts))
    if valid(path, item):
        return "existing"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".mocap-download")
    url = f"{HUB}/datasets/{NAME}/resolve/{REV}/{quote(str(relative))}"
    for attempt in range(4):
        try:
            with urlopen(url, timeout=18) as response, temporary.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            if not valid(temporary, item):
                raise ValueError("download hash or size mismatch")
            if path.exists() and not valid(path, item):
                raise ValueError("existing local file differs; preserved")
            temporary.replace(path)
            return "downloaded"
        except (OSError, ValueError) as error:
            if attempt == 3 or (isinstance(error, HTTPError) and error.code in (401, 403, 404)):
                with LOG_LOCK:
                    print(f"FAIL {relative}: {error}", flush=True)
                return "failed"
            retry = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
            if retry.isdecimal() and int(retry) > 60:
                with LOG_LOCK:
                    print(f"FAIL {relative}: HTTP retry after {retry}s", flush=True)
                return "failed"
            time.sleep(max(2 ** attempt, int(retry) if retry.isdecimal() else 0))


def main():
    from collections import Counter
    from itertools import islice

    manifest_url = f"{HUB}/api/datasets/{NAME}/revision/{REV}?blobs=true"
    with urlopen(manifest_url, timeout=25) as response:
        files = json.load(response)["siblings"]
    files.sort(key=lambda item: (
        not item["rfilename"].startswith(("obj1k/", "zoo1030/ref_images")),
        item["rfilename"],
    ))
    counts = Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = pool.map(install, files)
        while batch := list(islice(results, 100)):
            counts.update(batch)
            print(dict(counts), flush=True)
    return int(bool(counts["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
