"""Read-only audit of historical artifacts. Only M8 evidence is written."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import struct
from zoneinfo import ZoneInfo

import imageio_ffmpeg
import numpy as np

from m7_metrics import I, keep, load, read

def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")

def sha(path):
    with open(path,"rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(block)
        return digest.hexdigest()

def require(condition, detail):
    if not condition:
        raise ValueError(detail)

def array(a, shape):
    require(a.shape == shape and np.isfinite(a).all(), f"invalid array {a.shape}, expected {shape}")

def main(initialize):
    manifest = read("reports/source_manifest.json")
    m4 = read("logs/m4_status.json")
    inputs = {Path(p): v["sha256"] for p,v in manifest["inputs"]["hashes"].items()}
    root = Path(manifest["inputs"]["video01"])/"input"
    meta = manifest["inputs"]["metadata"]
    for kind in ("original","processed"):
        inputs[root/meta[f"{kind}_filename"]] = meta[f"{kind}_sha256"]
    sampling = m4["runs"][0]["sampling"]
    checkpoint = Path(sampling["checkpoint"])
    snapshot = next(Path("logs/codex_m7m8").glob("snapshot_before*.txt"))
    evidence = snapshot.read_text(errors="replace")
    for line in evidence.splitlines():
        if re.match(r"^[0-9a-f]{64}  /",line):
            digest, name = line.split("  ",1)
            inputs[Path(name)] = digest
    checks = {}
    def check(name, function):
        try:
            function()
        except Exception as exc:
            checks[name] = {"status":"FAIL","detail":str(exc)}
        else:
            checks[name] = {"status":"PASS"}
        print(name, checks[name], flush=True)

    def source_hashes():
        for p,h in inputs.items():
            require(sha(p)==h,p)
    check("official input hashes",source_hashes)

    def preserved():
        for line in evidence.splitlines():
            if not re.match(r"^\d+  ",line):
                continue
            fields = line.split("  ")
            p = Path(fields[-1])
            require(p.stat().st_size==int(fields[0]),p)
            if re.fullmatch("[0-9a-f]{64}",fields[-2]):
                require(sha(p)==fields[-2],p)
    check("pre-M7 experiment snapshot",preserved)

    def identity():
        m = re.search(re.escape(str(checkpoint))+r"  size=(\d+)  mtime=(.*?)  inode=(\d+)",evidence)
        require(m is not None,"checkpoint metadata missing")
        st = checkpoint.stat()
        require(st.st_size==int(m[1]) and st.st_ino==int(m[3])
                and abs(st.st_mtime-datetime.strptime(re.sub(r"(\.\d{6})\d+", r"\1", m[2]), "%Y-%m-%d %H:%M:%S.%f %z").timestamp())<1e-5,checkpoint)
        require(Path(sampling["config"]).read_bytes()==Path("references/unimate_meta/config.json").read_bytes(), "config identity")
    check("checkpoint metadata and official config",identity)

    ref = load(I/"m3/motion_features_normalized.npy")
    can = load(I/"m3/canonical_motion.npz")
    stats = load(I/"m3/normalization_arrays.npz")
    def normalization():
        array(ref,(370,22,12))
        raw = load(I/"m3/motion_features.npy")
        array(raw,ref.shape)
        for key in ("mean","std"):
            array(stats[key],(22,12))
        require((stats["std"]>0).all() and np.allclose((raw-stats["mean"])/stats["std"],ref,atol=1e-6),"normalization mismatch")
        official = np.load(checkpoint.parent.parent/"dataset_stats.npy",allow_pickle=True).item()["objaverse"]
        for key in ("mean","std"):
            require(np.array_equal(stats[key][0],official[key+"_root"]) and
                    np.array_equal(stats[key][1:],np.broadcast_to(official[key+"_local"],(21,12))),key)
    check("M3 normalization",normalization)

    def windows():
        groups = Counter()
        names = list(can["joint_names"])
        wrist, root_id = names.index("Wrist_L"),names.index("Root_M")
        shape = (1,71,12,60)
        for run in m4["runs"]:
            mode,seed,w = (run[k] for k in ("mode","seed","window"))
            groups[mode,seed,w]+=1
            folder = I/"m4"/mode/f"seed_{seed}"/f"window_{w:02d}"
            require(folder==Path(run["directory"]) and run==read(folder/"run.json"),folder)
            require(run["status"]=="PASS" and run["generation_called"] and run["sampling"]==sampling,folder)
            start,end = (w-1)*45,min((w-1)*45+59,369)
            size = end-start+1
            require((run["start"],run["end"],run["padding"])==(start,end,60-size),folder)
            expected = np.zeros(shape,np.float32)
            expected[0,:22] = np.pad(ref[start:end+1],((0,60-size),(0,0),(0,0)),mode="edge").transpose(1,2,0)
            mask = np.zeros(shape,bool)
            mask[0,root_id,[1,3,4,5,6,7,8],:size] = True
            real = np.arange(start,end+1)
            keys = real if mode=="dense" else np.unique(np.r_[start,real[real%8==0],end])
            mask[0,wrist,:3,keys-start] = True
            saved = {}
            for key in ("x1_known","keep_mask","output_features"):
                p = folder/f"{key}.npy"
                require(sha(p)==run["hashes"][key],p)
                saved[key]=load(p)
                array(saved[key],shape)
            require(np.array_equal(saved["x1_known"],expected) and np.array_equal(saved["keep_mask"],mask)
                    and keep(saved["output_features"],expected,saved["keep_mask"])<1e-5,folder)
        require(groups==Counter((m,s,w) for m in ("dense","sparse") for s in (42,43) for w in range(1,9)),groups)
    check("32 official windows seeds masks and tensors",windows)

    def stitched():
        array(can["global_positions"],(371,22,3))
        array(load(I/"m2/ik_motion.npz")["global_positions"],(371,22,3))
        expected = np.zeros(370,int)
        ranges = []
        for start in range(0,8*45,45):
            end = min(start+59,369)
            expected[start:end+1]+=1
            ranges.append((start,end,59-(end-start)))
        for label in ("linear_baseline","dense_seed_42","dense_seed_43","sparse_seed_42","sparse_seed_43"):
            folder = I/"m5"/label
            d = load(folder/"stitched_motion.npz")
            for key,shape in {"global_positions":(371,22,3),"weighted_global_positions":(371,22,3),
                              "local_rotations":(371,22,4),"normalized_features":(370,22,12),
                              "features":(370,22,12),"keep_mask":(370,22,12)}.items():
                array(d[key],shape)
            require(np.array_equal(d["coverage"],expected) and np.array_equal(d["frame_ranges"],ranges),label)
            mode, _, seed = label.partition("_seed_")
            folder4 = I/"m4"/mode/f"seed_{seed}" if seed else I/"m4/inputs/sparse"
            stitched_mask = np.zeros((370,22,12),bool)
            for w,(start,end,_) in enumerate(ranges,1):
                local = load(folder4/f"window_{w:02d}"/"keep_mask.npy")[0,:22,:,:end-start+1]
                stitched_mask[start:end+1] |= local.transpose(2,0,1)
            require(np.array_equal(d["keep_mask"],stitched_mask),f"{label} stitched mask")
            require(np.array_equal(d["known_normalized_features"][stitched_mask],
                                   ref.astype(np.float32)[stitched_mask]),f"{label} stitched target")
            require(keep(d["normalized_features"],d["known_normalized_features"],d["keep_mask"])<1e-5,label)
            require(np.allclose(d["normalized_features"]*stats["std"]+stats["mean"],d["features"],atol=1e-6),label)
            require(all((folder/name).stat().st_size>0 for name in ("stitched_preview.mp4","window_seam_metrics.csv")),label)
    check("stitched arrays and 370-frame coverage",stitched)

    def exports():
        for label in ("dense_seed42","dense_seed43","sparse_seed42","sparse_seed43"):
            for ext in ("glb","fbx") if label.endswith("42") else ("glb",):
                file = f"Box2Unimate_A_{label}.{ext}"
                p = Path("outputs/animated")/file
                j = read(I/"m6"/f"{file}.json")
                require(all(j[k] for k in ("plays","all_finite","hierarchy_matches")) and j["status"]=="PASS"
                        and j["bytes"]==p.stat().st_size and j["evaluated_frames"]==371 and j["joints"]==22,file)
                with p.open("rb") as f:
                    if ext=="glb":
                        magic,version,total,size,chunk = struct.unpack("<4sIII4s",f.read(20))
                        require((magic,version,total,chunk)==(b"glTF",2,j["bytes"],b"JSON"),file)
                        g = json.loads(f.read(size))
                        require(g["animations"] and len(g["skins"][0]["joints"])==22 and g["meshes"],file)
                    else:
                        require(f.read(23)==b"Kaydara FBX Binary  \x00\x1a\x00" and struct.unpack("<I",f.read(4))[0]>=7100,file)
    check("GLB/FBX structures and prior complete re-imports",exports)
    def video():
        with_frames = imageio_ffmpeg.read_frames("outputs/animated/Box2Unimate_A_comparison.mp4",output_params=["-s","160x120"])
        try:
            meta = next(with_frames)
            require(meta["fps"]==30 and sum(1 for _ in with_frames)==371,"comparison frame count")
        finally:
            with_frames.close()
    check("comparison video complete CPU decode",video)

    def history():
        for stage in ("m0","m1","m2","m3","smoke","m4","m5","m6","m7"):
            require(read(f"logs/{stage}_status.json")["status"]=="PASS",stage)
        require("exit=1" in Path("logs/m5_runner.log").read_text(),"M5 failure log")
        require(any(Path("logs/codex_m3/pre_codex_first_m3_run").rglob("*")),"M3 archive")
        require(any(Path("logs/codex_smoke/pre_fullaccess_blocked_20261204-224912").rglob("*")),"Smoke archive")
    check("stage status and required failure archives",history)

    def checksum_inventory():
        sums = Path("SHA256SUMS.txt")
        if initialize and not sums.exists():
            files = set(inputs) | {checkpoint,Path(sampling["config"])}
            files.update(map(Path, read("RUN_MANIFEST.json")["rig_inputs"]))
            for folder in ("intermediate","outputs","references","reports","scripts","visualizations","configs"):
                files.update(p for p in Path(folder).rglob("*") if p.is_file() and not p.name.endswith(".lock"))
            files.update(map(Path,("metrics.csv","FAILURES.md","commands.md","run_box2unimate_a.ps1","RUN_MANIFEST.json")))
            sums.write_text("".join(f"{sha(p)}  {p}\n" for p in sorted(files)))
        for line in sums.read_text().splitlines():
            digest,p = line.split("  ",1)
            require(sha(p)==digest,p)
    check("full input and output checksum inventory",checksum_inventory)

    patterns = re.compile(r"exit=[1-9]\d*\b|status[=: ]+FAIL\b|Traceback \(most recent|\bBLOCKED\b|fk_max=1\.195",re.I)
    events = []
    for p in sorted([*Path("logs").rglob("*.log"),*I.rglob("*.log")]):
        with p.open(errors="replace") as stream:
            events.extend({"file":str(p),"line":i,"text":line.strip()[:400]}
                          for i,line in enumerate(stream,1) if patterns.search(line))
    Path("logs/failure_log_index.json").write_text(json.dumps(events,indent=2,ensure_ascii=False))
    passed = all(r["status"]=="PASS" for r in checks.values())
    Path("logs/m8_status.json").write_text(json.dumps(dict(status="PASS" if passed else "FAIL",
        time=stamp(),process_exit=int(not passed),checks=checks, failure_log_matches=len(events)),indent=2))
    return int(not passed)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--initialize-checksums",action="store_true")
    args=parser.parse_args()
    print("RUN_START",stamp(),flush=True)
    code=1
    try:
        code=main(args.initialize_checksums)
    except Exception as exc:
        Path("logs/m8_status.json").write_text(json.dumps(
            dict(status="FAIL", time=stamp(), process_exit=1, error=repr(exc)), indent=2))
        raise
    finally:
        print("RUN_END",stamp(),f"exit={code}",flush=True)
    raise SystemExit(code)
