import csv, hashlib, json, re, shutil, tarfile
from pathlib import Path
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parents[1]
R=P.parents[2]; V=R/"dancingbox/results_5090/camera_tests/video_01"
arc=V/"mocap/working_dir.tar.gz"
S=P/"inputs/working_pi3"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()
def main():
    checks={}
    for key,rel,expected in [
        ("archive","mocap/working_dir.tar.gz",(V/"mocap/working_dir.tar.gz.sha256").read_text().split()[0]),
        ("video","input/processed_h264.mp4",json.loads((V/"input/metadata.json").read_text())["processed_sha256"]),
        ("original_bbox","mocap/bboxs.npy",None),("mapping","mocap/mocap_frame_mapping.csv",None),("clicks","input/clicks.json",None)]:
        p=V/rel; h=sha(p);assert expected is None or expected==h,(p,expected,h)
        checks[key]={"path":str(p.relative_to(R)),"bytes":p.stat().st_size,"sha256":h}
    mapping=list(csv.DictReader((V/"mocap/mocap_frame_mapping.csv").open()))
    assert len(mapping)==186
    assert list(mapping[0].keys())==["mocap_frame","processed_frame","original_frame","timestamp_seconds"],mapping[0]
    for i,r in enumerate(mapping):
        assert int(r["mocap_frame"])==i and int(r["processed_frame"])==int(r["original_frame"])==2*i and abs(float(r["timestamp_seconds"])-i/15)<1e-8,r
    (P/"inputs/provenance/frame_mapping.csv").write_bytes((V/"mocap/mocap_frame_mapping.csv").read_bytes())
    S.mkdir(exist_ok=False)
    for k in ("images_processed","point_maps"):(S/k).mkdir()
    keep=re.compile(r"working_dir_camera_video_01/(images_processed/[0-9]{5}\.jpg|point_maps/[0-9]{5}\.npy)")
    seen=set(); top=set()
    with tarfile.open(arc,"r|gz") as t:
        for e in t:
            top.add("/".join(e.name.split("/")[:2]))
            m=keep.fullmatch(e.name)
            if m:
                rel=m[1]
                assert rel not in seen and e.isfile() and e.size<30_000_000
                with t.extractfile(e) as src,(S/rel).open("xb") as dest: shutil.copyfileobj(src,dest)
                seen.add(rel)
                if len(seen)%60==0: print("Pi3 extracted",len(seen),flush=True)
    assert len(seen)==372, (len(seen),sorted(top))
    rows=[]; keysets=set()
    for i in range(186):
        img=S/f"images_processed/{i:05d}.jpg"; pc=S/f"point_maps/{i:05d}.npy"
        with Image.open(img) as im:
            assert im.size==(504,504); im.load()
        p=np.load(pc,allow_pickle=True).item()
        x,c=p["world_points"][0,0],p["world_points_conf"][0,0]
        assert x.shape==(504,504,3) and c.shape==(504,504)
        keysets.add(tuple(sorted(p.keys())))
        ok=np.isfinite(x).all(axis=-1)
        assert ok.mean()>.9
        if i==0:
            print("Pi3 first fields:",{k:np.asarray(v).shape for k,v in p.items()},flush=True)
        row={"M":i,"S":2*i,"finite_xyz":int(ok.sum()),"finite_conf":int(np.isfinite(c).sum()),"rgb_sha256":sha(img),"pointmap_sha256":sha(pc)}
        for k in ("depth","local_points","camera_poses","camera_intrinsics","intrinsics","extrinsics"):
            if k in p:
                q=np.asarray(p[k]);row[f"{k}_shape"]=str(q.shape);row[f"{k}_finite"]=int(np.isfinite(q).sum())
        rows.append(row)
    b=np.load(V/"mocap/bboxs.npy");assert b.shape==(186,2,8,3)
    np.save(P/"bbox/bboxs_original_20261203.npy",b)
    with (P/"inputs/provenance/pi3_frames.csv").open("w",newline="") as f:
        v=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));v.writeheader();v.writerows(rows)
    result={"checks":checks,"frames":186,"size":[504,504],"fps":15,"mapping":"M->S=2*M","present_pointmap_keysets":[list(k) for k in sorted(keysets)],"archive_entries_top":sorted(top),"coordinate":"archive world_points; monocular calibration must not be assumed metric","min_finite_xyz":min(r["finite_xyz"] for r in rows)}
    (P/"inputs/provenance/data_integrity.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=="__main__":main()
