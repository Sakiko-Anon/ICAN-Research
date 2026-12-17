import hashlib,json,csv
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def js(p):return json.loads((P/p).read_text(encoding="utf-8-sig"))
def main():
    b=np.load(P/"bbox/bboxs_observation_supported.npy"); ar=np.load(P/"bbox/upper_forearm_only.npy")
    s=js("audit/summary.json"); m=js("audit/mask_variant_comparison.json"); v=js("audit/preview.json"); inp=js("audit/input_provenance.json")
    assert b.shape==(186,3,8,3) and ar.shape==(186,2,8,3) and np.array_equal(ar,b[:,1:],equal_nan=True)
    f=np.isfinite(b).all(axis=(2,3)); assert f.sum(0).tolist()==[186,100,73] and int((f[:,1]&f[:,2]).sum())==61
    assert not np.isfinite(b[116:,2]).any()
    assert js("variants/B1_initial_tracking/summary.json")["both_arm_links_supported"]==46
    assert m["B1"]["r03_M40_67_xor"]==m["B1"]["r03_M0_39_xor"]==0
    assert m["B1"]["major_overlap"]==51 and m["rescue"]["major_overlap"]==28
    assert v["frame_count"]==186 and v["fps"]==15
    with np.load(P/"tracks/cotracker_online.npz") as tr,np.load(P/"tracks/xyz_provenance.npz") as x:
        assert tr["tracks_xy"].shape==(186,289,2) and tr["model_visible"].shape==(186,289)
        assert (tr["anchor"]==67).sum()==11 and not (x["eligible"]&~tr["model_visible"]).any()
        assert np.array_equal(np.isfinite(x["xyz"]).all(2),x["eligible"])
    checks=[]
    for x in sorted(P.rglob("*")):
        if x.is_file() and x.name!="manifest.json" and "__pycache__" not in x.parts:
            checks.append({"path":x.relative_to(P).as_posix(),"bytes":x.stat().st_size,"sha256":sha(x)})
    metadata={"run_id":P.name,"execution":"PASS","quality":"PARTIAL","co_visible_geometry_samples":61,"generators_run":False,"verified_input_file_count":inp["rechecked_files"],"files":checks}
    (P/"manifest.json").write_text(json.dumps(metadata,indent=2))
    print("manifest files",len(checks),"arm only sha",sha(P/"bbox/upper_forearm_only.npy"))
if __name__=="__main__":main()
