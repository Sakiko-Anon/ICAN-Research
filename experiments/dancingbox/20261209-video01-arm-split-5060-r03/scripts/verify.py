import hashlib,json,csv
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]; H=P.parent/"20261209-video01-arm-split-5060-r02"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()
def load(v,mode="full"):
    return np.load(P/f"outputs/masks/{v}/{mode}/threshold_masks.npz")
def check():
    base=H/"outputs/B_v03b/full/threshold_masks.npz"
    anchor=np.load(base)["masks"]
    d={}
    for v in ("A1","A2","B1","B2"):
        z=load(v); a=z["masks"]
        assert np.array_equal(z["mocap"],np.arange(68))
        count=40 if v[0]=="A" else dict(B1=46,B2=47)[v]
        assert np.array_equal(a[:count,:4],anchor[:count,:4])
        d[v]={"shape":list(a.shape),"matches_baseline_before_M":count,"sha256":sha(P/f"outputs/masks/{v}/full/threshold_masks.npz")}
    main,rep=load("B1"),load("B1","repeat")
    assert np.array_equal(main["masks"],rep["masks"])
    assert d["B1"]["sha256"]==sha(P/"outputs/masks/B1/repeat/threshold_masks.npz")
    d["B1"]["repeat_matches_bytes"]=True
    d["A2"]["ID0_to_3_xor_vs_A1"]=int(np.count_nonzero(load("A2")["masks"][:,:4]^load("A1")["masks"]))
    if (P/"audit/seam_short.csv").exists():
        z=load("C1","short")
        d["C1"]={"frames":z["mocap"].tolist(),"forward_40_42_xor_vs_baseline":int(np.count_nonzero(z["masks"][1:]^anchor[40:43]))}
    d["baseline_sha256"]=sha(base)
    return d
def main():
    a=check();print(json.dumps(a,indent=2))
    (P/"audit/reproducibility.json").write_text(json.dumps(a,indent=2)+"\n")
    files=[{"path":str(f.relative_to(P)),"bytes":f.stat().st_size,"sha256":sha(f)}
           for f in sorted(P.rglob("*")) if f.is_file() and f.name!="manifest.json"]
    m={"run_id":P.name,"baseline":H.name+"/B_v03b","technical_state":"complete","research_acceptance":"PARTIAL","cotracker3":"NO_GO","sampling":{"source_fps":30,"mocap_fps":15,"interval":2,"M_to_S":"S=2*M"},"checks":a,"files":files}
    (P/"manifest.json").write_text(json.dumps(m,indent=2)+"\n")
if __name__=="__main__":main()
