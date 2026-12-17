import csv,hashlib,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1];R=P.parents[2]
def js(s):return json.loads((P/s).read_text(encoding="utf-8-sig"))
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def main():
    f=P/"bbox/bboxs_clean.npy";h=sha(f)
    a=js("downstream/dancingbox_mogen/reviewed_loader.json"); b=js("downstream/box2unimate_a/delivery_reviewed/verification.json"); u=js("audit/summary.json")
    assert a["sha256"]==b["clean_sha256"]==h
    assert a["torso_idx"]==0 and a["input_shape"]==[186,2,8,3] and a["padded_shape"]==[1,186,552]
    assert b["effective_weighted_joints"]==52 and b["condition_frames"]==371
    assert u["observed"]==[184,134] and u["clean_fills_count"]==54
    fpts=js("inputs/provenance/data_integrity.json")
    assert all((R/v["path"]).stat().st_size==v["bytes"] for v in fpts["checks"].values())
    for k in ("original_bbox","video","mapping","clicks"):
        v=fpts["checks"][k];assert sha(R/v["path"])==v["sha256"]
    assert sha(P/"bbox/bboxs_original_20261203.npy")==fpts["checks"]["original_bbox"]["sha256"]
    for folder,label in [("native_smoke_reviewed","[11, 52, 12]"),("native_delivery_reviewed","[370, 52, 12]")]:
        npys=list((P/"downstream/box2unimate_a"/folder).rglob("*"))
        assert npys,folder
    assert "[11, 52, 12]" in (P/"logs/xbot_native_smoke_reviewed.log").read_text(encoding="utf-8-sig")
    assert "[370, 52, 12]" in (P/"logs/xbot_native_reviewed.log").read_text(encoding="utf-8-sig")
    assert js("audit/render_verification.json")["source_overlay"]["frames"]==371
    assert js("audit/render_verification.json")["bbox_preview"]["frames"]==186
    files=[]
    for p in sorted(P.rglob("*")):
        rel=p.relative_to(P)
        if not p.is_file() or p.name=="manifest.json" or ("working_pi3" in rel.parts) or "__pycache__" in rel.parts:continue
        files.append(dict(path=rel.as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)))
    m={"run_id":P.name,"execution":"PASS","quality":"PARTIAL","animation_generation":False,"bbox_clean_sha256":h,"weights_and_calibration":"inputs/provenance/weights_and_calibration_input.json","pi3":"inputs/provenance/pi3_frames.csv","pi3_archive_sha256":fpts["checks"]["archive"]["sha256"],"cache_exclusion":"372 extracted duplicate assets are listed and hashed in inputs/provenance/pi3_frames.csv; not repeated in this manifest.","files":files}
    (P/"manifest.json").write_text(json.dumps(m,indent=2))
    print(json.dumps({k:m[k] for k in ("run_id","execution","quality","bbox_clean_sha256","pi3_archive_sha256")}))
    print("manifest_files",len(files))
if __name__=="__main__":main()
