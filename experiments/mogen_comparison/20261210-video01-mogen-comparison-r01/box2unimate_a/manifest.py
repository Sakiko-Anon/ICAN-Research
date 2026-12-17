import hashlib,json
from pathlib import Path
base=Path(__file__).resolve().parent
files=[p for p in base.rglob("*") if p.is_file() and "work" not in p.relative_to(base).parts and p.name!="manifest.json" and p.suffix!=".pyc"]
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as r:
        for b in iter(lambda:r.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
D={str(p.relative_to(base)):{"sha256":sha(p),"bytes":p.stat().st_size} for p in sorted(files)}
bc=[("smoke_42",60),("fixed_ik",371),("linear_fixed_ik",371)]+[(f"{m}_{s}",371) for m in ("dense","sparse") for s in (42,43)]
res={}
for name,T in bc:
    q=base/name/"export_verification.json"
    st=base/name/"status.json"
    info=json.loads(q.read_text()) if q.is_file() else {}
    samp=json.loads(st.read_text()) if st.is_file() else {}
    res[name]=dict(export_verified=bool(info.get("pass_roundtrip") and info.get("frames")==T and info.get("joints")==52),sample_windows=len(samp.get("windows",[])),reimport_error=info.get("errors"))
(base/"manifest.json").write_text(json.dumps(dict(routes=res,files=D),indent=2))
print(json.dumps(res))
