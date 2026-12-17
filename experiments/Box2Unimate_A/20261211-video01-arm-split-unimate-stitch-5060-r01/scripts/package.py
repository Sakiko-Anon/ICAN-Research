"""Package the model evidence and X-Bot assets after their local verification."""
import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile

from measure import GROUPS, METHODS, RUN


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def archive(name, files):
    dest=RUN/"outputs"/name
    index={}
    with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for path in files:
            rel=path.relative_to(RUN).as_posix()
            z.write(path,rel)
            index[rel]={"sha256":digest(path),"size_bytes":path.stat().st_size}
    with ZipFile(dest) as z:
        assert z.testzip() is None
        assert z.namelist()==list(index)
    return index


def main():
    source=[RUN/"inputs"/f for f in ("conditions.npz","motion.npz")]
    details={"conditions_and_reference.zip":archive("conditions_and_reference.zip",source)}
    for group in GROUPS:
        motion_name=f"{group}_decoded_motion.zip"
        details[motion_name]=archive(motion_name,[RUN/m/group/"motion.npz" for m in METHODS])
        for method in ("hard_cut","conditioned_sliding"):
            name=f"{group}_{method}_windows.zip"
            details[name]=archive(name, sorted((RUN/method/group).glob("window_*.npz")))
    for group in GROUPS:
        assets=[RUN/m/group/f for m in METHODS for f in ("motion.glb","motion.fbx","export_verification.json")]
        name=f"{group}_xbots.zip"
        details[name]=archive(name,assets)
    out=RUN/"outputs/package_index.json"
    out.write_text(json.dumps(details,indent=2)+"\n",encoding="utf8")
    print("Verified",len(details),"archives")


if __name__=="__main__":
    main()
