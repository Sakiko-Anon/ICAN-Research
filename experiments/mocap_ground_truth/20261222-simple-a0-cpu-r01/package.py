from pathlib import Path
import json,shutil,zipfile,hashlib
for role in 'AB':
    folder=Path('packs')/role
    files=['annotate.py','start.cmd','操作说明.txt']
    for name in files:
        shutil.copyfile(name,folder/name)
    files+=['task.json']+[a+'.png' for a in json.loads((folder/'task.json').read_text())['order']]
    with zipfile.ZipFile(folder.with_suffix('.zip'),'w') as z:
        for name in files:
            z.writestr(zipfile.ZipInfo(name),(folder/name).read_bytes())
    with zipfile.ZipFile(folder.with_suffix('.zip')) as z:
        assert len(z.namelist())==16 and z.testzip() is None
        print(role,hashlib.sha256(folder.with_suffix('.zip').read_bytes()).hexdigest())
