import tempfile, shutil, hashlib
from types import SimpleNamespace
from annotate import *
from check import compare, KEY
from unittest.mock import patch

root=tk.Tk()
root.withdraw()
exports=[]
for role in 'AB':
    src=Path('packs')/role
    task=json.loads((src/'task.json').read_text())
    assert set(task['order'])==set(KEY) and len(task['order'])==12
    for alias in task['order']:
        p=src/(alias+'.png')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==KEY[alias]['sha256']
        with Image.open(p) as im:
            assert im.size==(1920,1080) and not im.getexif()
    with tempfile.TemporaryDirectory(dir='private') as tmp:
        folder=Path(tmp)
        shutil.copy(src/'task.json',folder)
        for alias in task['order']:
            Image.new('RGB',(1920,1080),'white').save(folder/(alias+'.png'))
        def start():
            win=tk.Toplevel(root)
            win.withdraw()
            return App(win,folder)
        a=start()
        a.x=a.y=0
        a.z=1
        a.click(SimpleNamespace(x=1919,y=1079))
        assert a.rows[JOINTS[0]]['x']==1919
        a.undo()
        assert not a.rows
        a.z=3
        a.click(SimpleNamespace(x=1,y=1))
        assert a.rows[JOINTS[0]]['x']==a.rows[JOINTS[0]]['y']==0
        a.root.destroy()
        a=start()
        assert a.k==1
        for i in range(12):
            a.load(i)
            for k in range(12):
                a.select(k)
                s='VVVVVVVVPOFU'[k]
                a.status.set(s)
                a.mode()
                if s!='V' and s!='F': a.reason.set('人手')
                if s in 'VP':
                    a.record(*( (10,10) if role=='A' else (13,14) ))
                else: a.empty.invoke()
        with patch.object(messagebox,'showinfo'):
            a.export()
        exports.append(json.loads(next(folder.glob(role+'_*.json')).read_text(encoding='utf8')))
        a.root.destroy()
root.destroy()
r=compare(*exports)
assert r['numeric_gate'] and r['status_agreement']==1 and r['both_VH_px']==dict(n=96,median=5,p95=5)
assert r['both_P_px']['n']==12
exports[0]['rows'].pop()
try: compare(*exports)
except ValueError: print('PASS: images, GUI roundtrip, 5 states, 3-4-5 distance, missing row rejected')
else: raise AssertionError()
