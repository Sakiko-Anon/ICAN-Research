"""python check.py A.json B.json > agreement.json"""
import json, math, sys, random
from collections import Counter
from pathlib import Path
from statistics import median
from annotate import JOINTS, REASONS, VERSION

KEY=json.loads((Path(__file__).with_name('private')/'key.json').read_text())
def validate(data,role):
    if data['version']!=VERSION or data['annotator']!=role:
        raise ValueError('版本或标注者不符 '+role)
    out={}
    for r in data['rows']:
        k=r['image_alias'],r['joint']
        s=r['status']
        ok=k not in out and k[0] in KEY and k[1] in JOINTS and s in list('VPOFU')
        if s in ('V','P'):
            ok &= r['confidence'] in ('H','M') and all(type(r[c]) in (float,int) and 0<=r[c]<=n for c,n in [('x',1919),('y',1079)])
        else:
            ok &= all(r[c] is None for c in ('confidence','x','y'))
        ok &= bool(r['reason']) and all(v in REASONS for v in r['reason']) and (s=='V' or 'none' not in r['reason'])
        if not ok: raise ValueError((role,k))
        out[k]=r
    if len(out)!=144: raise ValueError(f'{role}: {len(out)}/144')
    return out

def stats(ds):
    if not ds: return dict(n=0,median=None,p95=None)
    ds=sorted(ds)
    i=.95*(len(ds)-1)
    return dict(n=len(ds),median=median(ds),p95=ds[int(i)]+(i-int(i))*(ds[math.ceil(i)]-ds[int(i)]))

def compare(a,b):
    a,b=validate(a,'A'),validate(b,'B')
    pairs=[]
    for k,x in a.items():
        y=b[k]
        d=None if None in (x['x'],y['x']) else math.hypot(x['x']-y['x'],x['y']-y['y'])
        u,v=[r['status']+(r['confidence'] or '') for r in (x,y)]
        pairs.append(dict(alias=k[0],video=KEY[k[0]]['video'],joint=k[1],A=u,B=v,px=d))
    def summary(rows):
        cm=Counter(r['A'][0]+'→'+r['B'][0] for r in rows)
        return dict(n=len(rows),confusion=cm,status_agreement=sum(n for k,n in cm.items() if k[0]==k[-1])/len(rows),
            eligibility_agreement=sum((r['A']=='VH')==(r['B']=='VH') for r in rows)/len(rows),
            both_VH_px=stats([r['px'] for r in rows if r['A']==r['B']=='VH']),
            both_P_px=stats([r['px'] for r in rows if r['A'][0]==r['B'][0]=='P']),
            all_locatable_px=stats([r['px'] for r in rows if r['px'] is not None]))
    total=summary(pairs)
    q=total['both_VH_px']
    total['numeric_gate']=total['status_agreement']>=.85 and q['n']>=48 and q['median']<=5 and q['p95']<=12
    for field in ['video','joint']:
        total[field]={v:summary([r for r in pairs if r[field]==v]) for v in sorted({r[field] for r in pairs})}
    review=[r for r in pairs if r['A']!=r['B'] or r['A'][0] in 'PU' or (r['px'] or 0)>8]
    rest=[r for r in pairs if r not in review]
    total['review']=review
    total['spot_check']=random.Random(20261222).sample(rest,math.ceil(len(rest)*.1))
    total['pairs']=pairs
    return total

if __name__=='__main__':
    print(json.dumps(compare(*(json.loads(Path(p).read_text(encoding='utf8')) for p in sys.argv[1:])),indent=2))

