from pathlib import Path
import csv,numpy as np
p=Path(__file__).resolve().parent
rows=[]
for d in sorted((p/'paired').glob('rank*')):
    f=d/'xbot/xbot_canonical.npz'
    assert f.exists(),f
    with np.load(f) as z:
        a=z['positions']; n=z['names'].tolist(); q=z['quaternions']
        assert a.shape==(371,52,3) and q.shape==(371,52,4)
        assert np.isfinite(a).all() and np.isfinite(q).all()
        assert np.array_equal(z['source_frame'],np.arange(371)) and z['fps']==30
        j=lambda k:n.index('mixamorig:'+k)
        v=a[:,j('LeftForeArm')]-a[:,j('LeftArm')]
        elbow=np.rad2deg(np.arccos(np.clip(-v[:,2]/np.linalg.norm(v,axis=-1),-1,1)))
        hand=a[:,j('LeftHand')]-a[:,j('LeftArm')]
        wrist=hand[:,2]
        rv=a[:,j('RightForeArm')]-a[:,j('RightArm')]
        right=np.rad2deg(np.arccos(np.clip(-rv[:,2]/np.linalg.norm(rv,axis=-1),-1,1)))
        speed=np.linalg.norm(np.diff(a[:,j('Hips')],axis=0),axis=1)*30
        rows.append(dict(pair=d.name,left_raise_angle_initial=elbow[0],left_raise_peak=elbow.max(),left_raise_peak_frame=elbow.argmax(),left_raise_end=elbow[-1],left_raise_range=np.ptp(elbow),right_raise_range=np.ptp(right),wrist_z_range=np.ptp(wrist),root_speed_p95=np.percentile(speed,95),root_speed_overlap_p95=np.percentile(speed[249:293],95)))
assert len(rows)==10
with (p/'xbot_distribution.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(rows[0])
print({k:[float(np.min(v)),float(np.median(v)),float(np.max(v))] for k in ('left_raise_range','right_raise_range','left_raise_peak_frame','root_speed_p95') for v in [[r[k] for r in rows]]})
