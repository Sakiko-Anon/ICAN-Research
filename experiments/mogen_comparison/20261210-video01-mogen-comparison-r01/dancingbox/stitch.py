import csv,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from scipy.optimize import linear_sum_assignment
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[3]/'dancingbox/DancingBox/tools'))
from visualization.joints2bvh import Joint2BVHConvertor
import visualization.BVH_mod as BVH
import visualization.Animation as Animation
from visualization.Quaternions import Quaternions
v=[]
for k,n in enumerate((196,82)):
    x=np.load(here/f'w{k}/official/results.npy',allow_pickle=True).item()
    y=x['motion'].transpose(0,3,1,2)
    assert y.shape==(10,n,22,3) and np.isfinite(y).all()
    assert np.array_equal(x['lengths'],[n]*10)
    v.append(y)
a,b=v
norm=np.load(here/'w0/global_normalized_20hz.npy')
assert np.array_equal(norm,np.load(here/'w1/global_normalized_20hz.npy'))
target=norm[:,1].mean(1)[:,1]-norm[:,0].mean(1)[:,1]
def corr(x,y):
    if np.std(x)<1e-6 or np.std(y)<1e-6:return 0.
    return float(np.clip(np.corrcoef(x,y)[0,1],-1,1))
def yarm(p):return p[:,20,1]-p[:,16,1]
def align(q,r):
    # yaw from body-centered overlap; no per-window scale.
    x=(q-q[:,[0]])[:,[1,2,3,9,12,16,17]][:,:,[0,2]].reshape(-1,2)
    y=(r-r[:,[0]])[:,[1,2,3,9,12,16,17]][:,:,[0,2]].reshape(-1,2)
    yaw=np.arctan2(np.sum(x[:,1]*y[:,0]-x[:,0]*y[:,1]),np.sum(x*y))
    rot=R.from_rotvec([0,yaw,0]); t=np.median(r[:,0]-rot.apply(q[:,0]),axis=0)
    return rot,t
cost=np.zeros((10,10)); detail=[]
for i in range(10):
    for j in range(10):
        ra,t=align(b[j,:30],a[i,166:])
        moved=ra.apply(b[j,:30].reshape(-1,3)).reshape(30,22,3)+t
        rms=np.sqrt(np.mean(np.sum((moved-a[i,166:])**2,axis=-1)))
        c0=corr(yarm(a[i]),target[:196]);c1=corr(yarm(b[j]),target[166:])
        # Guiding score is only a box-center height proxy; no metric ground truth.
        score=rms+.10*(2-c0-c1)
        cost[i,j]=score;detail.append([i,j,rms,c0,c1,score])
i,j=linear_sum_assignment(cost); matched=set(zip(i,j))
out=here/'stitched';out.mkdir(exist_ok=False)
with (out/'pair_scores.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['w0','w1','overlap_rms','w0_arm_proxy_corr','w1_arm_proxy_corr','cost','matched','winner'])
    winner=min(matched,key=lambda ij:(cost[ij],ij))
    for r in detail:wr.writerow([*r,tuple(r[:2]) in matched,tuple(r[:2])==winner])
c=Joint2BVHConvertor(); p0,p1=a[winner[0]],b[winner[1]]
anim0,g0=c.convert(p0,None,iterations=20,foot_ik=False)
anim1,g1=c.convert(p1,None,iterations=20,foot_ik=False)
ra,t=align(g1[:30],g0[166:])
r0=anim0.rotations.qs.copy();r1=anim1.rotations.qs.copy()
def rot(q):return R.from_quat(q[..., [1,2,3,0]])
def arr(r):
    x=r.as_quat()
    return x[..., [3,0,1,2]]
r1[:,0]=arr(ra*rot(r1[:,0]))
x0=anim0.positions.copy();x1=anim1.positions.copy()
x1[:,0]=ra.apply(x1[:,0])+t
weights=np.linspace(0,1,30)
q=np.concatenate((r0[:166],r0[166:].copy(),r1[30:]))
x=np.concatenate((x0[:166],x0[166:].copy(),x1[30:]))
for k,w in enumerate(weights):
    t0=166+k;x[t0]=(1-w)*x0[t0]+w*x1[k]
    for joint in range(22):
        s=Slerp([0,1],rot(np.stack((r0[t0,joint],r1[k,joint]))))
        q[t0,joint]=arr(s([w]))[0]
assert len(q)==248
def outfile(name,q,x,fps):
    anim=anim0.copy();anim.rotations=Quaternions(q);anim.positions=x
    dest=out/f'{name}.bvh'
    BVH.save(str(dest),anim,names=anim.names,frametime=1/fps,order='zyx',quater=True)
    loaded=BVH.load(str(dest),need_quater=True)
    assert len(loaded.positions)==len(x)
    g=Animation.positions_global(anim)
    delta=Animation.positions_global(loaded)-g
    np.savez_compressed(out/f'{name}.npz',positions=g,quaternions_wxyz=q,names=np.asarray(anim.names),root=x[:,0],fps=fps)
    return float(np.max(np.linalg.norm(delta,axis=-1)))
e20=outfile('humanml_native20',q,x,20)
time=np.arange(371)/30*20
q30=np.stack([arr(Slerp(np.arange(248),rot(q[:,k]))(time)) for k in range(22)],axis=1)
x30=(1-(time%1)[:,None,None])*x[time.astype(int)]+(time%1)[:,None,None]*x[time.astype(int)+1]
e30=outfile('humanml_canonical30',q30,x30,30)
import json
(out/'selection.json').write_text(json.dumps(dict(winner=list(map(int,winner)),score=float(cost[winner]),pairing_count=len(matched),overlap=30,yaw=float(ra.as_rotvec()[1]),translation=t.tolist(),bvh_roundtrip_max_abs20=e20,bvh_roundtrip_max_abs30=e30,method='Hungarian matching with body yaw/translation overlap distance and left-arm guide-height correlation. Winning local rotations obtained with official point-to-BVH IK (foot lock off); align root, SLERP overlap and resampling.',source_frames=371),indent=2))
print((out/'selection.json').read_text())
