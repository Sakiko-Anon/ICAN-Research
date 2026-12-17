import json,csv,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare import R,C,load,project,unit,MAP,LABELS
roster=json.loads((R/'config/roster.json').read_text())['runs']
fig,ax=plt.subplots(2,1,figsize=(13,7),sharex=True,layout='constrained')
t=np.arange(371)/30
shade=np.array([x['bbox_time_status_left_arm']=='CLEAN_FILL_TOUCHED' for x in MAP])
for a in ax:
 a.fill_between(t,0,1,where=shade,transform=a.get_xaxis_transform(),color='.8',alpha=.5,label='BBox fill touched')
 a.axvline(294/30,color='.42',ls=':');a.axvline(334/30,color='.42',ls=':')
 a.axhline(0,color='.35',lw=.6);a.grid(axis='y',alpha=.24)
 a.set_ylabel('Projected elevation (deg)')
A=[]
for r in roster:
 p,j,_,_=load(r); J=lambda k:p[:,j[k]]
 lat=J('LeftArm')[0]-J('RightArm')[0];lat[2]=0;lat=unit(lat)
 lines=[]
 for key in ('LeftForeArm','LeftHand'):
  q=project(J(key)-J('LeftArm'),lat)
  lines.append(np.rad2deg(np.arctan2(-q[:,1],np.abs(q[:,0]))))
 n=r['name']
 if r['route']=='A':A.append(lines)
 if r['route']=='A' and not r.get('preview'):continue
 for a,v in zip(ax,lines):a.plot(t,v,lw=1.2,label=n if not n.startswith('DBox') else 'DBox pair rank 1')
if A:
 mat=np.asarray(A)
 for i,a in enumerate(ax):
  a.fill_between(t,np.min(mat[:,i],axis=0),np.max(mat[:,i],axis=0),color='tab:blue',alpha=.13,label='DBox candidate range')
for a,key in zip(ax,['elbow','wrist']):
 xy=[]
 for x in LABELS:
  if not x[key+'_x_px']:continue
  dx=float(x[key+'_x_px'])-float(x['shoulder_x_px']);dy=float(x[key+'_y_px'])-float(x['shoulder_y_px'])
  xy.append((int(x['S'])/30,np.rad2deg(np.arctan2(-dy,abs(dx)))))
 if xy:a.scatter(*np.asarray(xy).T,label='Source visual landmark (2D)',c='black',marker='x',zorder=7)
 a.set_title('Shoulder → '+key+' | approximate front projection (not camera-calibrated)')
ax[0].legend(ncol=4,fontsize=8,loc='best');ax[-1].set_xlabel('Source video time (s)')
fig.savefig(C/'contact_sheet/elevation_timeline.png',dpi=130)

