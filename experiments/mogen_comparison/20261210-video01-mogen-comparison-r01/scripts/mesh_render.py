from pathlib import Path
import ctypes as ct,cv2,numpy as np,json,sys
R=Path(__file__).resolve().parents[1]
M=ct.CDLL(str(R/'scripts/raster.so')).raster
M.argtypes=[ct.c_void_p]*3+[ct.c_int,ct.c_void_p,ct.c_int,ct.c_int]
P=R.parents[2]; V=P/'dancingbox/results_5090/camera_tests/video_01/input/processed_h264.mp4'
D=R/'comparison/videos'
names=sys.argv[1:]
data={n:dict(np.load(R/f'comparison/mesh_cache/{n}_mesh.npz')) for n in names}
cap=cv2.VideoCapture(str(V))
w,h=300,350
vs={n:cv2.VideoWriter(str(D/('mesh_'+n+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),30,(w*2,h)) for n in names}
over=cv2.VideoWriter(str(D/'mesh_overview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(w*(len(names)+1),h))
assert over.isOpened() and all(v.isOpened() for v in vs.values())
panels=[]
for t in range(371):
 ok,fr=cap.read();assert ok
 l=np.full((h,w,3),246,'uint8');l[:,51:248]=cv2.resize(fr,(197,h))
 cv2.putText(l,'Source',(7,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1,cv2.LINE_AA)
 cv2.putText(l,f'S{t:03d}  {t/30:.2f}s',(8,h-8),cv2.FONT_HERSHEY_SIMPLEX,.43,(20,20,20),1,cv2.LINE_AA)
 all=[l]
 for n,d in data.items():
  Q=d['verts'][t]-d['initial_hips']
  a=d['lateral_rest']; angle=np.deg2rad(12); b=np.array([-a[1],a[0],0]); horizontal=a*np.cos(angle)+b*np.sin(angle); depth=a*np.sin(angle)-b*np.cos(angle)
  scale=180/float(d['height'])
  verts=np.ascontiguousarray(np.column_stack((Q@horizontal*scale+w/2,-Q[:,2]*scale+204,Q@depth*scale)),dtype=np.float32)
  im=np.full((h,w,3),246,'uint8')
  cv2.line(im,(0,326),(w,326),(222,222,222),1)
  M(verts.ctypes.data,d['faces'].ctypes.data,d['colors'].ctypes.data,len(d['faces']),im.ctypes.data,w,h)
  cv2.putText(im,n,(7,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1,cv2.LINE_AA)
  vs[n].write(np.hstack((l,im)));all.append(im)
 over.write(np.hstack(all))
 if t in (0,75,90,135,195,225,255,285,294,334,370):
  panels.append(np.hstack(all))
assert not cap.read()[0]
for ww in vs.values():ww.release()
over.release();cap.release()
cv2.imwrite(str(R/'comparison/contact_sheet/mesh_keyframes.jpg'),np.vstack(panels))



