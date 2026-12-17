import sys,csv,json
from pathlib import Path
import numpy as np
import cv2
P=Path(__file__).resolve().parents[1];R=P.parents[2]
V=R/"dancingbox/results_5090/camera_tests/video_01"
S=P/"inputs/working_pi3/images_processed"
E=[(i,j) for i in range(8) for j in range(i+1,8) if (i^j) in (1,2,4)]
C=[(85,215,60),(45,90,250)]
def label(im,s,xy=(7,19),size=.45,color=(255,255,255)):
    cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,size,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def blend(rgb,ms):
    im=rgb.copy()
    for j in range(2):
        m=ms[j]
        im[m]=.54*im[m]+.46*np.asarray(C[j])
    return im
def writer(p, fps, wh):
    o=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*"mp4v"),fps,wh);assert o.isOpened();return o
def main(tag):
    out=P/"overlays/bbox";out.mkdir(exist_ok=True)
    with np.load(P/f"masks/{tag}.npz") as z:m=z["masks"]
    # Precondition: audit affine RGB mapping before producing a full source overlay.
    cap=cv2.VideoCapture(str(V/"input/processed_h264.mp4"));assert cap.isOpened() and round(cap.get(cv2.CAP_PROP_FPS))==30
    w,h=540,960
    rgbs=[];test={}
    for s in range(371):
        ok,im=cap.read();assert ok,s
        assert im.shape==(1920,1080,3)
        if s in (0,78,94,294,334,370):
            pi=cv2.imread(str(S/f"{s//2:05d}.jpg"))
            compare=cv2.resize(im,(504,504),interpolation=cv2.INTER_LANCZOS4)
            test[s]=float(np.abs(compare.astype(float)-pi).mean())
        rgbs.append(cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA))
    assert not cap.read()[0];cap.release()
    assert max(test.values())<12,test
    ov=writer(P/"overlays/segmentation/video01_source_overlay_30fps.mp4",30,(w,h))
    mr=list(csv.DictReader((P/"bbox/bbox_validity.csv").open()))
    for s,outim in enumerate(rgbs):
        i=s//2
        if s%2==0:
            mscaled=np.array([cv2.resize(a.astype("uint8"),(w,h),interpolation=cv2.INTER_NEAREST)>0 for a in m[i]])
            outim=blend(outim,mscaled)
            st=f"S{s} M{i} torso={mr[2*i]['status']} arm={mr[2*i+1]['status']}"
        else:st=f"S{s} - unsampled, no mask observation"
        label(outim,st);ov.write(outim)
    ov.release()
    geom=np.load(P/"bbox/bboxs_clean.npy")
    raw=np.load(P/"bbox/bboxs_raw.npy")
    old=np.load(P/"bbox/bboxs_original_20261203.npy")
    ixyz=[(0,1),(2,1)]
    # One global normalization on new geometry; don't allow frame autoscale to hide jumps.
    lo=geom.min((0,1,2));hi=geom.max((0,1,2)); mid=(lo+hi)/2; k=220/max(hi-lo)
    def draw_box(im,b,color,xi,yi,xc,yc):
        xy=np.column_stack([(b[:,xi]-mid[xi])*k+xc,(mid[yi]-b[:,yi])*k+yc])
        for i,j in E:
            cv2.line(im,tuple(xy[i].astype(int)),tuple(xy[j].astype(int)),color,2,cv2.LINE_AA)
    vox=writer(out/"bbox_motion_15fps.mp4",15,(984,320)); mini=[]
    for i in range(186):
        im=np.zeros((320,984,3),np.uint8)+23
        pi=cv2.imread(str(S/f"{i:05d}.jpg"))
        seg=blend(pi,m[i]); im[:280,:280]=cv2.resize(seg,(280,280))
        for axis,(xid,yid) in enumerate(ixyz):
            x=459+axis*340
            label(im,("XY" if axis==0 else "ZY")+" corrected Y-up",(x-145,18))
            cv2.line(im,(x,50),(x,270),(75,75,75),1);cv2.line(im,(x-122,160),(x+122,160),(75,75,75),1)
            for j in (0,1):
                draw_box(im,geom[i,j],C[j] if np.isfinite(raw[i,j]).all() else (155,155,155),xid,yid,x,160)
        label(im,f"M{i} S{2*i} | torso: {mr[2*i]['clean_source']} | left arm: {mr[2*i+1]['clean_source']}",(10,307))
        vox.write(im);mini.append(cv2.resize(im,(328,106)))
    vox.release()
    for first in range(0,186,30):
        canvas=np.zeros((106*10,328*3,3),np.uint8)
        for idx,k0 in enumerate(range(first,min(first+30,186))):
            y=idx//3*106;x=idx%3*328; canvas[y:y+106,x:x+328]=mini[k0]
        cv2.imwrite(str(out/f"bbox_contact_{first:03d}.jpg"),canvas)
    for key in (147,167):
        sheet=np.zeros((3*300,3*440,3),np.uint8)
        for j,i in enumerate(range(key-4,key+5)):
            pi=cv2.imread(str(S/f"{i:05d}.jpg")); img=blend(pi,m[i])
            tile=cv2.resize(img[45:278,160:504],(440,275))
            label(tile,f"M{i} S{2*i} arm={mr[2*i+1]['status']}")
            x=j%3*440;y=j//3*300;sheet[y:y+275,x:x+440]=tile
        cv2.imwrite(str(out/f"anomaly_M{key}.jpg"),sheet)
    result={"affine_mapping_mean_absolute_pixel_difference":test,"source_overlay":{"frames":371,"fps":30,"masks_only_at_even_source_frames":True},"bbox_preview":{"frames":186,"fps":15,"colors":"green torso/red left arm/gray fill"},"reprojection":"No calibrated projection; source panels show exact mask affine, and geometry is separate orthographic view."}
    for p,n,fps in [(out/"bbox_motion_15fps.mp4",186,15),(P/"overlays/segmentation/video01_source_overlay_30fps.mp4",371,30)]:
        v=cv2.VideoCapture(str(p)); assert int(v.get(cv2.CAP_PROP_FRAME_COUNT))==n and round(v.get(cv2.CAP_PROP_FPS))==fps; v.release()
    (P/"audit/render_verification.json").write_text(json.dumps(result,indent=2))
    print(result)
if __name__=="__main__":main(sys.argv[1])
