import csv,json,sys
from pathlib import Path
import numpy as np
import cv2
P=Path(__file__).resolve().parents[1]
S=P.parent/"20261210-video01-mocap-full-r01/inputs/working_pi3/images_processed"
C=((60,212,80),(54,80,242),(247,169,63))
EE=[(i,j) for i in range(8) for j in range(i+1,8) if (i^j) in (1,2,4)]
def label(im,s,p=(7,20),scale=.48,col=(240,240,240)):
    cv2.putText(im,s,p,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA);cv2.putText(im,s,p,cv2.FONT_HERSHEY_SIMPLEX,scale,col,1,cv2.LINE_AA)
def render(tag):
    a=np.load(P/f"masks/{tag}.npz")["masks"][:,1:4].copy()
    a[:,0]=np.load(S.parent.parent.parent/"masks/corrected.npz")["masks"][:,0]
    b=np.load(P/"bbox/bboxs_observation_supported.npy")
    r=list(csv.DictReader((P/"audit/frame_metrics.csv").open()))
    table=[[r[3*i+j]["status"] for j in range(3)] for i in range(186)]
    with np.load(P/"tracks/cotracker_online.npz") as z:
        tr=z["tracks_xy"]; obj=z["obj"]
    with np.load(P/"tracks/xyz_provenance.npz") as z: accepted=z["support_cohort_mask"]; assert accepted.shape==tr.shape[:2]
    np.save(P/"bbox/upper_forearm_only.npy",b[:,1:].copy())
    g=np.nanpercentile(b,[1,99],axis=(0,1,2)); m=g.mean(0); scale=260/max(g[1]-g[0])
    dims=(1160,456)
    video=cv2.VideoWriter(str(P/"overlays/mocap_split_boxes_15fps.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),15,dims)
    assert video.isOpened()
    frames=[]
    for i in range(186):
        p=cv2.imread(str(S/f"{i:05d}.jpg"))
        for j in range(3):
            mask=a[i,j];p[mask]=.55*p[mask]+.45*np.array(C[j])
        for pp,j in zip(tr[i,accepted[i]],obj[accepted[i]]):
            cv2.circle(p,tuple(np.rint(pp).astype(int)),2,C[j],1,cv2.LINE_AA)
        k=np.zeros((dims[1],dims[0],3),np.uint8)+30
        k[24:424,0:400]=cv2.resize(p,(400,400))
        for ix,(x,y) in enumerate(((0,1),(2,1))):
            cx=[586,966][ix];cy=214
            label(k,["XY | Pi3 Y-up","ZY | Pi3 Y-up"][ix],(cx-160,18))
            for j in range(3):
                if not np.isfinite(b[i,j]).all():continue
                pxy=np.column_stack(((b[i,j,:,x]-m[x])*scale+cx,(m[y]-b[i,j,:,y])*scale+cy))
                out=np.rint(pxy).astype(int)
                for x1,x2 in EE:cv2.line(k,tuple(out[x1]),tuple(out[x2]),C[j],2,cv2.LINE_AA)
        label(k,f"M{i:03d} S{2*i:03d} | torso {table[i][0]} | upper {table[i][1]} | forearm {table[i][2]}",(8,446),.52)
        video.write(k)
        frames.append(cv2.resize(k,(464,182)))
    video.release()
    cap=cv2.VideoCapture(str(P/"overlays/mocap_split_boxes_15fps.mp4"))
    count=0
    while cap.read()[0]:count+=1
    assert count==186 and round(cap.get(cv2.CAP_PROP_FPS))==15
    cap.release()
    for p in range(0,186,18):
        mount=np.zeros((6*182,3*464,3),np.uint8)
        for j in range(min(18,186-p)):
            x=j%3*464;y=j//3*182;mount[y:y+182,x:x+464]=frames[p+j]
        cv2.imwrite(str(P/f"overlays/boxes_contact_{p:03d}.jpg"),mount)
    (P/"audit/preview.json").write_text(json.dumps(dict(frame_count=count,fps=15,observations_missing_are_not_rendered=True,ground_truth=False),indent=2))
if __name__=="__main__":render(sys.argv[1])

