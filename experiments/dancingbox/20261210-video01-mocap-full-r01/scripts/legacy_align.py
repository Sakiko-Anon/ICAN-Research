import json
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist
from pcds2bboxs import preprocess_sequence,estimate_rotation_to_align_normal_with_y,pca_bbox
P=Path(__file__).resolve().parents[1];R=P.parents[2]
V=R/"dancingbox/results_5090/camera_tests/video_01/mocap"
p=np.load(P/"inputs/working_pi3/point_maps/00000.npy",allow_pickle=True).item()
x=p["world_points"][0,0];c=p["world_points_conf"][0,0]
s=np.load(V/"video_segments.npy",allow_pickle=True).item()[0]
proc=[]
for j in range(3):
    a=s[j].squeeze().astype(bool);lab,n=ndimage.label(a,structure=np.ones((3,3)))
    counts=np.bincount(lab.ravel());counts[0]=0;m=lab==counts.argmax()
    proc.append(preprocess_sequence([np.column_stack((x[m],c[m])).astype(np.float32)],voxel=.02,nb_neighbors=3,std_ratio=10,densify_k=0,densify_sigma=.0005)[0])
q=estimate_rotation_to_align_normal_with_y(proc[0][:,:3])
b=np.load(V/"bboxs.npy")[0]
errs=[]
for i in range(2):
    p=proc[i+1].copy();p[:,:3]=p[:,:3]@q.T
    corners=pca_bbox(p).corners();diff=cdist(b[i],corners)
    errs.append(float(max(diff.min(0).max(),diff.min(1).max())))
a={"world_to_yup":q.tolist(),"legacy_id0_ground_points":len(proc[0]),"legacy_first_frame_corner_symmetric_error":errs,"verified_same_historical_bbox_basis":max(errs)<1e-4,"scope":"Replay original calibration only with original archived masks and pointmap; no Pi3, SAM or historical BBox overwrite. Units not independently metric."}
(P/"inputs/provenance/legacy_ground_alignment.json").write_text(json.dumps(a,indent=2))
print(a)
