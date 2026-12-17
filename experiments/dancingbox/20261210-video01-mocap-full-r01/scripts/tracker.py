import json, os, sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from cotracker.predictor import CoTrackerPredictor, CoTrackerOnlinePredictor
P=Path(__file__).resolve().parents[1];R=P.parents[2]; S=P/"inputs/working_pi3"
T=R/"dancingbox/DancingBox/step1_bbox/co-tracker"
def main(tag,mode,batch,end):
    gate=json.loads((P/"audit/identity_gate.json").read_text())
    assert gate["tracker_allowed"] and gate["masks"]==tag
    with np.load(P/f"masks/{tag}.npz") as z: m=z["masks"][0]
    vid=np.stack([np.asarray(Image.open(S/f"images_processed/{i:05d}.jpg").convert("RGB")) for i in range(end)])
    qs=[]; ids=[]; rng=np.random.RandomState(0)
    for i in range(2):
        y,x=np.where(m[i]); n=int(len(x)*.02)
        sel=rng.choice(len(x),n,replace=False)
        qs.extend(zip(np.zeros(n),x[sel],y[sel])); ids.extend([i]*n)
    q=np.array(qs,dtype=np.float32)
    assert len(q)>0 and all(i in ids for i in [0,1])
    name=f"{mode}_{batch}_{end}"; cfg={"sam2":tag,"query_anchor":0,"sample_rate":.02,"seed":0,"query_count":len(q),"object_counts":np.bincount(ids).tolist(),"batch":batch,"mode":mode,"frames":end,"fp32":True}
    (P/f"config/cotracker/{name}.json").write_text(json.dumps(cfg,indent=2))
    print(cfg,flush=True)
    video=torch.from_numpy(vid).permute(0,3,1,2)[None]
    preds=[]; vis=[]; start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        if mode=="offline":
            mod=CoTrackerPredictor(checkpoint=str(T/"checkpoints/scaled_offline.pth"),v2=False,offline=True,window_len=60).cuda().eval()
        else:
            mod=CoTrackerOnlinePredictor(checkpoint=str(T/"checkpoints/scaled_online.pth"),v2=False,window_len=16).cuda().eval()
        for i in range(0,len(q),batch):
            query=torch.tensor(q[None,i:i+batch],device="cuda")
            if mode=="offline":
                tracks,visibilities=mod(video.to("cuda",dtype=torch.float32),queries=query,grid_size=5,backward_tracking=False)
            else:
                v0=video[:,:2*mod.step].to("cuda",dtype=torch.float32)
                mod(v0,is_first_step=True,queries=query,add_support_grid=True)
                del v0
                for pos in range(0,end,mod.step):
                    # When a window already reaches the end, the overlapping state has processed all input.
                    chunk=video[:,pos:pos+mod.step*2].to("cuda",dtype=torch.float32)
                    tracks,visibilities=mod(chunk,is_first_step=False,add_support_grid=True)
                    if pos+2*mod.step>=end:break
            assert tracks.shape[1]==end,(tracks.shape,end)
            preds.append(tracks[0].cpu().numpy());vis.append(visibilities[0].cpu().numpy())
            peak=torch.cuda.max_memory_allocated()/2**20
            print("batch",i,"through",min(i+batch,len(q)),"peak MiB",peak,flush=True)
    a=np.concatenate(preds,axis=1);v=np.concatenate(vis,axis=1).astype(bool)
    assert a.shape==(end,len(q),2) and v.shape==a.shape[:2]
    np.savez_compressed(P/f"tracks/{name}.npz",tracks=a,visibility=v,query=q,object_id=np.array(ids))
    cfg.update(seconds=time.monotonic()-start,peak_mib=peak,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,visibility_by_part=[float(v[:,np.array(ids)==i].mean()) for i in range(2)])
    (P/f"logs/tracker_{name}.json").write_text(json.dumps(cfg,indent=2))
    print(cfg,flush=True)
if __name__=="__main__":main(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
