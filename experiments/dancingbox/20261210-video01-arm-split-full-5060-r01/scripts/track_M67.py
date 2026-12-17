import csv,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from cotracker.predictor import CoTrackerOnlinePredictor
P=Path(__file__).resolve().parents[1]; R=P.parents[2]
S=P.parent/"20261210-video01-mocap-full-r01/inputs/working_pi3"
W=R/"dancingbox/DancingBox/step1_bbox/co-tracker/checkpoints/scaled_online.pth"
def main(tag):
    cp=json.loads((P/"config/track_review_M67.json").read_text())
    assert tag==cp["mask_variant"] and cp["scope"]=="diagnostic with acceptance gating"
    with np.load(P/f"masks/{tag}.npz") as z: a=z["masks"][:,1:4]
    v=np.stack([np.asarray(Image.open(S/f"images_processed/{i:05d}.jpg").convert("RGB")) for i in range(186)])
    v=torch.from_numpy(v).permute(0,3,1,2)[None]
    mod=CoTrackerOnlinePredictor(checkpoint=str(W),v2=False,window_len=16).cuda().eval()
    rng=np.random.RandomState(0); coords=[]; flags=[]; anchors=[]; obj=[]; query=[]
    t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for k,parts in sorted(cp["anchors"].items(),key=lambda p:int(p[0])):
            k=int(k); rows=[]; who=[]; n=186-k
            for j in parts:
                mask=a[k,j]
                exclusive=mask&(a[k].sum(0)==1)
                interior=ndimage.distance_transform_edt(exclusive)>=3
                y,x=np.where(interior)
                target=min(int(.02*mask.sum()),len(x))
                if target<4:raise ValueError((k,j,target))
                use=rng.choice(len(x),target,replace=False)
                rows.extend(zip(np.zeros(target),x[use],y[use]));who.extend([j]*target)
            xy=np.array(rows,dtype="float32"); assert len(xy)
            chunks=[];bvis=[]
            for lo in range(0,len(xy),128):
                qs=torch.as_tensor(xy[None,lo:lo+128],device="cuda")
                mod(v[:,k:k+2*mod.step].to("cuda",dtype=torch.float32),is_first_step=True,queries=qs,add_support_grid=True)
                for pos in range(k,186,mod.step):
                    c=v[:,pos:min(pos+2*mod.step,186)].to("cuda",dtype=torch.float32)
                    pp,vis=mod(c,add_support_grid=True)
                    if pos+mod.step*2>=186:break
                assert pp.shape[1]==n,(k,n,pp.shape)
                chunks.append(pp[0].cpu().numpy());bvis.append(vis[0].cpu().numpy())
            pp=np.concatenate(chunks,axis=1);bb=np.concatenate(bvis,axis=1)
            raw=np.full((186,len(xy),2),np.nan,dtype=np.float32);was=np.zeros((186,len(xy)),bool)
            raw[k:]=pp;was[k:]=bb
            raw[k]=xy[:,1:];was[k]=True
            coords.append(raw); flags.append(was); obj.extend(who);anchors.extend([k]*len(xy)); xy[:,0]=k;query.extend(xy)
            print("query anchor",k,"counts",np.bincount(who,minlength=3).tolist(),"peak alloc MiB",torch.cuda.max_memory_allocated()/2**20,flush=True)
    out={"tracks_xy":np.concatenate(coords,axis=1),"model_visible":np.concatenate(flags,axis=1),"obj":np.array(obj),"anchor":np.array(anchors),"query_mxy":np.array(query)}
    assert out["tracks_xy"].shape[0]==186
    np.savez_compressed(P/"tracks/M67_cotracker_online.npz",**out)
    result={"mode":"online stateful","window":16,"stride":8,"seed":0,"query_density":0.02,"batch":128,"query_shapes":list(out["tracks_xy"].shape),"seconds":time.monotonic()-t,"allocated_peak_mib":torch.cuda.max_memory_allocated()/2**20,"model_visible_including_query_frame":True,"torch":torch.__version__,"device":torch.cuda.get_device_name()}
    (P/"logs/tracking_M67.json").write_text(json.dumps(result,indent=2));print(result)
if __name__=="__main__":main(sys.argv[1])

