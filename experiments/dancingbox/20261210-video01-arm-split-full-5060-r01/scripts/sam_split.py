import csv,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from sam2.build_sam import build_sam2_video_predictor
P=Path(__file__).resolve().parents[1];R=P.parents[2]
FULL=P.parent/"20261210-video01-mocap-full-r01"
R03=P.parent/"20261209-video01-arm-split-5060-r03"
R02=P.parent/"20261209-video01-arm-split-5060-r02"
DATA=FULL/"inputs/working_pi3"; SAM=R/"dancingbox/DancingBox/step1_bbox/sam2"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024**2),b""):h.update(block)
    return h.hexdigest()
def preflight():
    path=FULL/"inputs/provenance"
    with (path/"pi3_frames.csv").open() as f: rows=list(csv.DictReader(f))
    assert [int(r["M"]) for r in rows]==list(range(186))
    for row in rows:
        i=int(row["M"]);assert int(row["S"])==2*i
        assert sha(DATA/f"images_processed/{i:05d}.jpg")==row["rgb_sha256"]
        assert sha(DATA/f"point_maps/{i:05d}.npy")==row["pointmap_sha256"]
    inputs=[path/"pi3_frames.csv",path/"data_integrity.json",path/"legacy_ground_alignment.json",path/"frame_mapping.csv",R03/"config/clicks/B1.json",R03/"outputs/masks/B1/full/threshold_masks.npz",R02/"config/clicks_B_v03b.json",SAM/"checkpoints/sam2.1_hiera_large.pt",R/"dancingbox/DancingBox/step1_bbox/co-tracker/checkpoints/scaled_online.pth"]
    report={"frames":len(rows),"rechecked_files":2*len(rows),"paths":[{"path":str(x.relative_to(R)),"sha256":sha(x)} for x in inputs],"plane_alignment":"prior verified legacy world to Y-up rotation; no metric calibration"}
    (P/"audit/input_provenance.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
def plot(a,tag):
    target=P/f"overlays/{tag}";target.mkdir(exist_ok=True)
    for grp in range(0,len(a),48):
        s=Image.new("RGB",(8*144,6*148))
        for j,i in enumerate(range(grp,min(grp+48,len(a)))):
            im=Image.open(DATA/f"images_processed/{i:05d}.jpg").convert("RGB")
            p=np.asarray(im,dtype=float).copy()
            for k,c in zip([1,2,3],[(80,210,80),(235,70,54),(64,157,250)]):
                m=a[i,k]; p[m]=.52*p[m]+.48*np.array(c)
            im=Image.fromarray(p.astype("uint8")).crop((110,40,504,395)).resize((144,127))
            x=j%8*144;y=j//8*148;s.paste(im,(x,y));ImageDraw.Draw(s).text((x+2,y+128),f"M{i} S{2*i}",fill="white")
        s.save(target/f"contact_{grp:03d}.jpg",quality=92)
def main(tag):
    cfg=json.loads((R03/"config/clicks/B1.json").read_text())
    hist=json.loads((R02/"config/clicks_B_v03b.json").read_text())["anchors"][0]["clicks"]
    if tag=="rescue":
        a=json.loads((P/"config/late_clicks.json").read_text());cfg.update(a)
    end=49 if tag=="smoke" else 185
    settings={"prefix":{"0":hist},"fresh_state_anchors":cfg,"seed":0,"bf16":True,"tf32":True,"mocap_frames":end+1,"offload_video_to_cpu":False if tag=="smoke" else True,"offload_state_to_cpu":False}
    (P/f"config/sam_{tag}.json").write_text(json.dumps(settings,indent=2))
    torch.manual_seed(0);torch.cuda.manual_seed_all(0);np.random.seed(0);random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.cuda.reset_peak_memory_stats();t=time.monotonic(); output={}; anchors=[]
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        model=build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",str(SAM/"checkpoints/sam2.1_hiera_large.pt"),device="cuda",hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"])
        assert not model.non_overlap_masks and not model.non_overlap_masks_for_mem_enc
        def state():
            st=model.init_state(video_path=str(DATA/"images_processed"),offload_video_to_cpu=settings["offload_video_to_cpu"],offload_state_to_cpu=False)
            assert st["num_frames"]==186
            return st
        def phase(st,m,last,c):
            # Capture raw predicate results rather than forcing exclusivity.
            for obj,rows in c.items():
                x=np.asarray(rows); M,oid,score=model.add_new_points_or_box(st,m,int(obj),points=x[:,:2].astype("float32"),labels=x[:,2].astype("int32"))
                assert M==m
            preview={int(o):v for o,v in zip(oid,(score[:,0]>0).cpu().numpy())}
            ix=[]
            for n,ids,logits in model.propagate_in_video(st,start_frame_idx=m,max_frame_num_to_track=last-m):
                assert list(ids)==[0,1,2,3]; ix.append(n)
                output[n]=(logits[:,0]>0).cpu().numpy()
            assert ix==list(range(m,last+1))
            for obj in map(int,c):
                idx=st["obj_id_to_idx"][obj]
                assert m in st["output_dict_per_obj"][idx]["cond_frame_outputs"]
                anchors.append(dict(M=m,id=obj,preview_pixels=int(preview[obj].sum()),propagated_pixels=int(output[m][obj].sum()),xor=int(np.count_nonzero(preview[obj]^output[m][obj]))))
            print("anchor committed",m,"through",last,anchors[-len(c):],flush=True)
        if tag!="smoke":
            st=state();phase(st,0,39,hist);del st;torch.cuda.empty_cache()
        st=state()
        ai=sorted(int(k) for k in cfg if int(k)<=end)
        for j,m in enumerate(ai):
            phase(st,m,ai[j+1] if j+1<len(ai) else end,cfg[str(m)])
    first=40 if tag=="smoke" else 0
    assert sorted(output)==list(range(first,end+1))
    raw=np.stack([output[i] for i in range(first,end+1)])
    out=P/f"masks/{tag}.npz";np.savez_compressed(out,M=np.arange(first,end+1),S=np.arange(first,end+1)*2,ids=[0,1,2,3],masks=raw)
    if tag!="smoke":plot(raw,tag)
    r={"frames":len(raw),"shape":list(raw.shape),"first_M":first,"seconds":time.monotonic()-t,"allocated_peak_mib":torch.cuda.max_memory_allocated()/2**20,"reserved_peak_mib":torch.cuda.max_memory_reserved()/2**20,"torch":torch.__version__,"device":torch.cuda.get_device_name(),"out_sha256":sha(out),"anchors":anchors}
    (P/f"logs/sam_{tag}.json").write_text(json.dumps(r,indent=2));print(r,flush=True)
if __name__=="__main__":
    tag=sys.argv[1]
    preflight() if tag=="preflight" else main(tag)
