import argparse, json, random, time, hashlib
from pathlib import Path
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor
P=Path(__file__).resolve().parents[1]
R=P.parents[2]
H=P.parent/"20261209-video01-arm-split-5060-r02"
S=P.parent/"20261209-video01-arm-split-5090-r01"/"intermediate/pi3_shared"
sam=R/"dancingbox/DancingBox/step1_bbox/sam2"
weights=sam/"checkpoints/sam2.1_hiera_large.pt"
baseline=H/"outputs/B_v03b/full/threshold_masks.npz"

def setup():
    cfg=json.loads((H/"config/clicks_B_v03b.json").read_text())
    m40=cfg["anchors"][1]["clicks"]
    a=dict(m40); a["3"]=m40["3"]+[[471,136,0],[492,133,0],[457,136,0]]
    b=dict(a); b["4"]=[[471,136,1],[485,135,1],[494,132,1],[397,136,0],[430,153,0],[345,142,0],[466,121,0]]
    b46=[[371,115,1],[379,112,1],[428,89,1],[422,92,1],[328,132,0],[392,113,0],[458,75,0],[482,67,0]]
    b47=[[371,117,1],[417,89,1],[424,86,1],[329,132,0],[389,112,0],[446,80,0],[467,72,0],[481,67,0]]
    for tag,start,fix in [("A1",a,{}),("A2",b,{}),("B1",m40,{"46":{"3":b46}}),("B2",m40,{"47":{"3":b47}})]:
        with (P/f"config/clicks/{tag}.json").open("x") as file: json.dump({"40":start,**fix},file,indent=2)
        with (P/f"config/experiments/{tag}.json").open("x") as file:
            json.dump(dict(seed=0,dtype="bfloat16",tf32=True,initial_frame=40,frames_full=list(range(68)),frames_smoke=list(range(40,50)),preserve_history_0_39=True,add_all_frames_to_correct_as_cond=True,clicks=f"config/clicks/{tag}.json",m_to_s="S=2*M",fps=15),file,indent=2)

def infer(tag, attempt):
    cfg=json.loads((P/f"config/clicks/{tag}.json").read_text())
    out=P/f"outputs/masks/{tag}/{attempt}"; out.mkdir(parents=True,exist_ok=False)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    end=49 if attempt=="smoke" else 67
    ids=list(map(int,cfg["40"])); res={}; t=time.monotonic()
    if attempt!="smoke":
        with np.load(baseline) as z:
            assert list(z["ids"])==[0,1,2,3] and list(z["mocap"])==list(range(68))
            orig=z["masks"][:40]
        for i,frame in enumerate(orig):
            res[i]=list(frame)+([np.zeros_like(frame[0])] if 4 in ids else [])
    assert len(list((S/"images_processed").glob("*.jpg")))==68
    print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),weights,flush=True)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        model=build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",str(weights), device="cuda",hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"])
        assert model.add_all_frames_to_correct_as_cond and not model.non_overlap_masks and not model.non_overlap_masks_for_mem_enc and not model.clear_non_cond_mem_around_input
        st=model.init_state(video_path=str(S/"images_processed"))
        for i,(m,click) in enumerate(cfg.items()):
            m=int(m)
            last=int(list(cfg)[i+1]) if i+1<len(cfg) else end
            for obj,rows in click.items():
                q=np.asarray(rows)
                f,oi,logit=model.add_new_points_or_box(st,m,int(obj),points=q[:,:2].astype(np.float32),labels=q[:,2].astype(np.int32))
                assert f==m
            ante=(logit[:,0]>0).cpu().numpy()
            for f,oi,logit in model.propagate_in_video(st,start_frame_idx=m,max_frame_num_to_track=last-m):
                assert list(oi)==ids
                res[f]=(logit[:,0]>0).cpu().numpy()
            for obj in map(int,click):
                idx=st["obj_id_to_idx"][obj]
                assert m in st["output_dict_per_obj"][idx]["cond_frame_outputs"]
                assert np.array_equal(ante[ids.index(obj)],res[m][ids.index(obj)])
            print("committed",m,list(click),"through",last,flush=True)
    frames=np.arange(40 if attempt=="smoke" else 0,end+1); assert sorted(res)==list(frames)
    np.savez_compressed(out/"threshold_masks.npz",mocap=frames,ids=ids,masks=np.stack([res[m] for m in frames]))
    stats=dict(seconds=time.monotonic()-t,peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,sha256=hashlib.sha256((out/"threshold_masks.npz").read_bytes()).hexdigest())
    (out/"timings.json").write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("attempt",nargs="?");a=p.parse_args()
    setup() if a.tag=="setup" else infer(a.tag,a.attempt)
