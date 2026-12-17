import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch,random
from sam2.build_sam import build_sam2_video_predictor
P=Path(__file__).resolve().parents[1];R=P.parents[2]
V=R/"dancingbox/results_5090/camera_tests/video_01"
S=P/"inputs/working_pi3"; sam=R/"dancingbox/DancingBox/step1_bbox/sam2"
def render(masks,tag):
    o=P/f"overlays/segmentation/{tag}";o.mkdir(parents=True,exist_ok=False)
    frames=masks.shape[0]
    for k in range(0,frames,48):
        sheet=Image.new("RGB",(128*8,148*6))
        for j,m in enumerate(range(k,min(k+48,frames))):
            im=Image.open(S/f"images_processed/{m:05d}.jpg").convert("RGB")
            z=np.asarray(im).astype(float).copy()
            for mask,col in zip(masks[m],[(50,240,90),(240,70,50)]):z[mask]=.52*z[mask]+.48*np.asarray(col)
            im=Image.fromarray(z.astype("uint8")).resize((128,128))
            x=j%8*128;y=j//8*148
            sheet.paste(im,(x,y))
            ImageDraw.Draw(sheet).text((x+2,y+130),f"M{m} S{2*m}",fill="white")
        sheet.save(o/f"contact_{k:03d}.jpg",quality=90)
def main(tag):
    end=7 if tag=="smoke" else 185
    with (V/"input/clicks.json").open() as f: c=json.load(f)
    recover=P/f"config/sam2/{tag}.json"
    cfg=json.loads(recover.read_text()) if recover.exists() else {"anchors":{"0":{i:c[i] for i in ("1","2")}}}
    if not recover.exists(): recover.write_text(json.dumps(cfg,indent=2))
    rng=0;random.seed(rng);np.random.seed(rng);torch.manual_seed(rng);torch.cuda.manual_seed_all(rng)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.cuda.reset_peak_memory_stats(); start=time.monotonic()
    res={}
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        model=build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",str(sam/"checkpoints/sam2.1_hiera_large.pt"),device="cuda",hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"])
        st=model.init_state(video_path=str(S/"images_processed"),offload_video_to_cpu=True,offload_state_to_cpu=True)
        assert st["num_frames"]==186
        anchors=sorted(int(k) for k in cfg["anchors"] if int(k)<=end)
        assert anchors[0]==0
        for j,m in enumerate(anchors):
            last=anchors[j+1] if j+1<len(anchors) else end
            for obj,rows in cfg["anchors"][str(m)].items():
                q=np.asarray(rows)
                n,ii,logits=model.add_new_points_or_box(st,m,int(obj),points=q[:,:2].astype(np.float32),labels=q[:,2].astype(np.int32))
                assert n==m
            ante=(logits[:,0]>0).cpu().numpy()
            for n,ii,logits in model.propagate_in_video(st,start_frame_idx=m,max_frame_num_to_track=last-m):
                assert list(ii)==[1,2]
                res[n]=(logits[:,0]>0).cpu().numpy()
            for obj in cfg["anchors"][str(m)]:
                idx=st["obj_id_to_idx"][int(obj)]
                assert m in st["output_dict_per_obj"][idx]["cond_frame_outputs"]
                print("anchor preview xor",m,obj,int(np.count_nonzero(res[m][int(obj)-1]^ante[int(obj)-1])),flush=True)
            print("committed",m,"through",last,flush=True)
    assert sorted(res)==list(range(end+1))
    a=np.stack([res[m] for m in range(end+1)])
    np.savez_compressed(P/f"masks/{tag}.npz",mocap=np.arange(end+1),ids=[1,2],masks=a)
    render(a,tag)
    stats={"torch":torch.__version__,"device":torch.cuda.get_device_name(),"seed":rng,"bf16":True,"tf32":True,"video_offload":True,"state_offload":True,"peak_mib":torch.cuda.max_memory_allocated()/2**20,"seconds":time.monotonic()-start,"shape":list(a.shape)}
    (P/f"logs/sam_{tag}.json").write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=="__main__":main(sys.argv[1])

