import csv, json
import numpy as np
from PIL import Image,ImageDraw
from infer import P,H,S,baseline,weights,build_sam2_video_predictor,torch,random
def main():
    clicks=json.loads((H/"config/clicks_B_v03b.json").read_text())["anchors"][1]["clicks"]
    tag=P/"outputs/masks/C1/short";tag.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(0);torch.cuda.manual_seed_all(0);np.random.seed(0);random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        model=build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml",str(weights),device="cuda",hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"])
        res={}
        for reverse,last in [(True,39),(False,42)]:
            st=model.init_state(video_path=str(S/"images_processed"))
            for obj,q in clicks.items():
                a=np.asarray(q)
                model.add_new_points_or_box(st,40,int(obj),points=a[:,:2].astype(np.float32),labels=a[:,2].astype(np.int32))
            for f,oi,l in model.propagate_in_video(st,start_frame_idx=40,max_frame_num_to_track=abs(last-40),reverse=reverse):
                assert list(oi)==[0,1,2,3]
                m=(l[:,0]>0).cpu().numpy()
                if f in res: assert np.array_equal(m,res[f])
                res[f]=m
    assert sorted(res)==[39,40,41,42]
    np.savez_compressed(tag/"threshold_masks.npz",mocap=list(range(39,43)),ids=[0,1,2,3],masks=np.stack([res[i] for i in range(39,43)]))
    with np.load(baseline) as b:orig=b["masks"][39:43]
    rows=[]
    for i,m in enumerate(range(39,43)):
        for name,a in [("B_v03b",orig[i]),("C1",res[m])]:
            ry,rx=np.where(a[3]); xy=[float(rx.mean()),float(ry.mean())] if rx.size else None
            rows.append({"variant":name,"M":m,"S":2*m,"forearm_area":int(a[3].sum()),"intersection":int((a[2]&a[3]).sum()),"center":xy,"forearm_probe_382_151":int(a[3,151,382]) if m==39 else None,"upper_probe_332_150":int(a[3,150,332]) if m==39 else None})
        im=Image.open(S/f"images_processed/{m:05d}.jpg").convert("RGB")
        buf=np.asarray(im).astype(float).copy()
        for obj,col in [(2,[50,240,50]),(3,[250,60,60])]:
            ma=res[m][obj];buf[ma]=.52*buf[ma]+.48*np.asarray(col)
        im=Image.fromarray(buf.astype("uint8"));di=ImageDraw.Draw(im);di.text((5,5),f"C1 M{m} S{2*m}",fill="white")
        im.save(P/f"overlays/keyframes/C1_M{m}.png")
    with (P/"audit/seam_short.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(rows))
if __name__=="__main__":main()
